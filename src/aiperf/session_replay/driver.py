# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Play a schedule against a live server and record every request.

- On HTTP 429 the same request is sent again, with the same turn id, after 2 s,
  doubling up to 30 s. Its arrival time stays the first attempt's.
- Any other failure fails the user's play.
- Nothing is sent at or after the horizon, retries included. Requests in flight finish.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import orjson

from aiperf.session_replay.metrics import ReplayMetrics
from aiperf.session_replay.requests import SessionRequest, build_request
from aiperf.session_replay.transport import AttemptResult
from aiperf.session_replay.users import ReadyRequest, UserReplay

FIRST_RETRY_MS = 2_000.0
MAX_RETRY_MS = 30_000.0
REFUSED_STATUS = 429

Send = Callable[[SessionRequest, Callable[[], None]], Awaitable[AttemptResult]]
"""Sends one attempt, calling back when its first token arrives."""


def retry_delay_ms(refusals: int) -> float:
    """Wait after a request's n-th refusal: 2, 4, 8, 16, 30, 30 ... seconds."""
    return min(FIRST_RETRY_MS * 2 ** (refusals - 1), MAX_RETRY_MS)


class RunClock:
    """Milliseconds since the run's start.

    Create it inside the event loop. ``start_epoch_ms`` places the start at a wall
    time, so several processes can share it.
    """

    def __init__(self, start_epoch_ms: float | None = None) -> None:
        self._loop = asyncio.get_running_loop()
        self._start_s = self._loop.time()
        if start_epoch_ms is not None:
            self._start_s += start_epoch_ms / 1000.0 - time.time()

    def now_ms(self) -> float:
        """Time since the start. Negative before it."""
        return (self._loop.time() - self._start_s) * 1000.0

    async def wait(self, event: asyncio.Event, until_ms: float | None) -> float:
        """Wait until the event is set or the clock reaches ``until_ms``.

        Returns the time. A timer can fire a rounding error early, so a wait that
        timed out returns at least ``until_ms``.
        """
        deadline = None if until_ms is None else self._start_s + until_ms / 1000.0
        try:
            async with asyncio.timeout_at(deadline):
                await event.wait()
        except TimeoutError:
            return max(until_ms, self.now_ms())
        return self.now_ms()

    async def sleep_until(self, until_ms: float) -> None:
        """Sleep until the clock reaches ``until_ms``."""
        await self.wait(asyncio.Event(), until_ms)


class ReplayRecorder:
    """Writes a run's files.

    ``<prefix>.settings.json`` at the start, then ``<prefix>.jsonl`` and
    ``<prefix>.refusals.jsonl`` a line at a time.
    """

    def __init__(self, prefix: Path, settings: dict[str, Any]) -> None:
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_name(f"{prefix.name}.settings.json").write_bytes(
            orjson.dumps(settings, option=orjson.OPT_INDENT_2)
        )
        self._requests = prefix.with_name(f"{prefix.name}.jsonl").open("wb")
        self._refusals = prefix.with_name(f"{prefix.name}.refusals.jsonl").open("wb")

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._requests.close()
        self._refusals.close()

    def request(self, record: dict[str, Any]) -> None:
        """Record a finished request."""
        self._requests.write(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))
        self._requests.flush()

    def attempt(self, record: dict[str, Any]) -> None:
        """Record an offer, a refusal or a retry."""
        self._refusals.write(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))
        self._refusals.flush()


@dataclass(slots=True)
class ReplayDriver:
    """Runs users until the horizon has passed and nothing is in flight."""

    users: UserReplay
    send: Send
    recorder: ReplayRecorder
    clock: RunClock
    metrics: ReplayMetrics
    _in_flight: int = field(init=False, default=0)
    _progress: asyncio.Event = field(init=False, default_factory=asyncio.Event)
    """Set when a request is sent or ends: both can make other requests ready."""

    async def run(self) -> None:
        """Play the schedule. An error in the driver itself stops the run."""
        self.users.start()
        now_ms = self.clock.now_ms()
        async with asyncio.TaskGroup() as tasks:
            while True:
                for ready in self.users.pop_ready(now_ms):
                    self._in_flight += 1
                    tasks.create_task(self._play_request(ready))
                next_ready_ms = self.users.next_ready_ms()
                if next_ready_ms is None and not self._in_flight:
                    return
                self._progress.clear()
                now_ms = await self.clock.wait(self._progress, next_ready_ms)

    async def _play_request(self, ready: ReadyRequest) -> None:
        request = build_request(self.users.schedule, ready)
        arrival_ms = self.clock.now_ms()
        self.users.dispatched(ready, arrival_ms)
        self._progress.set()
        self._record_attempt(request, "offer", arrival_ms)
        self.metrics.offered(ready, request)
        result, refusals = await self._send_until_accepted(request)
        end_ms = self.clock.now_ms()
        self._record_request(
            request,
            result,
            arrival_time_ms=arrival_ms,
            ready_at_ms=ready.ready_at_ms,
            terminal_time_ms=end_ms,
            refusals=refusals,
        )
        if result.status == 200:
            # Think time counts from the last token, not from the end of the stream.
            if result.last_token_ms is not None:
                end_ms = result.last_token_ms
            self.users.completed(ready, end_ms)
        else:
            self.users.failed(ready, end_ms)
        self.metrics.ended(ready, request, result, arrival_ms=arrival_ms, end_ms=end_ms)
        self._in_flight -= 1
        self._progress.set()

    async def _send_until_accepted(
        self, request: SessionRequest
    ) -> tuple[AttemptResult, int]:
        """Send a request until it is not refused. Returns how often it was."""
        refusals = 0
        while True:
            result = await self._attempt(request)
            if result.status != REFUSED_STATUS:
                return result, refusals
            refusals += 1
            self._record_attempt(request, "refused", self.clock.now_ms())
            self.metrics.refused(request, refusals)
            retry_at_ms = self.clock.now_ms() + retry_delay_ms(refusals)
            if retry_at_ms >= self.users.schedule.horizon_ms:
                result.error = "retry at or after the horizon"
                return result, refusals
            await self.clock.sleep_until(retry_at_ms)
            self._record_attempt(request, "retry", self.clock.now_ms())
            self.metrics.retried(request)

    async def _attempt(self, request: SessionRequest) -> AttemptResult:
        try:
            return await self.send(request, lambda: self.metrics.first_token(request))
        except Exception as e:
            return AttemptResult(0, error=f"{type(e).__name__}: {e}")

    def _record_attempt(self, request: SessionRequest, kind: str, t_ms: float) -> None:
        self.recorder.attempt(
            {
                "t": t_ms / 1000.0,
                "kind": kind,
                "uuid": _record_id(request),
                "class": self.users.schedule.users[request.user].policy_class,
                "session": request.session_id,
            }
        )

    def _record_request(
        self, request: SessionRequest, result: AttemptResult, **fields: float
    ) -> None:
        self.recorder.request(
            {
                "uuid": _record_id(request),
                "request_id": request.request_id,
                "session_id": request.session_id,
                **fields,
                "first_token_ms": result.first_token_ms,
                "last_token_ms": result.last_token_ms,
                "input_length": request.input_tokens,
                "output_length": result.output_tokens,
                "itl_ms": result.itl_ms,
                "status": result.status,
                "error": result.error,
            }
        )


def _record_id(request: SessionRequest) -> str:
    """The id that joins the two record files. The same in every run of a schedule."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, request.request_id))
