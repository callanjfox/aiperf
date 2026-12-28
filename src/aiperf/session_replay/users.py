# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The closed-loop users, independent of clock and transport.

- A user makes its plays one after another. A play starts at the later of the
  previous play's end plus the cooldown and the entry's ``at_ms``. It is skipped if
  that is at or after the entry's ``until_ms``.
- A request is ready once every dependency has released it and its delays have
  passed.
- A failed request fails its play: nothing more of it is sent, and the user's next
  play waits ``loss_cooldown_ms`` instead of ``cooldown_ms``.
- Nothing is sent at or after the horizon.

The caller takes requests from ``pop_ready`` and reports back with ``dispatched`` and
then ``completed`` or ``failed``.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from aiperf.session_replay.schedule import (
    ReplaySchedule,
    ReplayTemplate,
    RequestDependency,
)


@dataclass(slots=True, eq=False)
class UserPlay:
    """One user's copy of a template."""

    user: int
    template: ReplayTemplate
    key: str
    """Six digits of user index, then six of plan position. Unique in the schedule."""
    ready_after_ms: list[float]
    """Per request, the earliest send time known so far."""
    waiting_on: list[int]
    """Per request, how many dependencies have not released it yet."""
    done: int = 0
    in_flight: int = 0
    failed: bool = False
    settled: bool = False


@dataclass(slots=True, frozen=True)
class ReadyRequest:
    """A request that can be sent now."""

    play: UserPlay
    index: int
    """Index of the request in the play's template."""
    ready_at_ms: float


@dataclass(slots=True)
class UserReplay:
    """The state of every user of a schedule."""

    schedule: ReplaySchedule
    shard: tuple[int, int] = (0, 1)
    """``(index, count)``: play only the users with ``user % count == index``."""
    current_play: list[UserPlay | None] = field(init=False)
    """Each user's latest play, ``None`` before its first."""
    _next_entry: list[int] = field(init=False)
    _ready: list[tuple[float, int, UserPlay, int]] = field(
        init=False, default_factory=list
    )
    """Heap of (ready time, push order, play, request index)."""
    _pushed: int = field(init=False, default=0)
    _dependents: dict[int, list[list[tuple[int, RequestDependency]]]] = field(
        init=False, default_factory=dict
    )
    """Per template (by ``id``), the edges out of each request."""

    def __post_init__(self) -> None:
        self.current_play = [None] * len(self.schedule.users)
        self._next_entry = [0] * len(self.schedule.users)
        for template in self.schedule.templates:
            edges: list[list[tuple[int, RequestDependency]]] = [
                [] for _ in template.requests
            ]
            for index, request in enumerate(template.requests):
                for dependency in request.dependencies:
                    edges[dependency.request].append((index, dependency))
            self._dependents[id(template)] = edges

    def start(self) -> None:
        """Start this shard's users at time 0."""
        index, count = self.shard
        for user in range(index, len(self.schedule.users), count):
            self._start_next_play(user, 0.0)

    def next_ready_ms(self) -> float | None:
        """When the next request is ready, or ``None`` if none is before the horizon."""
        while self._ready and self._ready[0][2].failed:
            heapq.heappop(self._ready)
        if not self._ready or self._ready[0][0] >= self.schedule.horizon_ms:
            return None
        return self._ready[0][0]

    def pop_ready(self, now_ms: float) -> list[ReadyRequest]:
        """Take every request that is ready by ``now_ms``, earliest first."""
        ready: list[ReadyRequest] = []
        while (at_ms := self.next_ready_ms()) is not None and at_ms <= now_ms:
            _, _, play, index = heapq.heappop(self._ready)
            ready.append(ReadyRequest(play, index, at_ms))
        return ready

    def dispatched(self, ready: ReadyRequest, now_ms: float) -> None:
        """Record that a request was first sent at ``now_ms``."""
        ready.play.in_flight += 1
        self._release(ready, now_ms, on_dispatch=True)

    def completed(self, ready: ReadyRequest, now_ms: float) -> None:
        """Record that a request's response ended at ``now_ms``."""
        play = ready.play
        play.in_flight -= 1
        play.done += 1
        if not play.failed:
            self._release(ready, now_ms, on_dispatch=False)
        self._settle_if_over(play, now_ms)

    def failed(self, ready: ReadyRequest, now_ms: float) -> None:
        """Record that a request ended without a complete response."""
        ready.play.in_flight -= 1
        ready.play.failed = True
        self._settle_if_over(ready.play, now_ms)

    def _release(
        self, ready: ReadyRequest, now_ms: float, *, on_dispatch: bool
    ) -> None:
        play = ready.play
        for index, dependency in self._dependents[id(play.template)][ready.index]:
            if dependency.on_dispatch != on_dispatch:
                continue
            play.waiting_on[index] -= 1
            play.ready_after_ms[index] = max(
                play.ready_after_ms[index], now_ms + dependency.delay_ms
            )
            if play.waiting_on[index] == 0:
                self._push(play, index)

    def _push(self, play: UserPlay, index: int) -> None:
        heapq.heappush(
            self._ready, (play.ready_after_ms[index], self._pushed, play, index)
        )
        self._pushed += 1

    def _settle_if_over(self, play: UserPlay, now_ms: float) -> None:
        if play.in_flight or not (
            play.failed or play.done == len(play.template.requests)
        ):
            return
        play.settled = True
        schedule = self.schedule
        cooldown = schedule.loss_cooldown_ms if play.failed else schedule.cooldown_ms
        self._start_next_play(play.user, now_ms + cooldown)

    def _start_next_play(self, user: int, start_ms: float) -> None:
        entries = self.schedule.users[user].entries
        while self._next_entry[user] < len(entries):
            position = self._next_entry[user]
            entry = entries[position]
            self._next_entry[user] += 1
            at_ms = max(start_ms, entry.at_ms)
            if entry.until_ms is not None and at_ms >= entry.until_ms:
                continue
            if at_ms >= self.schedule.horizon_ms:
                return
            start_ms = at_ms
            template = self.schedule.templates[entry.template]
            if template.requests:
                self._start_play(user, position, template, start_ms)
                return

    def _start_play(
        self, user: int, position: int, template: ReplayTemplate, start_ms: float
    ) -> None:
        origin = min(template.requests[root].not_before_ms for root in template.roots)
        play = UserPlay(
            user=user,
            template=template,
            key=f"{user:06d}{position:06d}",
            ready_after_ms=[
                start_ms + max(0.0, request.not_before_ms - origin)
                for request in template.requests
            ],
            waiting_on=[len(request.dependencies) for request in template.requests],
        )
        self.current_play[user] = play
        for root in template.roots:
            self._push(play, root)
