# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The driver on virtual time, against a function in place of a server."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import orjson
import pytest

from aiperf.session_replay.driver import (
    ReplayDriver,
    ReplayRecorder,
    RunClock,
    retry_delay_ms,
)
from aiperf.session_replay.dry_run import describe_request, dry_run
from aiperf.session_replay.metrics import ReplayMetrics
from aiperf.session_replay.requests import SessionRequest
from aiperf.session_replay.schedule import ReplaySchedule
from aiperf.session_replay.targets import OnTimeTargets
from aiperf.session_replay.transport import AttemptResult
from aiperf.session_replay.users import UserReplay
from tests.unit.session_replay.conftest import MakeSchedule, one_template, user

pytestmark = [
    pytest.mark.looptime,
    pytest.mark.usefixtures("time_traveler_no_patch_sleep"),
]

Server = Callable[[SessionRequest, RunClock], Awaitable[AttemptResult]]
Records = list[dict[str, Any]]


async def play(
    schedule: ReplaySchedule,
    server: Server,
    output: Path,
    shard: tuple[int, int] = (0, 1),
) -> tuple[Records, Records]:
    """Run a schedule. Returns its request records and its attempt records."""
    clock = RunClock()
    with ReplayRecorder(output / "run", {}) as recorder:
        users = UserReplay(schedule, shard)
        driver = ReplayDriver(
            users,
            lambda request, on_first_token: server(request, clock),
            recorder,
            clock,
            ReplayMetrics(users, clock.now_ms, OnTimeTargets()),
        )
        await driver.run()
    return tuple(
        [orjson.loads(line) for line in (output / name).read_bytes().splitlines()]
        for name in ("run.jsonl", "run.refusals.jsonl")
    )


async def serve_at_once(request: SessionRequest, clock: RunClock) -> AttemptResult:
    now_ms = clock.now_ms()
    return AttemptResult(200, now_ms, now_ms, request.max_tokens)


def test_retry_delay_ms_doubles_up_to_a_cap() -> None:
    delays = [retry_delay_ms(refusals) for refusals in range(1, 7)]
    assert delays == [2_000, 4_000, 8_000, 16_000, 30_000, 30_000]


async def test_driver_sends_what_the_dry_run_lists(
    make_schedule: MakeSchedule, tmp_path: Path
) -> None:
    schedule = make_schedule(user("gold", 0, 1), user("silver", 1, 0))
    sent: Records = []

    async def server(request: SessionRequest, clock: RunClock) -> AttemptResult:
        sent.append(describe_request(request, clock.now_ms()))
        return await serve_at_once(request, clock)

    await play(schedule, server, tmp_path)
    listed = dry_run(schedule)
    for lines in (sent, listed):
        lines.sort(key=lambda line: line["request_id"])
    times = [[line.pop("t_ms") for line in lines] for lines in (sent, listed)]
    assert sent == listed
    assert times[0] == pytest.approx(times[1], abs=1)


async def test_driver_shards_together_send_the_whole_schedule(
    make_schedule: MakeSchedule, tmp_path: Path
) -> None:
    schedule = make_schedule(*[user("gold", 0, 1)] * 3)
    whole, _ = await play(schedule, serve_at_once, tmp_path)
    shards = [
        (await play(schedule, serve_at_once, tmp_path, (i, 2)))[0] for i in (0, 1)
    ]
    ids = [{r["request_id"] for r in records} for records in (whole, *shards)]
    assert ids[1] | ids[2] == ids[0]
    assert not ids[1] & ids[2]


async def test_driver_resends_a_refused_request_unchanged_with_backoff(
    make_schedule: MakeSchedule, tmp_path: Path
) -> None:
    attempts: list[SessionRequest] = []

    async def server(request: SessionRequest, clock: RunClock) -> AttemptResult:
        attempts.append(request)
        if len(attempts) <= 2:
            return AttemptResult(429, error="busy")
        return await serve_at_once(request, clock)

    schedule = make_schedule(user("gold", 1))
    records, events = await play(schedule, server, tmp_path)
    assert len(attempts) == 3
    assert attempts[0] is attempts[1] is attempts[2]
    assert [(e["kind"], round(e["t"], 3)) for e in events] == [
        ("offer", 0),
        ("refused", 0),
        ("retry", 2),
        ("refused", 2),
        ("retry", 6),
    ]
    (record,) = records
    assert record["arrival_time_ms"] == pytest.approx(0, abs=1)
    assert record["first_token_ms"] == pytest.approx(6_000, abs=1)
    assert (record["status"], record["refusals"]) == (200, 2)
    assert {e["uuid"] for e in events} == {record["uuid"]}


async def test_driver_gives_up_a_retry_that_falls_at_the_horizon(
    make_schedule: MakeSchedule, tmp_path: Path
) -> None:
    async def server(request: SessionRequest, clock: RunClock) -> AttemptResult:
        return AttemptResult(429, error="busy")

    schedule = make_schedule(user("gold", 1), horizon_s=6)
    (record,), events = await play(schedule, server, tmp_path)
    assert [e["kind"] for e in events] == ["offer", "refused", "retry", "refused"]
    assert (record["status"], record["refusals"]) == (429, 2)
    assert record["error"] == "retry at or after the horizon"


@pytest.mark.parametrize("raises", [True, False])
async def test_driver_failure_ends_the_play_and_the_user_goes_on(
    make_schedule: MakeSchedule, tmp_path: Path, raises: bool
) -> None:
    async def server(request: SessionRequest, clock: RunClock) -> AttemptResult:
        if not request.request_id.endswith("t0:r0"):
            return await serve_at_once(request, clock)
        if raises:
            raise ConnectionError("gone")
        return AttemptResult(500, error="boom")

    schedule = make_schedule(user("gold", 0, 1))
    failed, served = (await play(schedule, server, tmp_path))[0]
    expected = (0, "ConnectionError: gone") if raises else (500, "boom")
    assert (failed["status"], failed["error"]) == expected
    assert served["request_id"] == "cp000000000001:t1:r0"
    assert served["arrival_time_ms"] == pytest.approx(20_000, abs=1)


async def test_driver_counts_think_time_from_the_last_token(
    make_schedule: MakeSchedule, tmp_path: Path
) -> None:
    async def server(request: SessionRequest, clock: RunClock) -> AttemptResult:
        first_ms = clock.now_ms()
        await asyncio.sleep(0.1)
        last_ms = clock.now_ms()
        await asyncio.sleep(0.3)
        return AttemptResult(200, first_ms, last_ms, 3)

    schedule = make_schedule(user("gold", 0))
    records, _ = await play(schedule, server, tmp_path)
    by_id = {r["request_id"].partition(":")[2]: r for r in records}
    assert by_id["t0:r0"]["terminal_time_ms"] == pytest.approx(400, abs=1)
    assert by_id["t0:r0"]["itl_ms"] == pytest.approx(50, abs=1)
    assert by_id["t0:r2"]["ready_at_ms"] == pytest.approx(600.5, abs=1)
    assert by_id["t0:r2"]["arrival_time_ms"] == pytest.approx(600.5, abs=1)


async def test_driver_sends_a_request_released_by_the_sending_of_another(
    make_schedule: MakeSchedule, tmp_path: Path
) -> None:
    async def server(request: SessionRequest, clock: RunClock) -> AttemptResult:
        await asyncio.sleep(5)
        return await serve_at_once(request, clock)

    templates = one_template(
        ["t0:r0", "t0:s", 4, 1, 0.0, [], -1, 0, [0]],
        ["t0:r1", "t0:s", 4, 1, 0.0, [[0, 0, 1_000, 0]], -1, 0, [0]],
    )
    schedule = make_schedule(user("gold", 0), templates=templates, hints=None)
    records, _ = await play(schedule, server, tmp_path)
    arrivals = [record["arrival_time_ms"] for record in records]
    assert arrivals == pytest.approx([0, 1_000], abs=1), "while the first is in flight"


async def test_driver_error_of_its_own_stops_the_run(
    make_schedule: MakeSchedule, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self: ReplayRecorder, record: dict[str, Any]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ReplayRecorder, "request", fail)
    with pytest.raises(ExceptionGroup) as error:
        await play(make_schedule(user("gold", 1)), serve_at_once, tmp_path)
    assert error.group_contains(OSError, match="disk full")


async def test_run_clock_start_can_be_a_wall_time_ahead() -> None:
    clock = RunClock(time.time() * 1000 + 5_000)
    assert clock.now_ms() == pytest.approx(-5_000, abs=1)
    await clock.sleep_until(0)
    assert clock.now_ms() == pytest.approx(0, abs=1)
