# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live metrics of a run on virtual time."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from prometheus_client import generate_latest
from pytest import param

from aiperf.session_replay.agents import LINGER_MS, AgentState
from aiperf.session_replay.driver import ReplayDriver, ReplayRecorder, RunClock
from aiperf.session_replay.metrics import ReplayMetrics, serve_metrics
from aiperf.session_replay.requests import SessionRequest, build_request
from aiperf.session_replay.schedule import ReplaySchedule
from aiperf.session_replay.targets import OnTimeTarget, OnTimeTargets
from aiperf.session_replay.transport import AttemptResult
from aiperf.session_replay.users import UserReplay
from tests.unit.session_replay.conftest import MakeSchedule, one_template, user

GOLD = {"tier": "gold", "policy_class": "standard"}
SILVER = {"tier": "silver", "policy_class": "standard"}
STANDARD = {"standard": {"slo_ttft_ms": 8_000, "slo_itl_ms": 40}}
TARGETS = OnTimeTargets(STANDARD, {"gold": 0.5})
ROOT = {
    "tier": "gold",
    "family_id": "cp000000000000:t0:main",
    "member": "00",
    "role": "root",
    "session": "cp000000000000:t0:main",
    "parent": "",
}
SUBAGENT = ROOT | {
    "member": "01",
    "role": "subagent",
    "session": "cp000000000000:t0:sub",
    "parent": "cp000000000000:t0:main",
}

# The turns run one after another: r0 on "main", r1 on its sub-agent, r2 on "main".
CHAIN = one_template(
    ["t0:r0", "t0:main", 4, 2, 0.0, [], -1, 0, [0]],
    ["t0:r1", "t0:sub", 4, 2, 0.0, [[0, 1, 0.0, 1]], -1, 0, [0]],
    ["t0:r2", "t0:main", 4, 2, 0.0, [[1, 1, 0.0, 0]], -1, 0, [0]],
)

virtual_time = [
    pytest.mark.looptime,
    pytest.mark.usefixtures("time_traveler_no_patch_sleep"),
]


class Run:
    """A replay against ``serve``, with the metrics at hand."""

    def __init__(
        self,
        schedule: ReplaySchedule,
        output: Path,
        serve: Callable[[Run, SessionRequest, Callable[[], None]], Awaitable[Any]],
        targets: OnTimeTargets = TARGETS,
        per_agent: bool = True,
    ) -> None:
        self.clock = RunClock()
        self.users = UserReplay(schedule)
        self.metrics = ReplayMetrics(
            self.users, self.clock.now_ms, targets, per_agent=per_agent
        )
        self.output = output
        self.serve = serve

    async def play(self) -> Run:
        with ReplayRecorder(self.output / "run", {}) as recorder:
            await ReplayDriver(
                self.users, self._send, recorder, self.clock, self.metrics
            ).run()
        return self

    async def _send(
        self, request: SessionRequest, on_first_token: Callable[[], None]
    ) -> AttemptResult:
        result = await self.serve(self, request, on_first_token)
        return result or self.served(request)

    def served(self, request: SessionRequest) -> AttemptResult:
        now_ms = self.clock.now_ms()
        return AttemptResult(200, now_ms, now_ms, request.max_tokens)

    def value(self, name: str, labels: dict[str, str]) -> float | None:
        return self.metrics.registry.get_sample_value(
            f"aiperf_session_replay_{name}", labels
        )

    def state(self, labels: dict[str, str]) -> float | None:
        return self.value("agent_state", labels)


async def serve_at_once(
    run: Run, request: SessionRequest, on_first_token: Callable[[], None]
) -> None:
    on_first_token()


class TestOnTimeTargets:
    # fmt: off
    @pytest.mark.parametrize(
        ("target", "ttft_ms", "itl_ms", "met"),
        [
            param(OnTimeTarget(8_000, 40), 8_000, 40, True, id="at-both-limits"),
            param(OnTimeTarget(8_000, 40), 10, None, True, id="one-token-has-no-itl"),
            param(OnTimeTarget(8_000, 40), 8_001, 10, False, id="late-first-token"),
            param(OnTimeTarget(8_000, 40), 10, 41, False, id="slow-tokens"),
            param(OnTimeTarget(8_000, 40), None, 1, False, id="no-first-token"),
            param(OnTimeTarget(None, 200), None, 150, True, id="ttft-not-checked"),
        ],
    )
    # fmt: on
    def test_is_met(
        self, target: OnTimeTarget, ttft_ms: float | None, itl_ms: float | None, met: bool
    ) -> None:
        assert target.is_met(ttft_ms, itl_ms) is met

    def test_from_policy_reads_targets_and_goals(self, tmp_path: Path) -> None:
        policy = tmp_path / "policy.yaml"
        policy.write_text(
            """
policy_classes:
  - {name: standard, slo_ttft_ms: 8000, slo_itl_ms: 40}
  - {name: best_effort, slo_itl_ms: 100}
  - {name: open}
request_classifier:
  parameters:
    tiers:
      gold: {share: 8, on_time: 0.90}
      bronze: {share: 1, class: best_effort}
"""
        )
        targets = OnTimeTargets.from_policy(policy)
        assert targets.get("gold", "standard") == OnTimeTarget(8_000, 40, 0.9)
        assert targets.get("silver", "standard") == OnTimeTarget(8_000, 40, None)
        assert targets.get("bronze", "best_effort") == OnTimeTarget(None, 100, None)
        assert targets.tiers == ("gold", "bronze")
        assert targets.get("gold", "open") is None
        assert targets.get("gold", "missing") is None

    def test_from_policy_without_goals(self, tmp_path: Path) -> None:
        policy = tmp_path / "policy.yaml"
        policy.write_text("policy_classes:\n  - {name: standard, slo_itl_ms: 40}\n")
        targets = OnTimeTargets.from_policy(policy)
        assert targets.get("gold", "standard") == OnTimeTarget(None, 40, None)

    # fmt: off
    @pytest.mark.parametrize(
        ("written", "expected"),
        [
            param("tier_order: [gold, silver, bronze]", ("gold", "silver", "bronze"), id="tier-order"),
            param("tier_order: [bronze, gold, silver]", ("bronze", "gold", "silver"), id="not-by-name"),
            param("", ("silver", "bronze", "gold"), id="older-file-without-it"),
        ],
    )
    # fmt: on
    def test_from_policy_ranks_the_tiers(
        self, tmp_path: Path, written: str, expected: tuple[str, ...]
    ) -> None:
        policy = tmp_path / "policy.yaml"
        policy.write_text(
            f"""
request_classifier:
  parameters:
    {written}
    tiers:
      silver: {{on_time: 0.70}}
      bronze: {{class: best_effort}}
      gold: {{on_time: 0.90}}
"""
        )
        targets = OnTimeTargets.from_policy(policy)
        assert targets.tiers == expected
        assert targets.goals == {"silver": 0.70, "gold": 0.90}


class TestTurns:
    pytestmark = virtual_time

    # fmt: off
    @pytest.mark.parametrize(
        ("ttft_target_ms", "on_time"),
        [
            param(8_000, 1, id="within-target"),
            param(6_000, 0, id="late-once-the-retries-count"),
        ],
    )
    # fmt: on
    async def test_retried_turn_is_one_turn_timed_from_its_first_attempt(
        self,
        make_schedule: MakeSchedule,
        tmp_path: Path,
        ttft_target_ms: float,
        on_time: int,
    ) -> None:
        attempts = 0

        async def serve(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> AttemptResult | None:
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                return AttemptResult(429, error="busy")
            await asyncio.sleep(0.1)

        targets = OnTimeTargets({"standard": {"slo_ttft_ms": ttft_target_ms}})
        schedule = make_schedule(user("gold", 1))
        run = await Run(schedule, tmp_path, serve, targets).play()
        expected = {
            "turns_sent_total": 1,
            "turns_refused_total": 1,
            "retries_total": 2,
            "turns_served_total": 1,
            "errors_total": 0,
            "output_tokens_total": 1,
            "on_time_output_tokens_total": on_time,
            "turns_on_time_total": on_time,
        }
        assert {name: run.value(name, GOLD) for name in expected} == expected
        assert run.value("ttft_seconds_sum", GOLD) == pytest.approx(6.1, abs=0.01)

    async def test_wait_between_turns_is_think_time_and_cooldown(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        templates = [
            *one_template(
                ["t0:r0", "t0:s", 4, 1, 0.0, [], -1, 0, [0]],
                ["t0:r1", "t0:s", 4, 1, 0.0, [[0, 1, 1_000, 0]], -1, 0, [0]],
            ),
            {"i": 1, "blocks": 1, "nodes": [["t1:r0", "s", 4, 1, 0.0, [], -1, 0, [0]]]},
        ]
        schedule = make_schedule(user("gold", 0, 1), templates=templates, hints=None)
        run = await Run(schedule, tmp_path, serve_at_once, OnTimeTargets()).play()
        assert run.value("wait_between_turns_seconds_count", GOLD) == 2
        total = run.value("wait_between_turns_seconds_sum", GOLD)
        assert total == pytest.approx(1 + 2, abs=0.01)
        assert run.value("turns_served_total", GOLD) == 3
        assert run.value("turns_on_time_total", GOLD) == 0, "no target, never on time"


class TestUserGauges:
    pytestmark = virtual_time

    async def test_gauges_follow_a_user_from_first_request_to_last(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        names = ("users_in_turn", "users_waiting_next_turn", "users_never_served")

        def gauges(run: Run, labels: dict[str, str]) -> tuple[float | None, ...]:
            return tuple(run.value(name, labels) for name in names)

        in_first_turn = []

        async def serve(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> AttemptResult | None:
            if request.user == 1:
                return AttemptResult(500, error="boom")
            if run.value("turns_served_total", GOLD) == 0:
                in_first_turn.append(gauges(run, GOLD))

        # Gold waits out the cooldown (2 s), silver the longer one after a failure.
        schedule = make_schedule(user("gold", 1, 1), user("silver", 1, 1))
        run = Run(schedule, tmp_path, serve)
        assert gauges(run, GOLD) == (0, 0, 0)
        playing = asyncio.create_task(run.play())
        await run.clock.sleep_until(1_000)
        assert in_first_turn == [(1, 0, 1)]
        assert gauges(run, GOLD) == (0, 1, 0)
        assert gauges(run, SILVER) == (0, 1, 1)
        await playing
        assert gauges(run, GOLD) == (0, 0, 0)
        assert gauges(run, SILVER) == (0, 0, 1)
        assert run.value("errors_total", SILVER) == 2


class TestAgents:
    pytestmark = virtual_time

    async def test_state_follows_waits_refusals_and_streaming(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        async def serve(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> AttemptResult | None:
            if request.request_id.endswith("r0"):
                await asyncio.sleep(9)
            elif request.request_id.endswith("r1") and not run.value(
                "turns_refused_total", GOLD
            ):
                return AttemptResult(429, error="busy")
            on_first_token()
            await asyncio.sleep(1)
            now_ms = run.clock.now_ms()
            return AttemptResult(200, now_ms - 1_000, now_ms - 990, 2)

        schedule = make_schedule(user("gold", 0), templates=CHAIN, hints=None)
        run = Run(schedule, tmp_path, serve)
        assert run.state(ROOT) is None
        playing = asyncio.create_task(run.play())
        # r0 0-10 s with its first token at 9 s, r1 refused at 10 s and served
        # 12-13 s, r2 13-14 s.
        S = AgentState
        # fmt: off
        for at_s, root, subagent, why in (
            (4, S.WAITING, None, "r0 sent"),
            (8.5, S.WAITING_LATE, None, "past the 8 s TTFT target"),
            (9.5, S.STREAMING_LATE, None, "r0's first token was late"),
            (11, S.BETWEEN_TURNS_BEHIND, S.REFUSED, "0 of 1 on time, goal 0.5"),
            (12.5, S.BETWEEN_TURNS_BEHIND, S.STREAMING, "r1 served in time"),
            (13.5, S.STREAMING_BEHIND, S.FINISHED, "in time, but still 0 of 1"),
        ):
        # fmt: on
            await run.clock.sleep_until(at_s * 1_000)
            assert (run.state(ROOT), run.state(SUBAGENT)) == (root, subagent), why
        await playing
        assert run.state(ROOT) == run.state(SUBAGENT) == S.FINISHED
        for labels, sent, on_time in ((ROOT, 2, 1), (SUBAGENT, 1, 1)):
            assert run.value("agent_turns_sent", labels) == sent, "retries not counted"
            assert run.value("agent_turns", labels) == sent
            assert run.value("agent_turns_on_time", labels) == on_time
        # Each session's latest turn. The refused one counts from its first attempt.
        for labels, ttft_s in ((ROOT, 0), (SUBAGENT, 2)):
            ttft = run.value("agent_last_ttft_seconds", labels)
            assert ttft == pytest.approx(ttft_s, abs=0.01)
        await run.clock.sleep_until(run.clock.now_ms() + LINGER_MS)
        assert run.state(ROOT) is None
        assert run.value("agent_last_ttft_seconds", ROOT) is None
        assert run.value("families_finished_total", {"tier": "gold"}) == 1

    async def test_turns_in_flight_are_counted_one_by_one(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        # One agent: r0 waits 10 s, r1 is sent a second later and streams from the start.
        templates = one_template(
            ["t0:r0", "t0:main", 4, 1, 0.0, [], -1, 0, [0]],
            ["t0:r1", "t0:main", 4, 1, 0.0, [[0, 0, 1_000, 0]], -1, 0, [0]],
        )

        async def serve(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> None:
            if request.request_id.endswith("r0"):
                await asyncio.sleep(10)
            on_first_token()
            await asyncio.sleep(10)

        schedule = make_schedule(user("gold", 0), templates=templates, hints=None)
        run = Run(schedule, tmp_path, serve, per_agent=False)
        playing = asyncio.create_task(run.play())

        def in_flight() -> dict[str, float]:
            names = ("waiting", "waiting_late", "streaming", "streaming_late")
            values = {
                name: run.value("turns_in_flight", {"tier": "gold", "state": name})
                for name in names
            }
            return {name: value for name, value in values.items() if value}

        def oldest_wait() -> float | None:
            return run.value("oldest_wait_seconds", {"tier": "gold"})

        await run.clock.sleep_until(4_000)
        assert in_flight() == {"waiting": 1, "streaming": 1}
        assert oldest_wait() == pytest.approx(4, abs=0.01)
        await run.clock.sleep_until(9_000)
        assert in_flight() == {"waiting_late": 1, "streaming": 1}
        await run.clock.sleep_until(10_500)
        assert in_flight() == {"streaming_late": 1, "streaming": 1}
        assert oldest_wait() == 0
        await playing
        assert in_flight() == {}

    async def test_agent_of_a_tier_without_a_goal_is_never_behind(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        async def serve(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> None:
            await asyncio.sleep(9)
            on_first_token()

        schedule = make_schedule(user("gold", 0), templates=CHAIN, hints=None)
        run = Run(schedule, tmp_path, serve, OnTimeTargets(STANDARD))
        playing = asyncio.create_task(run.play())
        await run.clock.sleep_until(10_000)
        assert run.value("agent_turns", ROOT) == 1
        assert run.value("agent_turns_on_time", ROOT) == 0
        assert run.state(ROOT) == AgentState.BETWEEN_TURNS
        await playing

    async def test_last_ttft_is_of_the_turn_sent_last(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        # r0 gets its first token after r1, which was sent a second later.
        templates = one_template(
            ["t0:r0", "t0:main", 4, 1, 0.0, [], -1, 0, [0]],
            ["t0:r1", "t0:main", 4, 1, 0.0, [[0, 0, 1_000, 0]], -1, 0, [0]],
        )

        async def serve(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> None:
            await asyncio.sleep(5 if request.request_id.endswith("r0") else 2)
            on_first_token()

        schedule = make_schedule(user("gold", 0), templates=templates, hints=None)
        run = Run(schedule, tmp_path, serve)
        playing = asyncio.create_task(run.play())
        await run.clock.sleep_until(2_000)
        assert run.value("agent_last_ttft_seconds", ROOT) is None, "no token yet"
        await playing
        ttft = run.value("agent_last_ttft_seconds", ROOT)
        assert ttft == pytest.approx(2, abs=0.01)

    async def test_agents_are_only_counted_unless_asked_for(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        schedule = make_schedule(user("gold", 0), templates=CHAIN, hints=None)
        scrapes = []

        async def serve(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> None:
            on_first_token()
            scrapes.append(generate_latest(run.metrics.registry).decode())

        await Run(schedule, tmp_path, serve, per_agent=False).play()
        assert len(scrapes) == 3
        for scrape in scrapes:
            assert "session=" not in scrape
            assert (
                'aiperf_session_replay_agents_active{role="root",tier="gold"} 1.0'
                in scrape
            )

    async def test_worst_of_parallel_requests_is_shown_and_all_must_end(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        # The first request outlives the one sent after it, the session's last.
        templates = one_template(
            ["t0:r0", "t0:main", 4, 1, 0.0, [], -1, 0, [0]],
            ["t0:r1", "t0:main", 4, 1, 0.0, [[0, 0, 1_000, 0]], -1, 0, [0]],
            ["t0:r2", "t0:sub", 4, 1, 0.0, [[1, 1, 20_000, 1]], -1, 0, [0]],
        )

        async def serve(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> None:
            first = request.request_id.endswith("r0")
            if not first:
                on_first_token()
            await asyncio.sleep(5 if first else 2)

        schedule = make_schedule(user("gold", 0), templates=templates, hints=None)
        run = Run(schedule, tmp_path, serve)
        playing = asyncio.create_task(run.play())
        await run.clock.sleep_until(2_000)
        assert run.state(ROOT) == AgentState.WAITING, "one waits, one streams"
        await run.clock.sleep_until(4_000)
        assert run.state(ROOT) == AgentState.WAITING, "the last sent has ended"
        await run.clock.sleep_until(6_000)
        assert run.state(ROOT) == AgentState.FINISHED
        assert run.value("families_active", {"tier": "gold"}) == 1, "sub-agent to come"
        await playing
        assert run.value("families_active", {"tier": "gold"}) == 0

    # fmt: off
    @pytest.mark.parametrize(
        "scrapes_at_s",
        [
            param([42], id="scraped-while-the-late-turn-is-in-flight"),
            param([35, 42], id="scraped-before-the-late-turn-is-sent"),
        ],
    )
    # fmt: on
    async def test_session_that_sends_again_after_its_last_request_goes_on(
        self, make_schedule: MakeSchedule, tmp_path: Path, scrapes_at_s: list[int]
    ) -> None:
        # r2 is the deepest request, so it carries session-final. r3 is sent 40 s later.
        templates = one_template(
            ["t0:r0", "t0:main", 4, 1, 0.0, [], -1, 0, [0]],
            ["t0:r1", "t0:main", 4, 1, 0.0, [[0, 1, 0.0, 0]], -1, 0, [0]],
            ["t0:r2", "t0:main", 4, 1, 0.0, [[1, 1, 0.0, 0]], -1, 0, [0]],
            ["t0:r3", "t0:main", 4, 1, 0.0, [[0, 1, 40_000, 0]], -1, 0, [0]],
        )

        async def serve(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> None:
            if request.request_id.endswith("r3"):
                await asyncio.sleep(5)
            on_first_token()

        schedule = make_schedule(user("gold", 0), templates=templates, hints=None)
        run = Run(schedule, tmp_path, serve)
        playing = asyncio.create_task(run.play())
        for at_s in scrapes_at_s:
            await run.clock.sleep_until(at_s * 1_000)
            generate_latest(run.metrics.registry)
        assert run.state(ROOT) == AgentState.WAITING
        await playing
        assert run.state(ROOT) == AgentState.FINISHED
        assert run.value("agent_turns", ROOT) == 4
        for name in ("families_started_total", "families_finished_total"):
            assert run.value(name, {"tier": "gold"}) == 1

    def test_scrape_at_the_horizon_just_before_a_send_keeps_the_agent(
        self, make_schedule: MakeSchedule
    ) -> None:
        schedule = make_schedule(user("gold", 0), templates=CHAIN, hints=None)
        users, now_ms = UserReplay(schedule), 0.0
        metrics = ReplayMetrics(users, lambda: now_ms, TARGETS, per_agent=True)
        users.start()
        served = AttemptResult(200, output_tokens=2)
        for _ in range(3):
            (ready,) = users.pop_ready(now_ms)
            request = build_request(schedule, ready)
            if request.request_id.endswith("r2"):
                # Taken before the horizon, sent after a scrape that is past it.
                now_ms = schedule.horizon_ms
                generate_latest(metrics.registry)
            users.dispatched(ready, now_ms)
            metrics.offered(ready, request)
            if now_ms:
                now_ms += LINGER_MS
                generate_latest(metrics.registry)
            users.completed(ready, now_ms)
            metrics.ended(ready, request, served, arrival_ms=now_ms, end_ms=now_ms)
        value = metrics.registry.get_sample_value
        assert value("aiperf_session_replay_agent_state", ROOT) == AgentState.FINISHED
        assert value("aiperf_session_replay_families_finished_total", {"tier": "gold"}) == 1

    async def test_horizon_finishes_an_agent_waiting_for_its_next_turn(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        run = Run(
            make_schedule(user("gold", 0), horizon_s=0.4), tmp_path, serve_at_once
        )
        playing = asyncio.create_task(run.play())
        await run.clock.sleep_until(300)
        assert run.state(ROOT) == AgentState.BETWEEN_TURNS
        await run.clock.sleep_until(401)
        scrape = generate_latest(run.metrics.registry).decode()
        assert 'aiperf_session_replay_families_finished_total{tier="gold"} 1.0' in scrape
        assert run.state(ROOT) == AgentState.FINISHED
        await playing

    async def test_failed_play_finishes_its_family(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        async def fail(
            run: Run, request: SessionRequest, on_first_token: Callable[[], None]
        ) -> AttemptResult:
            return AttemptResult(500, error="boom")

        run = await Run(make_schedule(user("gold", 0)), tmp_path, fail).play()
        assert run.state(ROOT) == AgentState.FINISHED
        assert run.value("families_finished_total", {"tier": "gold"}) == 1
        assert run.value("family_size_sum", {"tier": "gold"}) == 1

    async def test_family_holds_sub_agents_of_sub_agents(
        self, make_schedule: MakeSchedule, tmp_path: Path
    ) -> None:
        templates = one_template(
            ["t0:r0", "t0:main", 4, 1, 0.0, [], -1, 0, [0]],
            ["t0:r1", "t0:sub", 4, 1, 0.0, [[0, 1, 0.0, 1]], -1, 0, [0]],
            ["t0:r2", "t0:deep", 4, 1, 0.0, [[1, 1, 0.0, 1]], -1, 0, [0]],
        )
        schedule = make_schedule(user("gold", 0), templates=templates, hints=None)
        run = await Run(schedule, tmp_path, serve_at_once).play()
        deep = SUBAGENT | {
            "member": "02",
            "session": "cp000000000000:t0:deep",
            "parent": SUBAGENT["session"],
        }
        assert run.state(ROOT) == run.state(SUBAGENT) == run.state(deep) == 7
        tier = {"tier": "gold"}
        assert run.value("families_started_total", tier) == 1
        assert run.value("subagents_started_total", tier) == 2
        assert run.value("family_size_sum", tier) == 3


def test_targets_are_reported_in_the_order_of_the_policy(
    make_schedule: MakeSchedule,
) -> None:
    classes = STANDARD | {"best_effort": {"slo_itl_ms": 100}}
    targets = OnTimeTargets(classes, {"gold": 0.9}, ("silver", "gold", "platinum"))
    schedule = make_schedule(user("gold", 1), user("bronze", 1), user("silver", 1))
    metrics = ReplayMetrics(UserReplay(schedule), lambda: 0.0, targets)
    bronze = {"tier": "bronze", "policy_class": "best_effort"}
    # fmt: off
    for name, labels, value in (
        ("tier_order", {"tier": "silver"}, 0),
        ("tier_order", {"tier": "gold"}, 1),
        ("tier_order", {"tier": "bronze"}, 2),
        ("tier_order", {"tier": "platinum"}, None),
        ("on_time_goal_ratio", {"tier": "gold"}, 0.9),
        ("on_time_goal_ratio", {"tier": "bronze"}, None),
        ("ttft_target_seconds", GOLD, 8),
        ("ttft_target_seconds", bronze, None),
        ("itl_target_seconds", bronze, 0.1),
    ):
    # fmt: on
        got = metrics.registry.get_sample_value(f"aiperf_session_replay_{name}", labels)
        assert got == value, (name, labels)


async def test_serve_metrics_has_every_series_before_the_run(
    make_schedule: MakeSchedule,
) -> None:
    users = UserReplay(make_schedule(user("gold", 0), user("silver", 1)))
    metrics = ReplayMetrics(users, lambda: 0.0, TARGETS)
    async with (
        serve_metrics(metrics.registry, port=0, linger_seconds=0) as port,
        aiohttp.ClientSession() as session,
        session.get(f"http://127.0.0.1:{port}/metrics") as response,
    ):
        assert response.headers["Content-Type"].startswith("text/plain")
        lines = (await response.text()).splitlines()
    for line in (
        'aiperf_session_replay_turns_on_time_total{policy_class="standard",tier="silver"} 0.0',
        'aiperf_session_replay_ttft_seconds_count{policy_class="standard",tier="gold"} 0.0',
        'aiperf_session_replay_users_in_turn{policy_class="standard",tier="gold"} 0.0',
        'aiperf_session_replay_families_active{tier="gold"} 0.0',
        'aiperf_session_replay_agents_active{role="subagent",tier="gold"} 0.0',
        'aiperf_session_replay_family_size_count{tier="silver"} 0.0',
    ):
        assert line in lines
    assert not any(
        line.startswith("aiperf_session_replay_agent_state{") for line in lines
    )
