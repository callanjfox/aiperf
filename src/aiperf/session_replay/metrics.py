# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live Prometheus metrics of what users experience during a replay.

A turn is one request, timed from its first attempt: a refused turn that is sent
again stays one turn, and its TTFT includes the waits. A turn is on time if it is
served within the targets of its tier and policy class.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from aiohttp import web
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from aiperf.session_replay.agents import PREFIX, AgentMetrics
from aiperf.session_replay.requests import SessionRequest
from aiperf.session_replay.targets import OnTimeTargets
from aiperf.session_replay.transport import AttemptResult
from aiperf.session_replay.users import ReadyRequest, UserReplay

LABELS = ("tier", "policy_class")
# fmt: off
TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 300, 600)
ITL_BUCKETS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)
WAIT_BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600)
# fmt: on


@dataclass(slots=True)
class UserProgress:
    """What the user gauges need to know about a user."""

    in_flight: int = 0
    started: bool = False
    was_served: bool = False
    last_end_ms: float | None = None
    """End of the user's latest turn."""


class ReplayMetrics(Collector):
    """The run's Prometheus series, updated by the driver."""

    def __init__(
        self,
        users: UserReplay,
        now_ms: Callable[[], float],
        targets: OnTimeTargets,
        *,
        per_agent: bool = False,
    ) -> None:
        disable_created_metrics()
        self.registry = CollectorRegistry()
        self._users = users
        self._now_ms = now_ms
        self._labels = [(user.tier, user.policy_class) for user in users.schedule.users]
        self._targets = {pair: targets.get(*pair) for pair in self._labels}
        self._progress = [UserProgress() for _ in users.schedule.users]
        self._agents = AgentMetrics(
            users.schedule, now_ms, self.registry, per_agent=per_agent
        )
        self.registry.register(self)

        def counter(name: str, text: str) -> Counter:
            return Counter(PREFIX + name, text, LABELS, registry=self.registry)

        def histogram(name: str, text: str, buckets: tuple[float, ...]) -> Histogram:
            return Histogram(
                PREFIX + name, text, LABELS, buckets=buckets, registry=self.registry
            )

        self._sent = counter("turns_sent", "Turns sent, counted at the first attempt.")
        self._served = counter("turns_served", "Turns served.")
        self._on_time = counter("turns_on_time", "Served turns within their targets.")
        self._refused = counter("turns_refused", "Turns refused at least once.")
        self._retries = counter("retries", "Attempts after a refusal.")
        self._errors = counter("errors", "Turns that ended without being served.")
        self._output = counter("output_tokens", "Output tokens of served turns.")
        self._on_time_output = counter(
            "on_time_output_tokens",
            "Output tokens of served turns within their targets.",
        )
        self._ttft = histogram("ttft_seconds", "TTFT of served turns.", TTFT_BUCKETS)
        self._itl = histogram("itl_seconds", "Mean ITL of served turns.", ITL_BUCKETS)
        self._wait = histogram(
            "wait_between_turns_seconds",
            "Time between a user's turns with nothing in flight.",
            WAIT_BUCKETS,
        )
        self._create_series()
        self._report_targets(targets)

    def offered(self, ready: ReadyRequest, request: SessionRequest) -> None:
        """A request was first sent."""
        labels = self._labels[request.user]
        user = self._progress[request.user]
        if user.in_flight == 0 and user.last_end_ms is not None:
            waited_ms = max(0.0, self._now_ms() - user.last_end_ms)
            self._wait.labels(*labels).observe(waited_ms / 1000.0)
        user.started = True
        user.in_flight += 1
        self._sent.labels(*labels).inc()
        self._agents.offered(
            ready, request, tier=labels[0], target=self._targets[labels]
        )

    def first_token(self, request: SessionRequest) -> None:
        """A request's first token arrived."""
        self._agents.first_token(request)

    def refused(self, request: SessionRequest, refusals: int) -> None:
        """A request was refused for the n-th time."""
        if refusals == 1:
            self._refused.labels(*self._labels[request.user]).inc()
        self._agents.turn(request).backing_off = True

    def retried(self, request: SessionRequest) -> None:
        """A refused request is sent again."""
        self._retries.labels(*self._labels[request.user]).inc()
        self._agents.turn(request).backing_off = False

    def ended(
        self,
        ready: ReadyRequest,
        request: SessionRequest,
        result: AttemptResult,
        *,
        arrival_ms: float,
        end_ms: float,
    ) -> None:
        """A request ended, and ``users`` already reflects it."""
        labels = self._labels[request.user]
        user = self._progress[request.user]
        user.in_flight -= 1
        user.last_end_ms = end_ms
        served = result.status == 200
        on_time = False
        if served:
            user.was_served = True
            on_time = self._observe_served(labels, result, arrival_ms)
        else:
            self._errors.labels(*labels).inc()
        self._agents.ended(ready, request, served=served, on_time=on_time)

    def _observe_served(
        self, labels: tuple[str, str], result: AttemptResult, arrival_ms: float
    ) -> bool:
        """Count a served turn. Returns whether it was on time."""
        self._served.labels(*labels).inc()
        self._output.labels(*labels).inc(result.output_tokens)
        ttft_ms = None
        if result.first_token_ms is not None:
            ttft_ms = result.first_token_ms - arrival_ms
            self._ttft.labels(*labels).observe(ttft_ms / 1000.0)
        if result.itl_ms is not None:
            self._itl.labels(*labels).observe(result.itl_ms / 1000.0)
        target = self._targets[labels]
        on_time = target is not None and target.is_met(ttft_ms, result.itl_ms)
        self._on_time.labels(*labels).inc(on_time)
        self._on_time_output.labels(*labels).inc(result.output_tokens * on_time)
        return on_time

    def _create_series(self) -> None:
        """Create every series up front, so dashboards show zeros, not gaps."""
        for labels in sorted(self._targets):
            for metric in (
                self._sent,
                self._served,
                self._on_time,
                self._refused,
                self._retries,
                self._errors,
                self._output,
                self._on_time_output,
                self._ttft,
                self._itl,
                self._wait,
            ):
                metric.labels(*labels)

    def _report_targets(self, targets: OnTimeTargets) -> None:
        """What turns are judged by. A target or goal that is not set has no series."""

        def gauge(name: str, text: str, labels: tuple[str, ...]) -> Gauge:
            return Gauge(PREFIX + name, text, labels, registry=self.registry)

        order = gauge(
            "tier_order", "Place of the tier in the policy, 0 for the best.", ("tier",)
        )
        goal = gauge(
            "on_time_goal_ratio",
            "Share of the tier's turns that should be on time. None for best effort.",
            ("tier",),
        )
        ttft = gauge("ttft_target_seconds", "Longest TTFT of an on-time turn.", LABELS)
        itl = gauge("itl_target_seconds", "Largest ITL of an on-time turn.", LABELS)
        used = {tier for tier, _ in self._targets}
        listed = [tier for tier in targets.tiers if tier in used]
        for place, tier in enumerate(listed + sorted(used.difference(listed))):
            order.labels(tier).set(place)
            if tier in targets.goals:
                goal.labels(tier).set(targets.goals[tier])
        for labels, target in self._targets.items():
            if target is not None and target.ttft_ms is not None:
                ttft.labels(*labels).set(target.ttft_ms / 1000.0)
            if target is not None and target.itl_ms is not None:
                itl.labels(*labels).set(target.itl_ms / 1000.0)

    def collect(self) -> Iterator[GaugeMetricFamily]:
        """The user gauges, as of now."""
        in_turn = dict.fromkeys(sorted(self._targets), 0)
        waiting = in_turn.copy()
        never_served = in_turn.copy()
        run_over = self._now_ms() >= self._users.schedule.horizon_ms
        for index, user in enumerate(self._progress):
            labels = self._labels[index]
            never_served[labels] += user.started and not user.was_served
            if user.in_flight:
                in_turn[labels] += 1
            elif user.started and not run_over:
                # The last play of a finished user stays its current play, settled.
                waiting[labels] += not self._users.current_play[index].settled
        for name, text, counts in (
            ("users_in_turn", "Users with a request in flight.", in_turn),
            ("users_waiting_next_turn", "Users between two turns.", waiting),
            (
                "users_never_served",
                "Started users without a served turn.",
                never_served,
            ),
        ):
            gauge = GaugeMetricFamily(PREFIX + name, text, labels=LABELS)
            for labels, count in counts.items():
                gauge.add_metric(labels, count)
            yield gauge

    def describe(self) -> list[GaugeMetricFamily]:
        """Nothing up front: ``collect`` computes the gauges from the run's state."""
        return []


@asynccontextmanager
async def serve_metrics(
    registry: CollectorRegistry, port: int, linger_seconds: float
) -> AsyncIterator[int]:
    """Serve ``/metrics`` on every interface and yield the port.

    After the body ends the endpoint stays up ``linger_seconds``, for a last scrape.
    """

    async def handler(_: web.Request) -> web.Response:
        return web.Response(
            body=generate_latest(registry),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    app = web.Application()
    app.router.add_get("/metrics", handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "0.0.0.0", port).start()
        yield runner.addresses[0][1]
        await asyncio.sleep(linger_seconds)
    finally:
        await runner.cleanup()
