# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live Prometheus series per agent and per family of agents.

An agent is one session of a play. A family is a root session and the sub-agents
below it. An agent has series from its first request until ``LINGER_MS`` after it
finishes, so their number follows the live agents, not the length of the run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import IntEnum

from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from aiperf.session_replay.requests import SessionRequest, session_id
from aiperf.session_replay.schedule import ReplaySchedule
from aiperf.session_replay.targets import OnTimeTarget
from aiperf.session_replay.users import ReadyRequest, UserPlay

PREFIX = "aiperf_m1_"
LINGER_MS = 30_000.0
"""How long a finished agent keeps its series."""
FAMILY_SIZE_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64)
ROOT, SUBAGENT = "root", "subagent"


class AgentState(IntEnum):
    """The value of ``agent_state``."""

    BETWEEN_TURNS = 1
    BETWEEN_TURNS_BEHIND = 2
    WAITING = 3
    WAITING_LATE = 4
    STREAMING = 5
    REFUSED = 6
    FINISHED = 7
    STREAMING_BEHIND = 8


_WORST_FIRST = (
    AgentState.REFUSED,
    AgentState.WAITING_LATE,
    AgentState.STREAMING_BEHIND,
    AgentState.WAITING,
    AgentState.STREAMING,
)


@dataclass(slots=True)
class AgentTurn:
    """A request in flight."""

    offered_ms: float
    first_token_ms: float | None = None
    backing_off: bool = False


@dataclass(slots=True, eq=False)
class AgentFamily:
    """A root session and its sub-agents."""

    family_id: str
    """The root's ``x-dynamo-session-id``."""
    play: UserPlay
    tier: str
    size: int
    """Sessions of the family in the template, started or not."""
    agents: list[ReplayAgent] = field(default_factory=list)
    """Agents that have started."""
    finished_ms: float | None = None


@dataclass(slots=True, eq=False)
class ReplayAgent:
    """One session of a play."""

    session_id: str
    family: AgentFamily
    member: str
    """``00`` for the root, then ``01``, ``02`` ... for sub-agents in start order."""
    target: OnTimeTarget | None
    turns_left: int
    """Requests of the session that have not ended."""
    turns: dict[str, AgentTurn] = field(default_factory=dict)
    """Requests in flight, by request id."""
    sent: int = 0
    served: int = 0
    on_time: int = 0
    finished_ms: float | None = None

    @property
    def role(self) -> str:
        """``root`` or ``subagent``."""
        return ROOT if self.member == "00" else SUBAGENT

    def state(self, now_ms: float) -> AgentState:
        """The agent's state. With several requests in flight, the worst of them."""
        if self.finished_ms is not None:
            return AgentState.FINISHED
        behind = (
            self.target is not None
            and self.served > 0
            and self.on_time / self.served < self.target.goal
        )
        if not self.turns:
            return (
                AgentState.BETWEEN_TURNS_BEHIND if behind else AgentState.BETWEEN_TURNS
            )
        states = [self._turn_state(t, now_ms, behind) for t in self.turns.values()]
        return min(states, key=_WORST_FIRST.index)

    def _turn_state(self, turn: AgentTurn, now_ms: float, behind: bool) -> AgentState:
        if turn.backing_off:
            return AgentState.REFUSED
        streaming = turn.first_token_ms is not None
        waited_ms = (turn.first_token_ms if streaming else now_ms) - turn.offered_ms
        ttft_ms = self.target.ttft_ms if self.target is not None else None
        late = ttft_ms is not None and waited_ms > ttft_ms
        if streaming:
            late = late or behind
            return AgentState.STREAMING_BEHIND if late else AgentState.STREAMING
        return AgentState.WAITING_LATE if late else AgentState.WAITING


class AgentMetrics(Collector):
    """Follows agents through their requests and exposes their state."""

    def __init__(
        self,
        schedule: ReplaySchedule,
        now_ms: Callable[[], float],
        registry: CollectorRegistry,
    ) -> None:
        self._now_ms = now_ms
        self._horizon_ms = schedule.horizon_ms
        self._tiers = sorted({user.tier for user in schedule.users})
        self._agents: dict[str, ReplayAgent] = {}
        self._families: dict[str, AgentFamily] = {}
        # Before the counters, so that a scrape first counts what has just finished.
        registry.register(self)

        def counter(name: str, text: str) -> Counter:
            return Counter(PREFIX + name, text, ["tier"], registry=registry)

        self._families_started = counter("families_started", "Families started.")
        self._families_finished = counter("families_finished", "Families finished.")
        self._subagents_started = counter("subagents_started", "Sub-agents started.")
        self._family_size = Histogram(
            f"{PREFIX}family_size",
            "Agents started per finished family.",
            ["tier"],
            buckets=FAMILY_SIZE_BUCKETS,
            registry=registry,
        )
        for tier in self._tiers:
            self._families_started.labels(tier)
            self._families_finished.labels(tier)
            self._subagents_started.labels(tier)
            self._family_size.labels(tier)

    def offered(
        self,
        ready: ReadyRequest,
        request: SessionRequest,
        *,
        tier: str,
        target: OnTimeTarget | None,
    ) -> None:
        """A request was first sent."""
        agent = self._agents.get(request.session_id)
        if agent is None:
            agent = self._start_agent(ready, request, tier=tier, target=target)
        # A scrape past the horizon can finish an agent that is about to send.
        agent.finished_ms = None
        agent.sent += 1
        agent.turns[request.request_id] = AgentTurn(offered_ms=self._now_ms())

    def turn(self, request: SessionRequest) -> AgentTurn:
        """The state of a request in flight."""
        return self._agents[request.session_id].turns[request.request_id]

    def ended(
        self,
        ready: ReadyRequest,
        request: SessionRequest,
        *,
        served: bool,
        on_time: bool,
    ) -> None:
        """A request ended. The play already reflects it."""
        now_ms = self._now_ms()
        agent = self._agents[request.session_id]
        del agent.turns[request.request_id]
        agent.served += served
        agent.on_time += on_time
        agent.turns_left -= 1
        if agent.turns_left == 0:
            self._finish(agent, now_ms)
        if ready.play.settled:
            for family in list(self._families.values()):
                if family.play is ready.play:
                    self._finish_idle_agents(family, now_ms)

    def collect(self) -> Iterator[GaugeMetricFamily]:
        """The series of the live agents and families, as of now."""
        now_ms = self._now_ms()
        if now_ms >= self._horizon_ms:
            for family in self._families.values():
                self._finish_idle_agents(family, now_ms)
        self._drop_finished(now_ms - LINGER_MS)
        yield from self._agent_gauges(now_ms)
        yield from self._family_gauges()

    def describe(self) -> list[GaugeMetricFamily]:
        """Nothing up front: the series depend on the live agents."""
        return []

    def _start_agent(
        self,
        ready: ReadyRequest,
        request: SessionRequest,
        *,
        tier: str,
        target: OnTimeTarget | None,
    ) -> ReplayAgent:
        play = ready.play
        session = play.template.requests[ready.index].session_id
        root = play.template.root_session[session]
        family_id = session_id(play.key, root)
        family = self._families.get(family_id)
        if family is None:
            size = list(play.template.root_session.values()).count(root)
            family = AgentFamily(family_id, play, tier, size)
            self._families[family_id] = family
            self._families_started.labels(tier).inc()
        member = 0
        if session != root:
            member = 1 + sum(agent.role == SUBAGENT for agent in family.agents)
            self._subagents_started.labels(tier).inc()
        agent = ReplayAgent(
            session_id=request.session_id,
            family=family,
            member=f"{member:02d}",
            target=target,
            turns_left=sum(r.session_id == session for r in play.template.requests),
        )
        family.agents.append(agent)
        self._agents[agent.session_id] = agent
        return agent

    def _finish_idle_agents(self, family: AgentFamily, now_ms: float) -> None:
        """Finish agents that will send nothing more: their play or the run is over."""
        for agent in family.agents:
            if agent.finished_ms is None and not agent.turns:
                self._finish(agent, now_ms)
        self._finish_family_if_over(family, now_ms)

    def _finish(self, agent: ReplayAgent, now_ms: float) -> None:
        agent.finished_ms = now_ms
        self._finish_family_if_over(agent.family, now_ms)

    def _finish_family_if_over(self, family: AgentFamily, now_ms: float) -> None:
        if family.finished_ms is not None:
            return
        all_started = (
            len(family.agents) == family.size
            or family.play.settled
            or now_ms >= self._horizon_ms
        )
        if all_started and all(a.finished_ms is not None for a in family.agents):
            family.finished_ms = now_ms
            self._families_finished.labels(family.tier).inc()
            self._family_size.labels(family.tier).observe(len(family.agents))

    def _drop_finished(self, before_ms: float) -> None:
        for members in (self._agents, self._families):
            gone = [
                key
                for key, member in members.items()
                if member.finished_ms is not None and member.finished_ms <= before_ms
            ]
            for key in gone:
                del members[key]

    def _agent_gauges(self, now_ms: float) -> Iterator[GaugeMetricFamily]:
        labels = ["tier", "family_id", "member", "role", "session"]
        states = "; ".join(
            f"{state.value} {state.name.lower().replace('_', ' ')}"
            for state in AgentState
        )
        state = GaugeMetricFamily(
            f"{PREFIX}agent_state", f"State of the agent: {states}.", labels=labels
        )
        sent = GaugeMetricFamily(
            f"{PREFIX}agent_turns_sent", "Turns the agent has sent.", labels=labels
        )
        served = GaugeMetricFamily(
            f"{PREFIX}agent_turns", "Served turns of the agent.", labels=labels
        )
        on_time = GaugeMetricFamily(
            f"{PREFIX}agent_turns_on_time", "On-time turns of the agent.", labels=labels
        )
        active = GaugeMetricFamily(
            f"{PREFIX}agents_active", "Live agents.", labels=["tier", "role"]
        )
        live = {(tier, role): 0 for tier in self._tiers for role in (ROOT, SUBAGENT)}
        for agent in self._agents.values():
            family = agent.family
            values = [
                family.tier,
                family.family_id,
                agent.member,
                agent.role,
                agent.session_id,
            ]
            state.add_metric(values, agent.state(now_ms))
            sent.add_metric(values, agent.sent)
            served.add_metric(values, agent.served)
            on_time.add_metric(values, agent.on_time)
            live[family.tier, agent.role] += agent.finished_ms is None
        for key, count in live.items():
            active.add_metric(key, count)
        yield from (state, sent, served, on_time, active)

    def _family_gauges(self) -> Iterator[GaugeMetricFamily]:
        active = GaugeMetricFamily(
            f"{PREFIX}families_active", "Live families.", labels=["tier"]
        )
        largest = GaugeMetricFamily(
            f"{PREFIX}family_live_agents_max",
            "Most live agents in one family.",
            labels=["tier"],
        )
        for tier in self._tiers:
            live_agents = [
                sum(agent.finished_ms is None for agent in family.agents)
                for family in self._families.values()
                if family.tier == tier and family.finished_ms is None
            ]
            active.add_metric([tier], len(live_agents))
            largest.add_metric([tier], max(live_agents, default=0))
        yield from (active, largest)
