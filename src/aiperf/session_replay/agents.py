# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live Prometheus series per agent and per family of agents.

An agent is one session of a play. A family is a root session and the sub-agents
below it. The series of single agents are an option, because there is a set of them
for every live agent. An agent has them from its first request until ``LINGER_MS``
after it finishes, so their number follows the live agents, not the length of the run.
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

PREFIX = "aiperf_session_replay_"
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
    STREAMING_LATE = 8
    """The first token came after the TTFT target."""
    STREAMING_BEHIND = 9
    """The first token was in time, but the agent is behind its on-time goal."""


_WORST_FIRST = (
    AgentState.REFUSED,
    AgentState.WAITING_LATE,
    AgentState.STREAMING_LATE,
    AgentState.STREAMING_BEHIND,
    AgentState.WAITING,
    AgentState.STREAMING,
)


TURN_STATES = (
    AgentState.WAITING,
    AgentState.WAITING_LATE,
    AgentState.STREAMING,
    AgentState.STREAMING_LATE,
    AgentState.REFUSED,
)
"""The states of ``turns_in_flight``."""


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
    parent: str
    """The parent's ``x-dynamo-session-id``. Empty for a root."""
    target: OnTimeTarget | None
    turns_left: int
    """Requests of the session that have not ended."""
    turns: dict[str, AgentTurn] = field(default_factory=dict)
    """Requests in flight, by request id."""
    sent: int = 0
    served: int = 0
    on_time: int = 0
    last_ttft: tuple[float, float] | None = None
    """When the latest turn with a first token was sent, and its TTFT, in ms."""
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
            and self.target.goal is not None
            and self.served > 0
            and self.on_time / self.served < self.target.goal
        )
        if not self.turns:
            return (
                AgentState.BETWEEN_TURNS_BEHIND if behind else AgentState.BETWEEN_TURNS
            )
        states = [self.turn_state(t, now_ms, behind) for t in self.turns.values()]
        return min(states, key=_WORST_FIRST.index)

    def turn_state(
        self, turn: AgentTurn, now_ms: float, behind: bool = False
    ) -> AgentState:
        """The state of one request in flight."""
        if turn.backing_off:
            return AgentState.REFUSED
        streaming = turn.first_token_ms is not None
        waited_ms = (turn.first_token_ms if streaming else now_ms) - turn.offered_ms
        ttft_ms = self.target.ttft_ms if self.target is not None else None
        late = ttft_ms is not None and waited_ms > ttft_ms
        if streaming:
            if late:
                return AgentState.STREAMING_LATE
            return AgentState.STREAMING_BEHIND if behind else AgentState.STREAMING
        return AgentState.WAITING_LATE if late else AgentState.WAITING


class AgentMetrics(Collector):
    """Follows agents through their requests and exposes their state."""

    def __init__(
        self,
        schedule: ReplaySchedule,
        now_ms: Callable[[], float],
        registry: CollectorRegistry,
        *,
        per_agent: bool,
    ) -> None:
        self._now_ms = now_ms
        self._horizon_ms = schedule.horizon_ms
        self._per_agent = per_agent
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

    def first_token(self, request: SessionRequest) -> None:
        """A request's first token arrived."""
        agent = self._agents[request.session_id]
        turn = agent.turns[request.request_id]
        turn.first_token_ms = self._now_ms()
        # Requests of one agent can overlap: a turn sent earlier is not the latest.
        if agent.last_ttft is None or turn.offered_ms >= agent.last_ttft[0]:
            ttft_ms = turn.first_token_ms - turn.offered_ms
            agent.last_ttft = (turn.offered_ms, ttft_ms)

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
        yield self._active_agents()
        yield from self._turn_gauges(now_ms)
        if self._per_agent:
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
        parent = play.template.parent_session.get(session)
        agent = ReplayAgent(
            session_id=request.session_id,
            family=family,
            member=f"{member:02d}",
            parent="" if parent is None else session_id(play.key, parent),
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

    def _active_agents(self) -> GaugeMetricFamily:
        active = GaugeMetricFamily(
            f"{PREFIX}agents_active", "Live agents.", labels=["tier", "role"]
        )
        live = {(tier, role): 0 for tier in self._tiers for role in (ROOT, SUBAGENT)}
        for agent in self._agents.values():
            live[agent.family.tier, agent.role] += agent.finished_ms is None
        for key, count in live.items():
            active.add_metric(key, count)
        return active

    def _turn_gauges(self, now_ms: float) -> Iterator[GaugeMetricFamily]:
        in_flight = GaugeMetricFamily(
            f"{PREFIX}turns_in_flight",
            "Turns that have not ended. Late: the first token came, or is still to come, "
            "after the TTFT target.",
            labels=["tier", "state"],
        )
        oldest = GaugeMetricFamily(
            f"{PREFIX}oldest_wait_seconds",
            "Longest current wait for a first token, from the turn's first attempt.",
            labels=["tier"],
        )
        counts = {(tier, state): 0 for tier in self._tiers for state in TURN_STATES}
        longest_ms = dict.fromkeys(self._tiers, 0.0)
        for agent in self._agents.values():
            tier = agent.family.tier
            for turn in agent.turns.values():
                counts[tier, agent.turn_state(turn, now_ms)] += 1
                if turn.first_token_ms is None:
                    waited_ms = now_ms - turn.offered_ms
                    longest_ms[tier] = max(longest_ms[tier], waited_ms)
        for (tier, state), count in counts.items():
            in_flight.add_metric([tier, state.name.lower()], count)
        for tier, waited_ms in longest_ms.items():
            oldest.add_metric([tier], waited_ms / 1000.0)
        yield from (in_flight, oldest)

    def _agent_gauges(self, now_ms: float) -> Iterator[GaugeMetricFamily]:
        labels = ["tier", "family_id", "member", "role", "session", "parent"]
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
        last_ttft = GaugeMetricFamily(
            f"{PREFIX}agent_last_ttft_seconds",
            "TTFT of the agent's latest turn that got a first token.",
            labels=labels,
        )
        for agent in self._agents.values():
            family = agent.family
            values = [
                family.tier,
                family.family_id,
                agent.member,
                agent.role,
                agent.session_id,
                agent.parent,
            ]
            state.add_metric(values, agent.state(now_ms))
            sent.add_metric(values, agent.sent)
            served.add_metric(values, agent.served)
            on_time.add_metric(values, agent.on_time)
            if agent.last_ttft is not None:
                last_ttft.add_metric(values, agent.last_ttft[1] / 1000.0)
        yield from (state, sent, served, on_time, last_ttft)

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
