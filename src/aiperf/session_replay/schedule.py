# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the closed-loop users schedule that ``aiperf session-replay`` plays.

A schedule lists users and the plays each one makes. A play is one user's copy of a
template: a recorded tree of requests with their sessions, dependencies and prompt
blocks. Prompts are stored as deltas, so a request names an earlier ``base`` request
and how many of its blocks it repeats. The files are the ones AISimulate reads.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Any

import orjson

from aiperf.session_replay.hint_noise import EXACT_HINTS, HintNoise

SCHEDULE_SCHEMA = "aisim.users.schedule.timed"
TEMPLATES_SCHEMA = "aisim.users.templates"
EARLIER_NAMES = {
    SCHEDULE_SCHEMA: "dynosim.users.schedule.timed",
    TEMPLATES_SCHEMA: "dynosim.users.templates",
}
"""What the same formats were called before. Files with these names still load."""
SPAWN_RELATION = 1
"""The dependency relation of a sub-agent's first request on the one that spawned it."""
HINTS_BY_SWITCH = {
    "osl": ("osl",),
    "next_turn": ("next_request_ms", "next_new_tokens"),
}
"""The agent hints that each switch of the schedule's ``hints`` turns on."""
COMPACTION_SWITCH = "compaction"
"""The switch of ``hints`` that marks compacted prompts. It needs no hint values."""
COMPACTION_MIN_DROP = 0.05
"""The smallest drop in prompt size, as a share, that can be a compaction."""
COMPACTION_CONFIRM_REQUESTS = 3
"""A recorded drop counts only if this many later requests stay small too. This reads
the trace to find past compactions; nothing is announced before it happens."""


@dataclass(slots=True, frozen=True)
class RequestDependency:
    """One edge into a template request."""

    request: int
    """Index of the request this one waits on."""
    on_dispatch: bool
    """Released when that request is sent, else when its response ends."""
    delay_ms: float
    """Time between the release and the earliest send."""


@dataclass(slots=True)
class TemplateRequest:
    """One request of a template."""

    request_id: str
    session_id: str
    input_tokens: int
    output_tokens: int
    not_before_ms: float
    """Recorded offset; the play keeps offsets relative to its earliest root."""
    dependencies: list[RequestDependency]
    spawned_by: int | None
    """Index of the request that spawned this one, when it starts a sub-agent."""
    base: int | None
    """Index of the earlier request whose leading blocks this prompt repeats."""
    prefix_blocks: int
    """How many blocks are repeated from ``base``."""
    new_blocks: list[int]
    """Block ranks, local to the template, after the repeated ones."""


@dataclass(slots=True)
class ReplayTemplate:
    """A recorded tree of requests that a user can play."""

    requests: list[TemplateRequest]
    roots: list[int]
    """Requests that wait on nothing."""
    last_request: dict[str, int]
    """Each session's last request in the order the session sends them."""
    parent_session: dict[str, str]
    """The parent of each sub-agent session. Root sessions are absent."""
    root_session: dict[str, str]
    """The root above each session. A root session maps to itself."""

    def prompt_blocks(self, index: int) -> list[int]:
        """The block ranks of a request's whole prompt."""
        request = self.requests[index]
        length = request.prefix_blocks + len(request.new_blocks)
        parts: list[list[int]] = []
        while True:
            parts.append(request.new_blocks[: max(0, length - request.prefix_blocks)])
            length = min(length, request.prefix_blocks)
            if length == 0:
                break
            request = self.requests[request.base]
        return [rank for part in reversed(parts) for rank in part]


@dataclass(slots=True)
class UserEntry:
    """One play in a user's plan."""

    template: int
    at_ms: float
    """The play starts no earlier than this."""
    until_ms: float | None
    """The play is skipped if it would start at or after this."""


@dataclass(slots=True)
class ReplayUser:
    """One closed-loop user."""

    policy_class: str
    tenant: str
    tier: str
    entries: list[UserEntry]


@dataclass(slots=True)
class ReplaySchedule:
    """Everything a run plays."""

    templates: list[ReplayTemplate]
    block_size: int
    users: list[ReplayUser]
    horizon_ms: float
    """Nothing is sent at or after this time."""
    cooldown_ms: float
    """Wait after a finished play before the user's next one."""
    loss_cooldown_ms: float
    """Wait after a failed play before the user's next one."""
    hints: dict[str, dict[str, int]] = field(default_factory=dict)
    """Agent hints by template request id."""
    compacted: frozenset[str] = frozenset()
    """Template request ids that are the first of a shortened conversation."""


def round_ms(value: float) -> int:
    """Round a non-negative time to the nearest ms, halves up."""
    return math.floor(value + 0.5)


def load_schedule(path: Path, hint_noise: HintNoise = EXACT_HINTS) -> ReplaySchedule:
    """Read a schedule file, its templates and its hint values, with noise on these."""
    doc = orjson.loads(path.read_bytes())
    _check_schema(doc, SCHEDULE_SCHEMA, path)
    if doc.get("client_headers") is not True:
        raise ValueError(
            f"{path.name}: client_headers must be true; session replay always sends "
            "the identity headers"
        )
    if doc.get("stopping_points"):
        raise NotImplementedError(f"{path.name}: stopping_points are not supported")
    templates, block_size = _load_templates(path.parent / doc["templates"])
    users = [
        _parse_user(user, f"{path.name} user {index}", templates)
        for index, user in enumerate(doc["plan"])
    ]
    if not users:
        raise ValueError(f"{path.name}: the plan has no users")
    return ReplaySchedule(
        templates=templates,
        block_size=block_size,
        users=users,
        horizon_ms=_seconds_to_ms(doc["horizon_s"], f"{path.name}: horizon_s"),
        cooldown_ms=_seconds_to_ms(doc["cooldown_s"], f"{path.name}: cooldown_s"),
        loss_cooldown_ms=_seconds_to_ms(
            doc["loss_cooldown_s"], f"{path.name}: loss_cooldown_s"
        ),
        hints=_load_hints(path, doc, hint_noise),
        compacted=_compacted_requests(templates)
        if (doc.get("hints") or {}).get(COMPACTION_SWITCH)
        else frozenset(),
    )


def _check_schema(doc: dict, schema: str, path: Path) -> None:
    if doc.get("schema") not in (schema, EARLIER_NAMES[schema]):
        raise ValueError(f"{path.name}: schema {doc.get('schema')!r} is not {schema!r}")


def _non_negative(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{what} must be a number, got {value!r}")
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{what} must be finite and not negative, got {value!r}")
    return float(value)


def _seconds_to_ms(value: Any, what: str) -> float:
    return _non_negative(value, what) * 1000.0


def _parse_user(raw: dict, where: str, templates: list[ReplayTemplate]) -> ReplayUser:
    missing = [key for key in ("cls", "tenant", "tier") if not raw.get(key)]
    if missing:
        raise ValueError(f"{where}: missing {', '.join(missing)}")
    entries = []
    for entry in raw["entries"]:
        if entry.get("holds"):
            raise NotImplementedError(f"{where}: entries with holds are not supported")
        if not 0 <= entry["tmpl"] < len(templates):
            raise ValueError(f"{where}: unknown template {entry['tmpl']}")
        until_s = entry.get("until_s")
        entries.append(
            UserEntry(
                template=entry["tmpl"],
                at_ms=_seconds_to_ms(entry.get("at_s") or 0.0, f"{where}: at_s"),
                until_ms=None
                if until_s is None
                else _seconds_to_ms(until_s, f"{where}: until_s"),
            )
        )
    return ReplayUser(raw["cls"], raw["tenant"], raw["tier"], entries)


def _json_lines(path: Path) -> Iterator[tuple[str, dict]]:
    """Each JSON line of a file, with its location for error messages."""
    for number, line in enumerate(path.read_bytes().splitlines(), start=1):
        if line.strip():
            yield f"{path.name} line {number}", orjson.loads(line)


def _load_templates(path: Path) -> tuple[list[ReplayTemplate], int]:
    rows = _json_lines(path)
    _, header = next(rows, ("", {}))
    _check_schema(header, TEMPLATES_SCHEMA, path)
    block_size = int(header["block_size"])
    templates: list[ReplayTemplate] = []
    for where, row in rows:
        if row["i"] != len(templates):
            raise ValueError(f"{where}: templates must be numbered in order")
        templates.append(_parse_template(row, where, block_size))
    if len(templates) != header["templates"]:
        raise ValueError(
            f"{path.name}: the header announces {header['templates']} templates, "
            f"the file has {len(templates)}"
        )
    return templates, block_size


def _parse_template(row: dict, where: str, block_size: int) -> ReplayTemplate:
    if row.get("spawned_by"):
        raise NotImplementedError(f"{where}: spawned_by links are not supported")
    requests: list[TemplateRequest] = []
    for raw in row["nodes"]:
        request = _parse_request(raw, where, count=len(row["nodes"]))
        _check_blocks(request, requests, blocks=row["blocks"], block_size=block_size)
        requests.append(request)
    roots = [i for i, request in enumerate(requests) if not request.dependencies]
    if requests and not roots:
        raise ValueError(f"{where}: a template needs a request without dependencies")
    last_request = {requests[i].session_id: i for i in _send_order(requests)}
    parent_session = _parent_sessions(requests)
    return ReplayTemplate(
        requests=requests,
        roots=roots,
        last_request=last_request,
        parent_session=parent_session,
        root_session={s: _root_session(s, parent_session) for s in last_request},
    )


def _parse_request(raw: list, where: str, *, count: int) -> TemplateRequest:
    (
        request_id,
        session_id,
        input_tokens,
        output_tokens,
        not_before_ms,
        edges,
        base,
        prefix_blocks,
        new_blocks,
    ) = raw
    where = f"{where} request {request_id}"
    for target, *_ in edges:
        if not 0 <= target < count:
            raise ValueError(f"{where}: unknown dependency {target}")
    return TemplateRequest(
        request_id=request_id,
        session_id=session_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        not_before_ms=_non_negative(not_before_ms, f"{where}: not_before_ms"),
        dependencies=[
            RequestDependency(
                request=target,
                on_dispatch=trigger == 0,
                delay_ms=_non_negative(delay_ms, f"{where}: dependency delay"),
            )
            for target, trigger, delay_ms, _ in edges
        ],
        spawned_by=min(
            (target for target, _, _, relation in edges if relation == SPAWN_RELATION),
            default=None,
        ),
        base=None if base < 0 else base,
        prefix_blocks=prefix_blocks,
        new_blocks=new_blocks,
    )


def _check_blocks(
    request: TemplateRequest,
    earlier: list[TemplateRequest],
    *,
    blocks: int,
    block_size: int,
) -> None:
    """Check that a request's prompt can be rebuilt from the requests before it."""
    available = 0
    if request.base is not None:
        if request.base >= len(earlier):
            raise ValueError(f"{request.request_id}: base must be an earlier request")
        base = earlier[request.base]
        available = base.prefix_blocks + len(base.new_blocks)
    if request.prefix_blocks > available:
        raise ValueError(f"{request.request_id}: prefix is longer than its base prompt")
    if any(not 0 <= rank < blocks for rank in request.new_blocks):
        raise ValueError(f"{request.request_id}: block rank outside the template")
    capacity = (request.prefix_blocks + len(request.new_blocks)) * block_size
    if request.input_tokens > capacity:
        raise ValueError(
            f"{request.request_id}: {request.input_tokens} input tokens do not fit "
            f"its blocks ({capacity} tokens)"
        )


def _natural_key(request_id: str) -> list[str | int]:
    """Sort key that orders digit runs as numbers: ``turn:2`` before ``turn:10``."""
    parts: list[str | int] = list(re.split(r"(\d+)", request_id))
    parts[1::2] = map(int, parts[1::2])
    return parts


def _send_order(requests: list[TemplateRequest]) -> list[int]:
    """Request indexes by dependency depth, then by natural request id.

    Rows are sorted by request id as text, which is not the order a session sends
    them in, so a session's last request has to come from the dependencies.
    """
    sorter = TopologicalSorter(
        {i: [d.request for d in r.dependencies] for i, r in enumerate(requests)}
    )
    depth: dict[int, int] = {}
    for i in sorter.static_order():
        depth[i] = max(
            (depth[d.request] + 1 for d in requests[i].dependencies), default=0
        )
    return sorted(
        depth, key=lambda i: (depth[i], _natural_key(requests[i].request_id), i)
    )


def _parent_sessions(requests: list[TemplateRequest]) -> dict[str, str]:
    """Map each sub-agent session to the session of the lowest request that spawns it.

    A session's spawned request is often not its first one, so the parent belongs to
    the session, not to the request.
    """
    spawner: dict[str, int] = {}
    for request in requests:
        parent = request.spawned_by
        if parent is None or requests[parent].session_id == request.session_id:
            continue
        spawner[request.session_id] = min(
            parent, spawner.get(request.session_id, parent)
        )
    return {session: requests[i].session_id for session, i in spawner.items()}


def _root_session(session: str, parent_session: dict[str, str]) -> str:
    """Follow parent links up to the root, stopping at a loop."""
    seen = {session}
    while (parent := parent_session.get(session)) is not None and parent not in seen:
        seen.add(parent)
        session = parent
    return session


def _compacted_requests(templates: list[ReplayTemplate]) -> frozenset[str]:
    """Find the first request after each compaction, from the recorded prompt sizes.

    Traces do not record compactions. A prompt that shrinks and soon grows back is a
    side request or a small edit, so only a drop that lasts counts.
    """
    compacted: set[str] = set()
    for template in templates:
        sessions: dict[str, list[TemplateRequest]] = {}
        for index in _send_order(template.requests):
            request = template.requests[index]
            sessions.setdefault(request.session_id, []).append(request)
        for requests in sessions.values():
            for position in range(1, len(requests)):
                full = requests[position - 1].input_tokens * (1 - COMPACTION_MIN_DROP)
                following = requests[
                    position : position + 1 + COMPACTION_CONFIRM_REQUESTS
                ]
                if all(request.input_tokens <= full for request in following):
                    compacted.add(requests[position].request_id)
    return frozenset(compacted)


def _load_hints(path: Path, doc: dict, noise: HintNoise) -> dict[str, dict[str, int]]:
    """Read the hint values file, keeping the hints that the schedule switches on."""
    switches = dict(doc.get("hints") or {})
    switches.pop(COMPACTION_SWITCH, None)
    unknown = set(switches) - set(HINTS_BY_SWITCH)
    if unknown:
        raise ValueError(f"{path.name}: unknown hints {sorted(unknown)}")
    enabled = {
        name
        for switch, on in switches.items()
        if on
        for name in HINTS_BY_SWITCH[switch]
    }
    if not enabled:
        return {}
    if not doc.get("hint_values"):
        raise ValueError(f"{path.name}: hints need a hint_values file")
    if noise.amount and doc.get("hint_noise"):
        raise ValueError(
            f"{path.name}: the hint_values file already has noise; "
            "play it with --hint-noise 0"
        )
    hints: dict[str, dict[str, int]] = {}
    for where, row in _json_lines(path.parent / doc["hint_values"]):
        request_id = row.pop("request_id", None)
        if not isinstance(request_id, str) or request_id in hints:
            raise ValueError(f"{where}: missing or repeated request_id {request_id!r}")
        hints[request_id] = {
            name: round_ms(noise.apply(value, request_id, name))
            for name, value in _parse_hint_row(row, where).items()
            if name in enabled
        }
    return hints


def _parse_hint_row(row: dict, where: str) -> dict[str, float]:
    """Check one row's hints. A null value means the hint is absent."""
    hints: dict[str, float] = {}
    known = {name for names in HINTS_BY_SWITCH.values() for name in names}
    for name, value in row.items():
        if name not in known:
            raise ValueError(f"{where}: unknown hint {name!r}")
        if value is None:
            continue
        number = _non_negative(value, f"{where}: {name}")
        if name != "next_request_ms" and not number.is_integer():
            raise ValueError(f"{where}: {name} must be a whole number, got {value!r}")
        hints[name] = number
    return hints
