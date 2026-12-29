# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What session replay sends for each request: headers, hints and prompt token ids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# numpy loads this module lazily, which would stall the first request.
from numpy.random import default_rng

from aiperf.session_replay.schedule import ReplaySchedule
from aiperf.session_replay.users import ReadyRequest

TENANT_HEADER = "x-dynamo-meta-tenant"
TIER_HEADER = "x-dynamo-meta-tier"
POLICY_CLASS_HEADER = "x-dynamo-meta-policy-class"
SESSION_HEADER = "x-dynamo-session-id"
PARENT_SESSION_HEADER = "x-dynamo-parent-session-id"
SESSION_FINAL_HEADER = "x-dynamo-session-final"
TURN_ID_HEADER = "x-dynamo-turn-id"
COMPACTED_HEADER = "x-dynamo-hint-compacted"
HINT_HEADERS = {
    "next_request_ms": "x-dynamo-hint-next-request-ms",
    "next_new_tokens": "x-dynamo-hint-next-new-tokens",
}
"""Hints a scheduler reads from headers. The other hints go in the body."""
REQUEST_ID_HEADER = "x-request-id"

TOKEN_ID_RANGE = (1000, 30000)
"""Prompt token ids are drawn from this range: past the special tokens and inside the
vocabulary of common models."""
_PLAY_BLOCK_BITS = 24


@dataclass(slots=True, frozen=True)
class SessionRequest:
    """One request, the same on every attempt."""

    request_id: str
    """``cp<play key>:<template request id>``. Also the turn id."""
    session_id: str
    user: int
    headers: dict[str, str]
    agent_hints: dict[str, int]
    """The hints sent in the body."""
    input_tokens: int
    max_tokens: int
    block_ids: tuple[int, ...]
    """Identities of the prompt's blocks. No two plays share one."""


def session_id(play_key: str, session: str) -> str:
    """The ``x-dynamo-session-id`` of a template session in one play."""
    return f"cp{play_key}:{session}"


def block_id(play_key: str, rank: int) -> int:
    """An identity for a play's block that is unique in the run."""
    if rank >= 1 << _PLAY_BLOCK_BITS:
        raise ValueError(f"block rank {rank} does not fit {_PLAY_BLOCK_BITS} bits")
    return int(play_key) << _PLAY_BLOCK_BITS | rank


def build_request(schedule: ReplaySchedule, ready: ReadyRequest) -> SessionRequest:
    """Build the request to send for a ready template request."""
    play = ready.play
    template = play.template
    source = template.requests[ready.index]
    user = schedule.users[play.user]
    session = session_id(play.key, source.session_id)
    request_id = f"cp{play.key}:{source.request_id}"
    headers = {
        TENANT_HEADER: user.tenant,
        TIER_HEADER: user.tier,
        POLICY_CLASS_HEADER: user.policy_class,
        SESSION_HEADER: session,
        TURN_ID_HEADER: request_id,
        REQUEST_ID_HEADER: request_id,
    }
    parent = template.parent_session.get(source.session_id)
    if parent is not None:
        headers[PARENT_SESSION_HEADER] = session_id(play.key, parent)
    if template.last_request[source.session_id] == ready.index:
        headers[SESSION_FINAL_HEADER] = "true"
    if source.request_id in schedule.compacted:
        headers[COMPACTED_HEADER] = "true"
    hints = dict(schedule.hints.get(source.request_id, {}))
    for name, header in HINT_HEADERS.items():
        if name in hints:
            headers[header] = str(hints.pop(name))
    return SessionRequest(
        request_id=request_id,
        session_id=session,
        user=play.user,
        headers=headers,
        agent_hints=hints,
        input_tokens=source.input_tokens,
        # Traces hold a few calls with no output, and servers reject max_tokens 0.
        max_tokens=max(1, source.output_tokens),
        block_ids=tuple(
            block_id(play.key, rank) for rank in template.prompt_blocks(ready.index)
        ),
    )


def completions_body(
    request: SessionRequest, model: str, prompt: np.ndarray
) -> dict[str, Any]:
    """The streamed ``/v1/completions`` body. The prompt is an array of token ids."""
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": request.max_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if request.agent_hints:
        body["nvext"] = {"agent_hints": request.agent_hints}
    return body


@dataclass(slots=True, frozen=True)
class TokenPrompts:
    """Builds prompt token ids from block identities.

    A block identity always gives the same ids, so requests of one play share their
    prefix exactly as recorded, plays share nothing, and a retry repeats its prompt.
    Token ids skip the server's tokenizer, which could move a block boundary.
    """

    block_size: int
    seed: int

    def build(self, request: SessionRequest) -> np.ndarray:
        """The prompt of a request: at least one token id."""
        length = max(request.input_tokens, 1)
        if not request.block_ids:
            return self._draw([1 << 32, *request.request_id.encode()[:64]], length)
        blocks = [self._draw([block], self.block_size) for block in request.block_ids]
        return np.concatenate(blocks)[:length]

    def _draw(self, key: list[int], count: int) -> np.ndarray:
        rng = default_rng([self.seed, *key])
        return rng.integers(*TOKEN_ID_RANGE, count, dtype=np.int64)
