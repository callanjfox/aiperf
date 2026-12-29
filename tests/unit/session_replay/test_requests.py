# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pytest import param

from aiperf.session_replay.dry_run import dry_run
from aiperf.session_replay.requests import (
    COMPACTED_HEADER,
    SessionRequest,
    TokenPrompts,
    block_id,
    build_request,
    completions_body,
)
from aiperf.session_replay.schedule import ReplaySchedule
from aiperf.session_replay.users import UserReplay
from tests.unit.session_replay.conftest import MakeSchedule, one_template, user


def first_request(schedule: ReplaySchedule) -> SessionRequest:
    users = UserReplay(schedule)
    users.start()
    return build_request(schedule, users.pop_ready(0)[0])


def request_with_blocks(blocks: tuple[int, ...], input_tokens: int) -> SessionRequest:
    return SessionRequest("r", "s", 0, {}, {}, input_tokens, 1, blocks)


def headers_by_request(schedule: ReplaySchedule) -> dict[str, dict[str, str]]:
    return {
        line["request_id"].partition(":")[2]: line["headers"]
        for line in dry_run(schedule)
    }


def test_build_request_sends_identity_and_turn_headers(
    make_schedule: MakeSchedule,
) -> None:
    request = first_request(make_schedule(user("silver", 0)))
    assert request.headers == {
        "x-dynamo-meta-tenant": "B",
        "x-dynamo-meta-tier": "silver",
        "x-dynamo-meta-policy-class": "standard",
        "x-dynamo-session-id": "cp000000000000:t0:main",
        "x-dynamo-turn-id": "cp000000000000:t0:r0",
        "x-request-id": "cp000000000000:t0:r0",
        "x-dynamo-hint-next-request-ms": "501",
        "x-dynamo-hint-next-new-tokens": "7",
    }
    assert request.agent_hints == {"osl": 2}, "the body has the other hints"


def test_next_turn_headers_are_left_out_without_a_next_turn(
    make_schedule: MakeSchedule,
) -> None:
    schedule = make_schedule(user("gold", 0))
    sent = {
        key: [name for name in headers if name.startswith("x-dynamo-hint-next-")]
        for key, headers in headers_by_request(schedule).items()
    }
    both = ["x-dynamo-hint-next-request-ms", "x-dynamo-hint-next-new-tokens"]
    assert sent == {"t0:r0": both, "t0:r1": [], "t0:r2": []}
    assert schedule.hints["t0:r0"]["next_request_ms"] == 501, "the schedule is kept"


def test_final_header_is_on_each_sessions_last_request(
    make_schedule: MakeSchedule,
) -> None:
    headers = headers_by_request(make_schedule(user("gold", 0)))
    finals = {
        k for k, h in headers.items() if h.get("x-dynamo-session-final") == "true"
    }
    assert finals == {"t0:r1", "t0:r2"}


def test_parent_header_is_on_every_request_of_a_sub_agent(
    make_schedule: MakeSchedule,
) -> None:
    # The spawned request (c1) is not the first one its session sends (c0).
    nodes = one_template(
        ["r1", "root", 4, 1, 0.0, [], -1, 0, [0]],
        ["c0", "c", 4, 1, 0.0, [[0, 1, 0.0, 3]], 0, 1, []],
        ["c1", "c", 4, 1, 0.0, [[1, 1, 0.0, 0], [0, 0, 0.0, 1]], 0, 1, []],
    )
    schedule = make_schedule(user("gold", 0), templates=nodes, hints=None)
    parents = {
        k: h.get("x-dynamo-parent-session-id")
        for k, h in headers_by_request(schedule).items()
    }
    root = "cp000000000000:root"
    assert parents == {"r1": None, "c0": root, "c1": root}


def test_a_request_without_output_asks_for_one_token(
    make_schedule: MakeSchedule,
) -> None:
    request = first_request(
        make_schedule(
            user("gold", 0),
            templates=one_template(["r0", "s", 4, 0, 0.0, [], -1, 0, [0]]),
            hints=[{"request_id": "r0", "osl": 0}],
        )
    )
    assert request.max_tokens == 1
    assert request.agent_hints == {"osl": 0}, "the hint keeps the recorded value"


@pytest.mark.parametrize("hints", [{}, {"osl": 5}])
def test_completions_body_leaves_out_empty_hints(hints: dict[str, int]) -> None:
    request = SessionRequest("r", "s", 0, {}, hints, 1, 7, (0,))
    body: dict[str, Any] = completions_body(request, "m", np.array([1]))
    assert body["max_tokens"] == 7 and body["ignore_eos"] and body["stream"]
    assert body.get("nvext") == ({"agent_hints": hints} if hints else None)


def test_token_prompts_share_a_plays_blocks_and_nothing_between_plays() -> None:
    prompts = TokenPrompts(block_size=4, seed=7)
    a = [block_id("000000000000", rank) for rank in range(3)]
    first = prompts.build(request_with_blocks((a[0], a[1]), 6)).tolist()
    later = prompts.build(request_with_blocks(tuple(a), 12)).tolist()
    other = prompts.build(request_with_blocks((block_id("000001000000", 0),), 4))
    assert len(first) == 6 and len(later) == 12
    assert later[:6] == first
    assert other.tolist() != later[:4]
    again = TokenPrompts(block_size=4, seed=7).build(request_with_blocks(tuple(a), 12))
    assert again.tolist() == later, "a retry repeats the prompt"
    other_seed = TokenPrompts(block_size=4, seed=8)
    assert other_seed.build(request_with_blocks(tuple(a), 12)).tolist() != later


def test_token_prompts_without_blocks_send_one_repeatable_token() -> None:
    prompts = TokenPrompts(block_size=4, seed=7)
    empty = request_with_blocks((), 0)
    assert len(prompts.build(empty)) == 1
    assert prompts.build(empty).tolist() == prompts.build(empty).tolist()


def test_dry_run_matches_the_simulators_request_list(
    make_schedule: MakeSchedule,
) -> None:
    """The list AISimulate writes for the same schedule."""
    schedule = make_schedule(
        user("gold", 0, 1), user("silver", 1, 0), user("bronze", 0)
    )
    lines = dry_run(schedule)
    assert [(line["t_ms"], line["request_id"]) for line in lines] == [
        (0, "cp000000000000:t0:r0"),
        (0, "cp000000000000:t0:r1"),
        (0, "cp000001000000:t1:r0"),
        (0, "cp000002000000:t0:r0"),
        (0, "cp000002000000:t0:r1"),
        (501, "cp000000000000:t0:r2"),
        (501, "cp000002000000:t0:r2"),
        (2000, "cp000001000001:t0:r0"),
        (2000, "cp000001000001:t0:r1"),
        (2501, "cp000000000001:t1:r0"),
        (2501, "cp000001000001:t0:r2"),
    ]
    assert lines[0]["nvext"] == {"agent_hints": {"osl": 2}}
    assert lines[0]["headers"]["x-dynamo-hint-next-request-ms"] == "501"
    assert lines[0]["headers"]["x-dynamo-hint-next-new-tokens"] == "7"
    assert (lines[0]["input_tokens"], lines[0]["max_tokens"]) == (8, 2)


@pytest.mark.parametrize(
    ("sizes", "compacted"),
    [
        param([100, 40, 50, 60, 70], [1], id="lasting-drop"),
        param([100, 40, 101, 102], [], id="one-side-request"),
        param([100, 40, 45, 50, 55, 101], [1], id="grows-back-later"),
        param([100, 96, 96, 96, 96], [], id="small-edit"),
        param([100, 95, 95, 95, 95], [1], id="smallest-compaction"),
        param([100, 40, 50, 60, 70, 110, 30, 35], [1, 6], id="twice"),
        param([10, 20, 30], [], id="only-grows"),
    ],
)  # fmt: skip
def test_compacted_header_marks_only_drops_that_last(
    make_schedule: MakeSchedule, sizes: list[int], compacted: list[int]
) -> None:
    # Row 10 sorts before row 2 as text, so give rows in text order to check that
    # the send order is used.
    names = [f"r{9 + i}" for i in range(len(sizes))]
    order = sorted(range(len(sizes)), key=lambda i: names[i])
    row = {i: position for position, i in enumerate(order)}
    nodes = [
        [names[i], "s", sizes[i], 1, 0.0,
         [[row[i - 1], 1, 0.0, 0]] if i else [], -1, 0, list(range(28))]
        for i in order
    ]  # fmt: skip
    templates = one_template(*nodes, blocks=28)

    marked = make_schedule(
        user("gold", 0), templates=templates, hints=None, compaction=True
    )
    unmarked = make_schedule(user("gold", 0), templates=templates, hints=None)

    expected = {names[i] for i in compacted}
    sent = [
        r["headers"] | {"id": r["request_id"].split(":")[-1]} for r in dry_run(marked)
    ]
    assert {h["id"] for h in sent if h.get(COMPACTED_HEADER) == "true"} == expected
    assert all(COMPACTED_HEADER not in r["headers"] for r in dry_run(unmarked))
