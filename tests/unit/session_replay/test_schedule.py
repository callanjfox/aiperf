# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import orjson
import pytest
from pytest import param

from aiperf.session_replay.schedule import load_schedule
from tests.unit.session_replay.conftest import (
    MakeSchedule,
    WriteSchedule,
    one_template,
    user,
)


def test_load_schedule_reads_users_times_and_hints(make_schedule: MakeSchedule) -> None:
    schedule = make_schedule(
        user("gold", {"tmpl": 0, "at_s": 1.5, "until_s": 9}, 1), horizon_s=30
    )
    assert (schedule.horizon_ms, schedule.cooldown_ms) == (30_000, 2_000)
    assert schedule.loss_cooldown_ms == 20_000
    (gold,) = schedule.users
    assert (gold.tenant, gold.tier, gold.policy_class) == ("A", "gold", "standard")
    first, second = gold.entries
    assert (first.at_ms, first.until_ms) == (1_500, 9_000)
    assert (second.at_ms, second.until_ms) == (0, None)
    assert schedule.hints == {
        "t0:r0": {"osl": 2, "next_request_ms": 501, "next_new_tokens": 7},
        "t0:r1": {"osl": 3},
        "t0:r2": {"osl": 2},
        "t1:r0": {"osl": 1},
    }


def test_load_schedule_reads_the_earlier_format_names(
    write_schedule: WriteSchedule,
) -> None:
    path = write_schedule(user("gold", 0, 1), user("bronze", 1), compaction=True)
    renamed = load_schedule(path)
    for name in ("schedule.json", "templates.jsonl"):
        file = path.with_name(name)
        text = file.read_bytes()
        assert text.count(b'"aisim.users.') == 1
        file.write_bytes(text.replace(b'"aisim.users.', b'"dynosim.users.'))
    assert load_schedule(path) == renamed


def test_load_schedule_rejects_another_templates_format(
    write_schedule: WriteSchedule,
) -> None:
    path = write_schedule(user("gold", 0))
    templates = path.with_name("templates.jsonl")
    templates.write_bytes(templates.read_bytes().replace(b"aisim.users", b"other"))
    with pytest.raises(ValueError, match="'other.templates' is not 'aisim.users"):
        load_schedule(path)


def test_load_schedule_hint_switches_select_hints(
    write_schedule: WriteSchedule,
) -> None:
    path = write_schedule(user("gold", 0))
    doc = orjson.loads(path.read_bytes())
    hints = {}
    for switch in ("osl", "next_turn"):
        path.write_bytes(orjson.dumps(doc | {"hints": {switch: True}}))
        hints[switch] = load_schedule(path).hints["t0:r0"]
    assert hints == {
        "osl": {"osl": 2},
        "next_turn": {"next_request_ms": 501, "next_new_tokens": 7},
    }


def test_prompt_blocks_rebuilds_prompts_from_deltas(
    make_schedule: MakeSchedule,
) -> None:
    template = make_schedule(user("gold", 0)).templates[0]
    assert [template.prompt_blocks(i) for i in range(3)] == [
        [0, 1],
        [0, 1],
        [0, 1, 2, 3],
    ]


def test_prompt_blocks_cuts_a_base_that_repeats_only_part_of_its_own_base(
    make_schedule: MakeSchedule,
) -> None:
    nodes = one_template(
        ["r0", "s", 12, 1, 0.0, [], -1, 0, [0, 1, 2]],
        ["r1", "s", 12, 1, 0.0, [[0, 1, 0.0, 0]], 0, 2, [3]],
        ["r2", "s", 8, 1, 0.0, [[1, 1, 0.0, 0]], 1, 1, [4]],
        blocks=5,
    )
    template = make_schedule(user("gold", 0), templates=nodes, hints=None).templates[0]
    assert template.prompt_blocks(2) == [0, 4]


def test_last_request_follows_dependencies_not_rows(
    make_schedule: MakeSchedule,
) -> None:
    # Rows are sorted as text: turn:10 comes before turn:2.
    nodes = one_template(
        ["s:turn:0", "s", 4, 1, 0.0, [], -1, 0, [0]],
        ["s:turn:1", "s", 4, 1, 0.0, [[0, 1, 5.0, 0]], 0, 1, []],
        ["s:turn:10", "s", 4, 1, 0.0, [[3, 1, 7.0, 0]], 0, 1, []],
        ["s:turn:2", "s", 4, 1, 0.0, [[1, 1, 6.0, 0]], 0, 1, []],
    )
    template = make_schedule(user("gold", 0), templates=nodes, hints=None).templates[0]
    assert template.last_request == {"s": 2}


def test_last_request_of_parallel_requests_is_the_highest_number(
    make_schedule: MakeSchedule,
) -> None:
    nodes = one_template(
        ["s:turn:10", "s", 4, 1, 0.0, [], -1, 0, [0]],
        ["s:turn:9", "s", 4, 1, 0.0, [], -1, 0, [0]],
    )
    template = make_schedule(user("gold", 0), templates=nodes, hints=None).templates[0]
    assert template.last_request == {"s": 0}


@pytest.mark.parametrize(
    "fields, message",
    [
        param({"schema": "other"}, "schema 'other'", id="schema"),
        param({"schema": "aisim.users.schedule"}, "is not 'aisim.users.schedule.timed'", id="untimed"),
        param({"client_headers": False}, "client_headers", id="no-identity-headers"),
        param({"hints": {"typo": True}}, "unknown hints", id="unknown-hint-switch"),
        param({"hint_values": None}, "need a hint_values file", id="hints-without-file"),
        param({"horizon_s": -1}, "horizon_s", id="negative-time"),
        param({"plan": []}, "no users", id="no-users"),
        param({"plan": [{"cls": "x", "entries": []}]}, "missing tenant, tier", id="user"),
        param({"plan": [user("gold", 7)]}, "unknown template 7", id="template-index"),
    ],
)  # fmt: skip
def test_load_schedule_rejects_bad_fields(
    write_schedule: WriteSchedule, fields: dict[str, Any], message: str
) -> None:
    path = write_schedule(user("gold", 0))
    path.write_bytes(orjson.dumps(orjson.loads(path.read_bytes()) | fields))
    with pytest.raises(ValueError, match=message):
        load_schedule(path)


@pytest.mark.parametrize(
    "fields",
    [
        param({"stopping_points": "stops.jsonl"}, id="stopping-points"),
        param({"plan": [user("gold", {"tmpl": 0, "holds": [[1, 5]]})]}, id="holds"),
        param(
            {"templates": [{"i": 0, "blocks": 1, "nodes": [], "spawned_by": {"a": "b"}}]},
            id="spawned-by",
        ),
    ],
)  # fmt: skip
def test_load_schedule_unsupported_feature_raises_instead_of_ignoring_it(
    make_schedule: MakeSchedule, fields: dict[str, Any]
) -> None:
    with pytest.raises(NotImplementedError, match="not supported"):
        make_schedule(user("gold", 0), **fields)


@pytest.mark.parametrize(
    "node, message",
    [
        param(["r1", "s", 4, 1, 0.0, [], 1, 1, []], "earlier request", id="base"),
        param(["r1", "s", 4, 1, 0.0, [], 0, 2, []], "longer than its base", id="prefix"),
        param(["r1", "s", 4, 1, 0.0, [], -1, 0, [3]], "block rank", id="rank"),
        param(["r1", "s", 5, 1, 0.0, [], -1, 0, [0]], "do not fit", id="capacity"),
        param(["r1", "s", 4, 1, 0.0, [[9, 1, 0.0, 0]], -1, 0, [0]], "unknown dependency", id="edge"),
        param(["r1", "s", 4, 1, 0.0, [[0, 1, -1.0, 0]], -1, 0, [0]], "delay", id="delay"),
        param(["r1", "s", 4, 1, 0.0, [[1, 1, 0.0, 0]], -1, 0, [0]], "cycle", id="cycle"),
    ],
)  # fmt: skip
def test_load_schedule_rejects_bad_template_requests(
    make_schedule: MakeSchedule, node: list[Any], message: str
) -> None:
    nodes = one_template(["r0", "s", 4, 1, 0.0, [], -1, 0, [0]], node)
    with pytest.raises(ValueError, match=message):
        make_schedule(user("gold", 0), templates=nodes, hints=None)


@pytest.mark.parametrize(
    "row, message",
    [
        param({"request_id": "a", "typo": 1}, "unknown hint 'typo'", id="unknown"),
        param({"osl": 1}, "request_id", id="no-request-id"),
        param({"request_id": "t0:r0"}, "repeated", id="repeated"),
        param({"request_id": "a", "osl": 1.5}, "whole number", id="fraction"),
        param({"request_id": "a", "osl": -1}, "negative", id="negative"),
        param({"request_id": "a", "osl": True}, "must be a number", id="boolean"),
    ],
)  # fmt: skip
def test_load_schedule_rejects_bad_hint_rows(
    make_schedule: MakeSchedule, row: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        make_schedule(user("gold", 0), hints=[{"request_id": "t0:r0"}, row])
