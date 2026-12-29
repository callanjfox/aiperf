# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared schedules for the session replay tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson
import pytest

from aiperf.session_replay.hint_noise import EXACT_HINTS, HintNoise
from aiperf.session_replay.schedule import ReplaySchedule, load_schedule

# Template 0: "main" sends r0; r0's end releases r1, the only request of sub-agent
# "sub", and r2 on "main" 500.5 ms later. Template 1 is a single request.
# Fields: id, session, input, output, not_before, edges, base, prefix, new blocks.
# Edges: request, trigger (0 sent, 1 ended), delay, relation (0 sequence, 1 spawn).
TEMPLATES: list[dict[str, Any]] = [
    {
        "i": 0,
        "blocks": 4,
        "nodes": [
            ["t0:r0", "t0:main", 8, 2, 0.0, [], -1, 0, [0, 1]],
            ["t0:r1", "t0:sub", 8, 3, 0.0, [[0, 1, 0.0, 1]], 0, 2, []],
            ["t0:r2", "t0:main", 15, 2, 0.0, [[0, 1, 500.5, 0]], 0, 2, [2, 3]],
        ],
    },
    {"i": 1, "blocks": 1, "nodes": [["t1:r0", "t1:s", 4, 1, 0.0, [], -1, 0, [0]]]},
]
HINTS: list[dict[str, Any]] = [
    {"request_id": "t0:r0", "osl": 2, "next_request_ms": 500.5, "next_new_tokens": 7},
    {"request_id": "t0:r1", "osl": 3},
    {"request_id": "t0:r2", "osl": 2},
    {"request_id": "t1:r0", "osl": 1, "next_request_ms": None},
]

WriteSchedule = Callable[..., Path]
MakeSchedule = Callable[..., ReplaySchedule]


def user(tier: str, *entries: int | dict[str, Any]) -> dict[str, Any]:
    """A plan row. An entry is a template index or a full entry."""
    return {
        "cls": "best_effort" if tier == "bronze" else "standard",
        "tenant": {"gold": "A", "silver": "B", "bronze": "C"}[tier],
        "tier": tier,
        "entries": [{"tmpl": e} if isinstance(e, int) else e for e in entries],
    }


def one_template(*nodes: list[Any], blocks: int = 1) -> list[dict[str, Any]]:
    """A templates list holding one template."""
    return [{"i": 0, "blocks": blocks, "nodes": list(nodes)}]


@pytest.fixture
def write_schedule(tmp_path: Path) -> WriteSchedule:
    """Write a schedule and its side files, and return the schedule's path."""

    def _write(
        *plan: dict[str, Any],
        templates: list[dict[str, Any]] = TEMPLATES,
        hints: list[dict[str, Any]] | None = HINTS,
        compaction: bool = False,
        **fields: Any,
    ) -> Path:
        header = {
            "schema": "dynosim.users.templates",
            "block_size": 4,
            "templates": len(templates),
        }
        _write_lines(tmp_path / "templates.jsonl", [header, *templates])
        doc = {
            "schema": "dynosim.users.schedule.timed",
            "horizon_s": 60,
            "cooldown_s": 2,
            "loss_cooldown_s": 20,
            "templates": "templates.jsonl",
            "client_headers": True,
            "plan": list(plan),
        }
        if hints is not None:
            _write_lines(tmp_path / "hints.jsonl", hints)
            doc["hints"] = {"osl": True, "next_turn": True}
            doc["hint_values"] = "hints.jsonl"
        if compaction:
            doc["hints"] = {**doc.get("hints", {}), "compaction": True}
        path = tmp_path / "schedule.json"
        path.write_bytes(orjson.dumps(doc | fields))
        return path

    return _write


@pytest.fixture
def make_schedule(write_schedule: WriteSchedule) -> MakeSchedule:
    """Write a schedule and load it."""

    def _make(
        *plan: dict[str, Any], noise: HintNoise = EXACT_HINTS, **fields: Any
    ) -> ReplaySchedule:
        return load_schedule(write_schedule(*plan, **fields), noise)

    return _make


def _write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_bytes(
        b"".join(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE) for row in rows)
    )
