# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""List the requests a schedule sends, without a server.

Every response ends the moment its request is sent and nothing is refused, so the
result depends only on the schedule. AISimulate can write the same list, which is how
to check that a simulation and a live run send the same requests.
"""

from __future__ import annotations

from typing import Any

from aiperf.session_replay.requests import SessionRequest, build_request
from aiperf.session_replay.schedule import ReplaySchedule, round_ms
from aiperf.session_replay.users import UserReplay


def dry_run(schedule: ReplaySchedule) -> list[dict[str, Any]]:
    """Every request of the schedule, sorted by send time and request id."""
    users = UserReplay(schedule)
    users.start()
    lines: list[dict[str, Any]] = []
    while (now_ms := users.next_ready_ms()) is not None:
        for ready in users.pop_ready(now_ms):
            users.dispatched(ready, now_ms)
            lines.append(describe_request(build_request(schedule, ready), now_ms))
            users.completed(ready, now_ms)
    lines.sort(key=lambda line: (line["t_ms"], line["request_id"]))
    return lines


def describe_request(request: SessionRequest, now_ms: float) -> dict[str, Any]:
    """One line of the list."""
    return {
        "t_ms": round_ms(now_ms),
        "request_id": request.request_id,
        "attempt": 0,
        "headers": request.headers,
        "nvext": {"agent_hints": request.agent_hints} if request.agent_hints else {},
        "input_tokens": request.input_tokens,
        "max_tokens": request.max_tokens,
    }
