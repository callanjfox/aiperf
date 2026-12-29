# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Implementation of ``aiperf session-replay``."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from pathlib import Path

import aiohttp
import orjson

from aiperf.common.bootstrap import register_sigusr1_faulthandler
from aiperf.common.environment import Environment
from aiperf.session_replay.driver import ReplayDriver, ReplayRecorder, RunClock
from aiperf.session_replay.dry_run import dry_run
from aiperf.session_replay.hint_noise import HintNoise
from aiperf.session_replay.metrics import ReplayMetrics, serve_metrics
from aiperf.session_replay.requests import TokenPrompts
from aiperf.session_replay.schedule import load_schedule
from aiperf.session_replay.targets import OnTimeTargets
from aiperf.session_replay.transport import CompletionsSender
from aiperf.session_replay.users import UserReplay
from aiperf.transports.aiohttp_client import create_tcp_connector

MAX_IDLE_CONNECTION_SECONDS = 15
"""Longest a pooled connection is kept idle. ``AIPERF_HTTP_KEEPALIVE_TIMEOUT`` can lower
it. A turn sent on a connection that the other side is closing fails and ends its play."""


def parse_shard(text: str) -> tuple[int, int]:
    """Parse ``I/N`` into ``(I, N)``."""
    index, _, count = text.partition("/")
    if not (index.isdecimal() and count.isdecimal() and int(index) < int(count)):
        raise ValueError(f"shard {text!r} must be I/N with 0 <= I < N")
    return int(index), int(count)


def write_dry_run(
    schedule: Path, output: Path, *, hint_noise: float, hint_noise_seed: int
) -> None:
    """Write the requests a schedule sends as JSON lines."""
    lines = dry_run(load_schedule(schedule, HintNoise(hint_noise, hint_noise_seed)))
    options = orjson.OPT_SORT_KEYS | orjson.OPT_APPEND_NEWLINE
    output.write_bytes(b"".join(orjson.dumps(line, option=options) for line in lines))


def run_replay(
    schedule: Path,
    *,
    url: str,
    model: str,
    output_prefix: Path,
    seed: int,
    hint_noise: float,
    hint_noise_seed: int,
    read_timeout_seconds: float,
    shard: str,
    start_at: float | None,
    metrics_port: int | None,
    metrics_policy: Path | None,
    metrics_per_agent: bool,
    metrics_linger_seconds: float,
) -> None:
    """Play a schedule against a live server."""
    register_sigusr1_faulthandler()
    noise = HintNoise(hint_noise, hint_noise_seed)
    users = UserReplay(load_schedule(schedule, noise), shard=parse_shard(shard))
    settings = {
        "schedule": str(schedule),
        "model": model,
        "seed": seed,
        "shard": shard,
        "hint_noise": hint_noise,
        "hint_noise_seed": hint_noise_seed,
    }
    targets = (
        OnTimeTargets()
        if metrics_policy is None
        else OnTimeTargets.from_policy(metrics_policy)
    )

    async def _run() -> None:
        clock = RunClock(start_at)
        metrics = ReplayMetrics(
            users, clock.now_ms, targets, per_agent=metrics_per_agent
        )
        endpoint = (
            nullcontext()
            if metrics_port is None
            else serve_metrics(metrics.registry, metrics_port, metrics_linger_seconds)
        )
        with ReplayRecorder(output_prefix, settings) as recorder:
            async with (
                endpoint,
                aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(
                        total=None, sock_read=read_timeout_seconds
                    ),
                    connector=create_tcp_connector(
                        limit=0,
                        keepalive_timeout=min(
                            Environment.HTTP.KEEPALIVE_TIMEOUT,
                            MAX_IDLE_CONNECTION_SECONDS,
                        ),
                    ),
                ) as session,
            ):
                sender = CompletionsSender(
                    session=session,
                    base_url=url,
                    model=model,
                    prompts=TokenPrompts(users.schedule.block_size, seed),
                    now_ms=clock.now_ms,
                )
                await ReplayDriver(users, sender, recorder, clock, metrics).run()

    asyncio.run(_run())
