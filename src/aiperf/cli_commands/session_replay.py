# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI command for replaying multi-agent user sessions against a Dynamo frontend."""

from __future__ import annotations

from pathlib import Path

from cyclopts import App

app = App(name="session-replay")


@app.command
def run(
    schedule: Path,
    *,
    url: str,
    model: str,
    output_prefix: Path,
    seed: int = 0,
    hint_noise: float = 0.2,
    hint_noise_seed: int = 0,
    read_timeout_seconds: float = 1800.0,
    shard: str = "0/1",
    start_at: float | None = None,
    metrics_port: int | None = None,
    metrics_policy: Path | None = None,
    metrics_per_agent: bool = False,
    metrics_linger_seconds: float = 30.0,
) -> None:
    """Play a users schedule, closed loop, against a live server.

    Each user sends its next request only when the ones it depends on have ended.
    Requests carry their tenant, tier, session and turn id, and hints about the
    session's next turn. A refused request (HTTP 429) is sent again until it is
    accepted or the schedule ends.

    Examples:
        # Play a schedule and write run.jsonl and run.refusals.jsonl
        aiperf session-replay run schedule.json --url http://localhost:8000 \\
            --model my-model --output-prefix run

        # One of two processes that share the users and the start time
        aiperf session-replay run schedule.json --url http://localhost:8000 \\
            --model my-model --output-prefix run.0 --shard 0/2 \\
            --start-at 1767225600000

    Args:
        schedule: Users schedule file. Its templates and hint values are found next to it.
        url: Base URL of the server, without the /v1 path.
        model: Model name to send.
        output_prefix: Path prefix of the output files. Writes PREFIX.jsonl with one
            line per request, PREFIX.refusals.jsonl with one line per attempt event, and
            PREFIX.settings.json with the options that decide what is sent.
        seed: Seed of the prompt token ids.
        hint_noise: Largest relative error added to the agent hints, from 0 up to but not
            including 1. With 0.2, each hint is off by its own factor between 0.8 and
            1.2. The requests themselves do not change. 0 sends the exact hints.
        hint_noise_seed: Seed of the hint noise.
        read_timeout_seconds: Fail a request when the server sends nothing for this long.
            It has to cover the time a request waits in the server's queue.
        shard: Play a share of the users, as I/N with I from 0. The N processes together
            send exactly the requests of an unsharded run.
        start_at: Start of the run as a wall time in ms since the epoch. Give every shard
            the same value. Defaults to now.
        metrics_port: Serve live Prometheus metrics on this port, at /metrics, while the
            run plays. Off by default.
        metrics_policy: Router policy YAML of the server under test. Its latency targets
            and on-time goals decide which turns the metrics count as on time.
        metrics_per_agent: Also report every live user and sub-agent by itself: what it
            is doing, its parent, its turns and its latest TTFT. This makes five series
            for each of them, so it is off by default.
        metrics_linger_seconds: Keep /metrics up this long after the run, for a last scrape.
    """
    from aiperf.cli_utils import exit_on_error

    with exit_on_error(
        ValueError,
        NotImplementedError,
        OSError,
        title="Session Replay Error",
        show_traceback=False,
    ):
        from aiperf.session_replay.cli import run_replay

        run_replay(
            schedule,
            url=url,
            model=model,
            output_prefix=output_prefix,
            seed=seed,
            hint_noise=hint_noise,
            hint_noise_seed=hint_noise_seed,
            read_timeout_seconds=read_timeout_seconds,
            shard=shard,
            start_at=start_at,
            metrics_port=metrics_port,
            metrics_policy=metrics_policy,
            metrics_per_agent=metrics_per_agent,
            metrics_linger_seconds=metrics_linger_seconds,
        )


@app.command
def dry_run(
    schedule: Path,
    *,
    output: Path,
    hint_noise: float = 0.2,
    hint_noise_seed: int = 0,
) -> None:
    """List the requests a schedule sends, without a server.

    Assumes that every response ends at once and nothing is refused. Use it to inspect
    a schedule, or to compare the requests of a simulation and a live run.

    Examples:
        aiperf session-replay dry-run schedule.json --output requests.jsonl

    Args:
        schedule: Users schedule file. Its templates and hint values are found next to it.
        output: JSON lines file to write, one line per request, sorted by send time.
        hint_noise: Largest relative error added to the agent hints, as in run.
        hint_noise_seed: Seed of the hint noise.
    """
    from aiperf.cli_utils import exit_on_error

    with exit_on_error(
        ValueError,
        NotImplementedError,
        OSError,
        title="Session Replay Error",
        show_traceback=False,
    ):
        from aiperf.session_replay.cli import write_dry_run

        write_dry_run(
            schedule,
            output,
            hint_noise=hint_noise,
            hint_noise_seed=hint_noise_seed,
        )
