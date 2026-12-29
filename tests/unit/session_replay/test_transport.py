# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The transport and the command against a real HTTP server."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from itertools import count
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import aiohttp
import orjson
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pytest import param

from aiperf.common.environment import Environment
from aiperf.session_replay.cli import parse_shard, run_replay, write_dry_run
from aiperf.session_replay.requests import SessionRequest, TokenPrompts
from aiperf.session_replay.transport import AttemptResult, CompletionsSender
from aiperf.transports.aiohttp_client import create_tcp_connector
from tests.unit.session_replay.conftest import WriteSchedule, user

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]
SendTo = Callable[[Handler], Awaitable[tuple[AttemptResult, list[float]]]]
REQUEST = SessionRequest(
    "r", "s", 0, {"x-dynamo-turn-id": "r"}, {"osl": 3}, 6, 3, (1, 2)
)


@pytest.fixture
async def send_to() -> AsyncIterator[SendTo]:
    """Send ``REQUEST`` to a handler, on a clock that ticks 10 ms per reading."""
    servers: list[TestServer] = []

    async def _send(handler: Handler) -> tuple[AttemptResult, list[float]]:
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        server = TestServer(app)
        servers.append(server)
        await server.start_server()
        clock = count(10, 10)
        first_tokens: list[bool] = []
        async with aiohttp.ClientSession() as session:
            sender = CompletionsSender(
                session=session,
                base_url=str(server.make_url("/")),
                model="m",
                prompts=TokenPrompts(block_size=4, seed=0),
                now_ms=lambda: next(clock),
            )
            result = await sender(REQUEST, lambda: first_tokens.append(True))
        return result, first_tokens

    yield _send
    for server in servers:
        await server.close()


def stream(*chunks: dict) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b": keep-alive\n\n")
        for chunk in chunks:
            await response.write(b"data: " + orjson.dumps(chunk) + b"\n\n")
        await response.write(b"data: [DONE]\n\n")
        return response

    return handler


def text(value: str) -> dict:
    return {"choices": [{"index": 0, "text": value}]}


async def test_sender_posts_token_ids_hints_and_headers(send_to: SendTo) -> None:
    seen: list[tuple[str, dict]] = []

    async def handler(request: web.Request) -> web.StreamResponse:
        body = orjson.loads(await request.read())
        seen.append((request.headers["x-dynamo-turn-id"], body))
        return await stream(text("a"))(request)

    await send_to(handler)
    ((turn_id, body),) = seen
    assert turn_id == "r"
    prompt = body.pop("prompt")
    assert prompt == TokenPrompts(block_size=4, seed=0).build(REQUEST).tolist()
    assert body == {
        "model": "m",
        "max_tokens": 3,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "nvext": {"agent_hints": {"osl": 3}},
    }


async def test_sender_times_chunks_with_text_and_trusts_reported_usage(
    send_to: SendTo,
) -> None:
    usage = {"choices": [], "usage": {"completion_tokens": 5}}
    result, first_tokens = await send_to(
        stream(text(""), text("a"), text("b"), text("c"), usage)
    )
    assert (result.first_token_ms, result.last_token_ms) == (10, 30)
    assert result.output_tokens == 5
    assert result.itl_ms == 5
    assert first_tokens == [True]


async def test_sender_counts_chunks_without_usage(send_to: SendTo) -> None:
    result, _ = await send_to(stream(text("a"), text("b")))
    assert result.output_tokens == 2


async def test_sender_reports_an_http_error(send_to: SendTo) -> None:
    async def handler(request: web.Request) -> web.Response:
        return web.Response(status=429, text="full")

    result, first_tokens = await send_to(handler)
    assert (result.status, result.error) == (429, "full")
    assert result.first_token_ms is None and not first_tokens


@pytest.mark.parametrize("text", ["1", "2/2", "-1/2", "a/b", "/"])
def test_parse_shard_rejects_bad_shards(text: str) -> None:
    with pytest.raises(ValueError, match="0 <= I < N"):
        parse_shard(text)


def test_parse_shard_reads_index_and_count() -> None:
    assert parse_shard("1/4") == (1, 4)


def test_write_dry_run_writes_a_line_per_request(
    write_schedule: WriteSchedule, tmp_path: Path
) -> None:
    output = tmp_path / "requests.jsonl"
    write_dry_run(
        write_schedule(user("gold", 0)), output, hint_noise=0.0, hint_noise_seed=0
    )
    lines = [orjson.loads(line) for line in output.read_bytes().splitlines()]
    assert [line["request_id"][-2:] for line in lines] == ["r0", "r1", "r2"]


# fmt: off
@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        param(300, 15, id="default-is-capped"),
        param(4, 4, id="lower-setting-applies"),
    ],
)
# fmt: on
def test_run_replay_drops_idle_connections_within_15_seconds(
    write_schedule: WriteSchedule,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting: int,
    expected: int,
) -> None:
    monkeypatch.setattr(Environment.HTTP, "KEEPALIVE_TIMEOUT", setting)
    connector = Mock(side_effect=create_tcp_connector)
    monkeypatch.setattr("aiperf.session_replay.cli.create_tcp_connector", connector)
    replay(write_schedule(user("gold", 1), horizon_s=0.1), tmp_path / "run")
    assert connector.call_args.kwargs["keepalive_timeout"] == expected
    assert (tmp_path / "run.jsonl").exists()


async def test_run_replay_shards_and_retries_send_the_hints_of_the_dry_run(
    write_schedule: WriteSchedule, tmp_path: Path
) -> None:
    path = write_schedule(*[user("gold", 0)] * 3, horizon_s=10)
    hints: dict[str, list[dict]] = {}

    async def handler(request: web.Request) -> web.StreamResponse:
        attempts = hints.setdefault(request.headers["x-request-id"], [])
        attempts.append((await request.json())["nvext"])
        if len(attempts) == 1 and request.headers["x-request-id"].endswith("r0"):
            return web.Response(status=429)
        return await stream(text("a"))(request)

    app = web.Application()
    app.router.add_post("/v1/completions", handler)
    noise = {"hint_noise": 0.9, "hint_noise_seed": 3}
    async with TestServer(app) as server:
        url = str(server.make_url("/"))
        async with asyncio.TaskGroup() as shards:
            for i in range(2):
                options = {"url": url, "shard": f"{i}/2", "seed": 5, **noise}
                prefix = tmp_path / f"run.{i}"
                shards.create_task(asyncio.to_thread(replay, path, prefix, **options))
    write_dry_run(path, tmp_path / "dry.jsonl", **noise)
    listed = [orjson.loads(x) for x in (tmp_path / "dry.jsonl").read_bytes().splitlines()]
    assert len(hints) == 9
    for line in listed:
        attempts = hints[line["request_id"]]
        assert len(attempts) == (2 if line["request_id"].endswith("r0") else 1)
        assert all(sent == line["nvext"] for sent in attempts)
    assert orjson.loads((tmp_path / "run.1.settings.json").read_bytes()) == {
        "schedule": str(path),
        "model": "m",
        "seed": 5,
        "shard": "1/2",
        "hint_noise": 0.9,
        "hint_noise_seed": 3,
    }


def replay(schedule: Path, output_prefix: Path, **options: Any) -> None:
    """``run_replay`` with exact hints and without metrics, unless told otherwise."""
    defaults: dict[str, Any] = {
        "url": "http://127.0.0.1:1",
        "model": "m",
        "seed": 0,
        "hint_noise": 0.0,
        "hint_noise_seed": 0,
        "read_timeout_seconds": 1,
        "shard": "0/1",
        "start_at": None,
        "metrics_port": None,
        "metrics_policy": None,
        "metrics_per_agent": False,
        "metrics_linger_seconds": 0,
    }
    run_replay(schedule, output_prefix=output_prefix, **(defaults | options))
