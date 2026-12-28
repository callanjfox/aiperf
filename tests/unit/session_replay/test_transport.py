# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The transport and the command against a real HTTP server."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from itertools import count
from pathlib import Path

import aiohttp
import orjson
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from aiperf.session_replay.cli import parse_shard, write_dry_run
from aiperf.session_replay.requests import SessionRequest, TokenPrompts
from aiperf.session_replay.transport import AttemptResult, CompletionsSender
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
    write_dry_run(write_schedule(user("gold", 0)), output)
    lines = [orjson.loads(line) for line in output.read_bytes().splitlines()]
    assert [line["request_id"][-2:] for line in lines] == ["r0", "r1", "r2"]
