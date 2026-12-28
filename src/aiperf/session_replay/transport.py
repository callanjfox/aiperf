# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stream one ``/v1/completions`` attempt and time its tokens."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import aiohttp
import orjson

from aiperf.session_replay.requests import (
    SessionRequest,
    TokenPrompts,
    completions_body,
)

_MAX_ERROR_CHARS = 500


@dataclass(slots=True)
class AttemptResult:
    """How one attempt ended."""

    status: int
    """HTTP status, or 0 if there was no response."""
    first_token_ms: float | None = None
    last_token_ms: float | None = None
    output_tokens: int = 0
    error: str | None = None

    @property
    def itl_ms(self) -> float | None:
        """Mean time between output tokens."""
        if self.first_token_ms is None or self.output_tokens < 2:
            return None
        return (self.last_token_ms - self.first_token_ms) / (self.output_tokens - 1)


@dataclass(slots=True)
class CompletionsSender:
    """Sends requests to one server. Times are on the run clock, ``now_ms``."""

    session: aiohttp.ClientSession
    base_url: str
    model: str
    prompts: TokenPrompts
    now_ms: Callable[[], float]

    async def __call__(
        self, request: SessionRequest, on_first_token: Callable[[], None]
    ) -> AttemptResult:
        """Send one attempt and read its stream to the end."""
        body = completions_body(request, self.model, self.prompts.build(request))
        async with self.session.post(
            f"{self.base_url.rstrip('/')}/v1/completions",
            data=orjson.dumps(body, option=orjson.OPT_SERIALIZE_NUMPY),
            headers={**request.headers, "content-type": "application/json"},
        ) as response:
            if response.status != 200:
                text = (await response.text())[:_MAX_ERROR_CHARS]
                return AttemptResult(
                    response.status, error=text or f"HTTP {response.status}"
                )
            return await self._read_stream(response, on_first_token)

    async def _read_stream(
        self, response: aiohttp.ClientResponse, on_first_token: Callable[[], None]
    ) -> AttemptResult:
        result = AttemptResult(200)
        reported_tokens = None
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = orjson.loads(data)
            if usage := chunk.get("usage"):
                reported_tokens = usage.get("completion_tokens", reported_tokens)
            if not any(choice.get("text") for choice in chunk.get("choices") or ()):
                continue
            result.last_token_ms = self.now_ms()
            result.output_tokens += 1
            if result.first_token_ms is None:
                result.first_token_ms = result.last_token_ms
                on_first_token()
        if reported_tokens is not None:
            result.output_tokens = reported_tokens
        return result
