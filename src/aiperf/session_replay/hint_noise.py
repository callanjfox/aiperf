# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Noise on agent hints, because a real client can only estimate them."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class HintNoise:
    """Multiplies each hint by its own factor, uniform in ``[1 - amount, 1 + amount]``.

    The factor depends only on the seed, the template request id and the hint's name.
    So every shard, retry and run sends the same hints, and a simulation that follows
    the same rule sees them too.
    """

    amount: float = 0.0
    """Largest relative error, from 0 up to but not including 1. 0 is exact."""
    seed: int = 0
    """Seed of the factors."""

    def __post_init__(self) -> None:
        if not 0 <= self.amount < 1:
            raise ValueError(
                f"hint noise must be at least 0 and below 1, got {self.amount}"
            )

    def apply(self, value: float, request_id: str, name: str) -> float:
        """The hint to send. 0 stays 0, and other values are whole and at least 1."""
        if not self.amount or not value:
            return value
        digest = hashlib.sha256(f"{self.seed}:{request_id}:{name}".encode()).digest()
        uniform = int.from_bytes(digest[:8], "big") / 2**64
        return max(1, round(value * (1 + self.amount * (2 * uniform - 1))))


EXACT_HINTS = HintNoise()
