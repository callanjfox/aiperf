# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""On-time targets, read from the router policy file that the server runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from ruamel.yaml import YAML


@dataclass(slots=True, frozen=True)
class OnTimeTarget:
    """What makes a turn on time, and how often it should be."""

    ttft_ms: float | None
    """Longest wait for the first token. ``None`` is not checked."""
    itl_ms: float | None
    """Largest mean time between tokens. ``None`` is not checked."""
    goal: float | None = None
    """Share of served turns that should be on time. ``None`` for a best-effort tier."""

    def is_met(self, ttft_ms: float | None, itl_ms: float | None) -> bool:
        """Whether a served turn was on time."""
        if self.ttft_ms is not None and (ttft_ms is None or ttft_ms > self.ttft_ms):
            return False
        return self.itl_ms is None or itl_ms is None or itl_ms <= self.itl_ms


@dataclass(slots=True, frozen=True)
class OnTimeTargets:
    """The targets of every tier and policy class. Empty without a policy file."""

    policy_classes: dict[str, dict[str, Any]] = field(default_factory=dict)
    """The policy file's classes, by name."""
    goals: dict[str, float] = field(default_factory=dict)
    """On-time goals by tier. A best-effort tier has none."""
    tiers: tuple[str, ...] = ()
    """The policy file's tiers, best first."""

    @classmethod
    def from_policy(cls, path: Path) -> Self:
        """Read ``slo_ttft_ms`` and ``slo_itl_ms`` of each entry of ``policy_classes``,
        and ``on_time`` of each tier in ``request_classifier.parameters.tiers``. The
        tiers are ranked by ``tier_order`` beside them. A file written before that key
        existed ranks them by the order of their lines."""
        doc = YAML(typ="safe").load(path.read_text(encoding="utf-8")) or {}
        parameters = doc
        for key in ("request_classifier", "parameters"):
            parameters = parameters.get(key) or {}
        tiers = parameters.get("tiers") or {}
        goals = {
            name: tier["on_time"] for name, tier in tiers.items() if "on_time" in tier
        }
        classes = {entry["name"]: entry for entry in doc.get("policy_classes") or ()}
        return cls(classes, goals, tuple(parameters.get("tier_order") or tiers))

    def get(self, tier: str, policy_class: str) -> OnTimeTarget | None:
        """The target of a tier and class, or ``None`` if the class sets none."""
        entry = self.policy_classes.get(policy_class, {})
        ttft_ms, itl_ms = entry.get("slo_ttft_ms"), entry.get("slo_itl_ms")
        if ttft_ms is None and itl_ms is None:
            return None
        return OnTimeTarget(ttft_ms, itl_ms, self.goals.get(tier))
