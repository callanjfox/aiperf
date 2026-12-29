# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Noise on agent hints."""

from __future__ import annotations

from typing import Any

import pytest
from pytest import param

from aiperf.session_replay.dry_run import dry_run
from aiperf.session_replay.hint_noise import HintNoise
from aiperf.session_replay.requests import HINT_HEADERS
from aiperf.session_replay.schedule import load_schedule
from tests.unit.session_replay.conftest import MakeSchedule, WriteSchedule, user

HINTS = [
    {
        "request_id": "t0:r0",
        "osl": 1000,
        "next_request_ms": 500.5,
        "next_new_tokens": 20000,
    },
    {"request_id": "t0:r1", "osl": 1},
    {"request_id": "t0:r2", "osl": 0, "next_request_ms": 0.4, "next_new_tokens": 7},
    {"request_id": "t1:r0", "osl": 300, "next_request_ms": None},
]


def hint_values(first: tuple[int, int, int], r1_osl: int, last_osl: int) -> dict:
    """The hints of ``HINTS`` after noise. The small ones of r2 always end the same."""
    names = ("osl", "next_request_ms", "next_new_tokens")
    return {
        "t0:r0": dict(zip(names, first, strict=True)),
        "t0:r1": {"osl": r1_osl},
        "t0:r2": {"osl": 0, "next_request_ms": 1, "next_new_tokens": 7},
        "t1:r0": {"osl": last_osl},
    }


# Values written by the script that adds the noise to simulated schedules.
@pytest.mark.parametrize(
    ("noise", "expected"),
    [
        param(HintNoise(0.2, 0), hint_values((913, 498, 21310), 1, 300), id="seed-0"),
        param(HintNoise(0.2, 59), hint_values((1196, 452, 19562), 1, 243), id="seed-59"),
        param(HintNoise(0.9, 3), hint_values((970, 436, 21861), 2, 395), id="noise-0.9"),
    ],
)  # fmt: skip
def test_hint_noise_gives_the_hints_of_a_simulated_schedule(
    make_schedule: MakeSchedule, noise: HintNoise, expected: dict[str, dict[str, int]]
) -> None:
    schedule = make_schedule(user("gold", 0), hints=HINTS, noise=noise)
    assert schedule.hints == expected


def test_hint_noise_zero_keeps_the_exact_hints(make_schedule: MakeSchedule) -> None:
    exact = make_schedule(user("gold", 0), hints=HINTS)
    zero = make_schedule(user("gold", 0), hints=HINTS, noise=HintNoise(0.0, 7))
    assert zero == exact
    assert exact.hints["t0:r0"]["next_request_ms"] == 501
    assert exact.hints["t0:r2"]["next_request_ms"] == 0


def test_hint_noise_changes_nothing_but_the_hints(make_schedule: MakeSchedule) -> None:
    def requests(noise: HintNoise) -> tuple[list[dict[str, Any]], list[Any]]:
        lines = dry_run(
            make_schedule(user("gold", 0, 1), user("silver", 0), noise=noise)
        )
        hints = [
            [line.pop("nvext")]
            + [line["headers"].pop(name, None) for name in HINT_HEADERS.values()]
            for line in lines
        ]
        return lines, hints

    exact, exact_hints = requests(HintNoise())
    noisy, noisy_hints = requests(HintNoise(0.9, 3))
    assert noisy == exact, "same requests, times, max_tokens and other headers"
    assert all(
        any(a[i] != b[i] for a, b in zip(noisy_hints, exact_hints, strict=True))
        for i in range(1 + len(HINT_HEADERS))
    )


def test_hint_noise_stays_within_its_range_and_centred() -> None:
    values = [HintNoise(0.2, 0).apply(10_000, f"r{i}", "osl") for i in range(2_000)]
    assert 8_000 <= min(values) < 8_050
    assert 11_950 < max(values) <= 12_000
    assert sum(values) / len(values) == pytest.approx(10_000, rel=0.01)


@pytest.mark.parametrize("amount", [-0.1, 1.0, 20.0, float("nan")])
def test_hint_noise_outside_its_range_is_refused(amount: float) -> None:
    with pytest.raises(ValueError, match="hint noise"):
        HintNoise(amount)


def test_hint_noise_on_a_schedule_that_has_it_already_is_refused(
    write_schedule: WriteSchedule,
) -> None:
    path = write_schedule(user("gold", 0), hint_noise={"p": 0.2, "seed": "59"})
    with pytest.raises(ValueError, match="already has noise.*--hint-noise 0"):
        load_schedule(path, HintNoise(0.2))
    assert load_schedule(path, HintNoise(0.0)).hints["t0:r0"]["osl"] == 2
