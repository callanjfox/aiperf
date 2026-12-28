# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from aiperf.session_replay.users import ReadyRequest, UserReplay
from tests.unit.session_replay.conftest import MakeSchedule, one_template, user


def ids(ready: list[ReadyRequest]) -> list[str]:
    return [
        f"{r.play.key}:{r.play.template.requests[r.index].request_id}" for r in ready
    ]


def started(users: UserReplay) -> UserReplay:
    users.start()
    return users


def test_user_plays_entries_in_order_with_a_cooldown(
    make_schedule: MakeSchedule,
) -> None:
    users = started(UserReplay(make_schedule(user("gold", 1, 1))))
    (first,) = users.pop_ready(0)
    assert ids([first]) == ["000000000000:t1:r0"]
    users.dispatched(first, 0)
    assert users.next_ready_ms() is None
    users.completed(first, 5_000)
    assert users.next_ready_ms() == 7_000
    assert users.pop_ready(6_999) == []
    assert ids(users.pop_ready(7_000)) == ["000000000001:t1:r0"]


def test_requests_wait_for_their_dependencies_and_delays(
    make_schedule: MakeSchedule,
) -> None:
    users = started(UserReplay(make_schedule(user("gold", 0))))
    (first,) = users.pop_ready(0)
    users.dispatched(first, 0)
    assert users.pop_ready(50_000) == [], "both wait for the response, not the send"
    users.completed(first, 1_000)
    assert ids(users.pop_ready(1_000)) == ["000000000000:t0:r1"]
    assert users.next_ready_ms() == 1_500.5
    assert ids(users.pop_ready(1_501)) == ["000000000000:t0:r2"]


def test_a_dispatch_dependency_releases_when_the_request_is_sent(
    make_schedule: MakeSchedule,
) -> None:
    nodes = one_template(
        ["r0", "main", 4, 1, 100.0, [], -1, 0, [0]],
        ["r1", "sub", 4, 1, 130.0, [[0, 0, 10.0, 1]], -1, 0, [0]],
        ["r2", "main", 4, 1, 0.0, [[0, 1, 0.0, 0], [1, 1, 0.0, 2]], -1, 0, [0]],
    )
    users = started(
        UserReplay(make_schedule(user("gold", 0), templates=nodes, hints=None))
    )
    (root,) = users.pop_ready(0)
    users.dispatched(root, 5)
    assert users.next_ready_ms() == 30, "the recorded offset from the root is later"
    (sub,) = users.pop_ready(30)
    users.dispatched(sub, 30)
    users.completed(root, 40)
    assert users.next_ready_ms() is None, "r2 joins both"
    users.completed(sub, 60)
    assert users.next_ready_ms() == 60


def test_a_failed_request_ends_its_play_and_waits_the_loss_cooldown(
    make_schedule: MakeSchedule,
) -> None:
    users = started(UserReplay(make_schedule(user("gold", 0, 1))))
    (first,) = users.pop_ready(0)
    users.dispatched(first, 0)
    users.completed(first, 0)
    (sub,) = users.pop_ready(0)
    users.dispatched(sub, 0)
    users.failed(sub, 100)
    assert users.next_ready_ms() == 20_100, "r2 was due at 500 ms and is dropped"
    assert ids(users.pop_ready(20_100)) == ["000000000001:t1:r0"]


def test_a_failed_play_settles_only_when_nothing_is_in_flight(
    make_schedule: MakeSchedule,
) -> None:
    nodes = one_template(
        ["r0", "a", 4, 1, 0.0, [], -1, 0, [0]], ["r1", "b", 4, 1, 0.0, [], -1, 0, [0]]
    )
    schedule = make_schedule(user("gold", 0, 0), templates=nodes, hints=None)
    users = started(UserReplay(schedule))
    a, b = users.pop_ready(0)
    users.dispatched(a, 0)
    users.dispatched(b, 0)
    users.failed(a, 1_000)
    assert users.next_ready_ms() is None and not a.play.settled
    users.completed(b, 3_000)
    assert users.next_ready_ms() == 23_000 and a.play.settled


def test_entry_times_delay_or_skip_a_play(make_schedule: MakeSchedule) -> None:
    schedule = make_schedule(
        user("gold", {"tmpl": 1, "at_s": 3}, {"tmpl": 1, "until_s": 5}, {"tmpl": 1})
    )
    users = started(UserReplay(schedule))
    assert users.next_ready_ms() == 3_000
    (first,) = users.pop_ready(3_000)
    users.dispatched(first, 3_000)
    users.completed(first, 3_000)
    assert ids(users.pop_ready(5_000)) == ["000000000002:t1:r0"], (
        "the second play would start at 5 s, when its stay is over"
    )


def test_nothing_is_ready_at_or_after_the_horizon(make_schedule: MakeSchedule) -> None:
    users = started(UserReplay(make_schedule(user("gold", 0, 1), horizon_s=1.5)))
    (first,) = users.pop_ready(0)
    users.dispatched(first, 0)
    users.completed(first, 1_000)
    assert ids(users.pop_ready(60_000)) == ["000000000000:t0:r1"], "r2 is due at 1500.5"
    assert users.next_ready_ms() is None


def test_shards_split_the_users(make_schedule: MakeSchedule) -> None:
    schedule = make_schedule(*[user("gold", 1)] * 5)
    shards = [ids(started(UserReplay(schedule, (i, 2))).pop_ready(0)) for i in (0, 1)]
    assert [len(shard) for shard in shards] == [3, 2]
    whole = ids(started(UserReplay(schedule)).pop_ready(0))
    assert sorted(shards[0] + shards[1]) == whole
