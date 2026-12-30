---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Replay Users with Sessions and Sub-Agents
---

# Replay Users with Sessions and Sub-Agents

`aiperf session-replay` plays a fixed set of users against an OpenAI-compatible server, usually a Dynamo frontend that schedules by session. Each user replays recorded agent work: the turns of a session, the sub-agents it spawns, and the think time between them.

The schedule fixes who the users are and what each one does next. The server's speed decides when: a user sends a request only after the requests it depends on have been sent or have ended. AISimulate reads the same schedule files, so one load can be simulated and played live.

Use it to test how a server treats tenants, tiers and sessions under load. To benchmark with agent traces that have no tenants or tiers, see [Weka traces](weka-trace.md).

## Run an Example

The example has two users. The gold user sends a turn, spawns a sub-agent, and sends a second turn 1.5 s after the first one ends. The silver user plays a one-turn session, waits 2 s, and plays it again.

Write the schedule:

```bash
mkdir session-replay-example
cd session-replay-example

cat > schedule.json <<'EOF'
{
  "schema": "aisim.users.schedule.timed",
  "horizon_s": 20,
  "cooldown_s": 2,
  "loss_cooldown_s": 10,
  "templates": "templates.jsonl",
  "client_headers": true,
  "hints": {"osl": true, "next_turn": true},
  "hint_values": "hints.jsonl",
  "plan": [
    {"cls": "standard", "tenant": "team-a", "tier": "gold",
     "entries": [{"tmpl": 0}]},
    {"cls": "standard", "tenant": "team-b", "tier": "silver",
     "entries": [{"tmpl": 1, "at_s": 1}, {"tmpl": 1, "until_s": 15}]}
  ]
}
EOF

cat > templates.jsonl <<'EOF'
{"schema": "aisim.users.templates", "block_size": 512, "templates": 2}
{"i": 0, "blocks": 5, "nodes": [["a:0", "a:main", 1000, 40, 0, [], -1, 0, [0, 1]], ["a:1", "a:helper", 900, 20, 0, [[0, 1, 100, 1]], 0, 1, [2]], ["a:2", "a:main", 1900, 60, 0, [[0, 1, 1500, 0]], 0, 2, [3, 4]]]}
{"i": 1, "blocks": 1, "nodes": [["b:0", "b:main", 300, 30, 0, [], -1, 0, [0]]]}
EOF

cat > hints.jsonl <<'EOF'
{"request_id": "a:0", "osl": 40, "next_request_ms": 1500, "next_new_tokens": 860}
{"request_id": "a:1", "osl": 20}
{"request_id": "a:2", "osl": 60}
{"request_id": "b:0", "osl": 30}
EOF
```

List what the schedule sends, without a server:

```bash
aiperf session-replay dry-run schedule.json --output requests.jsonl
```

Start a server in another terminal. This is AIPerf's mock server, available in a source checkout after `make install-mock-server`:

```bash
aiperf-mock-server --port 8000 --ttft 50 --itl 10
```

Play the schedule:

```bash
aiperf session-replay run schedule.json \
  --url http://localhost:8000 \
  --model my-model \
  --output-prefix run
```

The run ends when every play has finished, or after the horizon once nothing is in flight. This one writes five lines to `run.jsonl`.

## What Each Request Carries

Requests go to `/v1/completions`, streamed, with `ignore_eos` and with `max_tokens` set to the recorded output length (at least 1). The prompt is a list of token ids drawn from the schedule's block numbers and `--seed`. Requests of one play share their prefix exactly as recorded, different plays share nothing, and the server's tokenizer cannot move a block boundary.

Headers:

| Header | Value | Sent on |
| --- | --- | --- |
| `x-dynamo-meta-tenant` | The user's `tenant` | Every request |
| `x-dynamo-meta-tier` | The user's `tier` | Every request |
| `x-dynamo-meta-policy-class` | The user's `cls` | Every request |
| `x-dynamo-session-id` | `cp<user><entry>:<session id>`, unique to the play | Every request |
| `x-dynamo-parent-session-id` | The session that spawned this one | Every request of a sub-agent |
| `x-dynamo-session-final` | `true` | The last request of a session |
| `x-dynamo-turn-id` | `cp<user><entry>:<request id>`, the same on every retry | Every request |
| `x-request-id` | The turn id | Every request |
| `x-dynamo-hint-compacted` | `true` | The first request after a compaction, if the schedule sets `hints.compaction` |

Hints:

| Hint | Meaning | Sent as | Schedule switch |
| --- | --- | --- | --- |
| `osl` | Output tokens to expect | `nvext.agent_hints.osl` in the body | `osl` |
| `next_request_ms` | Think time before the session's next turn | Header `x-dynamo-hint-next-request-ms` | `next_turn` |
| `next_new_tokens` | New input tokens in the next turn | Header `x-dynamo-hint-next-new-tokens` | `next_turn` |

### Compaction

Coding agents shorten a long conversation by replacing it with a summary. The session's next prompt is then smaller, and a scheduler no longer has to reserve KV cache for the old size.

Traces do not record when this happened, so it is worked out from the prompt sizes. A request is marked when its prompt is at least 5% smaller than the session's previous one and none of the session's next three requests gets back above 95% of the old size. A smaller prompt that soon grows back is a side request or a small edit, and is not marked.

The mark is off unless the schedule sets `"compaction": true` in `hints`. It needs no `hint_values`, and noise does not apply to it.

### Hint Noise

The schedule knows the future exactly. A real client can only estimate it, so by default each hint is multiplied by a factor drawn evenly from 0.8 to 1.2. `--hint-noise` sets the largest relative error, from 0 up to but not including 1, and `--hint-noise-seed` picks another set of factors. The requests do not change: prompts, `max_tokens`, think times and order stay as scheduled.

A factor depends only on the seed, the request id in the templates file, and the hint. Shards, retries and repeated runs therefore send the same hints. Results are whole numbers of at least 1, and a hint of 0 stays 0. A simulation can send the same hints with this rule:

```text
u      = first 8 bytes of sha256("<seed>:<request id>:<hint>"), as a big-endian integer, divided by 2^64
factor = 1 + noise * (2 * u - 1)
hint   = max(1, round(value * factor))
```

To compare two runs, use the same `--hint-noise` and `--hint-noise-seed` for both. Use `--hint-noise 0` to send the exact hints. A schedule whose hints file already contains noise, marked by `hint_noise` in the schedule, also needs `--hint-noise 0`: adding more is refused.

`dry-run` takes the same two options, with the same defaults.

## Refusals and Failures

A request answered with HTTP 429 is sent again, unchanged and with the same turn id, after 2 s. The wait doubles with each refusal, up to 30 s. A retry that would fall at or after the horizon is not sent, and the request is recorded with status 429.

Any other failure ends the play: its unsent requests are dropped, and the user starts its next play after `loss_cooldown_s`. A final 429 ends the play in the same way.

## Output Files

`PREFIX.jsonl` has one line per request, written when it ends. Times are in ms from the start of the run.

| Field | Meaning |
| --- | --- |
| `uuid` | Joins the two files. The same in every run of a schedule |
| `request_id`, `session_id` | As sent in the headers |
| `ready_at_ms` | When the schedule released the request |
| `arrival_time_ms` | When it was first sent. TTFT measured from here includes refusals |
| `first_token_ms`, `last_token_ms`, `terminal_time_ms` | First token, last token, end of the response |
| `itl_ms` | Mean time between tokens |
| `input_length`, `output_length` | Tokens sent and tokens generated |
| `status`, `error`, `refusals` | Final HTTP status (0 without a response), error message, number of 429 answers |

`PREFIX.refusals.jsonl` has one line per `offer`, `refused` and `retry` of a request, with its time `t` in seconds.

`PREFIX.settings.json` is written at the start. It has the options that decide what is sent: `schedule`, `model`, `seed`, `shard`, `hint_noise` and `hint_noise_seed`.

## Live Metrics

`--metrics-port` serves Prometheus metrics at `/metrics` while the run plays and for `--metrics-linger-seconds` after it. Per `tier` and `policy_class` they count turns sent, served, on time, refused, retried and failed, and measure TTFT, ITL and the wait between a user's turns. A retried turn is one turn, timed from its first attempt. `aiperf_session_replay_turns_in_flight` counts the turns that have not ended by what they are doing, and `aiperf_session_replay_oldest_wait_seconds` is the longest current wait for a first token.

The client also reports what it judges by: `aiperf_session_replay_on_time_goal_ratio`, `aiperf_session_replay_ttft_target_seconds`, `aiperf_session_replay_itl_target_seconds`, and `aiperf_session_replay_tier_order`, the tier's place in the policy's `tier_order`, 0 for the best. A tier without `on_time` is best effort: it has no goal and is never behind. To compare two servers, give both runs the same `--metrics-policy` file.

`--metrics-per-agent` adds series for every live user and sub-agent, for a view of single users. They have the labels `tier`, `session`, `role` (`root` or `subagent`), `parent` (the parent's session id, empty for a root), `family_id` (the root's session id) and `member`:

| Metric | Value |
|---|---|
| `aiperf_session_replay_agent_state` | 1 between turns, 2 between turns and behind its on-time goal, 3 waiting for a first token, 4 waiting past the TTFT target, 5 receiving output, 6 refused and waiting to retry, 7 finished, 8 receiving output after a late first token, 9 receiving output after a first token in time, but behind its on-time goal |
| `aiperf_session_replay_agent_last_ttft_seconds` | TTFT of its latest turn that got a first token |
| `aiperf_session_replay_agent_turns_sent` | Turns sent |
| `aiperf_session_replay_agent_turns` | Turns served |
| `aiperf_session_replay_agent_turns_on_time` | Served turns that were on time |

A request held by the server's scheduler and one being prefilled look the same to a client: both are waiting for a first token. The series of a finished agent go away 30 s after it ends.

A turn is on time when it meets the latency targets in `--metrics-policy`, the server's router policy file. The client reads these keys:

```yaml
policy_classes:
  - name: standard
    slo_ttft_ms: 8000
    slo_itl_ms: 40
request_classifier:
  parameters:
    tier_order: [gold, bronze]   # best first
    tiers:
      gold: {on_time: 0.9}   # share of turns that should be on time
      bronze: {}             # best effort: no goal
```

In a policy file without `tier_order`, the tiers rank in the order of their lines.

With that saved as `policy.yaml`:

```bash
aiperf session-replay run schedule.json \
  --url http://localhost:8000 \
  --model my-model \
  --output-prefix run \
  --metrics-port 9400 \
  --metrics-policy policy.yaml
```

The endpoint listens on every interface and has no authentication.

## Split the Load over Processes

One process runs one event loop. For more load, start N processes with `--shard 0/N` to `--shard N-1/N`. Each plays its share of the users, and together they send exactly the requests of an unsharded run. Give all of them the same `--start-at`, a wall time in ms far enough ahead for every process to load the schedule:

```bash
START_AT=$(( ($(date +%s) + 20) * 1000 ))
for i in 0 1; do
  aiperf session-replay run schedule.json \
    --url http://localhost:8000 \
    --model my-model \
    --output-prefix run.$i \
    --shard $i/2 \
    --start-at $START_AT &
done
wait
```

Each shard writes its own files, which can be concatenated, and needs its own `--metrics-port`. Sum the metrics over shards in Prometheus.

## File Formats

These are the files of an AISimulate users run. Paths in the schedule are relative to it.

The client needs some things that AISimulate leaves optional:

- `client_headers` set to `true`.
- A `tenant` and a `tier` for every user.
- `cooldown_s` and `loss_cooldown_s`.
- A `hint_values` file for the hints `osl` and `next_turn`. AISimulate can take these hints from the templates, the client cannot.

It does not read all of the format:

- It refuses a schedule with `holds` in an entry or `spawned_by` in a template, and one with the schema `aisim.users.schedule`, which has no times.
- It ignores the `compactions` file and [works out compactions from the prompt sizes](#compaction). A simulation of the same schedule marks the requests listed in that file, which can be different ones.

**Schedule**

| Key | Meaning |
| --- | --- |
| `schema` | `aisim.users.schedule.timed` |
| `horizon_s` | Nothing is sent at or after this time |
| `cooldown_s`, `loss_cooldown_s` | Wait before a user's next play, after a finished and after a failed one |
| `templates` | Templates file |
| `client_headers` | Must be `true` |
| `hints` | Switches `osl`, `next_turn` and `compaction`. Each is off unless set to `true` |
| `hint_values` | Hints file, required if `osl` or `next_turn` is on |
| `plan` | The users. Each has `cls`, `tenant`, `tier`, and `entries`, its plays in order |

An entry names a template by number in `tmpl`. It starts no earlier than `at_s`, and is skipped if it would start at or after `until_s`.

**Templates** (JSON lines). The first line has the `schema`, the `block_size` in tokens and the number of `templates`. Every other line is a template with its number `i`, its count of prompt `blocks`, and its requests in `nodes`. A request is a list:

| Position | Field | Meaning |
| --- | --- | --- |
| 0 | Request id | Unique in the file |
| 1 | Session id | Shared by the requests of one agent |
| 2, 3 | Input and output tokens | |
| 4 | Not before | Earliest send, in ms, relative to the template's first request |
| 5 | Dependencies | List of `[request, trigger, delay ms, relation]`. Trigger 0 releases when that request is sent, 1 when it ends. Relation 1 marks the spawn of a sub-agent |
| 6 | Base | Position in `nodes` of an earlier request whose prompt this one starts with, or -1 |
| 7 | Prefix blocks | How many blocks it takes from the base |
| 8 | New blocks | Numbers of the blocks that follow |

**Hints** (JSON lines). One line per request with its `request_id` and any of the three hints. A missing or `null` hint is not sent.
