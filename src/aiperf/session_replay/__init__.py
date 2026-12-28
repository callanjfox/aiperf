# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay multi-agent user sessions, closed loop, against a Dynamo frontend.

Every request carries its tenant, tier, session, parent session and turn id, plus
hints about the session's next turn, so a session-aware scheduler can act on them.
See ``docs/tutorials/session-replay.md``.
"""
