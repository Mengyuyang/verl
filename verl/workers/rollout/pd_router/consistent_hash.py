# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Consistent-hash decode selection."""

from __future__ import annotations

import bisect

from .base import DecodeCandidate
from .hashing import _fbi_hash
from .registry import register_decode_policy


@register_decode_policy("consistent_hash")
class ConsistentHashDecodeSelector:
    """Virtual-node consistent hashing over ``routing_key`` with FBI hash."""

    def __init__(self, virtual_nodes: int = 160) -> None:
        self._virtual_nodes = max(1, int(virtual_nodes))
        self._ring_keys: tuple[str, ...] | None = None
        self._ring: list[tuple[int, int]] = []
        self._points: list[int] = []

    def select(self, req: dict, candidates: list[DecodeCandidate]) -> DecodeCandidate:
        if not candidates:
            raise ValueError("no decode candidates available")
        routing_key = (req or {}).get("routing_key") or (req or {}).get("request_id") or ""
        self._ensure_ring(candidates)
        # The first virtual node clockwise from the session hash identifies its decode engine.
        position = bisect.bisect_left(self._points, _fbi_hash(str(routing_key)))
        if position == len(self._ring):
            position = 0
        index = self._ring[position][1]
        return candidates[index]

    def _ensure_ring(self, candidates: list[DecodeCandidate]) -> None:
        keys = tuple(c.key for c in candidates)
        if keys == self._ring_keys:
            return
        ring = sorted(
            (_fbi_hash(f"{key}:{virtual_node}"), index)
            for index, key in enumerate(keys)
            for virtual_node in range(self._virtual_nodes)
        )
        self._ring = ring
        self._points = [point for point, _ in ring]
        self._ring_keys = keys
