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

"""Rendezvous-hash decode selection."""

from __future__ import annotations

from .base import DecodeCandidate
from .hashing import _fbi_hash
from .registry import register_decode_policy


@register_decode_policy("rendezvous_hash")
class RendezvousHashDecodeSelector:
    """Highest-random-weight (rendezvous) hashing with FBI hash."""

    def select(self, req: dict, candidates: list[DecodeCandidate]) -> DecodeCandidate:
        if not candidates:
            raise ValueError("no decode candidates available")
        routing_key = (req or {}).get("routing_key") or (req or {}).get("request_id") or ""
        # The engine with the highest stable hash score for this session wins affinity.
        return max(candidates, key=lambda c: _fbi_hash(f"{routing_key}:{c.key}"))
