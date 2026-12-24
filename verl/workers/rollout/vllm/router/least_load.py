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

"""Power-of-two least-load decode selection."""

from __future__ import annotations

import random

from .base import DecodeCandidate
from .registry import register_decode_policy


@register_decode_policy("least_load", "power_of_two")
class LeastLoadDecodeSelector:
    """Power-of-two choices over instance-local in-flight counters.

    ``select`` increments the chosen candidate's local count; the router uses
    ``release_request(index, reservation_id)`` to decrement it on completion.
    No load RPC is required.
    Changing candidate identities resets the counts, even when the candidate
    count is unchanged, so array indices cannot retain another server's load.
    """

    def __init__(self, sample_size: int = 2) -> None:
        self._sample_size = max(1, int(sample_size))
        self._candidate_keys: tuple[str, ...] = ()
        self._pending_requests: list[int] = []

    def select(self, req: dict, candidates: list[DecodeCandidate]) -> DecodeCandidate:
        if not candidates:
            raise ValueError("no decode candidates available")
        candidate_keys = tuple(candidate.key for candidate in candidates)
        if candidate_keys != self._candidate_keys:
            self._candidate_keys = candidate_keys
            self._pending_requests = [0] * len(candidates)
        if len(candidates) == 1:
            self._pending_requests[0] += 1
            return candidates[0]
        # Pick the sampled candidate with the fewest active requests. Sampling two gives power of two choices.
        sampled = random.sample(range(len(candidates)), min(self._sample_size, len(candidates)))
        chosen = min(sampled, key=self._pending_requests.__getitem__)
        self._pending_requests[chosen] += 1
        return candidates[chosen]

    def release_request(self, index: int, reservation_id: str | None = None) -> None:
        """Decrement the chosen candidate; count-only policies do not need the reservation id."""
        if 0 <= index < len(self._pending_requests) and self._pending_requests[index] > 0:
            self._pending_requests[index] -= 1
