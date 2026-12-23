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

"""Token-prefix cache-aware decode selection."""

from __future__ import annotations

import time

from .base import DecodeCandidate
from .radix_tree import _TokenRadixTree
from .registry import register_decode_policy


@register_decode_policy("cache_aware")
class CacheAwareDecodeSelector:
    """Token-prefix radix tree affinity with a least-load fallback."""

    def __init__(
        self,
        # Defaults aligned with the reference cache_aware policy
        # (vLLM Router): 0.5 / 32 / 1.1. The old 0.3 / 64 / 1.5 pair made the
        # balance gate unreachable at max_concurrent_sessions=96 (a 3591:1
        # skew was never corrected).
        cache_threshold: float = 0.5,
        balance_abs_threshold: int = 32,
        balance_rel_threshold: float = 1.1,
        eviction_interval_secs: int = 120,
        max_tree_size: int = 2**26,
    ) -> None:
        self._cache_threshold = float(cache_threshold)
        self._balance_abs_threshold = int(balance_abs_threshold)
        self._balance_rel_threshold = float(balance_rel_threshold)
        self._eviction_interval_secs = int(eviction_interval_secs)
        self._max_tree_size = int(max_tree_size)
        self._tree: _TokenRadixTree | None = None
        self._num_tenants = 0
        self._candidate_keys: tuple[str, ...] = ()
        self._pending_requests: list[int] = []
        self._last_eviction = time.monotonic()

    def select(self, req: dict, candidates: list[DecodeCandidate]) -> DecodeCandidate:
        if not candidates:
            raise ValueError("no decode candidates available")
        prompt_ids = req.get("prompt_ids") if isinstance(req, dict) else None
        if not prompt_ids:
            raise ValueError("cache_aware requires prompt_ids")

        candidate_keys = tuple(candidate.key for candidate in candidates)
        if candidate_keys != self._candidate_keys:
            self._candidate_keys = candidate_keys
            self._pending_requests = [0] * len(candidates)
            self._tree = None
        if self._tree is None:
            self._tree = _TokenRadixTree(len(candidates))
            self._num_tenants = len(candidates)
        self._evict_cache_if_due()

        candidate_loads = self._pending_requests
        min_load = min(candidate_loads)
        max_load = max(candidate_loads)
        # Override prefix affinity only when both absolute and relative load gaps exceed their thresholds.
        imbalanced = (
            max_load - min_load > self._balance_abs_threshold and max_load > min_load * self._balance_rel_threshold
        )

        if imbalanced:
            selected = min(range(len(candidates)), key=candidate_loads.__getitem__)
        else:
            matched_tenant, matched_tokens = self._tree.prefix_match(prompt_ids)
            match_rate = matched_tokens / len(prompt_ids) if prompt_ids else 0.0
            if match_rate > self._cache_threshold and matched_tenant < len(candidates):
                selected = matched_tenant
            else:
                selected = min(range(len(candidates)), key=candidate_loads.__getitem__)

        # Estimate prefix reuse from past dispatches and periodically evict entries to stay within capacity.
        self._tree.insert(prompt_ids, selected)
        self._pending_requests[selected] += 1
        return candidates[selected]

    def release_request(self, index: int, reservation_id: str | None = None) -> None:
        """Decrement the chosen candidate; count-only policies do not need the reservation id."""
        if 0 <= index < len(self._pending_requests) and self._pending_requests[index] > 0:
            self._pending_requests[index] -= 1

    def reset(self) -> None:
        """Drop cached prefix affinity (rebuilt lazily on the next ``select``).

        Called by the prefill server after wake_up, sleep, or clear_kv_cache.
        """
        # In-flight requests still release their counters after cache invalidation.
        self._tree = None
        self._num_tenants = 0
        self._last_eviction = time.monotonic()

    def _evict_cache_if_due(self) -> None:
        if self._tree is None:
            return
        interval = self._eviction_interval_secs
        now = time.monotonic()
        if interval <= 0 or now - self._last_eviction < interval:
            return
        for tenant in range(self._num_tenants):
            self._tree.evict_tenant_by_size(tenant, self._max_tree_size)
        self._last_eviction = now
