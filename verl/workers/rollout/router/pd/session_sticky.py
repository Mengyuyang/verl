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

"""Session-sticky decode selection with optional replica pressure guards."""

from __future__ import annotations

import logging
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence

from .base import DecodeCandidate
from .hashing import _fbi_hash
from .registry import register_decode_policy

logger = logging.getLogger(__name__)


@dataclass
class _PressureSnapshot:
    """Latest relevant ``/metrics`` readings for one decode replica."""

    ts: float
    kv_usage: float | None = None
    running: float | None = None
    wait_capacity: float | None = None


def _metric_value(line: str) -> float | None:
    try:
        return float(line.rsplit(" ", 1)[1])
    except (IndexError, ValueError):
        return None


class _MetricsPressureCache:
    """Poll decode replicas' ``/metrics`` on a daemon thread and cache snapshots.

    A candidate key is its HTTP base address, such as ``http://host:port``.
    The metrics endpoint uses the same address, so polling needs no additional
    metrics RPC.

    Read ``vllm:kv_cache_usage_perc``, ``vllm:num_requests_running`` and
    ``vllm:num_requests_waiting_by_reason{reason="capacity"}``.
    Failed fetches retain the previous snapshot until it becomes stale.
    ``snapshot()`` only reads the cache, with no network I/O on the event loop.
    """

    def __init__(
        self,
        interval_secs: float = 1.0,
        timeout_secs: float = 0.15,
        stale_secs: float = 3.0,
    ) -> None:
        self._interval = max(0.05, float(interval_secs))
        self._timeout = max(0.01, float(timeout_secs))
        self._stale = max(self._interval, float(stale_secs))
        self._lock = threading.Lock()
        self._snapshots: dict[str, _PressureSnapshot] = {}
        self._keys: tuple[str, ...] = ()
        self._thread: threading.Thread | None = None

    def observe(self, keys: Sequence[str]) -> None:
        """Update the keys to poll, starting the thread on the first call."""
        keys = tuple(keys)
        if keys == self._keys:
            return
        self._keys = keys
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="pd-decode-pressure-cache", daemon=True)
            self._thread.start()

    def snapshot(self, key: str) -> _PressureSnapshot | None:
        # Use local token counts for pressure when the background sample is missing or stale.
        with self._lock:
            snap = self._snapshots.get(key)
        if snap is None or (time.monotonic() - snap.ts) > self._stale:
            return None
        return snap

    def _loop(self) -> None:
        while True:
            for key in self._keys:
                snap = self._fetch(key)
                if snap is not None:
                    with self._lock:
                        self._snapshots[key] = snap
            time.sleep(self._interval)

    def _fetch(self, key: str) -> _PressureSnapshot | None:
        url = key.rstrip("/") + "/metrics"
        try:
            with urllib.request.urlopen(url, timeout=self._timeout) as resp:
                body = resp.read(200_000).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - Network errors or sleeping engines yield no fresh snapshot.
            return None
        kv_usage = running = wait_capacity = None
        for line in body.splitlines():
            if not line.startswith("vllm:"):
                continue
            if line.startswith("vllm:kv_cache_usage_perc"):
                kv_usage = _metric_value(line)
            elif line.startswith("vllm:num_requests_running"):
                running = _metric_value(line)
            elif line.startswith("vllm:num_requests_waiting_by_reason") and 'reason="capacity"' in line:
                wait_capacity = _metric_value(line)
        if kv_usage is None and running is None and wait_capacity is None:
            return None
        return _PressureSnapshot(
            ts=time.monotonic(),
            kv_usage=kv_usage,
            running=running,
            wait_capacity=wait_capacity,
        )


@register_decode_policy("session_sticky")
class SessionStickyDecodeSelector:
    """Session-scoped sticky routing with a light overload guard.

    Why this exists
    ---------------
    ``CacheAwareDecodeSelector`` keys affinity on the *prompt prefix*. In this
    workload every session shares ~96-100% of its prompt (system prompt + tool
    definitions), so the radix tree hands out a single owner for all sessions and
    traffic collapses onto one decode replica (measured: 4.7:1 request skew and a
    92.7% KV peak while the other two replicas sat idle). Keying affinity on the
    *session* keeps the useful part (cross-turn KV reuse) without the collapse:

    * ``routing_key`` (session id) -> rendezvous hash -> one replica per session,
      stable across all of that session's turns (prefix reuse where it matters);
    * different sessions hash evenly across replicas, so a shared system-prefix
      can no longer drag every session onto the same replica;
    * if the sticky owner is overloaded, fall back to the least loaded candidate.

    Overload is decided by explicit hard thresholds only (KV watermark, queue
    depth, in-flight prompt tokens). The soft scores are used exclusively to rank
    fallback candidates, so the guard cannot silently swallow the sticky path the
    way the previous token-budgeted variant did (its budget was ~10x below the real in-flight
    token volume, so every replica looked hot on every request).

    Parameters are sized for the SWE-agent workload: prompts are ~18-30k tokens
    and each decode replica holds ~20-60 concurrent requests, i.e. 0.5-1.8M
    in-flight prompt tokens, hence the 2M default budget.
    """

    def __init__(
        self,
        kv_hard_stop: float = 0.95,
        wait_budget: int = 32,
        inflight_token_budget: int = 2_000_000,
        kv_high_watermark: float = 0.8,
        snapshot_interval_secs: float = 1.0,
        snapshot_timeout_secs: float = 0.15,
        snapshot_stale_secs: float = 3.0,
        log_interval_secs: float = 60.0,
        pressure_cache: Any = None,
    ) -> None:
        self._kv_hard_stop = float(kv_hard_stop)
        self._kv_high_watermark = max(1e-6, float(kv_high_watermark))
        self._wait_budget = max(1, int(wait_budget))
        self._inflight_token_budget = max(1, int(inflight_token_budget))
        self._log_interval_secs = float(log_interval_secs)
        self._pressure = (
            pressure_cache
            if pressure_cache is not None
            else _MetricsPressureCache(
                interval_secs=snapshot_interval_secs,
                timeout_secs=snapshot_timeout_secs,
                stale_secs=snapshot_stale_secs,
            )
        )
        self._candidate_keys: tuple[str, ...] = ()
        self._pending_tokens: list[int] = []
        self._request_weights: dict[str, tuple[int, int]] = {}
        self._last_log = 0.0
        self.stats = {"sticky": 0, "rebalance": 0, "overload_all": 0, "no_key": 0}

    # -- PDDecodeSelector protocol ----------------------------------------

    def select(self, req: dict, candidates: list[DecodeCandidate]) -> DecodeCandidate:
        if not candidates:
            raise ValueError("no decode candidates available")

        payload = req if isinstance(req, dict) else {}
        reservation_id = payload.get("reservation_id")
        if not reservation_id:
            raise ValueError("reservation_id is required")
        if reservation_id in self._request_weights:
            raise ValueError(f"reservation {reservation_id!r} is already active")
        candidate_keys = tuple(candidate.key for candidate in candidates)
        if candidate_keys != self._candidate_keys:
            if self._request_weights:
                raise RuntimeError("drain active reservations before changing decode candidates")
            self._candidate_keys = candidate_keys
            self._pending_tokens = [0] * len(candidates)
        self._pressure.observe(candidate_keys)

        prompt_ids = payload.get("prompt_ids") or []
        tokens = len(prompt_ids)
        sticky_key = payload.get("routing_key") or payload.get("request_id")

        scores, hot = self._pressure_scores()
        available = [i for i in range(len(candidates)) if not hot[i]]
        # Prefer engines below their pressure limits. If all are overloaded, use the full pool to make progress.
        pool = available or list(range(len(candidates)))
        if not available:
            self.stats["overload_all"] += 1

        if sticky_key:
            owner = self._sticky_owner(str(sticky_key), candidate_keys)
            if owner in available:
                selected = owner
                self.stats["sticky"] += 1
            else:
                # Rank by locally tracked pending prompt tokens, using the pressure score to break ties.
                selected = min(pool, key=lambda i: (self._pending_tokens[i], scores[i], i))
                self.stats["rebalance"] += 1
        else:
            # No session identity (non-agent callers): stay on token load only.
            selected = min(pool, key=lambda i: (self._pending_tokens[i], scores[i], i))
            self.stats["no_key"] += 1

        self._pending_tokens[selected] += tokens
        # Record the selected index and token count so completion removes exactly this call's load.
        self._request_weights[reservation_id] = (selected, tokens)
        self._maybe_log(scores, hot)
        return candidates[selected]

    def release_request(self, index: int, reservation_id: str) -> None:
        """Return exactly this request's prompt weight, independent of completion order."""
        # Look up the reservation so concurrent calls of different sizes can finish in any order.
        reservation = self._request_weights.get(reservation_id)
        if reservation is None:
            return
        owner, weight = reservation
        if owner != index:
            raise ValueError(f"reservation {reservation_id!r} belongs to candidate {owner}, not {index}")
        del self._request_weights[reservation_id]
        self._pending_tokens[index] -= weight

    def reset(self) -> None:
        """Called by verl on weight update / sleep / wake / cache clear.

        There is nothing to drop: the sticky mapping is a pure function of
        ``routing_key`` and the candidate set, so a session simply keeps the
        replica it was already using (and rebuilds its KV there instead of
        ping-ponging between replicas). In-flight token accounting must survive,
        because those requests are still running and will call ``release_request``.
        """
        return None

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _sticky_owner(sticky_key: str, candidate_keys: tuple[str, ...]) -> int:
        """Rendezvous (highest-random-weight) hashing over the session id."""
        return max(
            range(len(candidate_keys)),
            key=lambda i: _fbi_hash(f"{sticky_key}:{candidate_keys[i]}"),
        )

    def _pressure_scores(self) -> tuple[list[float], list[bool]]:
        """Per-replica soft score (for ranking) and hard overload flag."""
        # The largest pressure ratio determines the ranking score. An engine is hot when its local
        # token count, KV usage, or queue length reaches its respective limit.
        n = len(self._candidate_keys)
        scores: list[float] = [0.0] * n
        hot: list[bool] = [False] * n
        for i, key in enumerate(self._candidate_keys):
            score = self._pending_tokens[i] / self._inflight_token_budget
            if self._pending_tokens[i] >= self._inflight_token_budget:
                hot[i] = True
            snap = self._pressure.snapshot(key)
            if snap is not None:
                if snap.kv_usage is not None:
                    score = max(score, snap.kv_usage / self._kv_high_watermark)
                    if snap.kv_usage >= self._kv_hard_stop:
                        hot[i] = True
                if snap.wait_capacity is not None:
                    score = max(score, snap.wait_capacity / self._wait_budget)
                    if snap.wait_capacity >= self._wait_budget:
                        hot[i] = True
            scores[i] = score
        return scores, hot

    def _maybe_log(self, scores: list[float], hot: list[bool]) -> None:
        if self._log_interval_secs <= 0 or not any(hot):
            return
        now = time.monotonic()
        if now - self._last_log < self._log_interval_secs:
            return
        self._last_log = now
        logger.warning(
            "[session_sticky] overload guard engaged: scores=%s pending_tokens=%s hot=%s stats=%s",
            [round(s, 2) for s in scores],
            list(self._pending_tokens),
            hot,
            dict(self.stats),
        )
