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

"""Reservation-aware decode router hosted in one Ray actor per prefill server."""

from __future__ import annotations

from typing import Any

from .base import DecodeCandidate
from .registry import create_decode_selector


class PDDecodeRouter:
    """Select one decode engine and track calls with explicit reservations.

    Each prefill server launches one plain router object in a dedicated Ray
    actor. Its state is intentionally local: every prefill server has an
    independent reservation ledger and load estimate.
    """

    def __init__(self, servers: dict[str, Any], policy: str = "least_load", **selector_kwargs: Any) -> None:
        if not servers:
            raise ValueError("PDDecodeRouter requires at least one decode server")

        self._policy = policy
        self._selector = create_decode_selector(policy, **selector_kwargs)
        self._servers = dict(servers)
        # Selectors track load by candidate index. Use the same order for selection and release.
        # Drain active reservations before changing pool membership or replacing a handle.
        self._order = list(self._servers)
        # Map each active call's reservation ID to its selected decode engine.
        self._reservations: dict[str, str] = {}

    @property
    def policy(self) -> str:
        return self._policy

    def require_acquire_fields(self) -> list[str]:
        return ["prompt_ids", "reservation_id"]

    def require_release_fields(self) -> list[str]:
        # Reservation IDs are unique per active call, so release needs no session key.
        return ["reservation_id"]

    def acquire_server(
        self,
        request_id: str,
        prompt_ids: list[int] | None = None,
        reservation_id: str | None = None,
    ) -> tuple[str, Any]:
        """Reserve and return ``(server_id, actor_handle)`` for one decode call."""
        if not reservation_id:
            raise ValueError("reservation_id is required")
        if reservation_id in self._reservations:
            raise ValueError(f"reservation {reservation_id!r} is already active")

        candidates = [DecodeCandidate(key=key, handle=self._servers[key]) for key in self._order]
        selected = self._selector.select(
            {"routing_key": request_id, "prompt_ids": prompt_ids, "reservation_id": reservation_id},
            candidates,
        )
        server_id = str(getattr(selected, "key", selected))
        if server_id not in self._servers:
            raise RuntimeError(f"selector returned unknown server: {server_id!r}")
        self._reservations[reservation_id] = server_id
        return server_id, self._servers[server_id]

    def release_server(self, server_id: str, reservation_id: str | None = None) -> None:
        """Release the exact reservation owned by ``server_id``.

        Duplicate and unknown releases are idempotent no-ops. Releasing a
        reservation through a different server ID is rejected without
        changing the recorded state.
        """
        if not reservation_id:
            raise ValueError("reservation_id is required")
        reserved_server = self._reservations.get(reservation_id)
        if reserved_server is None:
            return
        if reserved_server != server_id:
            raise ValueError(f"reservation {reservation_id!r} belongs to {reserved_server!r}, not {server_id!r}")

        index = self._order.index(server_id)
        release_request = getattr(self._selector, "release_request", None)
        if callable(release_request):
            release_request(index, reservation_id)
        del self._reservations[reservation_id]

    def add_servers(self, servers: dict[str, Any]) -> None:
        replacements = any(key in self._servers and self._servers[key] != handle for key, handle in servers.items())
        # Re-registering the same handle is safe. Drain reservations before changing the pool.
        if self._reservations and (replacements or any(key not in self._servers for key in servers)):
            raise RuntimeError("drain active reservations before changing the selector server pool")
        if replacements:
            # Keep the candidate index but discard cached prefix affinity for the old decode process.
            self.clear_sticky_cache()
        for server_id, handle in servers.items():
            if server_id not in self._servers:
                self._order.append(server_id)
            self._servers[server_id] = handle

    def remove_servers(self, server_ids: list[str]) -> None:
        if self._reservations and any(key in self._servers for key in server_ids):
            raise RuntimeError("drain active reservations before changing the selector server pool")
        for server_id in server_ids:
            self._servers.pop(server_id, None)
            if server_id in self._order:
                self._order.remove(server_id)

    def get_all_servers(self) -> list[str]:
        return list(self._order)

    def get_status(self) -> dict[str, Any]:
        # total_inflight counts every call, including zero-token calls. pending_prompt_tokens counts tokens.
        # A policy that does not track tokens reports None so callers can distinguish it from zero.
        pending_tokens = getattr(self._selector, "_pending_tokens", None)
        return {
            "policy": self._policy,
            "selector": type(self._selector).__name__,
            "servers": list(self._order),
            "total_inflight": self.get_total_inflight(),
            "pending_prompt_tokens": (
                sum(int(value) for value in pending_tokens) if isinstance(pending_tokens, list) else None
            ),
            "active_servers": len(self._order),
        }

    def clear_sticky_cache(self) -> dict[str, Any]:
        """Drop routing affinity derived from engine KV caches while preserving active accounting."""
        reset = getattr(self._selector, "reset", None)
        if callable(reset):
            reset()
        return {"cleared_entries": 0, "server_loads": {}}

    def get_total_inflight(self) -> int:
        """Count active calls for every policy, including zero-token requests."""
        return len(self._reservations)
