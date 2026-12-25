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

"""Select a decode peer locally or reserve it through a per-prefill Ray actor."""

from __future__ import annotations

import asyncio
import functools
import logging
import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any

from .round_robin import RoundRobinDecodeSelector
from .router import PDDecodeRouter

logger = logging.getLogger(__name__)

_pd_release: ContextVar[Callable[[], Awaitable[None]] | None] = ContextVar("pd_release")


def pd_dispatch_scope(method):
    """Skip all dispatch-cleanup bookkeeping while the optional router is disabled."""

    @functools.wraps(method)
    async def wrapped(self, *args, **kwargs):
        client = getattr(self, "_pd_router_client", None)
        if client is None or not client.active:
            return await method(self, *args, **kwargs)

        token = _pd_release.set(None)
        cancelled = None
        try:
            return await method(self, *args, **kwargs)
        except asyncio.CancelledError as exc:
            cancelled = exc
        finally:
            release = _pd_release.get()
            _pd_release.reset(token)
            if release is not None:
                cleanup = asyncio.create_task(release())
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError as exc:
                        cancelled = cancelled or exc
                    except Exception:
                        logger.warning("PD decode router dispatch cleanup failed", exc_info=True)
                        break
            if cancelled is not None:
                raise cancelled

    return wrapped


class PDDecodeRouterClient:
    """One local round-robin cursor per P, optionally fronted by a router actor."""

    def __init__(
        self,
        decode_peers: Sequence[Any],
        *,
        router: Any = None,
        peer_ids: Collection[str] = (),
    ) -> None:
        if not decode_peers:
            raise ValueError("at least one decode peer is required")
        self._peers = tuple(decode_peers)
        self._round_robin = RoundRobinDecodeSelector()
        self._router = router
        self._peer_ids = set(peer_ids)
        self._cleanup_tasks: set[asyncio.Task[Any]] = set()

    @property
    def active(self) -> bool:
        """Only an active actor needs a dispatch reservation and cleanup scope."""
        return self._router is not None

    def _select_local(self) -> Any:
        return self._round_robin.select({}, self._peers)

    async def _release_reservation(
        self,
        router: Any,
        server_id: str,
        release_fields: dict[str, str],
        decode_task: asyncio.Task[Any] | None,
    ) -> None:
        if decode_task is not None:
            try:
                await decode_task
            except (Exception, asyncio.CancelledError):
                pass
        try:
            await router.release_server.remote(server_id=server_id, **release_fields)
        except Exception as exc:
            self._router = None
            logger.warning("PD decode router release failed (%s); switching this P to round-robin.", exc)

    async def select_for_dispatch(self, routing_key: str, prompt_ids: list[int]) -> Any:
        """Reserve a routed decode peer before prefill, falling back to native round-robin on failure."""
        router = self._router
        if router is None:
            return self._select_local()

        reservation_id = uuid.uuid4().hex
        release_fields = {"reservation_id": reservation_id}
        state: dict[str, Any] = {"acquire": None, "decode": None}

        async def release() -> None:
            acquire = state["acquire"]
            if acquire is None:
                return
            try:
                server_id, _ = await acquire
            except (Exception, asyncio.CancelledError):
                return
            decode_task = state["decode"]
            if decode_task is not None and not decode_task.done():
                # Cancelling the P-side waiter does not stop D. Keep its reservation until decode settles.
                cleanup = asyncio.create_task(self._release_reservation(router, server_id, release_fields, decode_task))
                self._cleanup_tasks.add(cleanup)
                cleanup.add_done_callback(self._cleanup_tasks.discard)
                return
            await self._release_reservation(router, server_id, release_fields, decode_task)

        try:
            acquire = asyncio.ensure_future(
                router.acquire_server.remote(
                    request_id=routing_key,
                    prompt_ids=prompt_ids,
                    reservation_id=reservation_id,
                )
            )
            state["acquire"] = acquire
            _pd_release.set(release)
            server_id, peer = await asyncio.shield(acquire)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._router = None
            logger.warning("PD decode router acquire failed (%s); switching this P to native round-robin.", exc)
            return self._select_local()

        if server_id not in self._peer_ids:
            self._router = None
            logger.warning(
                "Decode router returned unknown server %r; switching this P to native round-robin.",
                server_id,
            )
            return self._select_local()

        async def remote(*args: Any, **kwargs: Any) -> Any:
            decode_task = asyncio.ensure_future(peer.generate.remote(*args, **kwargs))
            state["decode"] = decode_task
            return await asyncio.shield(decode_task)

        return SimpleNamespace(generate=SimpleNamespace(remote=remote))

    async def clear_cache(self) -> None:
        """Disable the optional router if its cache reset fails; new requests fall back to round-robin."""
        router = self._router
        if router is None:
            return
        try:
            await router.clear_sticky_cache.remote()
        except Exception as exc:
            self._router = None
            logger.warning(
                "PD decode router cache clear failed (%s); switching new requests to native round-robin.",
                exc,
            )


def create_pd_decode_router_actor(servers: dict[str, Any], policy: str, **selector_kwargs: Any) -> Any:
    """Create the optional router as a dedicated Ray actor."""
    import ray

    return ray.remote(PDDecodeRouter).remote(servers, policy=policy, **selector_kwargs)


async def create_pd_decode_router_client(
    decode_peers: Sequence[Any],
    custom: Mapping[str, Any] | None,
    *,
    device: str,
) -> PDDecodeRouterClient:
    """Use local rotation unless an NPU policy needs an actor and HTTP addresses."""
    custom = custom or {}
    policy = custom.get("pd_decode_router_policy")
    if not custom.get("pd_decode_router_enabled", False) or not policy or policy == "round_robin":
        return PDDecodeRouterClient(decode_peers)
    if device != "npu":
        logger.warning("PD decode router is only supported on NPU; keeping local round-robin")
        return PDDecodeRouterClient(decode_peers)

    try:
        addresses = await asyncio.gather(*(peer.get_server_address.remote() for peer in decode_peers))
        servers = {
            (f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"): peer
            for (host, port), peer in zip(addresses, decode_peers, strict=True)
        }
        if len(servers) != len(decode_peers):
            raise ValueError("decode peers must have distinct server addresses")
        options = dict(custom.get("pd_decode_router_kwargs") or {})
        router = create_pd_decode_router_actor(servers, policy, **options)
        # Ray constructs actors asynchronously. Check startup before routing the first request.
        if set(await router.get_all_servers.remote()) != set(servers):
            raise RuntimeError("PD decode router initialized with an unexpected server pool")
    except Exception as exc:
        logger.warning("PD decode router %r failed to initialize; keeping local round-robin: %s", policy, exc)
        return PDDecodeRouterClient(decode_peers)

    logger.info("PD decode router enabled: policy=%s, decode_candidates=%d", policy, len(servers))
    return PDDecodeRouterClient(decode_peers, router=router, peer_ids=servers)
