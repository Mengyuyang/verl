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
"""CPU tests for verl's built-in PD decode router."""

import asyncio
import sys
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from verl.workers.rollout.router import create_embedded_load_balancer
from verl.workers.rollout.router.pd import (
    PD_DECODE_ROUTER_POLICIES,
    PDDecodeRouter,
    PDDecodeRouterClient,
    create_pd_decode_router_actor,
    create_pd_decode_router_client,
    pd_dispatch_scope,
)
from verl.workers.rollout.router.pd import (
    client as router_client,
)


class _NoPressure:
    def observe(self, keys):
        pass

    def snapshot(self, key):
        return None


class TestDecodeRouterSetup(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def peer(address):
        return types.SimpleNamespace(get_server_address=types.SimpleNamespace(remote=AsyncMock(return_value=address)))

    async def test_global_session_affinity_and_per_prefill_rotation_are_independent(self):
        peers = ["d0", "d1"]
        balancer = create_embedded_load_balancer({key: PDDecodeRouterClient(peers) for key in ("p0", "p1")})
        first_id, first = balancer.acquire_server("session-a")
        other_id, other = balancer.acquire_server("session-b")
        pinned_id, pinned = balancer.acquire_server("session-a")

        self.assertNotEqual(first_id, other_id)
        self.assertEqual(pinned_id, first_id)
        self.assertIs(pinned, first)
        self.assertEqual(await first.select_for_dispatch("session-a", []), "d0")
        self.assertEqual(await other.select_for_dispatch("session-b", []), "d0")
        self.assertEqual(await pinned.select_for_dispatch("session-a", []), "d1")
        for server_id in (first_id, other_id, pinned_id):
            balancer.release_server(server_id)
        self.assertEqual(balancer.get_total_inflight(), 0)

    async def test_default_and_disabled_routing_stay_local_per_prefill(self):
        peers = [self.peer(("::1", 8001)), self.peer(("10.0.0.2", 8002))]
        enabled = {"pd_decode_router_enabled": True}
        cases = [
            (None, "npu"),
            ({"pd_decode_router_policy": "least_load"}, "npu"),
            (enabled, "npu"),
            ({**enabled, "pd_decode_router_policy": "round_robin"}, "npu"),
            ({**enabled, "pd_decode_router_policy": "least_load"}, "cuda"),
        ]
        with patch.object(router_client, "create_pd_decode_router_actor") as make_actor:
            for custom, device in cases:
                with self.subTest(custom=custom, device=device):
                    first = await create_pd_decode_router_client(peers, custom, device=device)
                    second = await create_pd_decode_router_client(peers, custom, device=device)
                    self.assertFalse(first.active)
                    self.assertIs(await first.select_for_dispatch("s", []), peers[0])
                    await first.clear_cache()
                    self.assertIs(await first.select_for_dispatch("s", []), peers[1])
                    self.assertIs(await second.select_for_dispatch("s", []), peers[0])
                    self.assertIs(await first.select_for_dispatch("s", []), peers[0])
            make_actor.assert_not_called()
        for peer in peers:
            peer.get_server_address.remote.assert_not_called()

    async def test_npu_actor_receives_discovered_servers_and_policy_options(self):
        peers = [self.peer(("::1", 8001)), self.peer(("10.0.0.2", 8002))]
        servers = {"http://[::1]:8001": peers[0], "http://10.0.0.2:8002": peers[1]}
        actor = types.SimpleNamespace(
            get_all_servers=types.SimpleNamespace(remote=AsyncMock(return_value=list(servers)))
        )
        custom = {
            "pd_decode_router_enabled": True,
            "pd_decode_router_policy": "session_sticky",
            "pd_decode_router_kwargs": {"inflight_token_budget": 4096},
        }
        with patch.object(router_client, "create_pd_decode_router_actor", return_value=actor) as make_actor:
            client = await create_pd_decode_router_client(peers, custom, device="npu")
        self.assertTrue(client.active)
        make_actor.assert_called_once_with(servers, "session_sticky", inflight_token_budget=4096)
        actor.get_all_servers.remote.assert_awaited_once_with()

    async def test_setup_failures_use_all_original_peers(self):
        custom = {"pd_decode_router_enabled": True, "pd_decode_router_policy": "least_load"}
        for failure in ("discovery", "duplicate", "constructor", "startup", "wrong_pool"):
            with self.subTest(failure=failure):
                peers = [self.peer(("::1", 8001)), self.peer(("::1", 8002))]
                with patch.object(router_client, "create_pd_decode_router_actor") as make_actor:
                    if failure == "discovery":
                        peers[0].get_server_address.remote.side_effect = RuntimeError("discovery failed")
                    elif failure == "duplicate":
                        peers[1].get_server_address.remote.return_value = ("::1", 8001)
                    elif failure == "constructor":
                        make_actor.side_effect = ValueError("invalid policy options")
                    elif failure == "startup":
                        make_actor.return_value.get_all_servers.remote = AsyncMock(
                            side_effect=RuntimeError("actor died")
                        )
                    else:
                        make_actor.return_value.get_all_servers.remote = AsyncMock(return_value=["unknown"])
                    client = await create_pd_decode_router_client(peers, custom, device="npu")
                    if failure in ("discovery", "duplicate"):
                        make_actor.assert_not_called()
                    else:
                        make_actor.assert_called_once()
                self.assertFalse(client.active)
                self.assertEqual([await client.select_for_dispatch("s", []) for _ in range(3)], [*peers, peers[0]])


class TestPDDecodeRouter(unittest.TestCase):
    def setUp(self):
        self.servers = {"http://decode-a:1": object(), "http://decode-b:1": object()}
        self.router = PDDecodeRouter(
            self.servers,
            "session_sticky",
            pressure_cache=_NoPressure(),
        )

    def test_session_sticky_acquire_and_release(self):
        first_id, first_handle = self.router.acquire_server(
            "session-a",
            prompt_ids=list(range(32)),
            reservation_id="turn-1",
        )
        second_id, second_handle = self.router.acquire_server(
            "session-a",
            prompt_ids=list(range(32)),
            reservation_id="turn-2",
        )
        self.assertEqual(first_id, second_id)
        self.assertIs(first_handle, second_handle)
        self.assertEqual(self.router.get_total_inflight(), 2)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 64)
        self.router.release_server(first_id, reservation_id="turn-1")
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 32)

    def test_server_pool_can_be_updated(self):
        new_handle = object()
        self.router.add_servers({"http://decode-c:1": new_handle})
        self.assertIn("http://decode-c:1", self.router.get_all_servers())
        self.router.remove_servers(["http://decode-a:1"])
        self.assertNotIn("http://decode-a:1", self.router.get_all_servers())

    def test_declares_protocol_fields(self):
        self.assertEqual(self.router.require_acquire_fields(), ["prompt_ids", "reservation_id"])
        self.assertEqual(self.router.require_release_fields(), ["reservation_id"])

    def test_factory_creates_dedicated_ray_actor(self):
        actor_handle = object()
        actor_cls = MagicMock()
        actor_cls.remote.return_value = actor_handle
        ray_module = types.SimpleNamespace(remote=MagicMock(return_value=actor_cls))
        servers = {"d0": object()}
        pressure = _NoPressure()
        with patch.dict(sys.modules, {"ray": ray_module}):
            result = create_pd_decode_router_actor(servers, "session_sticky", pressure_cache=pressure)
        self.assertIs(result, actor_handle)
        ray_module.remote.assert_called_once_with(PDDecodeRouter)
        actor_cls.remote.assert_called_once_with(
            servers,
            policy="session_sticky",
            pressure_cache=pressure,
        )

    def test_client_reserves_before_prefill_and_releases_after_decode(self):
        async def scenario():
            decode = AsyncMock(return_value="decoded")
            peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=decode))
            acquire = AsyncMock(return_value=("d1", peer))
            release = AsyncMock()
            router = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=acquire),
                release_server=types.SimpleNamespace(remote=release),
            )
            client = PDDecodeRouterClient([peer], router=router, peer_ids={"d1"})

            class Server:
                _pd_router_client = client

                @pd_dispatch_scope
                async def dispatch(self):
                    peer = await client.select_for_dispatch("session", [1, 2])
                    return await peer.generate.remote("payload")

            self.assertEqual(await Server().dispatch(), "decoded")
            acquire.assert_awaited_once()
            reservation_id = acquire.await_args.kwargs["reservation_id"]
            self.assertEqual(len(reservation_id), 32)
            self.assertEqual(
                acquire.await_args.kwargs,
                {"request_id": "session", "prompt_ids": [1, 2], "reservation_id": reservation_id},
            )
            release.assert_awaited_once_with(server_id="d1", reservation_id=reservation_id)
            decode.assert_awaited_once_with("payload")

        asyncio.run(scenario())

    def test_client_acquire_failure_and_unknown_server_fall_back_to_native_round_robin(self):
        async def run_case(failure):
            native_peer = object()
            decode_peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=AsyncMock()))
            if failure == "acquire_error":
                acquire = AsyncMock(side_effect=RuntimeError("router down"))
            else:
                acquire = AsyncMock(return_value=("unknown", decode_peer))
            router = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=acquire),
                release_server=types.SimpleNamespace(remote=AsyncMock()),
            )
            client = PDDecodeRouterClient([native_peer, decode_peer], router=router, peer_ids={"d1", "d2"})

            class Server:
                _pd_router_client = client

                @pd_dispatch_scope
                async def dispatch(self):
                    return await client.select_for_dispatch("session", [1])

            self.assertIs(await Server().dispatch(), native_peer)
            self.assertFalse(client.active)
            self.assertIs(await Server().dispatch(), decode_peer)
            self.assertIs(await Server().dispatch(), native_peer)
            acquire.assert_awaited_once()
            if failure == "unknown_server":
                router.release_server.remote.assert_awaited_once_with(
                    server_id="unknown", reservation_id=acquire.await_args.kwargs["reservation_id"]
                )
            else:
                router.release_server.remote.assert_not_called()

        for failure in ("acquire_error", "unknown_server"):
            with self.subTest(failure=failure):
                asyncio.run(run_case(failure))

    def test_prefill_abort_releases_reservation_and_preserves_cancellation_during_cleanup(self):
        async def scenario(cancel):
            releasing, finish = asyncio.Event(), asyncio.Event()

            async def release(**kwargs):
                releasing.set()
                await finish.wait()

            peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=AsyncMock()))
            actor = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=AsyncMock(return_value=("d1", peer))),
                release_server=types.SimpleNamespace(remote=AsyncMock(side_effect=release)),
            )

            class Server:
                _pd_router_client = PDDecodeRouterClient([peer], router=actor, peer_ids={"d1"})

                @pd_dispatch_scope
                async def dispatch(self):
                    await self._pd_router_client.select_for_dispatch("s", [1])
                    return "aborted"

            task = asyncio.create_task(Server().dispatch())
            await asyncio.wait_for(releasing.wait(), timeout=5)
            if cancel:
                task.cancel()
            finish.set()
            if cancel:
                with self.assertRaises(asyncio.CancelledError):
                    await task
            else:
                self.assertEqual(await task, "aborted")
            peer.generate.remote.assert_not_called()
            actor.release_server.remote.assert_awaited_once_with(
                server_id="d1", reservation_id=actor.acquire_server.remote.await_args.kwargs["reservation_id"]
            )

        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                asyncio.run(scenario(cancel))

    def test_client_cancellation_keeps_reservation_until_remote_decode_settles(self):
        async def scenario():
            gate = asyncio.Event()
            decode_started = asyncio.Event()

            async def decode_remote(*args, **kwargs):
                decode_started.set()
                await gate.wait()
                return "decoded"

            peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=decode_remote))
            release = AsyncMock()
            router = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=AsyncMock(return_value=("d1", peer))),
                release_server=types.SimpleNamespace(remote=release),
            )
            client = PDDecodeRouterClient([peer], router=router, peer_ids={"d1"})

            class Server:
                _pd_router_client = client

                @pd_dispatch_scope
                async def dispatch(self):
                    peer = await client.select_for_dispatch("session", [1])
                    return await peer.generate.remote()

            task = asyncio.create_task(Server().dispatch())
            await decode_started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            release.assert_not_awaited()
            self.assertEqual(len(client._cleanup_tasks), 1)
            gate.set()
            await asyncio.gather(*tuple(client._cleanup_tasks))
            release.assert_awaited_once()

        asyncio.run(scenario())

    def test_unexpected_cleanup_error_does_not_mask_dispatch_result(self):
        async def scenario():
            decode = AsyncMock(return_value="decoded")
            peer = types.SimpleNamespace(generate=types.SimpleNamespace(remote=decode))
            router = types.SimpleNamespace(
                acquire_server=types.SimpleNamespace(remote=AsyncMock(return_value=("d1", peer))),
                release_server=types.SimpleNamespace(remote=AsyncMock()),
            )
            client = PDDecodeRouterClient([peer], router=router, peer_ids={"d1"})
            client._release_reservation = AsyncMock(side_effect=RuntimeError("cleanup bug"))

            class Server:
                _pd_router_client = client

                @pd_dispatch_scope
                async def dispatch(self):
                    peer = await client.select_for_dispatch("session", [1])
                    return await peer.generate.remote()

            self.assertEqual(await Server().dispatch(), "decoded")

        asyncio.run(scenario())

    def test_client_clear_or_release_failure_disables_router_without_raising(self):
        async def scenario():
            router = types.SimpleNamespace(
                release_server=types.SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError("release failed"))),
                clear_sticky_cache=types.SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError("clear failed"))),
            )
            client = PDDecodeRouterClient(["native"], router=router, peer_ids={"d1"})
            await client._release_reservation(router, "d1", {"reservation_id": "reservation"}, None)
            self.assertFalse(client.active)
            self.assertEqual(await client.select_for_dispatch("session", [1]), "native")

            client._router = router
            await client.clear_cache()
            self.assertFalse(client.active)

        asyncio.run(scenario())

    def test_reservation_id_is_required_for_acquire_and_release(self):
        with self.assertRaisesRegex(ValueError, "reservation_id is required"):
            self.router.acquire_server("session", [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "reservation_id is required"):
            self.router.release_server("http://decode-a:1")

    def test_all_builtin_policies_load(self):
        self.assertEqual(
            set(PD_DECODE_ROUTER_POLICIES),
            {
                "round_robin",
                "random",
                "least_load",
                "power_of_two",
                "consistent_hash",
                "rendezvous_hash",
                "cache_aware",
                "session_sticky",
            },
        )
        expected_selectors = {
            "round_robin": "RoundRobinDecodeSelector",
            "random": "RandomDecodeSelector",
            "least_load": "LeastLoadDecodeSelector",
            "power_of_two": "LeastLoadDecodeSelector",
            "consistent_hash": "ConsistentHashDecodeSelector",
            "rendezvous_hash": "RendezvousHashDecodeSelector",
            "cache_aware": "CacheAwareDecodeSelector",
            "session_sticky": "SessionStickyDecodeSelector",
        }
        for policy in PD_DECODE_ROUTER_POLICIES:
            with self.subTest(policy=policy):
                kwargs = {"pressure_cache": _NoPressure()} if policy == "session_sticky" else {}
                router = PDDecodeRouter(self.servers, policy, **kwargs)
                self.assertEqual(router.policy, policy)
                self.assertEqual(router.get_status()["selector"], expected_selectors[policy])
                self.assertEqual(router.get_total_inflight(), 0)
                server_id, handle = router.acquire_server(
                    "test-session",
                    [1, 2, 3],
                    reservation_id=f"{policy}-turn",
                )
                self.assertIs(handle, self.servers[server_id])
                self.assertEqual(router.get_total_inflight(), 1)
                expected_tokens = 3 if policy == "session_sticky" else None
                self.assertEqual(router.get_status()["pending_prompt_tokens"], expected_tokens)
                router.release_server(server_id, reservation_id=f"{policy}-turn")
                self.assertEqual(router.get_total_inflight(), 0)

    def test_unknown_policy_and_extra_kwargs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown PD decode router policy"):
            PDDecodeRouter(self.servers, "does_not_exist")
        with self.assertRaises(TypeError):
            PDDecodeRouter(self.servers, "random", unsupported_option=True)

    def test_reset_preserves_pending_tokens(self):
        self.router.acquire_server("a", [1, 2, 3], reservation_id="turn")
        self.router.clear_sticky_cache()
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 3)

    def test_out_of_order_release_returns_the_finished_request_weight(self):
        self.router = PDDecodeRouter({"d": object()}, "session_sticky", pressure_cache=_NoPressure())
        self.router.acquire_server("session", [0] * 10000, reservation_id="long")
        self.router.acquire_server("session", [0] * 1000, reservation_id="short")
        self.router.release_server("d", reservation_id="short")
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 10000)
        self.router.release_server("d", reservation_id="long")
        self.assertEqual(self.router.get_total_inflight(), 0)

    def test_same_session_uses_distinct_reservations(self):
        long_id, _ = self.router.acquire_server("session", [0] * 10000, reservation_id="long")
        short_id, _ = self.router.acquire_server("session", [0] * 1000, reservation_id="short")
        self.assertEqual(long_id, short_id)
        self.router.release_server(short_id, reservation_id="short")
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 10000)
        self.router.release_server(long_id, reservation_id="long")
        self.assertEqual(self.router.get_total_inflight(), 0)

    def test_duplicate_or_unknown_release_does_not_release_another_request(self):
        first, _ = self.router.acquire_server("session", [1, 2], reservation_id="first")
        second, _ = self.router.acquire_server("session", [3], reservation_id="second")
        self.router.release_server(first, reservation_id="first")
        self.router.release_server(first, reservation_id="first")
        self.router.release_server(second, reservation_id="unknown")
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.router.release_server(second, reservation_id="second")
        self.assertEqual(self.router.get_total_inflight(), 0)

    def test_duplicate_acquire_is_rejected_before_incrementing_load(self):
        self.router.acquire_server("same", [1, 2], reservation_id="same")
        with self.assertRaisesRegex(ValueError, "already active"):
            self.router.acquire_server("same", [3, 4, 5], reservation_id="same")
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 2)

    def test_zero_token_release_does_not_consume_a_nonempty_request(self):
        first, _ = self.router.acquire_server("session", [1, 2, 3], reservation_id="nonempty")
        empty, _ = self.router.acquire_server("session", [], reservation_id="empty")
        self.assertEqual(self.router.get_total_inflight(), 2)
        self.router.release_server(empty, reservation_id="empty")
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 3)
        self.router.release_server(first, reservation_id="nonempty")
        self.assertEqual(self.router.get_total_inflight(), 0)

    def test_wrong_server_release_keeps_the_reservation(self):
        server_id, _ = self.router.acquire_server("request", [1, 2], reservation_id="turn")
        wrong_id = next(key for key in self.servers if key != server_id)
        with self.assertRaisesRegex(ValueError, "belongs to"):
            self.router.release_server(wrong_id, reservation_id="turn")
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 2)
        self.router.release_server(server_id, reservation_id="turn")
        self.assertEqual(self.router.get_total_inflight(), 0)

    def test_pool_membership_requires_drain_and_preserves_pending_state(self):
        server_id, _ = self.router.acquire_server("request", [1, 2], reservation_id="turn")
        with self.assertRaisesRegex(RuntimeError, "drain"):
            self.router.add_servers({"new": object()})
        with self.assertRaisesRegex(RuntimeError, "drain"):
            self.router.remove_servers([server_id])
        self.assertEqual(self.router.get_all_servers(), list(self.servers))
        self.router.clear_sticky_cache()
        self.router.release_server(server_id, reservation_id="turn")
        self.router.add_servers({"new": object()})
        self.router.remove_servers([server_id])
        self.assertEqual(self.router.get_total_inflight(), 0)

    def test_duplicate_release_is_idempotent_for_request_count_policy(self):
        router = PDDecodeRouter({"d": object()}, "least_load")
        router.acquire_server("one", [1], reservation_id="one")
        router.acquire_server("two", [2], reservation_id="two")
        router.release_server("d", reservation_id="one")
        router.release_server("d", reservation_id="one")
        self.assertEqual(router.get_total_inflight(), 1)
        router.release_server("d", reservation_id="two")
        self.assertEqual(router.get_total_inflight(), 0)

    def test_status_separates_requests_from_zero_and_nonzero_token_weights(self):
        first, _ = self.router.acquire_server("session", [1, 2, 3], reservation_id="nonempty")
        empty, _ = self.router.acquire_server("session", [], reservation_id="empty")
        self.assertEqual(self.router.get_status()["total_inflight"], 2)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 3)
        self.router.release_server(first, reservation_id="nonempty")
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 0)
        self.router.release_server(empty, reservation_id="empty")
        self.assertEqual(self.router.get_total_inflight(), 0)

    def test_same_id_replacement_after_drain_uses_new_handle_and_resets_affinity(self):
        first_handle, old_handle, new_handle = object(), object(), object()
        router = PDDecodeRouter({"d0": first_handle, "d1": old_handle}, "cache_aware")
        self.assertEqual(router.acquire_server("busy", [9], reservation_id="busy")[0], "d0")
        self.assertEqual(router.acquire_server("warm", [1, 2, 3], reservation_id="warm")[0], "d1")
        router.release_server("d0", reservation_id="busy")
        router.release_server("d1", reservation_id="warm")
        router.add_servers({"d1": new_handle})
        self.assertEqual(router.get_all_servers(), ["d0", "d1"])
        # The replacement cannot inherit the old engine's prefix affinity.
        server_id, handle = router.acquire_server("next", [1, 2, 3], reservation_id="next")
        self.assertEqual(server_id, "d0")
        self.assertIs(handle, first_handle)
        replacement_id, replacement_handle = router.acquire_server("other", [4, 5], reservation_id="other")
        self.assertEqual(replacement_id, "d1")
        self.assertIs(replacement_handle, new_handle)
        router.release_server(server_id, reservation_id="next")
        router.release_server(replacement_id, reservation_id="other")
        self.assertEqual(router.get_total_inflight(), 0)

    def test_active_handle_replacement_rejects_the_entire_pool_update(self):
        server_id, _ = self.router.acquire_server("request", [1, 2], reservation_id="turn")
        replacement = object()
        with self.assertRaisesRegex(RuntimeError, "drain"):
            self.router.add_servers({server_id: replacement, "new": object()})
        self.assertEqual(self.router._servers, self.servers)
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.router.release_server(server_id, reservation_id="turn")
        self.router.add_servers({server_id: replacement})
        self.assertIs(self.router._servers[server_id], replacement)

    def test_readding_the_same_handle_does_not_change_active_accounting(self):
        server_id, handle = self.router.acquire_server("request", [1, 2], reservation_id="turn")
        self.router.add_servers({server_id: handle})
        self.assertEqual(self.router.get_total_inflight(), 1)
        self.assertEqual(self.router.get_status()["pending_prompt_tokens"], 2)
        self.router.release_server(server_id, reservation_id="turn")
        self.assertEqual(self.router.get_total_inflight(), 0)


if __name__ == "__main__":
    unittest.main()
