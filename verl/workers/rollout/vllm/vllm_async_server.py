# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import argparse
import asyncio
import inspect
import json
import logging
import os
import time
import uuid
import zlib

# Sequence[int] 表示一串有顺序的 token ID。选 D 的接口接受这样的序列，发给路由器时再转为 list。
from collections.abc import Mapping, Sequence
from pprint import pprint
from typing import Any, Callable, Optional

import ray
import vllm.entrypoints.cli.serve
from packaging import version
from ray.actor import ActorHandle
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.cli.serve import run_headless
from vllm.entrypoints.openai.api_server import build_app, init_app_state
from vllm.entrypoints.openai.parser.harmony_utils import get_encoding
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest
from vllm.outputs import STREAM_FINISHED, RequestOutput
from vllm.sampling_params import RequestOutputKind
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.metrics.loggers import PrometheusStatLogger

from verl.plugin.platform import get_platform
from verl.utils.distributed.device import (
    # set_pd_peer() 用它识别当前设备。#9136 在 NPU 上读取可选的 D 路由配置。
    get_device_name,
    get_resource_name,
    get_visible_devices_keyword,
    is_torch_npu_available,
)
from verl.utils.distributed.net_utils import get_free_port, is_valid_ipv6_address
from verl.utils.logger.tracking import RLInsightLogger
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.profiler import (
    build_rollout_dist_profiler,
    build_vllm_profiler_args,
    relocate_rollout_traces,
    rollout_profiler_global_ranks,
)
from verl.utils.tokenizer import normalize_token_ids
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.replica import RolloutMode, RolloutReplica, TokenOutput, prefix_cache_salt
from verl.workers.rollout.utils import (
    dedup_image_tokens,
    get_max_position_embeddings,
    get_node_visible_devices,
    log_incomplete_topk_coverage,
    run_uvicorn,
    warn_topk_logprob_budget,
)
from verl.workers.rollout.vllm.utils.logprob_utils import (
    extract_response_topk_logprobs_with_coverage,
    extract_sampled_logprobs,
    validate_topk_logprob_request,
)
from verl.workers.rollout.vllm.utils.vllm_utils import (
    VLLM_LORA_INT_ID,
    VLLM_LORA_NAME,
    VLLM_LORA_PATH,
    SuppressSignalInThread,
    build_cli_args_from_config,
    build_mtp_speculative_config,
    extract_prompt_logprobs,
    get_vision_placeholder_token_ids,
    get_vllm_max_lora_rank,
)

_VLLM_VERSION = version.parse(vllm.__version__)

# vLLM args that verl sets from its own config, and the config that controls each one.
# rollout.engine_kwargs.vllm passes everything else through but may not set these.
_VERL_MANAGED_VLLM_ARGS = {
    "tensor_parallel_size": "rollout.tensor_model_parallel_size",
    "data_parallel_size": "rollout.data_parallel_size",
    "enable_expert_parallel": "rollout.expert_parallel_size (= tensor_model_parallel_size * data_parallel_size)",
    "enable_lora": "actor_rollout_ref.model.lora",
    "max_lora_rank": "actor_rollout_ref.model.lora",
    "enable_tower_connector_lora": "actor_rollout_ref.model.lora",
    "enable_return_routed_experts": "rollout.enable_rollout_routing_replay",
}

# Max wait for admissions already past the submission gate to reach the engine.
_GATE_BARRIER_TIMEOUT_S = 60.0

if os.getenv("VERL_USE_GPT_OSS", "0") == "1":
    get_encoding()


logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)


def _build_mooncake_decode_kv_params(
    prefill_kv_params: Optional[Mapping[str, Any]],
    *,
    remote_engine_id: str,
    remote_bootstrap_addr: str,
    transfer_id: str,
) -> dict[str, Any]:
    """Build decode-side Mooncake params from the completed prefill leg."""
    params = dict(prefill_kv_params or {})
    params.setdefault("remote_engine_id", remote_engine_id)
    params.setdefault("remote_bootstrap_addr", remote_bootstrap_addr)
    params.setdefault("transfer_id", transfer_id)

    # A prefill request that stops before producing transferable blocks (for
    # example, because its first sampled token is EOS) returns no
    # remote_block_ids. Advertising a remote prefill in that case makes the
    # Mooncake scheduler assert num_external_tokens == 0 and kills the engine.
    # Fall back to computing the prompt locally on decode instead.
    blocks = params.get("remote_block_ids") or ()
    # A nonempty container of empty KV groups is not transferable. Block ID
    # zero is valid, so do not use the truth value of each scalar block ID.
    if any(bool(block) if isinstance(block, list | tuple) else True for block in blocks):
        params["do_remote_prefill"] = True
        params["do_remote_decode"] = False
    else:
        logger.warning(
            "Mooncake prefill returned no remote blocks; decoding the prompt locally (engine_id=%s, transfer_id=%s)",
            remote_engine_id,
            transfer_id,
        )
        params["do_remote_prefill"] = False
        params["do_remote_decode"] = False
    return params


class vLLMHttpServer:
    """vLLM http server in single node, this is equivalent to launch server with command line:
    ```
    vllm serve --tensor-parallel-size=8 ...
    ```
    """

    def __init__(
        self,
        config,
        model_config,
        rollout_mode: RolloutMode,
        workers: list[ActorHandle],
        replica_rank: int,
        node_rank: int,
        gpus_per_node: int,
        nnodes: int,
        cuda_visible_devices: str,
        disaggregation_role: str = "null",
        disaggregation_kv_transfer_config: Optional[dict] = None,
        placement_group: Any = None,
    ):
        """
        Args:
            config (RolloutConfig): full config.
            model_config (HFModelConfig): model config.
            rollout_mode (RolloutMode): rollout mode.
            replica_rank (int): replica rank, a replica may contain multiple nodes.
            node_rank (int): node rank.
            gpus_per_node (int): number of gpus per node.
            nnodes (int): number of nodes.
            cuda_visible_devices (str): cuda visible devices.
            disaggregation_role: PD role, or ``"null"`` for normal rollout.
            disaggregation_kv_transfer_config: vLLM KVTransferConfig dict for PD.
        """
        if disaggregation_role not in ("null", "prefill", "decode"):
            raise ValueError(f"disaggregation_role must be 'null'|'prefill'|'decode', got {disaggregation_role!r}")
        if disaggregation_role != "null" and disaggregation_kv_transfer_config is None:
            raise ValueError(
                f"disaggregation_role={disaggregation_role!r} requires disaggregation_kv_transfer_config to be set"
            )
        self._disaggregation_role = disaggregation_role
        self._disaggregation_kv_transfer_config = disaggregation_kv_transfer_config
        # Filled by vLLMPDReplica.set_pd_peer for prefill-side routing.
        self._pd_decode_peers: list[ActorHandle] = []
        self._pd_prefill_side_channel_port: Optional[int] = None
        self._pd_prefill_engine_id: Optional[str] = None
        # 从 set_pd_peer() 看 P 能选哪些 D，再从 _pd_dispatch() 跟着一条请求走，读 #9136 时可以按这个顺序。
        # 外层可以用 Agent-Aware Router 将整条请求交给 P0。下面看 P0 选 D、计算输入的 KV 缓存，再由 D 生成回答。
        # UniAgent #340 对应代码在 uni_agent/pd_decode_router/，以下用该目录下的文件名定位。
        # https://github.com/verl-project/uni-agent/tree/4ac0f3a4b348c98d17da46819beec1f490717329/uni_agent
        # PD decode routing is owned by verl's upstream router. The strategy
        # config lives in rollout.custom so no PD-specific schema is required.
        # 这个句柄用来远程调用路由器。启动时先置空，set_pd_peer() 读取配置后才可能填入。
        self._pd_router: Any = None
        # kind 决定新请求如何选 D。只有 configured 才向插件申请，初始值表示 P 自己轮询。
        self._pd_router_kind: str = "round_robin"
        # 申请时插件想额外收到哪些字段，由 PDDecodeRouter.require_acquire_fields() 告诉 P。
        self._pd_router_acquire_fields: list[str] = []
        # 归还时可带的字段单独保存，来源是同一适配器的 require_release_fields()。
        self._pd_router_release_fields: list[str] = []
        # 记录本组各 D 的标识（HTTP 地址），用来核对插件返回的 D。真正发生成请求用的是 Ray 句柄。
        self._pd_decode_peer_ids: list[str] = []
        # 已有的轮询游标也属于当前 P。P0 和 P1 各自计数，可能同时选中 D0。
        self._pd_peer_idx: int = 0
        self._placement_group = placement_group

        if placement_group is None:
            os.environ[get_visible_devices_keyword()] = cuda_visible_devices
        os.environ["VERL_REPLICA_RANK"] = str(replica_rank)
        # Forward the Ray job id into the vLLM worker subprocess so the
        # colocated weight-transfer IPC socket path is unique per Ray job.
        # Without this, two concurrent verl jobs on the same node both bind
        # the same /tmp/rl-colocate-zmq-replica-0-rank-0.sock and one fails
        # with EADDRINUSE; a stale socket from a crashed run trips the same
        # error on restart.
        os.environ["VERL_RAY_JOB_ID"] = ray.get_runtime_context().get_job_id()

        self.config = self._init_config(config)
        self.model_config = self._init_model_config(model_config)
        self._validate_configs()

        if self.config.full_determinism:
            from verl.utils.distributed.determinism import enable_full_determinism

            rollout_seed = replica_rank + self.config.seed
            enable_full_determinism(seed=rollout_seed)
            os.environ["VERL_FULL_DETERMINISM"] = "1"
            os.environ["VERL_SEED"] = str(rollout_seed)
            os.environ["VLLM_BATCH_INVARIANT"] = "1"

        self.rollout_mode = rollout_mode
        self.workers = workers

        self.replica_rank = replica_rank
        self.node_rank = node_rank
        self.gpus_per_node = gpus_per_node
        self.nnodes = nnodes
        # model weights version, set by ServerAdapter when update weights.
        self.global_steps = None
        self._warned_missing_spec_decode_stats = False

        # vLLM's pause stops requests being scheduled but still accepts them, and a request
        # admitted after the pause is invisible to the drain's liveness check.
        self._submission_paused = False
        self._admitting = 0
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        # Set by abort_all_requests(reject_request=True) when no resume is coming soon.
        self._rejecting = False

        # used for http server
        self._server_address = ray.util.get_node_ip_address().strip("[]")
        self._server_port = None

        # used for controlling vllm server profiler
        profiler_config = self.config.profiler
        tool_config = None
        if profiler_config is not None:
            if profiler_config.tool in ["torch", "npu"]:
                tool_config = omega_conf_to_dataclass((profiler_config.tool_config or {}).get(profiler_config.tool))
            else:
                logger.warning(f"agent loop only support torch and npu profiler, got {profiler_config.tool}")
                profiler_config = None
        # `ranks` in the rollout profiler config are global GPU ranks (as in the training roles);
        # map them to the replica that owns them so e.g. ranks=[0, 8] with tp=8 profiles the replicas
        # holding global ranks 0 and 8 (replicas 0 and 1), not replica indices 0 and 8.
        self.replica_world_size = (
            self.config.tensor_model_parallel_size
            * self.config.data_parallel_size
            * self.config.pipeline_model_parallel_size
        )
        self.profiler_controller = build_rollout_dist_profiler(
            self.replica_rank, self.replica_world_size, config=profiler_config, tool_config=tool_config
        )
        # A tp>1 engine profiles its whole replica, but the user asked for specific global GPU ranks;
        # keep only those when relocating so ranks=[0, 8] yields exactly GPU 0 and 8, not their tp-mates.
        self.profiler_keep_global_ranks = rollout_profiler_global_ranks(profiler_config)

        # used for data parallel: --data-parallel-address, --data-parallel-rpc-port
        if self.node_rank == 0:
            self._master_address = self._server_address
            # used for torch.distributed.init_process_group
            self._master_port, self._master_sock = get_free_port(self._server_address, with_alive_sock=True)
            # used for data parallel: --data-parallel-address, --data-parallel-rpc-port
            self._dp_rpc_port, self._dp_rpc_sock = get_free_port(self._server_address, with_alive_sock=True)
            self._dp_master_port, self._dp_master_sock = get_free_port(self._server_address, with_alive_sock=True)
        else:
            self._master_address = None
            self._master_port = None
            self._dp_rpc_port = None
            self._dp_master_port = None

        self._post_init(cuda_visible_devices)

    def get_master_address(self):
        """Get master address and port for data parallel.
        Returns:
            tuple: (master_address, master_port, dp_rpc_port)
        """
        return self._master_address, self._master_port, self._dp_rpc_port

    def get_server_address(self):
        """Get http server address and port."""
        assert self._server_port is not None, "http server is not launched, port is None"
        return self._server_address, self._server_port

    def get_rollout_config(self):
        """Get the RolloutConfig (e.g. max_num_seqs, max_model_len).

        Lets external routers fetch server-side config (vLLM doesn't expose
        these on /metrics) via the same handler-getter pattern as
        ``get_server_address``.
        """
        return self.config

    @property
    def lora_as_adapter(self) -> bool:
        return (
            self.model_config.lora_rank > 0 or self.model_config.lora.get("rank", 0) > 0
        ) and not self.model_config.lora.get("merge", False)

    async def collective_rpc(
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ):
        engine_core = getattr(self.engine, "engine_core", None)
        core_engines = getattr(engine_core, "core_engines", None)
        if core_engines and len(core_engines) > 1 and hasattr(engine_core, "call_utility_all_async"):
            # DPLBAsyncMPClient.call_utility_async broadcasts to every DP EngineCore via
            # call_utility_all_async but discards [1:] and returns only DP rank 0's workers.
            # Flatten every managed DP EngineCore's per-worker results in DP rank order so
            # callers (e.g. ServerAdapter.get_weight_ownership) see all DP * TP * PP workers.
            per_engine = await engine_core.call_utility_all_async("collective_rpc", method, timeout, args, kwargs)
            return [item for engine_results in per_engine for item in engine_results]
        return await self.engine.collective_rpc(
            method=method,
            timeout=timeout,
            args=args,
            kwargs=kwargs,
        )

    async def init_weight_transfer_engine(self, init_info: dict[str, Any]):
        """Initialize vLLM's native weight transfer engine across all workers."""
        from vllm.distributed.weight_transfer.base import WeightTransferInitRequest

        return await self.engine.init_weight_transfer_engine(WeightTransferInitRequest(init_info=init_info))

    async def shutdown_weight_transfer_engine(self):
        """Release vLLM's native weight transfer engine resources."""
        return await self.engine.shutdown_weight_transfer_engine()

    async def start_weight_update(self):
        """Begin a native weight update session."""
        return await self.engine.start_weight_update()

    async def start_draft_weight_update(self):
        """Begin a native speculative draft weight update session."""
        return await self.engine.start_draft_weight_update()

    async def update_weights(self, update_info: dict[str, Any] | list[dict[str, Any]]):
        """Deliver one native weight update payload."""
        from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest

        return await self.engine.update_weights(WeightTransferUpdateRequest(update_info=update_info))

    async def finish_weight_update(self, weight_version: str | None = None):
        """Finalize the active native weight update session."""
        return await self.engine.finish_weight_update(weight_version)

    # 启动时 vllm_pd_replica.py 的 launch_servers() 逐个调用每个 P 的这个方法。
    # decode_peers 是本组全部 D 的 Ray 句柄。另外两个实参属于当前 P 的 KV 交接配置。
    async def set_pd_peer(
        self,
        decode_peers: list,
        prefill_side_channel_port: int,
        prefill_engine_id: str,
    ) -> None:
        assert self._disaggregation_role == "prefill", (
            f"set_pd_peer must be called on the prefill server (got role={self._disaggregation_role!r})"
        )
        assert isinstance(decode_peers, list) and decode_peers, "decode_peers must be a non-empty list"
        self._pd_decode_peers = list(decode_peers)
        self._pd_prefill_side_channel_port = prefill_side_channel_port
        self._pd_prefill_engine_id = prefill_engine_id
        # 先清空供插件校验的 D 标识。上面的 _pd_decode_peers 已保存好句柄，直接轮询也能工作。
        self._pd_decode_peer_ids = []
        # 默认没有策略文件。下面只有当前设备和配置都符合条件才创建路由器。
        router_config_path = None
        # GPU 走已有的逐 P 轮询。NPU 允许通过下一行的配置启用插件。
        if get_device_name() == "npu":
            # 对应 rollout.custom.pd_router_config_path。custom 为空时按空字典取值，结果是 None。
            router_config_path = (self.config.custom or {}).get("pd_router_config_path")
        # 只有路径有值才查询各 D 的地址，并为当前 P 创建一个路由器 actor。
        if router_config_path:
            # 查询地址、加载策略、读取接口字段中任一步抛错，都会进入下方的启动回退。
            try:
                # 沿用 verl/workers/rollout/router.py 的工厂。要加载的外部类由 YAML 的 router_class 指定。
                from verl.workers.rollout.router import get_router_handle

                # 并发询问所有 D。gather 按传入顺序返回，因此地址仍能与 decode_peers 中同一位置的句柄配对。
                decode_addresses = await asyncio.gather(
                    # 每个 .remote() 先返回一个 Ray ObjectRef。上面的 await 等到的 (host, port) 属于对应的 D。
                    *[decode_peer.get_server_address.remote() for decode_peer in decode_peers]
                )
                # 这些 HTTP 地址就是 server_id。UniAgent 的 _MetricsPressureCache 会在 D 的地址后加 /metrics 读取压力。
                decode_peer_ids = [
                    # IPv6 的主机地址本身带冒号，方括号划出主机部分，如 http://[::1]:8000。IPv4 直接接端口。
                    f"http://[{host}]:{port}" if is_valid_ipv6_address(host) else f"http://{host}:{port}"
                    # 每个 (host, port) 都生成一个标识，D0、D1 在这个列表里的顺序与句柄列表一致。
                    for host, port in decode_addresses
                ]
                # 例如 configs/session_sticky.yaml 的 router_class 指向 verl_adapter.PDDecodeRouter。
                # 工厂以 (servers, YAML 配置字典) 构造它，再由适配器按 selector_class 加载具体策略。
                self._pd_router = get_router_handle(
                    # zip 把同一台 D 的地址和句柄配成一对。strict=True 要求两边数量一致，dict 供适配器按地址取句柄。
                    dict(zip(decode_peer_ids, decode_peers, strict=True)),
                    # 这条路径由工厂读取。session_sticky.yaml 选择 decode_selectors.SessionStickyDecodeSelector。
                    router_config_path=router_config_path,
                    # full_determinism 是工厂的通用参数，缺省值为 False。YAML 插件分支的构造参数是 servers 和配置字典。
                    full_determinism=getattr(self.config, "full_determinism", False),
                )
                # 一次问清申请和归还两份接口约定，保存在 P 上，后续每次请求都按它们筛选参数。
                acquire_fields, release_fields = await asyncio.gather(
                    # #340 的申请接口额外声明 prompt_ids 和 reservation_id。下面选 D 时还会固定传 request_id。
                    self._pd_router.require_acquire_fields.remote(),
                    # #340 的归还接口额外声明 request_id 和 reservation_id。归还时固定要传的是 server_id。
                    self._pd_router.require_release_fields.remote(),
                )
                # 接口查询都成功后，这些地址才成为 P 用来校验插件答复的候选名单。
                self._pd_decode_peer_ids = decode_peer_ids
                # 把申请字段保存在当前 P，供 _select_decode_peer_for_dispatch() 使用。
                self._pd_router_acquire_fields = list(acquire_fields)
                # 把归还字段保存在当前 P，供 _release_pd_decode_peer() 使用。
                self._pd_router_release_fields = list(release_fields)
                # 到这里才启用插件。组内另一个 P 也会独立完成同样的初始化，有自己的路由器和预留记录。
                self._pd_router_kind = "configured"
            # 例如 YAML 类无法导入，或查询插件接口的 RPC 失败，当前 P 仍能用原有 D 句柄接请求。
            except Exception as exc:  # noqa: BLE001 - router failure must not stop PD startup
                # 警告同时记录哪份配置加载失败和原始异常，便于找到出错的文件或远程调用。
                logger.warning(
                    "PD decode router %r failed to build; falling back to round-robin: %s",
                    router_config_path,
                    exc,
                )
                # 放弃这次启动拿到的路由器句柄，后面的新请求直接走 P 的轮询。
                self._pd_router = None
                # fallback 表示原本配置了插件，但启用失败。这个状态也会出现在最后的启动日志里。
                self._pd_router_kind = "round_robin(fallback)"
        # 没有策略路径时直接使用默认行为，包括 GPU 和未配置这个开关的 NPU。
        else:
            # 当前 P 没有路由器 actor 可调用。
            self._pd_router = None
            # 把调度状态设为默认的 round_robin，轮流选择组内的 D。
            self._pd_router_kind = "round_robin"
        # 这条启动日志一起打印实际策略、配置路径和 D 的数量。例如两个 D 时，candidates 为 2。
        logger.info(
            "PD decode selector: %s (router_config_path=%s, candidates=%d)",
            self._pd_router_kind,
            router_config_path,
            len(decode_peers),
        )

    async def launch_server(self, master_address: str = None, master_port: int = None, dp_rpc_port: int = None):
        if self.node_rank != 0:
            assert master_address and master_port and dp_rpc_port, (
                "non-master node should provide master_address, master_port and dp_rpc_port"
            )
            self._master_address = master_address
            self._master_port = master_port
            self._dp_rpc_port = dp_rpc_port

        # 1. setup vllm serve cli args
        engine_kwargs = self.config.get("engine_kwargs", {}).get(self._get_engine_kwargs_key(), {}) or {}
        engine_kwargs = {key: val for key, val in engine_kwargs.items() if val is not None}
        if self.config.get("limit_images", None):  # support for multi-image data
            engine_kwargs["limit_mm_per_prompt"] = {"image": self.config.get("limit_images")}

        self._preprocess_engine_kwargs(engine_kwargs)

        # Override default generation config from hugging face model config,
        # user can still override them by passing kwargs in each request.
        override_generation_config = self._get_override_generation_config()
        logger.info(f"override_generation_config: {override_generation_config}")

        logger.info(f"enable_sleep_mode: {self.config.enable_sleep_mode}")
        if not self.config.enable_sleep_mode:
            from verl.utils.distributed.device import set_expandable_segments

            set_expandable_segments(True)

        hf_overrides = self._apply_quantization()
        hf_quantization_config = getattr(self.model_config.hf_config, "quantization_config", None)
        effective_quantization_config = hf_overrides.get("quantization_config") or hf_quantization_config
        from verl.workers.rollout.vllm.patch.quant_patch import set_default_vllm_quantization_backends

        set_default_vllm_quantization_backends(
            effective_quantization_config, engine_kwargs, hf_config=self.model_config.hf_config
        )

        compilation_config = engine_kwargs.pop("compilation_config", None) or {}
        if isinstance(compilation_config, str):
            compilation_config = json.loads(compilation_config)
        from verl.workers.rollout.vllm.patch.nvfp4_per_token_patch import check_nvfp4_per_token_rollout

        check_nvfp4_per_token_rollout(self.config, effective_quantization_config, compilation_config, engine_kwargs)
        compilation_config.setdefault("cudagraph_mode", "FULL_AND_PIECEWISE")

        # FULL cuda graph is not yet supported with DCP, downgrade to PIECEWISE
        dcp_size = engine_kwargs.get("decode_context_parallel_size", 1) or 1
        if dcp_size > 1 and compilation_config["cudagraph_mode"] == "FULL_AND_PIECEWISE":
            logger.warning(
                "FULL cuda graph is not supported with DCP (decode_context_parallel_size=%d), "
                "downgrading cudagraph_mode to PIECEWISE.",
                dcp_size,
            )
            compilation_config["cudagraph_mode"] = "PIECEWISE"
        if self.config.cudagraph_capture_sizes:
            compilation_config["cudagraph_capture_sizes"] = self.config.cudagraph_capture_sizes

        compilation_config = json.dumps(compilation_config)
        args = {
            "dtype": self.config.dtype,
            "load_format": self.config.load_format,
            "skip_tokenizer_init": False,
            "distributed_executor_backend": "mp",
            "worker_extension_cls": self._get_worker_extension_cls(),
            "trust_remote_code": self.model_config.trust_remote_code,
            "max_model_len": self.config.max_model_len,
            "max_num_seqs": self.config.max_num_seqs,
            "enable_chunked_prefill": self.config.enable_chunked_prefill,
            "max_num_batched_tokens": self.config.max_num_batched_tokens,
            "enable_prefix_caching": self.config.enable_prefix_caching,
            "enable_sleep_mode": self.config.enable_sleep_mode,
            "logprobs_mode": self.config.logprobs_mode,
            "enforce_eager": self.config.enforce_eager,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
            "disable_log_stats": self.config.disable_log_stats,
            "tensor_parallel_size": self.config.tensor_model_parallel_size,
            "seed": self.replica_rank + self.config.seed,
            "override_generation_config": json.dumps(override_generation_config),
            "hf_overrides": hf_overrides,
            "scheduling_policy": self.config.scheduling_policy,
            "compilation_config": compilation_config,
            **engine_kwargs,
        }

        # update profiler args, only on the replica that will actually be profiled: configuring
        # the engine profiler everywhere makes every replica log that profiling is enabled while
        # only the selected one is ever started.
        if self._should_profile():
            # vLLM >= 0.13.0 takes the profiler config as a CLI arg and warns about the legacy
            # VLLM_TORCH_PROFILER_* environment variables it no longer reads.
            use_cli_args = _VLLM_VERSION >= version.parse("0.13.0")
            profiler_args = build_vllm_profiler_args(
                self.profiler_controller.config,
                self.profiler_controller.tool_config,
                self.replica_rank,
                legacy_env=not use_cli_args,
            )
            if use_cli_args:
                args.update(profiler_args)

        if self.config.prometheus.enable:
            if self.config.prometheus.served_model_name:
                # Extract model name from path if it's a full path
                served_model_name = self.config.prometheus.served_model_name
                if "/" in served_model_name:
                    # If it's a full path, extract the last part as model name
                    served_model_name = served_model_name.split("/")[-1]
                args["served_model_name"] = served_model_name

        if self.config.mtp is not None and self.config.mtp.enable and self.config.mtp.enable_rollout:
            args["speculative_config"] = build_mtp_speculative_config(
                self.config.mtp.method,
                self.config.mtp.num_speculative_tokens,
                args.get("speculative_config"),
            )

        if self.config.data_parallel_size > 1:
            assert self.gpus_per_node % self.config.tensor_model_parallel_size == 0, (
                "gpus_per_node should be divisible by tensor_model_parallel_size"
            )
            data_parallel_size_local = self.gpus_per_node // self.config.tensor_model_parallel_size
            assert len(self.workers) == data_parallel_size_local * self.config.tensor_model_parallel_size, (
                f"num workers ({len(self.workers)}) should be equal to "
                f"dp_size_local ({data_parallel_size_local}) * tp_size ({self.config.tensor_model_parallel_size})"
            )
            dp_args = {
                "data_parallel_size": self.config.data_parallel_size,
                "data_parallel_size_local": data_parallel_size_local,
                "data_parallel_address": self._master_address,
                "data_parallel_rpc_port": self._dp_rpc_port,
            }
            if self.node_rank > 0:
                # Only the headless follower nodes get a start rank. Since vLLM 0.28 a
                # non-headless server that receives ``data_parallel_start_rank`` is put
                # into hybrid-LB mode (EngineArgs.create_engine_config), and in that
                # mode the leader rejects headless remote engines with
                # "Remote engine N must not use --headless in external or hybrid dp lb
                # mode". The node-0 API server is the internal-LB leader and must not
                # carry a start rank (its local engines start at rank 0 anyway).
                dp_args["data_parallel_start_rank"] = self.node_rank * data_parallel_size_local
            else:
                # A start rank configured through engine_kwargs would put the leader into
                # hybrid-LB mode just the same; the leader's engines always start at rank 0.
                args.pop("data_parallel_start_rank", None)
            args.update(dp_args)

        args.update({"enable_expert_parallel": self.config.expert_parallel_size > 1})

        # used for torch.distributed.init_process_group
        if self.nnodes > 1:
            args.update(
                {
                    "master_addr": self._master_address,
                    "master_port": self._master_port,
                    "node_rank": self.node_rank,
                    "nnodes": self.nnodes,
                    "data_parallel_address": self._master_address,
                    "data_parallel_rpc_port": self._dp_rpc_port,
                }
            )

        # update lora-related args
        lora_rank = self.model_config.lora.get("rank", 0)
        if lora_rank <= 0:
            lora_rank = (
                self.model_config.lora_rank
            )  # FIXME: fallback to lora_rank for now, we should unify lora settings.

        if self.model_config.lora.get("merge", False):
            lora_rank = 0

        if lora_rank > 0:
            lora_args = {
                "enable_lora": True,
                "max_loras": 1,
                "max_lora_rank": get_vllm_max_lora_rank(lora_rank),
            }
            if self.model_config.lora.get("enable_tower_connector_lora", False):
                lora_args["enable_tower_connector_lora"] = True
            if self.model_config.lora.get("fully_sharded_loras", False):
                lora_args["fully_sharded_loras"] = True
            args.update(lora_args)

        if self.config.enable_rollout_routing_replay:
            # R3 (Rollout Router Replay) relies on vLLM's ``enable_return_routed_experts``
            # path (RoutedExpertsManager / RoutedExpertsCapturer), which is only correct
            # for hybrid-attention MoE models (e.g. Qwen3.5, whose linear + full attention
            # layout produces >1 KV-cache group) starting from vLLM 0.22.0. Earlier
            # releases either lack the feature or under-size the routed-experts host
            # buffer and crash with an IndexError. Fail fast with an actionable message
            # instead of surfacing an opaque runtime error deep inside vLLM.
            if _VLLM_VERSION < version.parse("0.22.0"):
                raise RuntimeError(
                    "rollout.enable_rollout_routing_replay=True requires vLLM >= 0.22.0 "
                    f"(installed: {vllm.__version__}). Upgrade vLLM (e.g. `pip install -U "
                    "'vllm>=0.22.0'`) or disable enable_rollout_routing_replay."
                )
            args.update({"enable_return_routed_experts": True})

        if self._disaggregation_role != "null":
            args["kv_transfer_config"] = json.dumps(self._disaggregation_kv_transfer_config)

        RLInsightLogger.configure_vllm_tracing(args, self.replica_rank, self.config.trace)

        server_args = ["serve", self.model_config.local_path] + build_cli_args_from_config(args)

        if self.replica_rank == 0:
            pprint(server_args)

        CMD_MODULES = self._get_cli_modules()
        parser = FlexibleArgumentParser(description=self._get_cli_description())
        subparsers = parser.add_subparsers(required=False, dest="subparser")
        cmds = {}
        for cmd_module in CMD_MODULES:
            new_cmds = cmd_module.cmd_init()
            for cmd in new_cmds:
                cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)
                cmds[cmd.name] = cmd
        server_args = parser.parse_args(args=server_args)
        server_args.model = server_args.model_tag
        if server_args.subparser in cmds:
            cmds[server_args.subparser].validate(server_args)

        # 3. launch server
        if self.node_rank == 0:
            await self.run_server(server_args)
        else:
            await self.run_headless(server_args)

    async def run_server(self, args: argparse.Namespace):
        engine_args = AsyncEngineArgs.from_cli_args(args)
        usage_context = UsageContext.OPENAI_API_SERVER
        vllm_config = engine_args.create_engine_config(usage_context=usage_context)
        vllm_config.parallel_config.data_parallel_master_port = self._dp_master_port
        if self._placement_group is not None and vllm_config.parallel_config.distributed_executor_backend == "ray":
            vllm_config.parallel_config.placement_group = self._placement_group

        fn_args = set(dict(inspect.signature(AsyncLLM.from_vllm_config).parameters).keys())
        kwargs = {}
        if "enable_log_requests" in fn_args:
            kwargs["enable_log_requests"] = engine_args.enable_log_requests
        if "disable_log_stats" in fn_args:
            kwargs["disable_log_stats"] = engine_args.disable_log_stats

        engine_client = AsyncLLM.from_vllm_config(vllm_config=vllm_config, usage_context=usage_context, **kwargs)

        # Don't keep the dummy data in memory
        await engine_client.reset_mm_cache()
        # A sampled <|image_pad|>/<|video_pad|> has no image behind it, and every consumer of the
        # sequence assumes it does. Mask them out with the OOV tail, so the policy cannot pick one.
        await engine_client.collective_rpc(
            method="monkey_patch_model",
            kwargs={
                "vocab_size": len(self.model_config.tokenizer),
                "banned_token_ids": get_vision_placeholder_token_ids(self.model_config.processor),
            },
        )

        build_app_sig = inspect.signature(build_app)
        supported_tasks: tuple[Any, ...] = ()
        build_app_kwargs: dict[str, Any] = {}
        if "supported_tasks" in build_app_sig.parameters:
            supported_tasks = await engine_client.get_supported_tasks()
            build_app_kwargs["supported_tasks"] = supported_tasks
        # vLLM >= 0.20.0 requires `model_config` to register pooling API routes
        # (e.g. ``/classify``, ``/embed``); see
        # ``register_pooling_api_routers`` in vllm/entrypoints/pooling/factories.py
        # which short-circuits when ``model_config`` is ``None``.
        if "model_config" in build_app_sig.parameters:
            build_app_kwargs["model_config"] = engine_client.model_config
        app = build_app(args, **build_app_kwargs)

        init_app_sig = inspect.signature(init_app_state)
        if "vllm_config" in init_app_sig.parameters:
            await init_app_state(engine_client, vllm_config, app.state, args)
        elif "supported_tasks" in init_app_sig.parameters:
            await init_app_state(engine_client, app.state, args, supported_tasks)
        else:
            await init_app_state(engine_client, app.state, args)
        if self.replica_rank == 0 and self.node_rank == 0:
            logger.info(f"Initializing a V1 LLM engine with config: {vllm_config}")

        self.engine = engine_client
        self._server_port, self._server_task = await run_uvicorn(app, args, self._server_address)

    async def run_headless(self, args: argparse.Namespace):
        """Run headless server in a separate thread."""
        args.api_server_count = 0

        def run_headless_wrapper():
            with SuppressSignalInThread():
                run_headless(args)

        def on_run_headless_done(future: asyncio.Future):
            try:
                exc = future.exception()
                if exc:
                    logger.exception(f"run_headless failed with exception: {exc}")
                else:
                    logger.warning("run_headless completed successfully, but it's not expected.")
            except Exception as e:
                logger.exception(f"get result from run_headless failed: {e}")
            finally:
                os._exit(1)

        self.task = asyncio.create_task(asyncio.to_thread(run_headless_wrapper))
        self.task.add_done_callback(on_run_headless_done)

    async def generate(
        self,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        request_id: str,
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        priority: int = 0,
        kv_transfer_params: Optional[dict] = None,
        session_id: Optional[str] = None,
    ) -> TokenOutput:
        """Generate sequence with token-in-token-out.

        Args:
            kv_transfer_params: vLLM KV-transfer payload for PD requests.
            session_id: Sticky caller id; turns of one session go to the same DP engine.
        """
        # 已有入口。外层选出的 P 收到完整请求时还没有 KV 交接参数，于是进入 #9136 修改的 _pd_dispatch()。
        # 稍后 P 带着 prefill_kv_params 再调用 generate()，会跳过这个入口，直接在本地计算 prompt。
        if self._disaggregation_role == "prefill" and self._pd_decode_peers and kv_transfer_params is None:
            return await self._pd_dispatch(
                prompt_ids,
                sampling_params,
                request_id,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                priority=priority,
                session_id=session_id,
            )

        prompt_ids = normalize_token_ids(prompt_ids)

        # Calculate the maximum possible new tokens based on available context space
        # This serves as a safety upper bound. vLLM v0.20+ rejects `max_tokens < 1`
        # (see vllm.sampling_params.SamplingParams._verify_args), so we require at
        # least one token of headroom to be able to generate at all.
        max_possible_tokens = self.config.max_model_len - len(prompt_ids)
        if max_possible_tokens < 1:
            raise ValueError(
                f"Prompt length ({len(prompt_ids)}) leaves no room to generate within the "
                f"model's maximum context length ({self.config.max_model_len}); need at least "
                f"1 token of headroom."
            )

        # Determine max_tokens from sampling_params or use configured response_length as default
        if "max_tokens" in sampling_params:
            max_tokens = sampling_params.pop("max_tokens")
        elif "max_new_tokens" in sampling_params:
            # support sglang-style 'max_new_tokens' param
            max_tokens = sampling_params.pop("max_new_tokens")
        else:
            # Default to a calculation that considers configured lengths
            # Cap max_tokens by response_length to ensure tensor alignment,
            # and by remaining budget to prevent OOM in multi-turn rollouts.
            max_tokens = min(
                self.config.response_length, self.config.prompt_length + self.config.response_length - len(prompt_ids)
            )

        # Clamp max_tokens to the valid range [1, max_possible_tokens]. The lower bound
        # is 1 because vLLM v0.20+ raises VLLMValidationError when max_tokens < 1.
        max_tokens = max(1, min(max_tokens, max_possible_tokens))

        assert 1 <= max_tokens <= max_possible_tokens, (
            f"max_tokens {max_tokens} not in valid range [1, {max_possible_tokens}]"
        )
        topk_log_probs = sampling_params.pop("topk_log_probs", 0)
        sampling_params["logprobs"] = (topk_log_probs or 0) if sampling_params.pop("logprobs", False) else None
        if sampling_params["logprobs"] is not None:
            # log-probs are read from flat lists, see extract_sampled_logprobs and extract_response_topk_logprobs
            sampling_params["flat_logprobs"] = True
        sampling_params.setdefault("repetition_penalty", self.config.get("repetition_penalty", 1.0))
        sampling_params.setdefault("ignore_eos", self.config.get("ignore_eos", False))
        # Inject per-request seed for deterministic sampling when full_determinism is enabled.
        if self.config.full_determinism:
            sampling_params.setdefault("seed", self.replica_rank + self.config.seed)

        if kv_transfer_params is not None:
            extra_args = dict(sampling_params.pop("extra_args", None) or {})
            extra_args["kv_transfer_params"] = kv_transfer_params
            sampling_params["extra_args"] = extra_args

        # verl rollout is token-in-token-out: the output path below only reads token_ids
        # and numeric logprobs (never .text), so detokenizing every generated token into a
        # string is pure overhead. Skip it. Guard: string-based `stop` / `bad_words` need
        # detokenized text to match, so only skip when neither is used (`stop_token_ids`
        # is unaffected). Teacher prompt-logprob requests get detokenize=False here too:
        # they never set `stop` / `bad_words`, and the teacher manager leaves `detokenize`
        # out of its sampling params because SGLang rejects it.
        if not sampling_params.get("stop") and not sampling_params.get("bad_words"):
            sampling_params.setdefault("detokenize", False)

        self._preprocess_sampling_params(sampling_params)
        # verl only uses the finished output, so it can skip intermediate updates.
        # With n > 1, FINAL_ONLY orders completions by sample index, which can
        # change which completion verl reads from final_res.outputs[0].
        if (sampling_params.get("n") or 1) == 1:
            sampling_params.setdefault("output_kind", RequestOutputKind.FINAL_ONLY)
        sampling_params = SamplingParams(max_tokens=max_tokens, **sampling_params)
        validate_topk_logprob_request(sampling_params)
        budget_warnings = getattr(self, "_topk_budget_warnings", set())
        warn_topk_logprob_budget(
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            top_k=sampling_params.top_k,
            min_p=sampling_params.min_p,
            logprobs=sampling_params.logprobs,
            warned_signatures=budget_warnings,
        )
        self._topk_budget_warnings = budget_warnings
        prompt_ids = dedup_image_tokens(prompt_ids, self.model_config.processor)
        multi_modal_data = {}
        if image_data is not None:
            multi_modal_data["image"] = image_data
        if video_data is not None:
            multi_modal_data["video"] = video_data
        if audio_data is not None:
            multi_modal_data["audio"] = audio_data

        prompt_kwargs = {"prompt_token_ids": prompt_ids, "multi_modal_data": multi_modal_data}
        if mm_processor_kwargs:
            prompt_kwargs["mm_processor_kwargs"] = mm_processor_kwargs
        try:
            prompt = TokensPrompt(**prompt_kwargs)
        except TypeError:
            prompt = prompt_kwargs

        # Add lora request
        lora_request = None
        if self.lora_as_adapter:
            # Make sure we also check that the lora is already loaded in the engine
            lora_loaded = VLLM_LORA_INT_ID in await self.engine.list_loras()
            if lora_loaded:
                lora_request = LoRARequest(
                    lora_name=VLLM_LORA_NAME, lora_int_id=VLLM_LORA_INT_ID, lora_path=VLLM_LORA_PATH
                )

        rejected = await self._park_until_admitted(request_id)
        if rejected is not None:
            return rejected

        cache_salt = prefix_cache_salt(self.config, self.global_steps)
        if cache_salt is not None:
            prompt["cache_salt"] = cache_salt

        with RLInsightLogger.trace_state(
            "vllm_generate",
            state_lane_id=ray.get_runtime_context().get_actor_name(),
        ):
            final_res = await self._generate_admitted(
                prompt=prompt,
                sampling_params=sampling_params,
                request_id=request_id,
                lora_request=lora_request,
                priority=priority,
                data_parallel_rank=self._dp_rank_for_session(session_id),
            )
            assert final_res is not None

        extra_fields = {"global_steps": self.global_steps}
        # Handle abort case: when the request is aborted by pause_generation(abort),
        # outputs may be empty. Return empty results with stop_reason="aborted"
        # instead of crashing with "IndexError: list index out of range".
        if not final_res.outputs:
            aborted = TokenOutput(
                token_ids=[],
                log_probs=None,
                routed_experts=None,
                stop_reason="aborted",
                extra_fields=extra_fields,
            )
            return self._postprocess_output(aborted, final_res, sampling_params)

        # Prefix-cache hit count for this request; consumers surface it as
        # OpenAI usage.prompt_tokens_details.cached_tokens.
        extra_fields["num_cached_tokens"] = getattr(final_res, "num_cached_tokens", None)
        extract_prompt_logprobs(
            output=final_res,
            num_prompt_logprobs=sampling_params.prompt_logprobs,
            result_dict=extra_fields,
        )
        token_ids = final_res.outputs[0].token_ids
        log_probs = None
        if sampling_params.logprobs:
            # indexing FlatLogprobs per position would rebuild a k+1 dict per token
            (
                log_probs,
                extra_fields["response_topk_ids"],
                extra_fields["response_topk_log_probs"],
                extra_fields["response_support_complete"],
            ) = extract_response_topk_logprobs_with_coverage(
                final_res.outputs[0].logprobs,
                sampling_params.logprobs,
                vocab_size=self.engine.model_config.get_vocab_size(),
            )
            truncated = sampling_params.top_p < 1 or sampling_params.top_k > 0 or sampling_params.min_p > 0
            if truncated and not extra_fields["response_support_complete"].all():
                # Use the effective request after defaults, hooks and vLLM canonicalization.
                warned = getattr(self, "_topk_coverage_warnings", set())
                log_incomplete_topk_coverage(
                    temperature=sampling_params.temperature,
                    top_p=sampling_params.top_p,
                    top_k=sampling_params.top_k,
                    min_p=sampling_params.min_p,
                    logprobs=sampling_params.logprobs,
                    warned_signatures=warned,
                    target_logger=logger,
                )
                self._topk_coverage_warnings = warned
        elif sampling_params.logprobs is not None:
            log_probs = extract_sampled_logprobs(final_res.outputs[0].logprobs)

        routed_experts = None
        if self.config.enable_rollout_routing_replay:
            routed_experts = final_res.outputs[0].routed_experts

        # Determine stop reason from finish_reason
        finish_reason = final_res.outputs[0].finish_reason
        if finish_reason == "abort":
            stop_reason = "aborted"
        elif finish_reason == "stop":
            stop_reason = "completed"
        else:
            stop_reason = finish_reason  # for more stop reason in the future

        num_preempted = None

        if hasattr(final_res.outputs[0], "num_preempted"):
            num_preempted = final_res.outputs[0].num_preempted

        # 已有的数据来源。generate() 把引擎结果中的 kv_transfer_params 放进 TokenOutput.extra_fields。
        # 后面构造给 D 的交接参数时会从这里取值。选 D 的 UniAgent 路由器只返回 D 的标识和句柄。
        response_kv_transfer_params = getattr(final_res, "kv_transfer_params", None)
        if response_kv_transfer_params is not None:
            extra_fields["kv_transfer_params"] = response_kv_transfer_params

        # Re-key backend spec-decoding stats to the rollout-common names.
        if self.config.mtp is not None and self.config.mtp.enable and self.config.mtp.enable_rollout:
            spec_decode_stats = getattr(final_res.metrics, "request_spec_decode_stats", None)
            if spec_decode_stats is None:
                if not self._warned_missing_spec_decode_stats:
                    logger.warning(
                        "vLLM MTP rollout metrics do not include request_spec_decode_stats; "
                        "speculative decoding acceptance metrics will be skipped."
                    )
                    self._warned_missing_spec_decode_stats = True
            else:
                extra_fields["spec_num_draft_tokens"] = spec_decode_stats.num_draft_tokens
                extra_fields["spec_num_accepted_tokens"] = spec_decode_stats.num_accepted_tokens
                extra_fields["spec_num_verify_steps"] = spec_decode_stats.num_verify_steps
        output = TokenOutput(
            token_ids=token_ids,
            log_probs=log_probs,
            routed_experts=routed_experts,
            stop_reason=stop_reason,
            num_preempted=num_preempted,
            extra_fields=extra_fields,
        )
        return self._postprocess_output(output, final_res, sampling_params)

    # 已有的轮询作为回退。两个 D 时，游标对 2 取余，依次得到下标 0、1、0。
    def _select_decode_peer(self) -> ActorHandle:
        """Round-robin across decode peers."""
        peer = self._pd_decode_peers[self._pd_peer_idx % len(self._pd_decode_peers)]
        self._pd_peer_idx += 1
        return peer

    # 每次完整请求都走这个选 D 入口，调用者是下面的 _pd_dispatch()。可结合 UniAgent 看一次申请的来回。
    async def _select_decode_peer_for_dispatch(
        self,
        # routing_key 表示这次按谁做亲和选择。有 session_id 时，同一会话的多次调用可以传同一个键 S。
        routing_key: str,
        # 输入 prompt 的 token ID。SessionStickyDecodeSelector 用长度记负载，CacheAwareDecodeSelector 用内容匹配前缀。
        prompt_ids: Sequence[int],
        # reservation_id 标识这一次调用。S 的两条并发请求可分别用 R1、R2，归还时各找各的记录。
        reservation_id: Optional[str] = None,
        # 这里还接收采样参数、优先级、多模态输入等候选字段，由插件在启动时声明实际要哪些。
        **generation_kwargs: Any,
    ) -> tuple[ActorHandle, Optional[str]]:
        """Use the configured router, or the upstream round-robin selector."""
        # 调用方先拿 D 的 Ray 句柄执行生成，再用可选的 server_id 归还预留。
        # 同时看句柄和当前状态。清理亲和记录失败时句柄还在，但新请求已经要走轮询。
        if self._pd_router is None or self._pd_router_kind != "configured":
            # 返回 (轮询选中的 D, None)。归还函数看到 None 就知道这条路径没有可用的预留标识。
            return self._select_decode_peer(), None
        try:
            # 跨仓调用进入 verl_adapter.py 的 PDDecodeRouter.acquire_server()。
            # 它把每个 D 包成 DecodeCandidate(key=地址, handle=句柄)，交给 decode_selectors.py 中的 select()。
            # 以 SessionSticky 为例，同一 S 通常选同一个 D。首选 D 过载时，策略结合在途 token 数和压力改选。
            # 选中 D1 后，适配器把 D1 的地址记入 _reservations[R1]，并按 (server_id, handle) 的顺序回复。
            # 会话策略另记 _request_weights[R1] = (D 的下标, 输入 token 数)，供归还时扣回原数。
            server_id, handle = await self._pd_router.acquire_server.remote(
                # 注意这里的形参叫 request_id，实际填的是 S。适配器把它作为 routing_key 交给策略。
                request_id=routing_key,
                # ** 把下面筛出的字典展开成 RPC 的关键字参数。
                **{
                    name: value
                    # 把本次可能用到的参数放进字典，再用 .items() 逐个取出字段名和值。
                    for name, value in {
                        # 先放入调用方给的生成参数，比如 priority、session_id 或 image_data。
                        **generation_kwargs,
                        # 有 token 序列时转成普通 list 发给策略。空列表仍是空列表，缺少序列时传 None。
                        "prompt_ids": list(prompt_ids) if prompt_ids is not None else None,
                        # 单独传本次预留号 R1。同一 S 下的下一条请求会有自己的 R2。
                        "reservation_id": reservation_id,
                    }.items()
                    # 只发插件声明的额外字段。#340 的这个 RPC 实际收到 request_id=S、prompt_ids 和 reservation_id=R1。
                    if name in self._pd_router_acquire_fields
                },
            )
        # 本次 acquire 抛错时，P 没拿到可用于归还的 server_id。
        except Exception as exc:  # noqa: BLE001 - router failure must not break rollout
            # 记录失败原因，定位是选 D 这次 RPC 出错。
            logger.warning("PD decode router failed; falling back to round-robin: %s", exc)
            # 只给当前请求回退轮询。kind 仍是 configured，所以下一次请求还会尝试插件。
            return self._select_decode_peer(), None
        # 核对正常回复里的 server_id 是否属于当前 P 的候选集合。
        if server_id not in self._pd_decode_peer_ids:
            # 插件返回了组外标识就报错。这一行在上面的 try 之外，错误会传给调用方。
            raise RuntimeError(f"decode router returned unknown server: {server_id!r}")
        # 把插件回复的顺序反过来，返回 (D1 的句柄, D1 的地址标识)，供派发和清账分别使用。
        return handle, server_id

    def _build_pd_decode_kv_params(
        self,
        prefill_out: TokenOutput,
        connector: str,
        transfer_id: str,
        request_id: str,
    ) -> dict[str, Any]:
        """Build decode KV parameters for NIXL, GPU Mooncake, or Ascend Mooncake."""
        prefill_kv_params = prefill_out.extra_fields.get("kv_transfer_params")
        if connector == "MooncakeConnector":
            return {
                "do_remote_decode": False,
                "do_remote_prefill": True,
                "remote_engine_id": self._pd_prefill_engine_id,
                "remote_bootstrap_addr": (f"http://127.0.0.1:{self._pd_prefill_side_channel_port}"),
                "transfer_id": transfer_id,
            }
        if connector == "MooncakeConnectorV1":
            return _build_mooncake_decode_kv_params(
                prefill_kv_params,
                remote_engine_id=self._pd_prefill_engine_id,
                remote_bootstrap_addr=(f"http://127.0.0.1:{self._pd_prefill_side_channel_port}"),
                transfer_id=transfer_id,
            )
        if prefill_kv_params is None:
            raise RuntimeError(f"PD prefill leg returned no kv_transfer_params (request_id={request_id})")
        return dict(prefill_kv_params)

    # 归还由 P 发起。UniAgent 负责扣回此前记在这个 D 上的一笔负载，D 引擎可以继续服务其他请求。
    # server_id 指向选中的 D，request_id 是选 D 时的键 S，reservation_id 仍是该次预留 R1。
    async def _release_pd_decode_peer(
        self, server_id: Optional[str], request_id: str, reservation_id: Optional[str] = None
    ) -> None:
        # 轮询返回的 server_id 为 None，可以直接跳过。已有 server_id 时只需原句柄，允许在回退后归还旧预留。
        if self._pd_router is None or server_id is None:
            return
        try:
            # 这里等待 verl_adapter.py 的 PDDecodeRouter.release_server()。它先按预留号查出原先选了哪个 D。
            await self._pd_router.release_server.remote(
                # 固定传 D 的标识，适配器用它核对归属。未知或已归还的预留会被忽略，归还给错误的 D 会报错。
                server_id=server_id,
                # 把适配器支持的额外归还字段展开为关键字参数。
                **{
                    name: value
                    # #340 收到 S 和 R1。会话策略的 release_request(index, R1) 会扣回 R1 实际占用的 token 数。
                    # 例如 R1 占 100、R2 占 30。R2 先结束时从 130 扣到 100，最后归还 R1 才到 0。
                    # UniAgent 的 tests/test_pd_decode_router.py 包含对应的并发用例。
                    # test_same_session_uses_distinct_reservations 验证短请求先结束时仍能扣对 token 数。
                    for name, value in {"request_id": request_id, "reservation_id": reservation_id}.items()
                    # 其他插件可以只声明部分字段。适配器会按策略接口调用 release_request 或按 D 下标调用 release。
                    if name in self._pd_router_release_fields
                },
            )
        # 归还 RPC 抛错时在这里处理，避免清账异常盖过原请求的生成结果或原异常。
        except Exception as exc:  # noqa: BLE001 - release errors are non-fatal
            # 这一层只记录归还失败，远端是否已经扣账取决于 RPC 的执行情况。
            logger.warning("PD decode router release failed: %s", exc)

    def _dp_rank_for_session(self, session_id: Optional[str]) -> Optional[int]:
        """Pin a session to one DP engine for prefix-cache reuse; hash-based, so it ignores engine load."""
        dp_size = self.config.data_parallel_size
        if session_id is None or dp_size <= 1:
            return None
        return zlib.crc32(str(session_id).encode()) % dp_size

    # 这是一次完整请求的派发顺序。P 先选 D，再本地做 prefill，最后让选中的 D 生成。
    async def _pd_dispatch(
        self,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        request_id: str,
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        priority: int = 0,
        session_id: Optional[str] = None,
    ) -> TokenOutput:
        """Reserve a decode peer, run prefill locally, then dispatch decode."""
        # 优先使用调用方传来的 session_id。没有时用本次 request_id 作路由键。
        effective_routing_key = session_id or request_id
        # Session affinity and per-call accounting are separate. A retry or
        # concurrent turn in the same session must not release another call.
        # 每次进入本函数都生成新的十六进制 UUID，例如示意中的 R1。会话标识 S 可以复用，R1 单次使用。
        reservation_id = uuid.uuid4().hex
        # 把选 D 放进独立的 asyncio Task。这样外层等待被取消时，后面仍能取得同一次申请的结果。
        acquire_task = asyncio.create_task(
            # 这一步调用前面的选择函数，由它决定询问插件还是直接轮询。
            self._select_decode_peer_for_dispatch(
                # 第一个参数是 S，给策略做会话亲和选择。
                effective_routing_key,
                # 第二个是原始 prompt 的 token 序列，供策略读取长度或前缀。
                prompt_ids,
                # 把新生成的 R1 送进 acquire。后面的清理和 finally 都使用这个值。
                reservation_id=reservation_id,
                # 原采样设置也放入候选字段，只有插件声明需要时才传给它。
                sampling_params=sampling_params,
                # 图像、视频和音频沿同一规则传递。#340 的 acquire 未声明这三项，实际不会收到它们。
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                # mm_processor_kwargs 描述多模态预处理，也要经过字段筛选。
                mm_processor_kwargs=mm_processor_kwargs,
                # priority 是本次请求的优先级，也是可选的策略输入。
                priority=priority,
                # 原 session_id 保留为可选字段。上面第一个位置参数已经提供了最终采用的路由键。
                session_id=session_id,
            )
        )
        # 第一段 try 专门覆盖尚在等待选 D 的时刻，此时 P 手上还没有预留结果。
        try:
            # shield 保护 acquire_task。本层收到取消时，申请仍可能在远端登记成功并返回 D 的标识。
            decode_peer, decode_peer_id = await asyncio.shield(acquire_task)
        # 调用方在等待期间取消了本次生成。先处理可能已在 UniAgent 登记的预留。
        except asyncio.CancelledError:
            # Cancelling an ObjectRef waiter does not cancel the remote acquire.
            # Keep its result so an already-recorded reservation can be released.
            # 定义清理协程，稍后交给单独的任务执行。
            async def release_after_acquire():
                # 等同一个 acquire_task 完成。此时只需返回值的第二项 server_id，D 的生成句柄用不到。
                _, server_id = await acquire_task
                # 拿到标识就带原来的 S 和 R1 去归还。若申请回退轮询，server_id 为 None，归还函数会直接返回。
                await self._release_pd_decode_peer(server_id, effective_routing_key, reservation_id=reservation_id)

            # 只创建这一个清理任务。后面的循环反复等待同一个任务，避免重复发起归还。
            cleanup_task = asyncio.create_task(release_after_acquire())
            # Repeated caller cancellation must not interrupt this cleanup.
            # 调用方可能再次发出取消信号。循环让 P 有机会继续等清理完成。
            while True:
                try:
                    # shield 也保护这次清理，调用方再次取消等待时不会顺带取消清理任务。
                    await asyncio.shield(cleanup_task)
                    # 清理任务正常结束就退出等待。
                    break
                # 等待再次被取消时，检查被取消的究竟是不是清理任务本身。
                except asyncio.CancelledError:
                    # 若清理任务自己已经取消，就无法再等到结果。否则继续循环等待它。
                    if cleanup_task.cancelled():
                        break
                except Exception as exc:  # noqa: BLE001 - preserve the caller's cancellation
                    # 清理抛出其他异常则记警告，接下来的 break 结束等待。
                    logger.warning("PD decode router cancellation cleanup failed: %s", exc)
                    break
            # 重新抛出调用方最初的取消信号，所以这个请求不会继续跑 P 或 D。
            raise
        # 第二段 try 从取得 D 以后开始。这里把已有的 P→D 执行过程包起来，让这些返回和异常都经过 finally。
        try:
            # 读当前引擎的 KV Connector 名称，决定稍后如何给 D 组装交接参数。选 D 的策略已经在上一步执行完。
            connector = (self._disaggregation_kv_transfer_config or {}).get("kv_connector", "")

            # Prefill only materializes KV; discard its single generated token.
            # 以下是原有的一步 prefill。先复制采样设置，只修改 P 的临时副本，原始设置稍后还要交给 D。
            prefill_sp = dict(sampling_params)
            # 移除用户给的 max_tokens。pop 的默认值为 None，所以原来没设置也可以继续。
            prefill_sp.pop("max_tokens", None)
            # max_new_tokens 是另一个长度参数，也移除，避免它覆盖下一行给 P 设置的长度。
            prefill_sp.pop("max_new_tokens", None)
            # 让 P 只跑一个生成步，完成这段请求以取得可用的 KV 交接信息。这个临时 token 会丢弃。
            prefill_sp["max_tokens"] = 1
            # 只在 P 忽略 EOS，避免临时 token 为结束符时过早结束这次交接。D 用原请求的 EOS 设置。
            prefill_sp["ignore_eos"] = True
            # 再生成一个 transfer_id，给 KV Connector 关联 P/D 的交接。R1 是 UniAgent 用来记账的另一份 ID。
            transfer_id = uuid.uuid4().hex
            # 这是传给本地 P 引擎的 kv_transfer_params，告诉 Connector 此次请求在交接中承担什么角色。
            prefill_kv_params = {
                # 站在 P 这一端，后续 decode 要交给远端，所以要求准备可交接的 KV。
                "do_remote_decode": True,
                # 本次 prompt 由 P 自己计算，P 无需从远端接收 prefill 结果。
                "do_remote_prefill": False,
                # 把本次传输号带给 Connector，后面构建 D 侧参数时也传入同一值。
                "transfer_id": transfer_id,
            }

            # 这里调用当前 P 自己的 generate()，并等待它返回 TokenOutput。
            prefill_out = await self.generate(
                # 计算的是原始输入的 token ID。
                prompt_ids,
                # 使用刚才限定为一个生成步的 P 段采样副本。
                prefill_sp,
                # 给原请求号加 _P，作为引擎侧 P 段的请求号，便于和下一段 _D 区分。
                f"{request_id}_P",
                # 原始图像、视频、音频以及以下处理选项继续传给推理引擎。路由器的字段筛选只用于选 D 的 RPC。
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                # 两段生成都保留调用方的调度优先级。
                priority=priority,
                # 显式传入 P 侧交接标志，使 generate() 直接执行本地 P 段。
                kv_transfer_params=prefill_kv_params,
                # 保留会话信息，供引擎已有的会话路由逻辑使用。
                session_id=session_id,
            )
            # An aborted prefill has no completed handoff; let the caller retry
            # after resume instead of sending incomplete KV metadata to D.
            # 如果 P 返回的是中止结果，说明这一段没有完成 KV 交接。
            if getattr(prefill_out, "stop_reason", None) in ("aborted", "abort"):
                # 直接返回给上游并跳过 D。Python 仍会执行下方 finally，所以之前选 D 取得的预留也尝试归还。
                return prefill_out
            # 已有的交接函数按 Connector 协议组参数。GPU Mooncake、Ascend V1 与 NIXL 各走自己的路径。
            decode_kv_params = self._build_pd_decode_kv_params(
                # P 的输出包含 extra_fields，可从中取出引擎返回的 kv_transfer_params。Ascend V1 会检查可传的远端块。
                prefill_out,
                # 用前面读取的 connector 名称选择对应协议。
                connector,
                # 这里传 KV 的 transfer_id，供需要它的协议构造 D 的交接参数。
                transfer_id,
                # 原始 request_id 用于定位交接错误，例如 NIXL 没有返回参数时会出现在报错里。
                request_id,
            )

            # 用此前选中的 D 的 Ray 句柄发起真正的远程 generate()。UniAgent 已经完成选 D 和登记。
            return await decode_peer.generate.remote(
                # D 仍收到同一串 prompt token，由 Connector 和引擎决定如何使用已交接的 KV。
                prompt_ids,
                # 复制原采样设置给 D。用户指定的生成长度、EOS 行为等在这里恢复为用户的配置。
                dict(sampling_params),
                # 同一个原请求号加 _D，标识引擎侧的 decode 请求。
                f"{request_id}_D",
                # 把原始媒体、预处理参数和优先级继续交给 D，与 P 收到的请求内容对应。
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                priority=priority,
                # D 收到的是根据 P 的结果构建的 KV 交接参数，选中的 server_id 和 R1 留在 P 的路由流程中。
                kv_transfer_params=decode_kv_params,
                # 将同一 session_id 传下去。D 的生成结果经由这个 return 回到 P 的调用方。
                session_id=session_id,
            )
        # P 中止、D 返回、引擎报错，或派发协程在这段 try 内被取消，都会进入 finally。
        finally:
            # 把 D 的标识、原路由键 S 和本次 R1 交回适配器，等待 release RPC 完成。
            # 若本地正在等待 D 时被取消，也按这条 finally 归还。此时远端 D 可能仍在运行。
            await self._release_pd_decode_peer(decode_peer_id, effective_routing_key, reservation_id=reservation_id)

    # R1222 涉及两份状态。引擎操作真实 KV，路由器另外保存“哪些输入前缀可能在某个 D 上”的估计。
    async def _clear_pd_router_cache(self) -> None:
        # 只有还在为新请求选 D 的插件才需要清理这些估计。默认轮询和已回退的 P 直接跳过。
        if self._pd_router is None or self._pd_router_kind != "configured":
            return
        try:
            # 跨仓进入 PDDecodeRouter.clear_sticky_cache()，它会调用策略提供的 reset()。
            # CacheAwareDecodeSelector 清掉前缀树，保留在途计数。
            # SessionStickyDecodeSelector 按会话和候选做哈希，reset() 保留在途账目。
            await self._pd_router.clear_sticky_cache.remote()
        # 这里只捕获清理路由状态的 RPC 异常。引擎操作在调用本函数之前执行，自身的异常仍由上层收到。
        except Exception as exc:
            # Stop new acquisitions, but keep the handle for outstanding releases.
            # 切换当前 P 的 kind，保留 _pd_router 句柄。新申请走轮询，已经拿到预留的请求还能尝试向原路由器归还。
            self._pd_router_kind = "round_robin(fallback)"
            # 记录这次清理失败的原因，然后正常返回。调用方可以完成此前已经成功的引擎状态切换。
            logger.warning("PD decode router cache clear failed (%s). Switching this P to round-robin.", exc)

    @RLInsightLogger.trace_state_decorator(
        "wake_up", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def wake_up(self, tags: list[str] | None = None):
        if self.node_rank != 0:
            return

        if self.rollout_mode == RolloutMode.HYBRID:
            # engine.wake_up() broadcasts via the DP coordinator to ALL EngineCore
            # processes across all DP shards (unlike collective_rpc which only reaches
            # TP workers within a single shard).
            # HYBRID 优先使用调用方的 tags。这里完成唤醒，前缀缓存的重置已移到两个成功分支的共同出口。
            await self.engine.wake_up(tags=tags or self._get_wake_up_tags())
        elif self.rollout_mode == RolloutMode.COLOCATED:
            # Directly call engine to wake up without sync weights.
            await self.engine.wake_up(tags=self._get_wake_up_tags())
        # standalone 跳过引擎唤醒，在下面直接返回，也就没有本次缓存失效需要通知路由器。
        else:
            logger.info("skip wake_up in standalone mode")
            return
        # HYBRID、COLOCATED 两个唤醒分支共用这一次引擎前缀缓存重置。执行失败会在这里抛出。
        await self._reset_prefix_cache()
        # 能执行到这里，就说明引擎已唤醒并重置缓存。R1222 因此可以去掉旧版 PR 反复赋值的 cache_invalidated。
        await self._clear_pd_router_cache()

    @RLInsightLogger.trace_state_decorator(
        "sleep", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def sleep(self):
        if self.node_rank != 0 or not self.config.free_cache_engine:
            return

        if self.rollout_mode == RolloutMode.HYBRID:
            await self._sleep_hybrid()
        elif self.rollout_mode == RolloutMode.COLOCATED:
            # A colocated teacher or reward server can wake without an actor weight upload.
            await self._engine_sleep(level=1)
        # standalone 直接返回。前面的非主 rank 和禁止释放缓存分支也已提前返回。
        else:
            logger.info("skip sleep in standalone mode")
            return
        # 实际执行了休眠且成功返回，才通知路由器。若引擎休眠抛错，异常会直接传给调用方。
        await self._clear_pd_router_cache()

    async def _engine_sleep(self, level: int):
        # Sleep discards the KV cache and, by default, resets the KV connector, which for a shared store
        # (e.g. MooncakeStoreConnector) deletes entries other replicas still use. Under "salt" that is never
        # needed: unchanged weights keep the current salt, and new weights get a new one.
        if self.config.external_kv_cache_invalidation == "salt":
            if "reset_connector" in inspect.signature(self.engine.sleep).parameters:
                await self.engine.sleep(level=level, reset_connector=False)
                return
            logger.warning(
                "external_kv_cache_invalidation='salt': this vLLM's sleep() cannot keep the KV connector's cache "
                "(needs vllm-project/vllm#57810), so the external KV store is reset on sleep."
            )
        await self.engine.sleep(level=level)

    async def _reset_prefix_cache(self):
        # Under "reset", reset_connector=True also drops any attached external KV store
        # (e.g. MooncakeStoreConnector) whose entries were computed against the previous
        # weights; with no connector it is a no-op success. Under "salt" those entries
        # are unreachable through their old salt, so the store, which other replicas may
        # still be reading and writing, is left intact.
        await self.engine.reset_prefix_cache(reset_connector=self.config.external_kv_cache_invalidation == "reset")

    @RLInsightLogger.trace_state_decorator(
        "clear_kv_cache", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def clear_kv_cache(self):
        if self.node_rank == 0:
            await self._reset_prefix_cache()

            await self.engine.reset_mm_cache()
            await self.engine.reset_encoder_cache()
            # 显式 clear_kv_cache() 同样先完成引擎的前缀、多模态和编码器缓存清理，再通知路由器丢掉旧估计。
            await self._clear_pd_router_cache()

    @RLInsightLogger.trace_state_decorator(
        "release_kv_cache", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def release_kv_cache(self):
        """Free the kv_cache pool for the duration of a weight sync."""
        # TODO: use the real release_kv_cache() method after vllm supports it (vllm#44890/46438)
        if self.node_rank != 0 or not self.config.free_cache_engine:
            return
        if self.rollout_mode == RolloutMode.COLOCATED:
            return
        # This sync path never re-sends LoRA adapters, so keep adapter-mode weights even with lora.resync_base.
        await self._engine_sleep(level=1 if self.lora_as_adapter else self._resolve_sleep_level())
        await self.engine.wake_up(tags=["weights"])

    @RLInsightLogger.trace_state_decorator(
        "resume_kv_cache", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def resume_kv_cache(self):
        """Restore kv_cache GPU memory after a weight sync. Counterpart to release_kv_cache()."""
        if self.node_rank != 0 or not self.config.free_cache_engine:
            return
        if self.rollout_mode == RolloutMode.COLOCATED:
            return
        await self.engine.wake_up(tags=["kv_cache"])
        await self._reset_prefix_cache()

    async def snapshot(self) -> dict[str, Any]:
        """Return live KV-cache and scheduler queue observations.

        Values come from vLLM's PrometheusStatLogger gauges so callers can
        route or admit traffic without scraping the HTTP metrics endpoint.

        PD disaggregation is not supported: prefill and decode engines keep
        independent KV pools and schedulers, so one engine's gauges are not a
        replica snapshot.

        Only node rank 0 owns AsyncLLM. Other actors in a multi-node replica
        run vLLM headless and have no engine to observe.
        """
        # TODO: aggregate prefill + decode KV/scheduler stats for PD replicas.
        if self._disaggregation_role != "null":
            raise NotImplementedError("vLLMHttpServer.snapshot() does not support PD disaggregation")
        # Match abort_all_requests: headless actors must fail before touching self.engine.
        if self.node_rank != 0 or not hasattr(self, "engine"):
            raise RuntimeError(
                "vLLMHttpServer.snapshot() requires the node-rank-0 AsyncLLM; "
                f"node_rank={self.node_rank} actors run headless and have no engine."
            )
        prometheus_logger = self._prometheus_logger
        kv_cache_usage = self._prometheus_values(
            prometheus_logger.gauge_kv_cache_usage,
            "vllm:kv_cache_usage_perc",
        )
        if not kv_cache_usage:
            raise RuntimeError("vLLM KV-cache gauges are unavailable")
        return {
            "kv_cache_usage": max(kv_cache_usage),
            "num_waiting_requests": int(
                sum(
                    self._prometheus_values(
                        prometheus_logger.gauge_scheduler_waiting,
                        "vllm:num_requests_waiting",
                    )
                )
            ),
            "num_running_requests": int(
                sum(
                    self._prometheus_values(
                        prometheus_logger.gauge_scheduler_running,
                        "vllm:num_requests_running",
                    )
                )
            ),
        }

    @staticmethod
    def _prometheus_values(metrics_by_engine: dict[int, Any], sample_name: str) -> list[float]:
        return [
            float(sample.value)
            for metric in metrics_by_engine.values()
            for family in metric.collect()
            for sample in family.samples
            if sample.name == sample_name
        ]

    @property
    def _prometheus_logger(self) -> PrometheusStatLogger:
        # vLLM has moved PrometheusStatLogger between logger_manager attributes.
        logger_manager = self.engine.logger_manager
        if logger_manager is None:
            raise RuntimeError("Metrics monitoring requires disable_log_stats=False, but it is currently True.")

        prometheus_logger = getattr(logger_manager, "prometheus_logger", None)
        if isinstance(prometheus_logger, PrometheusStatLogger):
            return prometheus_logger

        for stat_logger in getattr(logger_manager, "stat_loggers", []):
            if isinstance(stat_logger, PrometheusStatLogger):
                return stat_logger

        raise RuntimeError("Unable to locate vLLM PrometheusStatLogger on logger_manager.")

    def _should_profile(self) -> bool:
        """Whether this replica drives the engine profiler."""
        return (
            self.profiler_controller.check_enable()
            and self.profiler_controller.check_this_rank()
            and self.profiler_controller.is_discrete_mode()
        )

    async def start_profile(self, **kwargs):
        if self.node_rank != 0:
            return
        if self._should_profile():
            await self.engine.start_profile(**kwargs)

    async def stop_profile(self):
        if self.node_rank != 0:
            return
        if self._should_profile():
            await self.engine.stop_profile()
            # Relocate the engine's traces into save_path (when relocate_results is set) so the
            # training worker's single end-of-run upload of the whole save_path picks them up. The
            # rollout engine does not run the finish command itself: it shares save_path with the
            # colocated training worker, so uploading here too would send the same directory twice.
            relocate_rollout_traces(
                self.profiler_controller.config,
                self.replica_rank,
                self.replica_world_size,
                self.profiler_keep_global_ranks,
            )

    async def set_global_steps(self, global_steps: int):
        """Set the global steps of the model weights."""
        self.global_steps = global_steps

    async def wait_for_requests_to_drain(self):
        await self.engine.wait_for_requests_to_drain()

    async def abort_all_requests(
        self,
        reset_prefix_cache: bool = True,
        reject_request: bool = False,
        abort_only: bool = False,
    ) -> dict[str, Any]:
        """Abort in-flight requests, optionally pausing the replica.

        The default closes admission, aborts in-flight work, and optionally
        clears caches. The engine remains paused after this call — use
        resume_generation() to accept new requests (e.g. before validation).

        abort_only=True only cancels current engine requests. Admission stays
        open and caches are left untouched. reset_prefix_cache and
        reject_request apply only when abort_only is False. Use abort_request()
        for a single id.

        Args:
            reset_prefix_cache: Clear the prefix/mm caches along with the pause.
            reject_request: Fail requests that arrive while the gate is closed
                instead of parking them. Pass True when this server is leaving
                the load balancer with no resume_generation coming soon (a hybrid
                replica handed back to training); parked requests would otherwise
                wait until the replica returns to rotation. The flag is re-declared
                by every pause and cleared by the matching resume, so a subsequent
                plain pause (e.g. the one inside a weight sync) restores parking.
            abort_only: Cancel in-flight requests and leave admission open.
                reset_prefix_cache and reject_request are ignored.

        Returns:
            dict[str, Any]: Dictionary containing:
                - aborted_count: Number of requests aborted
                - request_ids: List of aborted request IDs. Parallel-sampling
                  parent ids are aborted so their bookkeeping is released, and
                  are not included in the count.
        """
        # Only node rank 0 owns AsyncLLM/self.engine. The remaining actors in a
        # multi-node replica run vLLM's headless entry point, so there is no
        # engine object to abort through on those actors.
        if self.node_rank != 0:
            return {"aborted_count": 0, "request_ids": []}

        if abort_only:
            processor = self.engine.output_processor
            # request_states holds in-flight requests. For sampling n>1 those are
            # child ids; the ParentRequest lives in parent_requests under the parent
            # id and is not a request_states key. engine.abort pops that entry only
            # when the parent id is passed. Children come first: aborting the parent
            # id first recursively aborts children, and this call has already
            # detached them from external_req_ids, so the recursive remove throws.
            request_ids = list(processor.request_states)
            parent_ids = [
                parent_id for parent_id in processor.parent_requests if parent_id not in processor.request_states
            ]
            await self.engine.abort([*request_ids, *parent_ids], internal=True)
            return {"aborted_count": len(request_ids), "request_ids": request_ids}

        try:
            # Close the gate first, then let admissions already past it land, so the pause
            # below actually covers them. Closing the gate and declaring how late arrivals
            # are handled happen together, so no request can observe one without the other.
            self._submission_paused = True
            self._rejecting = reject_request
            self._resume_event.clear()
            deadline = time.monotonic() + _GATE_BARRIER_TIMEOUT_S
            while self._admitting > 0:
                if time.monotonic() > deadline:
                    if self.config.external_kv_cache_invalidation == "salt":
                        # A straggler would run on the new weights under its old salt and write
                        # into the kept KV store, so do not proceed with the weight update.
                        raise RuntimeError(
                            f"Submission gate barrier timed out with {self._admitting} admission(s) in flight"
                        )
                    logger.warning(
                        "Submission gate barrier timed out with %d admission(s) in flight, proceeding",
                        self._admitting,
                    )
                    break
                await asyncio.sleep(0.01)

            # Snapshot request IDs before pausing for reporting
            request_ids = list(self.engine.output_processor.request_states.keys())

            # pause_generation in abort mode will:
            # 1. Set engine to paused state (new requests are accepted but not scheduled)
            # 2. Abort all in-flight requests
            # 3. Wait for requests to drain
            # 4. Clear prefix and mm caches if clear_cache=True.
            #    EngineCore._reset_caches defaults reset_connector=True
            #    on this path, so any attached external KV store (e.g.
            #    MooncakeStoreConnector) is invalidated along with the
            #    local prefix cache — RL-correct hard-reset at every
            #    weight update boundary. pause_generation cannot keep the
            #    connector, so "salt" pauses without clearing and then
            #    clears only the local caches via clear_kv_cache().
            reset_connector = self.config.external_kv_cache_invalidation == "reset"
            clear_cache = reset_prefix_cache and reset_connector
            if _VLLM_VERSION >= version.parse("0.32.0"):
                await self.engine.pause_generation(mode="abort", clear_cache=clear_cache)
            else:
                await self.engine.pause_generation(
                    wait_for_inflight_requests=False,
                    clear_cache=clear_cache,
                )
            if reset_prefix_cache and not reset_connector:
                await self.clear_kv_cache()

            logger.info(f"Aborted {len(request_ids)} requests: {request_ids}")
            return {"aborted_count": len(request_ids), "request_ids": request_ids}

        except Exception:
            # Weight updates must not proceed unless every in-flight request was
            # actually aborted and the old-weight caches were cleared.
            logger.exception("Error aborting requests")
            raise

    async def resume_engine_generation(self):
        """Resume the DP engines while request admission remains closed."""
        if self.node_rank == 0:
            await self.engine.resume_generation()

    async def open_submission_gate(self):
        """Admit requests after the replica has finished resuming its engines."""
        self._rejecting = False
        self._submission_paused = False
        self._resume_event.set()

    async def resume_generation(self):
        """Resume generation after abort_all_requests (pause_generation)."""
        await self.resume_engine_generation()
        await self.open_submission_gate()

    async def _park_until_admitted(self, request_id: str) -> Optional[TokenOutput]:
        """Wait out a closed gate, or fail the request when the gate rejects late arrivals.

        Returns None once the request is admitted, or an aborted TokenOutput that tells the
        client to re-route. Rejection is checked before waiting, so a rejecting gate never
        parks anyone and the request never reaches the engine.
        """
        while self._submission_paused:
            if self._rejecting:
                logger.debug("rejecting request %s: server left rotation behind a closed gate", request_id)
                return TokenOutput(
                    token_ids=[],
                    log_probs=None,
                    routed_experts=None,
                    stop_reason="aborted",
                    extra_fields={"global_steps": self.global_steps},
                )
            logger.debug("parking request %s until weight sync completes", request_id)
            await self._resume_event.wait()
        # No await between the final gate check and the bump: on the actor's single event loop
        # that keeps "gate closed and _admitting == 0" from being observed mid-admission.
        self._admitting += 1
        return None

    async def _generate_admitted(
        self,
        prompt: Any,
        sampling_params: SamplingParams,
        request_id: str,
        lora_request: Optional[LoRARequest],
        priority: int,
        data_parallel_rank: Optional[int] = None,
    ) -> Optional[RequestOutput]:
        """Run one admitted request to completion and return its final RequestOutput.

        The caller has already bumped ``_admitting`` in ``_park_until_admitted``; this method drops
        it exactly once, as soon as the request is guaranteed to be covered by a later
        ``pause_generation()``. That is when ``AsyncLLM.add_request()`` returns: the request is
        then registered in the output processor and has been sent to EngineCore over the same
        ordered input socket that ``pause_scheduler`` travels on.

        Releasing the barrier only on the first yielded token (the previous behaviour, via
        ``AsyncLLM.generate()``) made it wait for the request to be *scheduled and prefilled*.
        With ``len(batch) > max_num_seqs`` most requests sit in the scheduler's WAITING queue for
        seconds, and ``abort_all_requests()`` could not pause the engine until every one of them
        had been scheduled -- a 5-15s stall per weight sync on TPU GRPO runs.
        """
        final_res: Optional[RequestOutput] = None
        queue = None
        admitted = False
        try:
            queue = await self.engine.add_request(
                request_id,
                prompt,
                sampling_params,
                lora_request=lora_request,
                priority=priority,
                data_parallel_rank=data_parallel_rank,
            )
            # Landed in the engine: a pause from here on covers this request.
            admitted = True
            self._admitting -= 1

            # Drain the per-request collector exactly as AsyncLLM.generate() does.
            finished = False
            while not finished:
                output = queue.get_nowait() or await queue.get()
                finished = output.finished
                if output is STREAM_FINISHED:
                    continue
                final_res = output
        except (asyncio.CancelledError, Exception) as e:
            # Client disconnected or the request failed mid-flight: drop it from the engine like
            # AsyncLLM.generate() does, so no orphaned request is left in the scheduler. The collector
            # holds vLLM's internal request id, which may differ from the caller's request_id.
            if queue is not None and not isinstance(e, EngineDeadError):
                try:
                    await self.engine.abort(queue.request_id, internal=True)
                except Exception:
                    logger.debug("failed to abort request %s after %s", request_id, type(e).__name__, exc_info=True)
            raise
        finally:
            if not admitted:
                self._admitting -= 1
            if queue is not None:
                queue.close()
        return final_res

    async def abort_request(self, request_id: str, reset_prefix_cache: bool = True) -> dict[str, Any]:
        """Abort a specific generation request.

        Args:
            request_id: The ID of the request to abort.

        Returns:
            dict[str, Any]: Dictionary containing abort result.
        """
        if self.node_rank != 0:
            return {"aborted": False, "request_id": request_id}

        try:
            request_states = self.engine.output_processor.request_states
            req_state = request_states.get(request_id)

            if req_state is None:
                return {"aborted": False, "error": f"Request {request_id} not found"}

            # Create abort output and put it to the queue
            from vllm.v1.engine import FinishReason

            request_output = req_state.make_request_output(
                [], pooling_output=None, finish_reason=FinishReason.ABORT, stop_reason=None
            )
            req_state.queue.put(request_output)

            # Abort in output processor and engine core
            self.engine.output_processor.abort_requests([request_id])
            await self.engine.engine_core.abort_requests_async([request_id])

            # Try to reset prefix cache to ensure clean state
            if reset_prefix_cache:
                await self.clear_kv_cache()
                logger.info(f"Prefix cache reset after abort request {request_id}")

            logger.info(f"Aborted request: {request_id}")
            return {"aborted": True, "request_id": request_id}

        except Exception as e:
            logger.error(f"Error aborting request {request_id}: {e}")
            return {"aborted": False, "request_id": request_id, "error": str(e)}

    # -----------------------------------------------------------------------
    # Hook methods for subclass overrides
    # -----------------------------------------------------------------------

    def _init_config(self, config):
        """Initialise config. Override when a specific dataclass_type is needed."""
        return omega_conf_to_dataclass(config)

    def _init_model_config(self, model_config):
        """Initialise model_config. Override when a specific dataclass_type is needed."""
        return omega_conf_to_dataclass(model_config, dataclass_type=HFModelConfig)

    def _validate_configs(self) -> None:
        """Validate config/model_config after initialisation."""
        max_position_embeddings = get_max_position_embeddings(self.model_config.hf_config)
        if self.config.max_model_len is None:
            self.config.max_model_len = max_position_embeddings
        else:
            if self.config.max_model_len > max_position_embeddings:
                raise ValueError(
                    f"max_model_len ({self.config.max_model_len}) should be less than or equal to "
                    f"max_position_embeddings ({max_position_embeddings})"
                )

        if not self.config.enable_chunked_prefill and self.config.max_num_batched_tokens < self.config.max_model_len:
            logger.warning(
                "enable_chunked_prefill=False requires max_num_batched_tokens >= max_model_len "
                f"({self.config.max_model_len}); raising max_num_batched_tokens from "
                f"{self.config.max_num_batched_tokens} to {self.config.max_model_len}."
            )
            self.config.max_num_batched_tokens = self.config.max_model_len

    def _post_init(self, cuda_visible_devices: str) -> None:
        """Called at the end of __init__. Default logs server metadata."""
        logger.info(
            f"{self.__class__.__name__}, replica_rank: {self.replica_rank}, node_rank: {self.node_rank}, "
            f"{get_visible_devices_keyword()}: {cuda_visible_devices}, "
            f"master_address: {self._master_address}, master_port: {self._master_port}, "
            f"data_parallel_rpc_port: {self._dp_rpc_port}, data_parallel_master_port: {self._dp_master_port}"
        )

    def _get_engine_kwargs_key(self) -> str:
        """Return the key under config.engine_kwargs for this engine (e.g. 'vllm')."""
        return "vllm"

    def _preprocess_engine_kwargs(self, engine_kwargs: dict) -> None:
        """Mutate engine_kwargs in-place before the CLI args dict is built."""
        managed = [key for key in engine_kwargs if key.replace("-", "_") in _VERL_MANAGED_VLLM_ARGS]
        if managed:
            raise ValueError(
                "rollout.engine_kwargs.vllm may not set args that verl derives from its config: "
                + "; ".join(f"{key} (set {_VERL_MANAGED_VLLM_ARGS[key.replace('-', '_')]})" for key in managed)
            )
        if _VLLM_VERSION >= version.parse("0.27.1") and is_torch_npu_available(check_device=False):
            # Ascend RL defaults disable NZ weights for sleep/wake and weight updates.
            additional_config = dict(engine_kwargs.get("additional_config") or {})
            rl_config = dict(additional_config.get("rl_config") or {})
            rl_config.setdefault("enabled", True)
            additional_config["rl_config"] = rl_config
            engine_kwargs["additional_config"] = additional_config

        if _VLLM_VERSION < version.parse("0.22.0"):
            # Work around multimodal processor cache desync across pause/resume.
            # See: https://github.com/vllm-project/vllm/pull/43001/
            engine_kwargs.setdefault("mm_processor_cache_gb", 0)

        from verl.checkpoint_engine.vllm_weight_transfer import resolve_vllm_weight_transfer_backend

        checkpoint_config = getattr(self.config, "checkpoint_engine", None)
        wt_backend = resolve_vllm_weight_transfer_backend(
            getattr(checkpoint_config, "backend", None),
            engine_kwargs,
            allow_delta_sharded=getattr(self, "rollout_mode", None) == RolloutMode.HYBRID,
        )
        if wt_backend is not None:
            existing_wtc = dict(engine_kwargs.get("weight_transfer_config") or {})
            existing_wtc["backend"] = wt_backend
            engine_kwargs["weight_transfer_config"] = existing_wtc
            if wt_backend == "ipc":
                # CUDA IPC handles (reduce_tensor tuples) require pickle fallback on vLLM's ZMQ RPC.
                os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
            if wt_backend == "sharded_rdt":
                exec_backend = engine_kwargs.get("distributed_executor_backend")
                if exec_backend not in {None, "ray"}:
                    raise ValueError(
                        f"weight_transfer_config backend='sharded_rdt' requires distributed_executor_backend='ray'; "
                        f"got {exec_backend!r}"
                    )
                engine_kwargs["distributed_executor_backend"] = "ray"

        if getattr(checkpoint_config, "backend", None) == "sharded_nixl":
            if engine_kwargs.get("enable_eplb", False) or engine_kwargs.get("enable-eplb", False):
                raise NotImplementedError("sharded_nixl with vLLM does not support EPLB")

        lora_enabled = getattr(self, "lora_as_adapter", False) or bool(engine_kwargs.get("enable_lora"))
        if (
            not is_torch_npu_available(check_device=False)
            and wt_backend != "sharded_rdt"
            and not engine_kwargs.get("quantization")
            and not lora_enabled
        ):
            # refits update the weights in place (direct reload); sharded_rdt, LoRA, and online quant use layerwise
            os.environ.setdefault("VLLM_RELOAD_MODE", "direct")

    def _get_override_generation_config(self) -> dict:
        """Return the override_generation_config dict."""
        # Override default generation config from hugging face model config,
        # user can still override them by passing kwargs in each request.
        return dict(
            temperature=self.config.temperature,
            top_k=self.config.top_k,
            top_p=self.config.top_p,
            repetition_penalty=1.0,
            max_new_tokens=self.config.response_length,
        )

    def _apply_quantization(self) -> dict:
        """hf_overrides for a rollout quantization set in the rollout config.

        Models shipping their own ``quantization_config`` need nothing here; either way the
        workers install the refit patches from the resulting vLLM ``quant_config``.
        """
        quantization = self.config.quantization
        if not quantization.enabled:
            return {}

        # The trainer quantizes every refit to this config; vLLM picks the method up from hf_overrides.
        quantization_config = quantization.build_quantization_config(self.model_config.local_path)
        default_format = quantization_config.get("format")
        if get_platform().device_name == "npu" and default_format != "mixed-precision":
            groups = quantization_config["config_groups"].values()
            if any((group.get("format") or default_format) == "mxfp8-quantized" for group in groups):
                # vLLM-Ascend reads MXFP8 input activations under a mixed-precision top-level format.
                # Keep the original format of groups that inherited it from the config file.
                for group in groups:
                    if group.get("format") is None and default_format is not None:
                        group["format"] = default_format
                quantization_config["format"] = "mixed-precision"
        logger.info(f"Rollout compressed-tensors quantization_config: {quantization_config}")
        return {"quantization_config": quantization_config}

    def _get_worker_extension_cls(self) -> str:
        """Return the fully-qualified colocate worker extension class name."""
        return "verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension"

    def _get_cli_modules(self) -> list:
        """Return the list of CLI command modules used for argument parsing."""
        return [vllm.entrypoints.cli.serve]

    def _get_cli_description(self) -> str:
        """Return the description string for the CLI argument parser."""
        return "vLLM CLI"

    def _get_wake_up_tags(self) -> list[str]:
        """Return the tags passed to engine.wake_up(). Default includes kv_cache."""
        return ["kv_cache", "weights"]

    def _resolve_sleep_level(self) -> int:
        """Deepest sleep level whose discarded state a subsequent weight sync can restore.

        MTP drafter-only weights are initialized by vLLM and are not guaranteed
        to be restored by actor weight sync after level 2 sleep discards them.
        LoRA normally updates only adapter weights, so it requires level 1.
        With resync_base, hybrid mode restores discarded base weights on every
        update and can use level 2. vllm-ascend < 0.30.0 requires level 1 to
        avoid EP precision issues.
        """
        mtp_config = getattr(self.config, "mtp", None)
        mtp_rollout_enabled = (
            mtp_config is not None
            and getattr(mtp_config, "enable", False)
            and getattr(mtp_config, "enable_rollout", False)
        )
        checkpoint_backend = getattr(getattr(self.config, "checkpoint_engine", None), "backend", None)
        engine_kwargs = (
            self.config.get("engine_kwargs", {})
            if hasattr(self.config, "get")
            else getattr(self.config, "engine_kwargs", None)
        ) or {}
        vllm_engine_kwargs = engine_kwargs.get(self._get_engine_kwargs_key(), {}) or {}
        wtc = vllm_engine_kwargs.get("weight_transfer_config")
        sparse_update = checkpoint_backend == "vllm_sparse_nccl" or (
            isinstance(wtc, Mapping) and wtc.get("backend") == "sparse_nccl"
        )
        if mtp_rollout_enabled or sparse_update:
            return 1
        if _VLLM_VERSION < version.parse("0.30.0") and is_torch_npu_available(check_device=False):
            return 1
        if self.lora_as_adapter:
            return 2 if self.model_config.lora.get("resync_base", False) else 1
        return 2

    def _preprocess_sampling_params(self, sampling_params: dict[str, Any]) -> None:
        """Mutate a request's sampling_params in-place after defaults are filled.

        Runs before SamplingParams is built and before the request is admitted, so an
        exception fails the request without touching the admission gate.
        """

    def _postprocess_output(
        self, output: TokenOutput, final_res: RequestOutput, sampling_params: SamplingParams
    ) -> TokenOutput:
        """Return the output of a request that reached the engine, including aborted ones.

        Runs after the admission counter is released, so an exception fails only this
        request. Requests rejected at the admission gate never reach this hook.
        """
        return output

    async def _sleep_hybrid(self):
        """Sleep before the hybrid trainer restores weights and adapters.

        Uses engine.sleep() instead of engine.collective_rpc("sleep") to ensure
        that sleep is properly propagated to all data-parallel worker processes.
        collective_rpc only reaches the TP workers within a single DP shard,
        leaving other DP shards' weights unreleased, which causes OOM during
        FSDP training backward when DP > 1.
        """
        await self._engine_sleep(level=self._resolve_sleep_level())
        await self.engine.reset_encoder_cache()


class vLLMReplica(RolloutReplica):
    def __init__(
        self,
        replica_rank: int,
        config: RolloutConfig,
        model_config: HFModelConfig,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
        is_teacher_model: bool = False,
        name_suffix: str = "",
    ):
        super().__init__(
            replica_rank, config, model_config, gpus_per_node, is_reward_model, is_teacher_model, name_suffix
        )
        self.server_class = ray.remote(vLLMHttpServer)

    def _get_server_env_vars(self, node_ids: list[str]) -> dict[str, str]:
        """Environment variables of this replica's server actors (one per node, ``node_ids`` in node-rank order).

        Platforms whose engine needs per-replica settings (e.g. the device topology of the replica's hosts) can
        override this instead of ``launch_servers``.
        """
        return {
            **{var: "1" for var in get_platform().ray_noset_envvars()},
            **get_platform().rollout_env_vars(),
        }

    async def launch_servers(self):
        """Launch http server in each node."""
        assert len(self.workers) == self.world_size, (
            f"worker number {len(self.workers)} not equal to world size {self.world_size}"
        )

        # get (node_id, accelerator ids) of all workers; a worker that holds no accelerator has no ids
        worker_infos = await asyncio.gather(
            *[
                worker.__ray_call__.remote(
                    lambda self: (
                        ray.get_runtime_context().get_node_id(),
                        ray.get_runtime_context().get_accelerator_ids().get(get_resource_name(), []),
                    )
                )
                for worker in self.workers
            ]
        )
        worker_accelerator_ids = [worker_info[1] for worker_info in worker_infos]
        worker_node_ids = [worker_info[0] for worker_info in worker_infos]

        # create server actor in each node with node affinity and cuda visible devices
        nnodes, gpus_per_replica_node = self.nnodes, self.gpus_per_replica_node
        env_vars = self._get_server_env_vars(worker_node_ids[::gpus_per_replica_node])
        placement_group = None
        vllm_ek = (self.config.get("engine_kwargs", {}) or {}).get("vllm", {}) or {}
        checkpoint_backend = getattr(getattr(self.config, "checkpoint_engine", None), "backend", None)
        wtc_backend = (vllm_ek.get("weight_transfer_config") or {}).get("backend")
        if checkpoint_backend == "vllm_ipc" or wtc_backend == "ipc":
            # CUDA IPC handles (reduce_tensor tuples) require pickle fallback on vLLM's ZMQ RPC.
            env_vars = {**env_vars, "VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}
        if checkpoint_backend == "vllm_nccl_m2n" or wtc_backend == "nccl_m2n":
            # ncclDevCommCreate (NCCL Device API used by nccl_m2n) requires cuMem enabled.
            env_vars = {**env_vars, "NCCL_CUMEM_ENABLE": "1"}
        uses_ray_executor = (
            checkpoint_backend == "vllm_sharded_rdt"
            or wtc_backend == "sharded_rdt"
            or vllm_ek.get("distributed_executor_backend") == "ray"
        )
        pgs = getattr(self.resource_pool, "pgs", None) if self.resource_pool is not None else None
        if uses_ray_executor and pgs and len(pgs) == 1:
            placement_group = pgs[0]
            start_idx = int(getattr(self.resource_pool, "start_bundle_index", 0))
            bundle_indices = list(range(start_idx, start_idx + self.world_size))
            max_colocate = max(int(getattr(self.resource_pool, "max_colocate_count", 2)), 2)
            env_vars = {
                **env_vars,
                "VLLM_RAY_BUNDLE_INDICES": ",".join(str(i) for i in bundle_indices),
                "VLLM_RAY_PER_WORKER_GPUS": str(round(1.0 / max_colocate, 4)),
            }
        for node_rank in range(nnodes):
            workers = self.workers[node_rank * gpus_per_replica_node : (node_rank + 1) * gpus_per_replica_node]
            node_cuda_visible_devices = get_node_visible_devices(
                worker_accelerator_ids[node_rank * gpus_per_replica_node : (node_rank + 1) * gpus_per_replica_node]
            )
            node_id = worker_node_ids[node_rank * gpus_per_replica_node]
            prefix = self._get_server_name_prefix()
            if self.is_reward_model:
                name = f"{prefix}server_reward_{self.replica_rank}_{node_rank}{self.name_suffix}"
            elif self.is_teacher_model:
                name = f"{prefix}server_teacher_{self.replica_rank}_{node_rank}{self.name_suffix}"
            else:
                name = f"{prefix}server_{self.replica_rank}_{node_rank}{self.name_suffix}"
            server = self.server_class.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_id,
                    soft=False,
                ),
                runtime_env={"env_vars": env_vars},
                name=name,
                max_concurrency=self.config.ray_actor_max_concurrency,
            ).remote(
                config=self.config,
                model_config=self.model_config,
                rollout_mode=self.rollout_mode,
                workers=workers,
                replica_rank=self.replica_rank,
                node_rank=node_rank,
                gpus_per_node=gpus_per_replica_node,
                nnodes=nnodes,
                cuda_visible_devices=node_cuda_visible_devices,
                placement_group=placement_group,
            )
            self.servers.append(server)

        # launch http server in each node
        master_address, master_port, dp_rpc_port = await self.servers[0].get_master_address.remote()
        await asyncio.gather(
            *[
                server.launch_server.remote(
                    master_address=master_address, master_port=master_port, dp_rpc_port=dp_rpc_port
                )
                for server in self.servers
            ]
        )

        # get http server address from first server
        server_address, server_port = await self.servers[0].get_server_address.remote()
        self._server_handle = self.servers[0]
        self._server_address = (
            f"[{server_address}]:{server_port}"
            if is_valid_ipv6_address(server_address)
            else f"{server_address}:{server_port}"
        )

    async def sleep(self):
        """Sleep each rollout server."""
        # Drain DP engines for safe sleep.
        await self.servers[0].wait_for_requests_to_drain.remote()
        await asyncio.gather(*[server.sleep.remote() for server in self.servers])

    async def abort_all_requests(
        self,
        reject_request: bool = False,
        reset_prefix_cache: bool = True,
        abort_only: bool = False,
    ) -> dict[str, Any]:
        """Abort in-flight requests on every server.

        abort_only=False (default) also closes admission. See
        vLLMHttpServer.abort_all_requests(). reset_prefix_cache and
        reject_request apply only when abort_only is False.
        """
        results = await asyncio.gather(
            *[
                server.abort_all_requests.remote(
                    reject_request=reject_request,
                    reset_prefix_cache=reset_prefix_cache,
                    abort_only=abort_only,
                )
                for server in self.servers
            ]
        )

        total_aborted = sum(r.get("aborted_count", 0) for r in results)
        all_request_ids = []
        for r in results:
            all_request_ids.extend(r.get("request_ids", []))

        return {
            "aborted_count": total_aborted,
            "request_ids": all_request_ids,
            "server_results": results,
        }

    async def resume_generation(self):
        """Resume the DP engines before admitting requests on any server."""
        # KV-cache wake-up may already have resumed scheduling. Keep admission
        # closed during this resume too: new requests could otherwise start a
        # DP wave while only some ranks are still in the resume collective.
        await self.servers[0].resume_engine_generation.remote()
        await asyncio.gather(*[server.open_submission_gate.remote() for server in self.servers])

    async def abort_request(self, request_id: str) -> dict[str, Any]:
        """Abort a specific request. Tries all servers since we don't know which one has it.

        Args:
            request_id: The ID of the request to abort.

        Returns:
            dict[str, Any]: Abort result.
        """
        # TODO(petersh6): we should only abort on the server that has the request.
        results = await asyncio.gather(*[server.abort_request.remote(request_id) for server in self.servers])

        for r in results:
            if r.get("aborted", False):
                return r

        return {"aborted": False, "request_id": request_id, "error": "Request not found on any server"}

    async def snapshot(self) -> dict[str, Any]:
        """Return live KV-cache and scheduler observations from the head server.

        Colocated / non-PD replicas report the head HTTP server. PD is out of
        scope: prefill and decode engines have independent KV pools.
        """
        # TODO: aggregate prefill + decode snapshots for PD replicas.
        if self.config.disaggregation.enabled:
            raise NotImplementedError("vLLMReplica.snapshot() does not support PD disaggregation")
        return await self.servers[0].snapshot.remote()

    async def release_kv_cache(self):
        # Drain all in-flight requests so that vLLM worker threads go idle
        # before we touch engine.release_kv_cache()
        await self.servers[0].wait_for_requests_to_drain.remote()
        await asyncio.gather(*[server.release_kv_cache.remote() for server in self.servers])

    # -----------------------------------------------------------------------
    # Hook methods for subclass overrides
    # -----------------------------------------------------------------------

    def get_weight_transfer_targets(self) -> list[tuple[ActorHandle, int]]:
        """Return (server_handle, world_size) pairs for native weight transfer."""
        return [(self.servers[0], self.world_size)]

    def _get_server_name_prefix(self) -> str:
        """Return the Ray actor name prefix (e.g. 'vllm_')."""
        return "vllm_"
