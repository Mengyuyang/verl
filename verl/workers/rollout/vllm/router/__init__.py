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
"""Built-in PD decode routing package.

Adding a strategy module to this package registers its exported selector when
the package is imported. External plugins and Uni-Agent are not required.
"""

from .base import DecodeCandidate, DecodePolicy
from .cache_aware import CacheAwareDecodeSelector
from .client import (
    PDDecodeRouterClient,
    create_pd_decode_router_actor,
    create_pd_decode_router_client,
    pd_dispatch_scope,
)
from .consistent_hash import ConsistentHashDecodeSelector
from .least_load import LeastLoadDecodeSelector
from .random import RandomDecodeSelector
from .registry import discover_builtin_policies
from .rendezvous_hash import RendezvousHashDecodeSelector
from .round_robin import RoundRobinDecodeSelector
from .router import PDDecodeRouter
from .session_sticky import SessionStickyDecodeSelector

PD_DECODE_ROUTER_POLICIES = discover_builtin_policies()

__all__ = [
    "PD_DECODE_ROUTER_POLICIES",
    "PDDecodeRouter",
    "PDDecodeRouterClient",
    "CacheAwareDecodeSelector",
    "ConsistentHashDecodeSelector",
    "DecodeCandidate",
    "DecodePolicy",
    "LeastLoadDecodeSelector",
    "RandomDecodeSelector",
    "RendezvousHashDecodeSelector",
    "RoundRobinDecodeSelector",
    "SessionStickyDecodeSelector",
    "create_pd_decode_router_actor",
    "create_pd_decode_router_client",
    "discover_builtin_policies",
    "pd_dispatch_scope",
]
