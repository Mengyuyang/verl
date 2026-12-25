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
"""Rollout request routing.

The package exports the existing global routing API. The ``pd`` subpackage
handles decode peer selection within a replica.
"""

from .global_router import (
    DEFAULT_ROUTING_CACHE_SIZE,
    GlobalRequestLoadBalancer,
    RequestLoadBalancer,
    create_embedded_load_balancer,
    get_router_handle,
    load_router_config,
)

__all__ = [
    "DEFAULT_ROUTING_CACHE_SIZE",
    "GlobalRequestLoadBalancer",
    "RequestLoadBalancer",
    "create_embedded_load_balancer",
    "get_router_handle",
    "load_router_config",
]
