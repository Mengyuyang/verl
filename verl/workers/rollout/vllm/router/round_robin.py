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

"""Per-prefill round-robin selection for the default path and actor failures."""

from collections.abc import Sequence
from typing import TypeVar

from .registry import register_decode_policy

_T = TypeVar("_T")


@register_decode_policy("round_robin")
class RoundRobinDecodeSelector:
    """Cycle through local peer handles or registered decode candidates in order."""

    def __init__(self) -> None:
        self._index = 0

    def select(self, request: dict, candidates: Sequence[_T]) -> _T:
        if not candidates:
            raise ValueError("no decode candidates available")
        peer = candidates[self._index % len(candidates)]
        self._index += 1
        return peer
