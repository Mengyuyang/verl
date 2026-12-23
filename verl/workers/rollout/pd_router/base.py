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

"""Common types for built-in PD decode-selection policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class DecodeCandidate:
    """A decode server exposed to a decode selector."""

    key: str
    handle: Any


class DecodePolicy(Protocol):
    """Minimal selector interface; lifecycle hooks are optional."""

    def select(self, request: dict, candidates: list[DecodeCandidate]) -> DecodeCandidate: ...
