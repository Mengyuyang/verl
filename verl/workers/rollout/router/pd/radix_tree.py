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

"""Token-prefix radix tree used by the cache-aware policy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(eq=False)
class _RadixNode:
    text: tuple[int, ...]
    parent: _RadixNode | None
    children: dict[int, _RadixNode] = field(default_factory=dict)
    tenant_access: dict[int, int] = field(default_factory=dict)


class _TokenRadixTree:
    """Compressed, multi-tenant radix tree adapted from vLLM Router's Tree."""

    def __init__(self, num_tenants: int):
        self._epoch = 0
        self.root = _RadixNode((), None, tenant_access={tenant: 0 for tenant in range(num_tenants)})
        self.tenant_sizes = [0] * num_tenants

    @staticmethod
    def _shared_prefix_len(left: Sequence[int], right: Sequence[int]) -> int:
        return next(
            (index for index, pair in enumerate(zip(left, right, strict=False)) if pair[0] != pair[1]),
            min(len(left), len(right)),
        )

    def _next_epoch(self) -> int:
        self._epoch += 1
        return self._epoch

    def insert(self, token_ids: Sequence[int], tenant: int) -> None:
        tokens = tuple(token_ids)
        epoch = self._next_epoch()
        if not tokens:
            self.root.tenant_access[tenant] = epoch
            return

        parent = self.root
        offset = 0
        while offset < len(tokens):
            first_token = tokens[offset]
            child = parent.children.get(first_token)
            if child is None:
                segment = tokens[offset:]
                parent.children[first_token] = _RadixNode(segment, parent, tenant_access={tenant: epoch})
                self.tenant_sizes[tenant] += len(segment)
                return

            shared = self._shared_prefix_len(tokens[offset:], child.text)
            if shared < len(child.text):
                prefix = child.text[:shared]
                suffix = child.text[shared:]
                split = _RadixNode(prefix, parent, {suffix[0]: child}, dict(child.tenant_access))
                parent.children[first_token] = split
                child.text = suffix
                child.parent = split

                if tenant not in split.tenant_access:
                    split.tenant_access[tenant] = 0
                    self.tenant_sizes[tenant] += len(prefix)

                offset += shared
                if offset == len(tokens):
                    split.tenant_access[tenant] = epoch
                    return

                segment = tokens[offset:]
                split.children[segment[0]] = _RadixNode(segment, split, tenant_access={tenant: epoch})
                self.tenant_sizes[tenant] += len(segment)
                return

            if tenant not in child.tenant_access:
                child.tenant_access[tenant] = 0
                self.tenant_sizes[tenant] += len(child.text)
            offset += shared
            parent = child

        parent.tenant_access[tenant] = epoch

    def prefix_match(self, token_ids: Sequence[int]) -> tuple[int, int]:
        node = self.root
        offset = 0
        while offset < len(token_ids):
            child = node.children.get(token_ids[offset])
            if child is None:
                break
            shared = self._shared_prefix_len(token_ids[offset:], child.text)
            offset += shared
            node = child
            if shared < len(child.text):
                break
        return max(node.tenant_access, key=node.tenant_access.get), offset

    def evict_tenant_by_size(self, tenant: int, max_size: int) -> None:
        while self.tenant_sizes[tenant] > max_size:
            leaves: list[_RadixNode] = []
            stack = list(self.root.children.values())
            while stack:
                node = stack.pop()
                stack.extend(node.children.values())
                if tenant in node.tenant_access and not any(
                    tenant in child.tenant_access for child in node.children.values()
                ):
                    leaves.append(node)
            if not leaves:
                return

            leaf = min(leaves, key=lambda node: node.tenant_access[tenant])
            del leaf.tenant_access[tenant]
            self.tenant_sizes[tenant] = max(0, self.tenant_sizes[tenant] - len(leaf.text))
            if not leaf.tenant_access and not leaf.children and leaf.parent is not None:
                del leaf.parent.children[leaf.text[0]]
