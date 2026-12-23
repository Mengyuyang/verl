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

"""Registry and automatic discovery for built-in PD decode policies."""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any

_SELECTORS: dict[str, type] = {}
_DISCOVERED = False
_INTERNAL_MODULES = frozenset({"base", "registry", "router", "client", "hashing", "radix_tree"})


def register_decode_policy(*names: str):
    """Register a selector class under one or more configuration policy names."""

    def decorator(selector_cls: type) -> type:
        for name in names:
            if name in _SELECTORS:
                raise RuntimeError(f"PD decode policy {name!r} is already registered")
            _SELECTORS[name] = selector_cls
        return selector_cls

    return decorator


def discover_builtin_policies() -> tuple[str, ...]:
    """Import strategy modules shipped in this package and return registered policy names."""
    global _DISCOVERED
    if _DISCOVERED:
        return tuple(sorted(_SELECTORS))

    package = importlib.import_module(__package__)
    for module in sorted(pkgutil.iter_modules(package.__path__), key=lambda item: item.name):
        if module.ispkg or module.name.startswith("_") or module.name in _INTERNAL_MODULES:
            continue
        importlib.import_module(f"{__package__}.{module.name}")
    _DISCOVERED = True
    return tuple(sorted(_SELECTORS))


def create_decode_selector(policy: str, **selector_kwargs: Any) -> Any:
    """Instantiate a registered built-in selector for ``policy``."""
    discover_builtin_policies()
    selector_cls = _SELECTORS.get(policy)
    if selector_cls is None:
        raise ValueError(
            f"Unknown PD decode router policy {policy!r}; expected one of {tuple(sorted(_SELECTORS))}"
        )
    return selector_cls(**selector_kwargs)
