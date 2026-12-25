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

"""Stable FBI and murmur hashing helpers used by hashing and sticky policies."""

from __future__ import annotations


def _murmur_hash_64a(key: bytes, seed: int = 4193360111) -> int:
    mask = (1 << 64) - 1
    multiplier = 0xC6A4A7935BD1E995
    shift = 47
    value = (seed ^ (len(key) * multiplier)) & mask
    chunk_end = len(key) - len(key) % 8
    for offset in range(0, chunk_end, 8):
        chunk = int.from_bytes(key[offset : offset + 8], "little")
        chunk = (chunk * multiplier) & mask
        chunk ^= chunk >> shift
        chunk = (chunk * multiplier) & mask
        value ^= chunk
        value = (value * multiplier) & mask
    remainder = key[chunk_end:]
    for index, byte in enumerate(remainder):
        value ^= byte << (index * 8)
    if remainder:
        value = (value * multiplier) & mask
    value ^= value >> shift
    value = (value * multiplier) & mask
    value ^= value >> shift
    return value & mask


def _murmur_rehash_64a(key: int) -> int:
    return _murmur_hash_64a(key.to_bytes(8, "little"))


def _furc_get_bit(key: bytes, index: int, hash_cache: list[int]) -> bool:
    order = index >> 6
    while len(hash_cache) <= order:
        hash_cache.append(_murmur_hash_64a(key) if not hash_cache else _murmur_rehash_64a(hash_cache[-1]))
    return bool((hash_cache[order] >> (index & 0x3F)) & 1)


def _furc_hash(key: bytes, modulus: int) -> int:
    if modulus <= 1:
        return 0
    depth = 0
    while modulus > 1 << depth:
        depth += 1
    index = depth
    hash_cache: list[int] = []
    for _ in range(32):
        while not _furc_get_bit(key, index, hash_cache):
            if depth == 0:
                return 0
            depth -= 1
            index = depth
        index += 23
        value = 1
        for _ in range(max(0, depth - 1)):
            value = (value << 1) | _furc_get_bit(key, index, hash_cache)
            index += 23
        if value < modulus:
            return value
    return 0


def _fbi_hash(key: str) -> int:
    furc_result = _furc_hash(key.encode(), (1 << 23) - 1)
    return _murmur_hash_64a(furc_result.to_bytes(4, "little"))
