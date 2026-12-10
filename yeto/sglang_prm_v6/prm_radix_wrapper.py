"""SGLang PRM-V6 thin-compatible anti-poisoning prefix cache wrapper.

Implements two cache isolation modes without modifying RadixCache's internal
tree split/merge/LRU eviction algorithms:
1. 'salt' mode for wave OPD n=8 rollouts on fixed prompts.
2. 'turn_composite' mode for multi-turn online serving with 51-bit composite keys
   and thread-safe TurnBankCache.
"""

from __future__ import annotations

import collections
import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

CACHE_MODE_SALT = "salt"
CACHE_MODE_TURN_COMPOSITE = "turn_composite"
VALID_CACHE_MODES = frozenset({CACHE_MODE_SALT, CACHE_MODE_TURN_COMPOSITE})

# Composite ID bit layout:
# bits 0..17  (18 bits): original token_id in [0, 163840)
# bit  18     ( 1 bit ): prm_on (0 for system/tools prefix, 1 for active turn)
# bits 19..50 (32 bits): packed 4 sorted uint8 Stage-1 bank IDs
TOKEN_ID_MASK = 0x3FFFF  # 18 bits
PRM_ON_SHIFT = 18
BANKS_SHIFT = 19
MAX_COMPOSITE_ID = (1 << 51) - 1
MAX_TOKEN_ID = 163840


def pack_sorted_4banks(b0: int, b1: int, b2: int, b3: int) -> int:
    """Sort and pack 4 uint8 bank IDs into a 32-bit unsigned integer."""
    banks = sorted((int(b0), int(b1), int(b2), int(b3)))
    for b in banks:
        if not (0 <= b <= 255):
            raise ValueError(f"Bank ID {b} outside uint8 range [0, 255]")
    return banks[0] | (banks[1] << 8) | (banks[2] << 16) | (banks[3] << 24)


def unpack_sorted_4banks(packed: int) -> tuple[int, int, int, int]:
    """Unpack a 32-bit integer into 4 sorted uint8 bank IDs."""
    b0 = packed & 0xFF
    b1 = (packed >> 8) & 0xFF
    b2 = (packed >> 16) & 0xFF
    b3 = (packed >> 24) & 0xFF
    return b0, b1, b2, b3


def encode_composite_token_id(token_id: int, prm_on: int = 0, packed_banks: int = 0) -> int:
    """Encode position token into a positive 51-bit composite integer."""
    token_int = int(token_id)
    if token_int < 0 or token_int >= MAX_TOKEN_ID:
        raise ValueError(f"token_id {token_int} outside valid vocabulary range [0, {MAX_TOKEN_ID})")
    flag = 1 if prm_on else 0
    packed = int(packed_banks) & 0xFFFFFFFF
    composite = (packed << BANKS_SHIFT) | (flag << PRM_ON_SHIFT) | (token_int & TOKEN_ID_MASK)
    if not (0 <= composite <= MAX_COMPOSITE_ID):
        raise OverflowError(f"composite_id {composite} exceeds 51-bit integer limit")
    return composite


def decode_composite_token_id(composite_id: int) -> tuple[int, int, tuple[int, int, int, int]]:
    """Decode a 51-bit composite integer into (token_id, prm_on, (b0, b1, b2, b3))."""
    cid = int(composite_id)
    token_id = cid & TOKEN_ID_MASK
    prm_on = (cid >> PRM_ON_SHIFT) & 1
    packed = (cid >> BANKS_SHIFT) & 0xFFFFFFFF
    banks = unpack_sorted_4banks(packed)
    return token_id, prm_on, banks


def format_prm_cache_salt(wave_id: int | str, sys_len: int, turn_prompt_sha256: str) -> str:
    """Format structured cache_salt for SGLang OPD rollout isolation."""
    return f"prm_v6|w={wave_id}|sys={int(sys_len)}|sha256={str(turn_prompt_sha256)}"


def parse_prm_cache_salt(salt: str) -> dict[str, str | int] | None:
    """Parse structured cache_salt string."""
    if not isinstance(salt, str) or not salt.startswith("prm_v6|"):
        return None
    parts = salt.split("|")
    if len(parts) != 4:
        return None
    res: dict[str, str | int] = {"prefix": parts[0]}
    for part in parts[1:]:
        if "=" not in part:
            return None
        k, v = part.split("=", 1)
        if k == "sys":
            res["sys_len"] = int(v)
        elif k == "w":
            res["wave_id"] = int(v) if v.isdigit() else v
        elif k == "sha256":
            res["sha256"] = v
    return res


def compute_tokens_sha256(tokens: Sequence[int]) -> str:
    """Compute deterministic SHA256 hex digest for a sequence of token IDs."""
    hasher = hashlib.sha256()
    for tok in tokens:
        hasher.update(int(tok).to_bytes(4, byteorder="little", signed=False))
    return hasher.hexdigest()


@dataclass(frozen=True)
class RadixKey:
    """Key representing sequence tokens and optional cache_salt / extra_key."""

    token_ids: Sequence[int]
    extra_key: Any = None


def _extract_token_ids(key: Any) -> Sequence[int]:
    """Extract token_ids sequence from RadixKey, SGLang RadixKey, or raw Sequence."""
    if hasattr(key, "token_ids"):
        return key.token_ids
    return key


def _extract_extra_key(key: Any) -> Any:
    """Extract extra_key or cache_salt from any key object."""
    if hasattr(key, "extra_key"):
        return key.extra_key
    return None


def _reconstruct_key(orig_key: Any, new_token_ids: Sequence[int], extra_key: Any) -> Any:
    """Preserve original key class compatibility (e.g. SGLang RadixKey with is_bigram)."""
    if hasattr(orig_key, "token_ids") and type(orig_key) is not RadixKey:
        cls = type(orig_key)
        try:
            if hasattr(orig_key, "is_bigram"):
                return cls(list(new_token_ids), extra_key=extra_key, is_bigram=orig_key.is_bigram)
            return cls(list(new_token_ids), extra_key=extra_key)
        except Exception:
            try:
                return cls(list(new_token_ids))
            except Exception:
                pass
    return RadixKey(token_ids=new_token_ids, extra_key=extra_key)


class TurnBankCache:
    """Thread-safe bounded LRU cache mapping turn anchors to 4 Stage-1 bank IDs."""

    def __init__(self, max_size: int = 65536) -> None:
        self.max_size = max_size
        self._cache: collections.OrderedDict[tuple[str, int, str], tuple[int, int, int, int]] = (
            collections.OrderedDict()
        )
        self._lock = threading.RLock()

    @staticmethod
    def make_key(system_hash: str, turn_index: int, turn_anchor_sha256: str) -> tuple[str, int, str]:
        return str(system_hash), int(turn_index), str(turn_anchor_sha256)

    def get(self, key: tuple[str, int, str]) -> tuple[int, int, int, int] | None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def register(
        self,
        key: tuple[str, int, str],
        banks: Sequence[int] | tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        if len(banks) != 4:
            raise ValueError(f"Expected exactly 4 bank IDs, got {len(banks)}")
        sorted_banks = tuple(sorted(int(b) for b in banks))
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = sorted_banks
            if len(self._cache) > self.max_size:
                self._cache.popitem(last=False)
        return sorted_banks

    def has_turn(self, key: tuple[str, int, str]) -> bool:
        with self._lock:
            return key in self._cache

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


class RadixNode:
    """Internal node for PageAlignedRadixCache."""

    def __init__(self, token_ids: Sequence[int] | None = None, value: Any = None) -> None:
        self.token_ids: list[int] = list(token_ids) if token_ids is not None else []
        self.children: dict[int, RadixNode] = {}
        self.value: Any = value
        self.last_access_time: float = time.monotonic()

    def touch(self) -> None:
        self.last_access_time = time.monotonic()


class PageAlignedRadixCache:
    """Reference implementation of SGLang RadixCache with page alignment contract.

    Enforces that reusable KV cache matches only up to full page_size boundaries.
    """

    def __init__(self, page_size: int = 16) -> None:
        if page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {page_size}")
        self.page_size = page_size
        self._roots: dict[Any, RadixNode] = {}
        self._lock = threading.RLock()

    def _get_root(self, extra_key: Any) -> RadixNode:
        if extra_key not in self._roots:
            self._roots[extra_key] = RadixNode()
        return self._roots[extra_key]

    def match_prefix(self, key: Any) -> tuple[Any, int]:
        """Match longest prefix in radix tree, aligned to page_size."""
        token_ids = _extract_token_ids(key)
        extra_key = _extract_extra_key(key)
        token_list = list(token_ids)
        if not token_list:
            return None, 0

        with self._lock:
            if extra_key not in self._roots:
                return None, 0

            curr = self._roots[extra_key]
            curr.touch()
            matched_len = 0
            last_value = curr.value
            idx = 0

            while idx < len(token_list):
                first_tok = token_list[idx]
                if first_tok not in curr.children:
                    break
                child = curr.children[first_tok]
                child.touch()
                child_tokens = child.token_ids
                common = 0
                max_check = min(len(child_tokens), len(token_list) - idx)
                while common < max_check and child_tokens[common] == token_list[idx + common]:
                    common += 1

                matched_len += common
                idx += common
                if common == len(child_tokens):
                    curr = child
                    last_value = curr.value
                else:
                    # Partial match on child edge; stops here
                    break

            aligned_len = (matched_len // self.page_size) * self.page_size if self.page_size > 1 else matched_len
            return last_value, aligned_len

    def insert(self, key: Any, value: Any = None) -> int:
        """Insert sequence into radix tree with edge splitting."""
        token_ids = _extract_token_ids(key)
        extra_key = _extract_extra_key(key)
        token_list = list(token_ids)
        if not token_list:
            return 0

        with self._lock:
            curr = self._get_root(extra_key)
            curr.touch()
            idx = 0

            while idx < len(token_list):
                first_tok = token_list[idx]
                if first_tok not in curr.children:
                    new_node = RadixNode(token_list[idx:], value=value)
                    curr.children[first_tok] = new_node
                    return len(token_list)

                child = curr.children[first_tok]
                child.touch()
                child_tokens = child.token_ids
                common = 0
                max_check = min(len(child_tokens), len(token_list) - idx)
                while common < max_check and child_tokens[common] == token_list[idx + common]:
                    common += 1

                if common < len(child_tokens):
                    # Split child node
                    split_node = RadixNode(child_tokens[:common], value=None)
                    split_node.children[child_tokens[common]] = child
                    child.token_ids = child_tokens[common:]
                    curr.children[first_tok] = split_node

                    if common < (len(token_list) - idx):
                        # Add remaining suffix as child of split_node
                        suffix_first = token_list[idx + common]
                        split_node.children[suffix_first] = RadixNode(token_list[idx + common:], value=value)
                    else:
                        split_node.value = value
                    return len(token_list)

                curr = child
                idx += common

            curr.value = value
            return len(token_list)

    def total_tokens(self) -> int:
        """Count total tokens stored in the radix tree."""
        with self._lock:
            total = 0

            def _traverse(node: RadixNode) -> None:
                nonlocal total
                total += len(node.token_ids)
                for child in node.children.values():
                    _traverse(child)

            for root in self._roots.values():
                _traverse(root)
            return total

    def clear(self) -> None:
        """Clear all nodes in radix tree."""
        with self._lock:
            self._roots.clear()


class PRMRadixKeyAdapter:
    """Thin-compatible wrapper for SGLang RadixCache instances.

    Leaves SGLang internal RadixCache tree algorithms 100% untouched while
    providing anti-poisoning prefix caching for PRM-V6.
    """

    def __init__(
        self,
        radix_cache: Any,
        mode: str = CACHE_MODE_TURN_COMPOSITE,
        page_size: int = 16,
        turn_bank_cache: TurnBankCache | None = None,
    ) -> None:
        if mode not in VALID_CACHE_MODES:
            raise ValueError(f"Unknown cache mode '{mode}'. Choose from {sorted(VALID_CACHE_MODES)}")
        self.radix_cache = radix_cache
        self.mode = mode
        self.page_size = page_size
        self.turn_bank_cache = turn_bank_cache if turn_bank_cache is not None else TurnBankCache()

    @classmethod
    def wrap(
        cls,
        radix_cache: Any,
        mode: str = CACHE_MODE_TURN_COMPOSITE,
        page_size: int = 16,
        turn_bank_cache: TurnBankCache | None = None,
    ) -> PRMRadixKeyAdapter:
        return cls(radix_cache=radix_cache, mode=mode, page_size=page_size, turn_bank_cache=turn_bank_cache)

    def match_prefix(
        self,
        key: Any,
        *,
        system_prefix_len: int = 0,
        turn_spans: Sequence[Sequence[int]] | None = None,
        system_hash: str | None = None,
        cache_salt: str | None = None,
        **kwargs: Any,
    ) -> tuple[Any, int]:
        """Wrap match_prefix lookup with mode-dependent prefix protection."""
        if self.mode == CACHE_MODE_SALT:
            salt = cache_salt
            if salt is None:
                salt = _extract_extra_key(key)
            wrapped_key = _reconstruct_key(key, _extract_token_ids(key), salt)
            return self.radix_cache.match_prefix(wrapped_key, **kwargs)

        # Mode: turn_composite
        raw_tokens = _extract_token_ids(key)
        token_list = list(raw_tokens)
        sys_len = min(int(system_prefix_len), len(token_list))
        sys_tokens = token_list[:sys_len]
        sys_hash = system_hash if system_hash is not None else compute_tokens_sha256(sys_tokens)

        # System tokens keep composite_id == token_id (prm_on=0, packed_banks=0)
        composite_ids: list[int] = [encode_composite_token_id(t, 0, 0) for t in sys_tokens]

        last_resolved_boundary = sys_len
        spans = list(turn_spans) if turn_spans is not None else []

        for turn_idx, span in enumerate(spans):
            start, end = int(span[0]), int(span[1])
            if start < last_resolved_boundary or end > len(token_list):
                continue
            turn_tokens = token_list[start:end]
            turn_anchor = compute_tokens_sha256(turn_tokens)
            turn_key = TurnBankCache.make_key(sys_hash, turn_idx, turn_anchor)
            banks = self.turn_bank_cache.get(turn_key)

            if banks is None:
                # Unresolved turn: truncate lookup at page-aligned boundary of last resolved turn
                break

            packed_banks = pack_sorted_4banks(*banks)
            for tok in turn_tokens:
                composite_ids.append(encode_composite_token_id(tok, 1, packed_banks))
            last_resolved_boundary = end

        # Page-aligned safe truncation boundary
        truncate_boundary = (
            (last_resolved_boundary // self.page_size) * self.page_size if self.page_size > 1 else last_resolved_boundary
        )
        query_composite_tokens = composite_ids[:truncate_boundary]

        wrapped_key = _reconstruct_key(key, query_composite_tokens, _extract_extra_key(key))
        return self.radix_cache.match_prefix(wrapped_key, **kwargs)

    def insert(
        self,
        key: Any,
        value: Any = None,
        *,
        system_prefix_len: int = 0,
        turn_spans: Sequence[Sequence[int]] | None = None,
        stage1_banks: Sequence[Sequence[int]] | None = None,
        system_hash: str | None = None,
        cache_salt: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Wrap insert call, encoding resolved Stage-1 banks and populating TurnBankCache."""
        if self.mode == CACHE_MODE_SALT:
            salt = cache_salt
            if salt is None:
                salt = _extract_extra_key(key)
            wrapped_key = _reconstruct_key(key, _extract_token_ids(key), salt)
            return self.radix_cache.insert(wrapped_key, value, **kwargs)

        # Mode: turn_composite
        raw_tokens = _extract_token_ids(key)
        token_list = list(raw_tokens)
        sys_len = min(int(system_prefix_len), len(token_list))
        sys_tokens = token_list[:sys_len]
        sys_hash = system_hash if system_hash is not None else compute_tokens_sha256(sys_tokens)

        composite_ids: list[int] = [encode_composite_token_id(t, 0, 0) for t in sys_tokens]
        spans = list(turn_spans) if turn_spans is not None else []
        banks_list = list(stage1_banks) if stage1_banks is not None else []

        for turn_idx, span in enumerate(spans):
            start, end = int(span[0]), int(span[1])
            if start < len(composite_ids) or end > len(token_list):
                continue
            turn_tokens = token_list[start:end]
            turn_anchor = compute_tokens_sha256(turn_tokens)
            turn_key = TurnBankCache.make_key(sys_hash, turn_idx, turn_anchor)

            if turn_idx < len(banks_list):
                banks = banks_list[turn_idx]
                registered_banks = self.turn_bank_cache.register(turn_key, banks)
            else:
                existing = self.turn_bank_cache.get(turn_key)
                if existing is None:
                    raise ValueError(f"Turn {turn_idx} has no Stage-1 banks supplied and not in TurnBankCache")
                registered_banks = existing

            packed_banks = pack_sorted_4banks(*registered_banks)
            for tok in turn_tokens:
                composite_ids.append(encode_composite_token_id(tok, 1, packed_banks))

        wrapped_key = _reconstruct_key(key, composite_ids, _extract_extra_key(key))
        return self.radix_cache.insert(wrapped_key, value, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.radix_cache, name)
