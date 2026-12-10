"""SGLang PRM-V6 request/response I/O protocol and OPD replay metadata serializer.

Provides serialization and deserialization for PRM Stage-1 bank routing alongside
MoE R3 routed experts, with per-token expansion matching k31-prm-v6-miles-trainer.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any, Sequence, Set

import numpy as np

KEY_PRM_ROUTING = "prm_routing"
KEY_RETURN_PRM_ROUTING = "return_prm_routing"
KEY_ROUTED_EXPERTS = "routed_experts"


class PRMRoutingProtocolError(ValueError):
    """Raised when PRM routing metadata violates serialization or alignment contracts."""


@dataclass(frozen=True)
class OPDRolloutMeta:
    """Deserialized OPD rollout metadata for white-box replay training."""

    system_prefix_len: int
    seq_len: int
    turn_spans: list[list[int]]
    stage1_banks: list[list[int]]
    prm_active_mask: np.ndarray  # shape: (seq_len,), dtype: bool
    prm_stage1_bank_ids: np.ndarray  # shape: (seq_len, 4), dtype: uint8
    routed_experts: np.ndarray | None  # shape: (seq_len, num_moe_layers, topk), dtype: uint16
    raw_prm_routing: dict[str, Any]


def is_prm_routing_requested(params: dict[str, Any] | None) -> bool:
    """Check if request asks for PRM Stage-1 routing metadata."""
    if not isinstance(params, dict):
        return False
    val = params.get(KEY_RETURN_PRM_ROUTING, False)
    if isinstance(val, str):
        return val.lower() in ("true", "1")
    return bool(val)


def serialize_prm_routing(
    system_prefix_len: int,
    seq_len: int,
    turn_spans: Sequence[Sequence[int]],
    stage1_banks: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Serialize PRM routing information into meta_info['prm_routing']."""
    sys_len = int(system_prefix_len)
    total_len = int(seq_len)
    if sys_len < 0:
        raise PRMRoutingProtocolError(f"system_prefix_len must be non-negative, got {sys_len}")
    if total_len < sys_len:
        raise PRMRoutingProtocolError(f"seq_len ({total_len}) cannot be less than system_prefix_len ({sys_len})")

    spans_list = list(turn_spans)
    banks_list = list(stage1_banks)
    if len(spans_list) != len(banks_list):
        raise PRMRoutingProtocolError(
            f"Mismatched turn counts: {len(spans_list)} turn spans vs {len(banks_list)} stage1 bank sets"
        )

    clean_spans: list[list[int]] = []
    clean_banks: list[list[int]] = []
    prev_end = sys_len

    for i, (span, banks) in enumerate(zip(spans_list, banks_list)):
        if len(span) != 2:
            raise PRMRoutingProtocolError(f"Turn {i} span must have exactly [start, end], got {span}")
        start, end = int(span[0]), int(span[1])
        if start < prev_end:
            raise PRMRoutingProtocolError(
                f"Turn {i} start {start} precedes previous boundary {prev_end}"
            )
        if end <= start:
            raise PRMRoutingProtocolError(f"Turn {i} end {end} must be strictly greater than start {start}")
        if end > total_len:
            raise PRMRoutingProtocolError(f"Turn {i} end {end} exceeds seq_len {total_len}")

        if len(banks) != 4:
            raise PRMRoutingProtocolError(f"Turn {i} stage1_banks must have exactly 4 bank IDs, got {banks}")
        sorted_b = sorted(int(b) for b in banks)
        for b in sorted_b:
            if not (0 <= b <= 255):
                raise PRMRoutingProtocolError(f"Bank ID {b} in turn {i} outside uint8 range [0, 255]")

        clean_spans.append([start, end])
        clean_banks.append(list(sorted_b))
        prev_end = end

    return {
        "system_prefix_len": sys_len,
        "seq_len": total_len,
        "turn_spans": clean_spans,
        "stage1_banks": clean_banks,
    }


def deserialize_opd_rollout_meta(
    meta_info: dict[str, Any],
    wave_active_banks: Sequence[int] | Set[int] | None = None,
    num_moe_layers: int = 92,
    topk: int = 8,
) -> OPDRolloutMeta:
    """Validate meta_info and expand per-token prm_active_mask and prm_stage1_bank_ids."""
    if not isinstance(meta_info, dict) or KEY_PRM_ROUTING not in meta_info:
        raise PRMRoutingProtocolError(f"meta_info missing required key '{KEY_PRM_ROUTING}'")

    raw_routing = meta_info[KEY_PRM_ROUTING]
    if not isinstance(raw_routing, dict):
        raise PRMRoutingProtocolError(f"'{KEY_PRM_ROUTING}' must be a dictionary")

    for key in ("system_prefix_len", "seq_len", "turn_spans", "stage1_banks"):
        if key not in raw_routing:
            raise PRMRoutingProtocolError(f"'{KEY_PRM_ROUTING}' missing required field '{key}'")

    sys_len = int(raw_routing["system_prefix_len"])
    seq_len = int(raw_routing["seq_len"])
    turn_spans = raw_routing["turn_spans"]
    stage1_banks = raw_routing["stage1_banks"]

    if sys_len < 0 or seq_len < sys_len:
        raise PRMRoutingProtocolError(f"Invalid lengths: system_prefix_len={sys_len}, seq_len={seq_len}")
    if len(turn_spans) != len(stage1_banks):
        raise PRMRoutingProtocolError(
            f"Mismatched lengths: {len(turn_spans)} spans vs {len(stage1_banks)} stage1_banks"
        )

    # Validate wave bank active set if provided
    allowed_banks = set(int(b) for b in wave_active_banks) if wave_active_banks is not None else None

    # Construct per-token arrays
    prm_active_mask = np.zeros(seq_len, dtype=bool)
    prm_stage1_bank_ids = np.zeros((seq_len, 4), dtype=np.uint8)

    prev_end = sys_len
    clean_spans: list[list[int]] = []
    clean_banks: list[list[int]] = []

    for i, (span, banks) in enumerate(zip(turn_spans, stage1_banks)):
        if len(span) != 2 or len(banks) != 4:
            raise PRMRoutingProtocolError(f"Turn {i} invalid span {span} or banks {banks}")
        start, end = int(span[0]), int(span[1])
        if start < prev_end or end <= start or end > seq_len:
            raise PRMRoutingProtocolError(
                f"Turn {i} span [{start}, {end}] violates alignment with prev_end={prev_end}, seq_len={seq_len}"
            )

        sorted_b = sorted(int(b) for b in banks)
        if allowed_banks is not None:
            for b in sorted_b:
                if b not in allowed_banks:
                    raise PRMRoutingProtocolError(
                        f"Bank ID {b} in turn {i} not in wave_active_banks set"
                    )

        prm_active_mask[start:end] = True
        prm_stage1_bank_ids[start:end] = sorted_b
        clean_spans.append([start, end])
        clean_banks.append(list(sorted_b))
        prev_end = end

    # Decode routed_experts if present
    routed_experts_arr: np.ndarray | None = None
    if KEY_ROUTED_EXPERTS in meta_info and meta_info[KEY_ROUTED_EXPERTS] is not None:
        raw_experts = meta_info[KEY_ROUTED_EXPERTS]
        if isinstance(raw_experts, str):
            flat = np.frombuffer(base64.b64decode(raw_experts), dtype="<i4")
            expected_size = seq_len * num_moe_layers * topk
            if flat.size != expected_size:
                raise PRMRoutingProtocolError(
                    f"routed_experts payload size {flat.size} does not match expected {expected_size} "
                    f"({seq_len} tokens * {num_moe_layers} layers * {topk} topk)"
                )
            routed_experts_arr = flat.reshape(seq_len, num_moe_layers, topk).astype(np.uint16)
        elif isinstance(raw_experts, np.ndarray):
            expected_shape = (seq_len, num_moe_layers, topk)
            if raw_experts.shape != expected_shape:
                raise PRMRoutingProtocolError(
                    f"routed_experts array shape {raw_experts.shape} does not match expected {expected_shape}"
                )
            routed_experts_arr = raw_experts.astype(np.uint16)

    return OPDRolloutMeta(
        system_prefix_len=sys_len,
        seq_len=seq_len,
        turn_spans=clean_spans,
        stage1_banks=clean_banks,
        prm_active_mask=prm_active_mask,
        prm_stage1_bank_ids=prm_stage1_bank_ids,
        routed_experts=routed_experts_arr,
        raw_prm_routing=raw_routing,
    )
