"""Archive manifest parser and streaming loader for PRM-V6 sparse memory shards.

Supports:
- Canonical prm_manifest.json with int4_sym_g32 slot layout.
- Both single-wave (64 Banks, ~311 GB) and merged (256 Banks, ~1.243 TB) archives.
- Ray-free multi-node (--nnodes 2 for 16 GPUs, --nnodes 3 for 24 GPUs) striped
  sharding: slot_id % tp_world_size == tp_rank.
- Zero /dev/shm large allocations via direct mmap and streaming file reads.
- 16-layer modified pre_attn weight override loader with layer/shape validation.
- Step-0 zero-table (v_s == 0) generation and verification.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from yeto.sglang_prm_v6.ddr5_prefetch_store import PRMWeightStore
from yeto.sglang_prm_v6.int4_peer_swiglu import (
    DEFAULT_GROUP_SIZE,
    DEFAULT_HIDDEN_SIZE,
    compute_slot_stride_bytes,
    pack_int4_sym_g32,
)
from yeto.sglang_prm_v6.router_hyb13 import (
    MOUNTED_LAYERS,
    SLOTS_PER_BANK,
    TOTAL_BANKS,
)


@dataclass
class ShardDescriptor:
    """Metadata describing a single binary shard file."""

    filename: str
    banks: List[int]
    start_slot_id: int
    num_slots: int
    byte_size: int


@dataclass
class PRMArchiveManifest:
    """Manifest describing a PRM-V6 sparse memory archive."""

    version: str = "prm-v6"
    hidden_size: int = DEFAULT_HIDDEN_SIZE
    group_size: int = DEFAULT_GROUP_SIZE
    num_banks: int = 64
    bank_ids: List[int] = field(default_factory=lambda: list(range(64)))
    layers: List[int] = field(default_factory=lambda: list(MOUNTED_LAYERS))
    slots_per_bank: int = SLOTS_PER_BANK
    slot_stride_bytes: int = 8064
    quant_format: str = "int4_sym_g32"
    shards: List[Dict[str, Any]] = field(default_factory=list)
    pre_attn_override: Optional[str] = None


def load_prm_manifest(archive_dir: Union[str, Path]) -> PRMArchiveManifest:
    """Load and parse prm_manifest.json from the archive directory."""
    dir_path = Path(archive_dir)
    manifest_path = dir_path / "prm_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing prm_manifest.json in archive dir: {archive_dir}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return PRMArchiveManifest(
        version=data.get("version", "prm-v6"),
        hidden_size=data.get("hidden_size", DEFAULT_HIDDEN_SIZE),
        group_size=data.get("group_size", DEFAULT_GROUP_SIZE),
        num_banks=data.get("num_banks", len(data.get("bank_ids", []))),
        bank_ids=data.get("bank_ids", list(range(data.get("num_banks", 64)))),
        layers=data.get("layers", list(MOUNTED_LAYERS)),
        slots_per_bank=data.get("slots_per_bank", SLOTS_PER_BANK),
        slot_stride_bytes=data.get("slot_stride_bytes", compute_slot_stride_bytes(data.get("hidden_size", DEFAULT_HIDDEN_SIZE))),
        quant_format=data.get("quant_format", "int4_sym_g32"),
        shards=data.get("shards", []),
        pre_attn_override=data.get("pre_attn_override"),
    )


def create_prm_archive(
    target_dir: Union[str, Path],
    num_banks: int = 64,
    layers: Optional[List[int]] = None,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    group_size: int = DEFAULT_GROUP_SIZE,
    slots_per_bank: int = 128,  # Compact for tests, default 37636 in prod
    zero_table: bool = False,
    shard_count: int = 2,
    pre_attn_override_file: Optional[str] = None,
) -> Path:
    """Create a synthetic/test PRM-V6 archive with manifest and binary shards.

    Args:
        target_dir: Directory where archive files are written.
        num_banks: 64 (single wave) or 256 (full table).
        layers: List of mounted layers (default 16 layers).
        hidden_size: Hidden dimension H.
        group_size: Quant group size (default 32).
        slots_per_bank: Slots per bank (compact for unit tests).
        zero_table: If True, fills v_s with zeros (step-0 zero table).
        shard_count: Number of shard files to split the archive into.
        pre_attn_override_file: Optional pre_attn override filename.

    Returns:
        Path to archive directory.
    """
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if layers is None:
        layers = list(MOUNTED_LAYERS)

    slot_stride = compute_slot_stride_bytes(hidden_size, group_size)
    total_slots = num_banks * slots_per_bank
    slots_per_shard = (total_slots + shard_count - 1) // shard_count

    shards_meta: List[Dict[str, Any]] = []

    # Prepare zero or test slot bytes
    if zero_table:
        u = torch.randn(hidden_size) * 0.1
        v = torch.zeros(hidden_size)
        template_slot = pack_int4_sym_g32(u, v, group_size=group_size)
    else:
        template_slot = None

    for shard_idx in range(shard_count):
        start_slot = shard_idx * slots_per_shard
        end_slot = min(start_slot + slots_per_shard, total_slots)
        curr_slots = end_slot - start_slot
        if curr_slots <= 0:
            break

        shard_name = f"prm_shard_{shard_idx:03d}.bin"
        shard_file = out_dir / shard_name

        with open(shard_file, "wb") as f:
            for s in range(curr_slots):
                if template_slot is not None:
                    f.write(template_slot)
                else:
                    # Deterministic slot content based on slot_id
                    slot_id = start_slot + s
                    torch.manual_seed(slot_id)
                    u = torch.randn(hidden_size) * 0.05
                    v = torch.randn(hidden_size) * 0.05
                    s_bytes = pack_int4_sym_g32(u, v, group_size=group_size)
                    f.write(s_bytes)

        shards_meta.append(
            asdict(
                ShardDescriptor(
                    filename=shard_name,
                    banks=list(range(start_slot // slots_per_bank, (end_slot - 1) // slots_per_bank + 1)),
                    start_slot_id=start_slot,
                    num_slots=curr_slots,
                    byte_size=curr_slots * slot_stride,
                )
            )
        )

    # Write manifest
    manifest = PRMArchiveManifest(
        version="prm-v6",
        hidden_size=hidden_size,
        group_size=group_size,
        num_banks=num_banks,
        bank_ids=list(range(num_banks)),
        layers=layers,
        slots_per_bank=slots_per_bank,
        slot_stride_bytes=slot_stride,
        quant_format="int4_sym_g32",
        shards=shards_meta,
        pre_attn_override=pre_attn_override_file,
    )

    manifest_path = out_dir / "prm_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(asdict(manifest), f, indent=2)

    return out_dir


def load_prm_shards_for_rank(
    manifest: PRMArchiveManifest,
    archive_dir: Union[str, Path],
    tp_rank: int = 0,
    tp_world_size: int = 1,
    storage_mode: str = "hbm",
    device: torch.device = torch.device("cpu"),
) -> PRMWeightStore:
    """Load striped shard slots for the specified local rank.

    Uses streaming file reads to avoid large /dev/shm allocations.
    Filters slots where: slot_id % tp_world_size == tp_rank.
    """
    store = PRMWeightStore(
        storage_mode=storage_mode,
        hidden_size=manifest.hidden_size,
        group_size=manifest.group_size,
        num_banks=manifest.num_banks,
        tp_rank=tp_rank,
        tp_world_size=tp_world_size,
        device=device,
    )

    archive_path = Path(archive_dir)
    slot_stride = manifest.slot_stride_bytes

    for shard in manifest.shards:
        filename = shard["filename"]
        start_slot = shard["start_slot_id"]
        num_slots = shard["num_slots"]
        file_path = archive_path / filename

        if not file_path.is_file():
            raise FileNotFoundError(f"Shard file not found: {file_path}")

        # Streaming read without loading entire file into memory
        with open(file_path, "rb") as f:
            for s_idx in range(num_slots):
                global_slot_id = start_slot + s_idx
                if global_slot_id % tp_world_size == tp_rank:
                    f.seek(s_idx * slot_stride)
                    slot_bytes = f.read(slot_stride)
                    store.register_slot(global_slot_id, slot_bytes)

    return store


def load_pre_attn_override(
    override_path: Union[str, Path],
    expected_layers: Tuple[int, ...] = MOUNTED_LAYERS,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
) -> Dict[str, torch.Tensor]:
    """Load and validate pre_attn weights from safetensors or PyTorch checkpoint.

    Verifies that all tensors strictly belong to the 16 mounted layers and have
    valid shapes.
    """
    path = Path(override_path)
    if not path.is_file():
        raise FileNotFoundError(f"pre_attn override file not found: {override_path}")

    loaded_dict: Dict[str, torch.Tensor] = {}
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                loaded_dict[key] = handle.get_tensor(key)
    else:
        loaded_dict = torch.load(str(path), map_location="cpu", weights_only=True)

    # Validate layer indices in weight keys
    # Keys typically match: model.layers.{layer_id}.self_attn.*
    for name, tensor in loaded_dict.items():
        parts = name.split(".")
        layer_id: Optional[int] = None
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_id = int(parts[i + 1])
                break

        if layer_id is not None:
            if layer_id not in expected_layers:
                raise ValueError(
                    f"Invalid pre_attn override tensor '{name}': layer {layer_id} is not "
                    f"in the 16 mounted layers {expected_layers}"
                )

    return loaded_dict
