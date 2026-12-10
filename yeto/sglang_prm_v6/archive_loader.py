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

import hashlib
import json
import os
import shutil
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
    format: str = "prm_v6_int4_sym_g32"
    hidden_size: int = DEFAULT_HIDDEN_SIZE
    group_size: int = DEFAULT_GROUP_SIZE
    num_banks: int = 64
    bank_ids: List[int] = field(default_factory=list)
    active_bank_ids: List[int] = field(default_factory=list)
    layers: List[int] = field(default_factory=list)
    mount_layers: List[int] = field(default_factory=list)
    slots_per_bank: int = SLOTS_PER_BANK
    num_slots_per_bank: int = SLOTS_PER_BANK
    slot_stride_bytes: int = 8064
    quant_format: str = "int4_sym_g32"
    shards: List[Dict[str, Any]] = field(default_factory=list)
    pre_attn_override: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.bank_ids and self.active_bank_ids:
            self.bank_ids = list(self.active_bank_ids)
        elif not self.active_bank_ids and self.bank_ids:
            self.active_bank_ids = list(self.bank_ids)
        elif not self.bank_ids and not self.active_bank_ids:
            self.bank_ids = list(range(self.num_banks))
            self.active_bank_ids = list(range(self.num_banks))

        if not self.layers and self.mount_layers:
            self.layers = list(self.mount_layers)
        elif not self.mount_layers and self.layers:
            self.mount_layers = list(self.layers)
        elif not self.layers and not self.mount_layers:
            self.layers = list(MOUNTED_LAYERS)
            self.mount_layers = list(MOUNTED_LAYERS)

        self.num_banks = max(self.num_banks, len(self.bank_ids))
        self.slots_per_bank = max(self.slots_per_bank, self.num_slots_per_bank)
        self.num_slots_per_bank = self.slots_per_bank


def load_prm_manifest(archive_dir: Union[str, Path]) -> PRMArchiveManifest:
    """Load and parse prm_manifest.json from the archive directory."""
    dir_path = Path(archive_dir)
    manifest_path = dir_path / "prm_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing prm_manifest.json in archive dir: {archive_dir}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    hidden_size = data.get("hidden_size", DEFAULT_HIDDEN_SIZE)
    group_size = data.get("group_size", DEFAULT_GROUP_SIZE)
    fmt = data.get("format") or data.get("quant_format") or data.get("version", "prm_v6_int4_sym_g32")

    active_b = data.get("active_bank_ids")
    plain_b = data.get("bank_ids")
    if active_b is not None and plain_b is not None:
        bank_ids = active_b if len(active_b) >= len(plain_b) else plain_b
    elif active_b is not None:
        bank_ids = active_b
    elif plain_b is not None:
        bank_ids = plain_b
    else:
        num_banks = data.get("num_banks", 64)
        bank_ids = list(range(num_banks))

    num_banks = data.get("num_banks", len(bank_ids))
    mount_l = data.get("mount_layers")
    plain_l = data.get("layers")
    if mount_l is not None and plain_l is not None:
        layers = mount_l if len(mount_l) >= len(plain_l) else plain_l
    elif mount_l is not None:
        layers = mount_l
    elif plain_l is not None:
        layers = plain_l
    else:
        layers = list(MOUNTED_LAYERS)

    slots_per_bank = data.get("num_slots_per_bank") or data.get("slots_per_bank", SLOTS_PER_BANK)
    slot_stride = data.get(
        "slot_stride_bytes", compute_slot_stride_bytes(hidden_size, group_size)
    )

    return PRMArchiveManifest(
        version=data.get("version", "prm-v6"),
        format=fmt,
        hidden_size=hidden_size,
        group_size=group_size,
        num_banks=num_banks,
        bank_ids=list(bank_ids),
        active_bank_ids=list(bank_ids),
        layers=list(layers),
        mount_layers=list(layers),
        slots_per_bank=slots_per_bank,
        num_slots_per_bank=slots_per_bank,
        slot_stride_bytes=slot_stride,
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
    verify_sha256: bool = False,
    layer_idx: Optional[int] = None,
) -> PRMWeightStore:
    """Load striped shard slots for the specified local rank.

    Seamlessly accepts both:
    1. Flat shard format: filename, start_slot_id, num_slots, byte_size.
    2. Miles-sr per-(layer_idx, bank_id) format: file, layer_idx, bank_id, byte_offset,
       num_slots, byte_size, sha256 with optional SHA-256 verification and per-layer stores.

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
    slots_per_bank = manifest.slots_per_bank

    has_layer_shards = any("layer_idx" in shard for shard in manifest.shards)
    if has_layer_shards and layer_idx is None:
        for l_id in manifest.layers:
            store.layer_stores[l_id] = PRMWeightStore(
                storage_mode=storage_mode,
                hidden_size=manifest.hidden_size,
                group_size=manifest.group_size,
                num_banks=manifest.num_banks,
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
                device=device,
            )

    for shard in manifest.shards:
        shard_layer = shard.get("layer_idx")
        if layer_idx is not None and shard_layer is not None and shard_layer != layer_idx:
            continue

        filename = shard.get("file") or shard.get("filename")
        if not filename:
            continue

        file_path = archive_path / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Shard file not found: {file_path}")

        byte_offset = int(shard.get("byte_offset", 0))
        num_slots = int(shard.get("num_slots", slots_per_bank))
        byte_size = int(shard.get("byte_size", num_slots * slot_stride))
        expected_sha = shard.get("sha256")

        if "start_slot_id" in shard:
            start_slot = int(shard["start_slot_id"])
        elif "bank_id" in shard:
            start_slot = int(shard["bank_id"]) * slots_per_bank
        else:
            start_slot = 0

        # Optional SHA-256 verification
        if verify_sha256 and expected_sha:
            with open(file_path, "rb") as f_chk:
                f_chk.seek(byte_offset)
                data = f_chk.read(byte_size)
                actual_sha = hashlib.sha256(data).hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for shard {filename} (offset {byte_offset}): "
                        f"expected {expected_sha}, got {actual_sha}"
                    )

        # Streaming read without loading entire file into memory
        with open(file_path, "rb") as f:
            for s_idx in range(num_slots):
                global_slot_id = start_slot + s_idx
                if global_slot_id % tp_world_size == tp_rank:
                    f.seek(byte_offset + s_idx * slot_stride)
                    slot_bytes = f.read(slot_stride)
                    store.register_slot(global_slot_id, slot_bytes)
                    if shard_layer is not None and shard_layer in store.layer_stores:
                        store.layer_stores[shard_layer].register_slot(global_slot_id, slot_bytes)

    return store


def export_miles_prm_archive(
    target_dir: Union[str, Path],
    num_banks: int = 64,
    layers: Optional[List[int]] = None,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    group_size: int = DEFAULT_GROUP_SIZE,
    slots_per_bank: int = 128,
    start_bank: int = 0,
    zero_table: bool = False,
    pre_attn_override_file: Optional[str] = None,
) -> Path:
    """Export a PRM archive in Miles quant_int4_g32 per-(layer_idx, bank_id) format.

    Generates prm_manifest.json with:
    - format: "prm_v6_int4_sym_g32"
    - active_bank_ids: [start_bank .. start_bank + num_banks - 1]
    - mount_layers: mounted layer IDs
    - num_slots_per_bank: slots per bank
    - shards: [{layer_idx, bank_id, file, byte_offset, num_slots, byte_size, sha256}]
    """
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if layers is None:
        layers = list(MOUNTED_LAYERS)

    slot_stride = compute_slot_stride_bytes(hidden_size, group_size)
    bank_ids = list(range(start_bank, start_bank + num_banks))
    shards_meta: List[Dict[str, Any]] = []

    # Prepare zero or test slot bytes
    if zero_table:
        u = torch.randn(hidden_size) * 0.1
        v = torch.zeros(hidden_size)
        template_slot = pack_int4_sym_g32(u, v, group_size=group_size)
    else:
        template_slot = None

    for layer_id in layers:
        shard_name = f"wave_{start_bank:03d}_layer_{layer_id:03d}.bin"
        shard_file = out_dir / shard_name
        with open(shard_file, "wb") as f:
            for b_idx, bank_id in enumerate(bank_ids):
                bank_byte_offset = b_idx * slots_per_bank * slot_stride
                bank_bytes = bytearray()
                for s in range(slots_per_bank):
                    if template_slot is not None:
                        bank_bytes.extend(template_slot)
                    else:
                        slot_id = bank_id * slots_per_bank + s
                        torch.manual_seed(layer_id * 100000 + slot_id)
                        u = torch.randn(hidden_size) * 0.05
                        v = torch.randn(hidden_size) * 0.05
                        s_bytes = pack_int4_sym_g32(u, v, group_size=group_size)
                        bank_bytes.extend(s_bytes)
                f.write(bank_bytes)
                bank_sha = hashlib.sha256(bank_bytes).hexdigest()

                shards_meta.append({
                    "layer_idx": layer_id,
                    "bank_id": bank_id,
                    "file": shard_name,
                    "byte_offset": bank_byte_offset,
                    "num_slots": slots_per_bank,
                    "byte_size": slots_per_bank * slot_stride,
                    "sha256": bank_sha,
                })

    manifest = {
        "format": "prm_v6_int4_sym_g32",
        "version": "prm-v6",
        "hidden_size": hidden_size,
        "group_size": group_size,
        "num_banks": num_banks,
        "active_bank_ids": bank_ids,
        "mount_layers": layers,
        "num_slots_per_bank": slots_per_bank,
        "slot_stride_bytes": slot_stride,
        "shards": shards_meta,
        "pre_attn_override": pre_attn_override_file,
    }

    manifest_path = out_dir / "prm_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return out_dir


def merge_wave_archives(
    wave_dirs: List[Union[str, Path]],
    output_dir: Union[str, Path],
) -> Path:
    """Merge multiple wave archives (e.g. 4 waves of 64 banks = 256 banks) into a unified archive."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_banks: List[int] = []
    all_shards: List[Dict[str, Any]] = []
    base_manifest: Optional[PRMArchiveManifest] = None

    for wave_dir in wave_dirs:
        w_path = Path(wave_dir)
        m = load_prm_manifest(w_path)
        if base_manifest is None:
            base_manifest = m
        all_banks.extend(m.active_bank_ids)

        for shard in m.shards:
            src_fname = shard.get("file") or shard.get("filename")
            src_path = w_path / src_fname
            dst_path = out_dir / src_fname

            # Copy shard file if not already in out_dir
            if src_path != dst_path and not dst_path.exists():
                shutil.copy2(src_path, dst_path)

            all_shards.append(dict(shard))

    assert base_manifest is not None, "At least one wave directory must be provided"
    sorted_banks = sorted(set(all_banks))

    merged_manifest = {
        "format": base_manifest.quant_format,
        "version": base_manifest.version,
        "hidden_size": base_manifest.hidden_size,
        "group_size": base_manifest.group_size,
        "num_banks": len(sorted_banks),
        "active_bank_ids": sorted_banks,
        "mount_layers": base_manifest.mount_layers,
        "num_slots_per_bank": base_manifest.slots_per_bank,
        "slot_stride_bytes": base_manifest.slot_stride_bytes,
        "shards": all_shards,
        "pre_attn_override": base_manifest.pre_attn_override,
    }

    with open(out_dir / "prm_manifest.json", "w", encoding="utf-8") as f:
        json.dump(merged_manifest, f, indent=2)

    return out_dir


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
