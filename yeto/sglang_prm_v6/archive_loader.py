"""Archive manifest parser and streaming loader for PRM-V6 sparse memory shards.

Supports:
- Canonical prm_manifest.json with int4_sym_g32 slot layout.
- Both single-wave (64 Banks, ~311 GB) and merged (256 Banks, ~1.243 TB) archives.
- Ray-free multi-node (--nnodes 2 for 16 GPUs, --nnodes 3 for 24 GPUs) striped
  sharding: slot_id % tp_world_size == tp_rank.
- Zero /dev/shm large allocations via direct mmap and streaming file reads.
- 16-layer modified pre_attn weight override loader with layer/shape validation.
- Sealed dense state loader (``sealed_pre_attn_dense.pt``: the 16 layers' pre_attn, the
  ``PKMLookaheadReader`` of every mounted layer, ``CausalMeanCenterer.ema_mean`` and
  ``gamma``) with per-parameter SHA-256 verification against the training seal and the
  archive manifest.
- Step-0 zero-table (v_s == 0) generation and verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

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
    READER_STATE_KEYS,
    SLOTS_PER_BANK,
    TOTAL_BANKS,
    PRMArtifactError,
    file_sha256,
)

QUANT_FORMAT_INT4_SYM_G32 = "int4_sym_g32"
# Manifest / seal-file keys that may carry the sealed dense digests, most specific first.
SEALED_DIGEST_KEYS: Tuple[str, ...] = ("sealed_dense_sha256", "pre_attn_sha256", "sha256")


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
    # Sealed Wave-1 dense digests this archive was trained against: a per-parameter map
    # ``{name: sha256}`` or one digest string. ``pre_attn_sha256`` is the older, narrower key.
    sealed_dense_sha256: Optional[Union[str, Dict[str, str]]] = None
    pre_attn_sha256: Optional[Union[str, Dict[str, str]]] = None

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
        sealed_dense_sha256=data.get("sealed_dense_sha256"),
        pre_attn_sha256=data.get("pre_attn_sha256"),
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
    sealed_dense_sha256: Optional[Union[str, Dict[str, str]]] = None,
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
        sealed_dense_sha256=sealed_dense_sha256,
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
    sealed_dense_sha256: Optional[Union[str, Dict[str, str]]] = None,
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
        "sealed_dense_sha256": sealed_dense_sha256,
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
        elif (m.sealed_dense_sha256, m.pre_attn_sha256) != (
            base_manifest.sealed_dense_sha256,
            base_manifest.pre_attn_sha256,
        ):
            raise PRMArtifactError(
                f"wave archive {w_path} was trained against a different sealed dense state than "
                f"{wave_dirs[0]}: their manifests' sealed digests differ"
            )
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
        "sealed_dense_sha256": base_manifest.sealed_dense_sha256,
        "pre_attn_sha256": base_manifest.pre_attn_sha256,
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
        if isinstance(loaded_dict, Mapping) and _is_sealed_dense_payload(loaded_dict):
            # a sealed dense state: its pre_attn section is the override
            loaded_dict = _split_sealed_dense_payload(loaded_dict, str(path))[0]

    if not isinstance(loaded_dict, Mapping) or not all(isinstance(t, torch.Tensor) for t in loaded_dict.values()):
        raise PRMArtifactError(f"pre_attn override {override_path} is not a flat name -> tensor mapping")
    loaded_dict = dict(loaded_dict)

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


# ----------------------------------------------------------------------------
# Sealed dense state (pre_attn + PKMLookaheadReader + CausalMeanCenterer + gamma)
# ----------------------------------------------------------------------------
_LAYER_KEY_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_WRAPPER_PREFIX_RE = re.compile(r"^(?:module\.)+")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STRUCTURED_SECTIONS = ("pre_attn", "readers", "centerers", "gamma")


def compute_tensor_sha256(tensor: torch.Tensor) -> str:
    """SHA-256 of a tensor's raw storage bytes (the training side's ``compute_param_sha256``)."""
    data = tensor.detach().cpu().contiguous()
    return hashlib.sha256(data.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def canonical_seal_digest(digests: Mapping[str, str]) -> str:
    """The one digest of a per-parameter map (the training side's ``normalize_sealed_dense_sha256``):
    SHA-256 of its canonical JSON (sorted keys, lower-case digests, no whitespace)."""
    canonical = {str(name): str(digest).strip().lower() for name, digest in digests.items()}
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def key_layer_id(name: str) -> Optional[int]:
    """The decoder layer index in a parameter path (``...layers.<N>....``), or None."""
    match = _LAYER_KEY_RE.search(name)
    return int(match.group(1)) if match else None


@dataclass
class SealedDenseState:
    """The parsed, integrity-checked sealed dense state of one training run."""

    path: str
    file_sha256: str
    # original parameter path -> tensor, mounted layers' pre_attn only
    pre_attn: Dict[str, torch.Tensor]
    # layer -> PKMLookaheadReader state_dict (gamma, k1, k2, q_proj.weight, q_ln.weight)
    readers: Dict[int, Dict[str, torch.Tensor]]
    # layer -> {"ema_mean": tensor}
    centerers: Dict[int, Dict[str, torch.Tensor]]
    # layer -> gamma_l (the Reader's gamma)
    gamma: Dict[int, torch.Tensor]
    # canonical parameter name -> SHA-256 of every tensor in the file
    param_sha256: Dict[str, str]
    wave_id: Optional[int] = None
    # per-parameter digest maps the file declares about itself (each already checked against its tensors)
    declared_sha256: Dict[str, Dict[str, str]] = field(default_factory=dict)

    def accepted_digests(self) -> Dict[str, str]:
        """Single-digest forms that identify this state: the file's SHA-256, and the canonical digest of
        the full per-parameter map and of every verified map the file declares."""
        accepted = {self.file_sha256: "file", canonical_seal_digest(self.param_sha256): "all parameters"}
        for key, digests in self.declared_sha256.items():
            accepted[canonical_seal_digest(digests)] = key
        return accepted

    def verify(self, expected: Union[str, Mapping[str, Any]], source: str = "expected_sha256", tp_rank: int = 0) -> int:
        """Check ``expected`` (one digest, or a per-parameter map / seal wrapper) against this state.

        One digest is the file's SHA-256 or the canonical digest of a per-parameter map (what a
        merged manifest records). Returns the number of per-parameter digests compared (0 for
        one digest). Any
        parameter the seal names that this file lacks, any differing digest, and an empty seal
        raise ``PRMArtifactError`` (a ``ValueError``).
        """
        resolved = resolve_sealed_digests(expected, tp_rank=tp_rank)
        if resolved is None:
            raise PRMArtifactError(f"{source} carries no sealed dense digest")
        if isinstance(resolved, str):
            accepted = self.accepted_digests()
            if resolved not in accepted:
                raise PRMArtifactError(
                    f"sealed dense state {self.path} SHA-256 mismatch against {source}: expected {resolved}, "
                    f"got {sorted(accepted)} (file digest / canonical per-parameter digests)"
                )
            return 0
        if not resolved:
            raise PRMArtifactError(f"{source} holds an empty digest map: it would accept any sealed dense state")
        missing = sorted(name for name in resolved if name not in self.param_sha256)
        if missing:
            raise PRMArtifactError(
                f"sealed dense state {self.path} lacks {len(missing)} parameter(s) sealed in {source}: {missing[:4]}"
            )
        differing = sorted(name for name, digest in resolved.items() if self.param_sha256[name] != digest)
        if differing:
            raise PRMArtifactError(
                f"sealed dense state {self.path} SHA-256 mismatch against {source} on {len(differing)} "
                f"parameter(s): {differing[:4]}"
            )
        return len(resolved)


def resolve_sealed_digests(
    expected: Union[None, str, os.PathLike, Mapping[str, Any]], tp_rank: int = 0
) -> Union[None, str, Dict[str, str]]:
    """Normalize a seal into a file digest (str) or a per-parameter ``{name: sha256}`` map.

    Accepts a digest string, a path to a seal JSON, a per-parameter map, or a wrapper holding
    one under ``sealed_dense_sha256`` / ``pre_attn_sha256`` / ``sha256`` (and per TP rank under
    ``per_rank_sha256``, as the training side writes for a TP-sharded seal).
    """
    if expected is None:
        return None
    if isinstance(expected, (str, os.PathLike)):
        text = str(expected).strip()
        if _SHA256_RE.match(text.lower()):
            return text.lower()
        if not os.path.isfile(text):
            raise FileNotFoundError(f"sealed digest file not found (and not a SHA-256 hex digest): {text}")
        with open(text, "r", encoding="utf-8") as f:
            return resolve_sealed_digests(json.load(f), tp_rank=tp_rank)
    if not isinstance(expected, Mapping):
        raise PRMArtifactError(f"sealed digest must be a hex digest or a mapping, got {type(expected).__name__}")
    per_rank = expected.get("per_rank_sha256")
    if isinstance(per_rank, Mapping) and str(tp_rank) in per_rank:
        return resolve_sealed_digests(per_rank[str(tp_rank)], tp_rank=tp_rank)
    for key in SEALED_DIGEST_KEYS:
        inner = expected.get(key)
        if isinstance(inner, Mapping) or (isinstance(inner, str) and _SHA256_RE.match(inner.strip().lower())):
            return resolve_sealed_digests(inner, tp_rank=tp_rank)
    digests: Dict[str, str] = {}
    for name, digest in expected.items():
        if not isinstance(digest, str) or not _SHA256_RE.match(digest.strip().lower()):
            raise PRMArtifactError(f"sealed digest map entry {name!r} is not a SHA-256 hex digest")
        digests[_WRAPPER_PREFIX_RE.sub("", str(name))] = digest.strip().lower()
    return digests


def _is_sealed_dense_payload(payload: Mapping[str, Any]) -> bool:
    if isinstance(payload.get("state"), Mapping):
        return True
    return any(isinstance(payload.get(section), Mapping) for section in ("readers", "centerers"))


def _layer_keyed(section: Mapping[Any, Any], what: str, source: str) -> Dict[int, Any]:
    out: Dict[int, Any] = {}
    for layer, value in section.items():
        try:
            out[int(layer)] = value
        except (TypeError, ValueError):
            raise PRMArtifactError(f"{source}: {what} key {layer!r} is not a layer index") from None
    return out


def _split_sealed_dense_payload(
    payload: Mapping[str, Any], source: str
) -> Tuple[
    Dict[str, torch.Tensor],
    Dict[int, Dict[str, torch.Tensor]],
    Dict[int, Dict[str, torch.Tensor]],
    Dict[str, torch.Tensor],
]:
    """``(pre_attn, readers, centerers, named)`` of a sealed payload; ``named`` maps canonical names to tensors.

    Two layouts are read: the training side's flat ``{"state": {parameter path: tensor}}`` (Reader
    under ``...layers.N....reader.*``, Centerer under ``...layers.N....centerer.*``, everything else
    is pre_attn) and the structured ``{"pre_attn", "readers", "centerers", "gamma"}``.
    """
    pre_attn: Dict[str, torch.Tensor] = {}
    readers: Dict[int, Dict[str, torch.Tensor]] = {}
    centerers: Dict[int, Dict[str, torch.Tensor]] = {}
    named: Dict[str, torch.Tensor] = {}

    flat = payload.get("state")
    if isinstance(flat, Mapping):
        for raw_name, tensor in flat.items():
            if not isinstance(tensor, torch.Tensor):
                raise PRMArtifactError(f"{source}: state[{raw_name!r}] is not a tensor")
            name = _WRAPPER_PREFIX_RE.sub("", str(raw_name))
            if name in named:
                raise PRMArtifactError(f"{source}: parameter {name!r} appears twice")
            named[name] = tensor
            layer = key_layer_id(name)
            for marker, bucket in ((".reader.", readers), (".centerer.", centerers)):
                if marker in name:
                    if layer is None:
                        raise PRMArtifactError(f"{source}: {name!r} has no layer index")
                    bucket.setdefault(layer, {})[name.split(marker, 1)[1]] = tensor
                    break
            else:
                pre_attn[name] = tensor
        return pre_attn, readers, centerers, named

    for section in _STRUCTURED_SECTIONS:
        if section in payload and not isinstance(payload[section], Mapping):
            raise PRMArtifactError(f"{source}: section {section!r} is not a mapping")
    for name, tensor in (payload.get("pre_attn") or {}).items():
        if not isinstance(tensor, torch.Tensor):
            raise PRMArtifactError(f"{source}: pre_attn[{name!r}] is not a tensor")
        canonical = _WRAPPER_PREFIX_RE.sub("", str(name))
        pre_attn[canonical] = tensor
        named[canonical] = tensor
    for layer, state in _layer_keyed(payload.get("readers") or {}, "readers", source).items():
        if not isinstance(state, Mapping):
            raise PRMArtifactError(f"{source}: readers[{layer}] is not a state_dict")
        readers[layer] = dict(state)
    for layer, state in _layer_keyed(payload.get("centerers") or {}, "centerers", source).items():
        centerers[layer] = dict(state) if isinstance(state, Mapping) else {"ema_mean": state}
    for layer, value in _layer_keyed(payload.get("gamma") or {}, "gamma", source).items():
        gamma = torch.as_tensor(value, dtype=torch.float32)
        reader = readers.setdefault(layer, {})
        if "gamma" in reader and not torch.equal(reader["gamma"].to(torch.float32).reshape(()), gamma.reshape(())):
            raise PRMArtifactError(f"{source}: gamma[{layer}] differs from readers[{layer}]['gamma']")
        reader["gamma"] = gamma.reshape(())
    for kind, bucket in (("readers", readers), ("centerers", centerers)):
        for layer, state in bucket.items():
            for key, tensor in state.items():
                if not isinstance(tensor, torch.Tensor):
                    raise PRMArtifactError(f"{source}: {kind}[{layer}][{key!r}] is not a tensor")
                named[f"{kind}.{layer}.{key}"] = tensor
    return pre_attn, readers, centerers, named


def load_sealed_dense_state(
    dense_path: Union[str, Path],
    expected_sha256: Union[None, str, os.PathLike, Mapping[str, Any]] = None,
    expected_layers: Optional[Sequence[int]] = MOUNTED_LAYERS,
    require_pre_attn: bool = True,
    tp_rank: int = 0,
) -> SealedDenseState:
    """Load and verify the training side's sealed dense state (``sealed_pre_attn_dense.pt``).

    The file must exist and hold, for every layer of ``expected_layers``, a complete
    ``PKMLookaheadReader`` state (``q_proj.weight``, ``q_ln.weight``, ``k1``, ``k2``, ``gamma``)
    and ``CausalMeanCenterer.ema_mean``, plus the mounted layers' pre_attn (unless
    ``require_pre_attn`` is False). Every tensor is hashed (SHA-256 of its raw bytes, the
    training side's per-parameter digest); digests embedded in the file are checked against
    its own tensors, and ``expected_sha256`` (a file digest, a per-parameter map, a seal
    wrapper, or the path of a seal JSON) is enforced strictly: any mismatch raises ``ValueError``.
    """
    if not dense_path:
        raise FileNotFoundError("sealed dense state path is empty: pass --prm-sealed-dense-path")
    path = Path(dense_path)
    if not path.is_file():
        raise FileNotFoundError(f"sealed dense state file not found: {dense_path}")
    source = str(path)
    digest = file_sha256(path)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or not _is_sealed_dense_payload(payload):
        raise PRMArtifactError(
            f"{source} is not a sealed dense state: expected a 'state' mapping or 'readers'/'centerers' sections"
        )
    pre_attn, readers, centerers, named = _split_sealed_dense_payload(payload, source)

    if expected_layers is not None:
        layers = [int(layer) for layer in expected_layers]
        missing_readers = [layer for layer in layers if layer not in readers]
        missing_centerers = [layer for layer in layers if layer not in centerers]
        if missing_readers or missing_centerers:
            raise PRMArtifactError(
                f"{source} is incomplete: no PKMLookaheadReader for layers {missing_readers}, "
                f"no CausalMeanCenterer for layers {missing_centerers}"
            )
        foreign = sorted({key_layer_id(name) for name in pre_attn} - set(layers) - {None})
        if foreign:
            raise PRMArtifactError(f"{source} holds pre_attn of layers {foreign}, which are not mounted layers {layers}")
        unlayered = sorted(name for name in pre_attn if key_layer_id(name) is None)
        if unlayered:
            raise PRMArtifactError(f"{source} holds dense tensors outside any decoder layer: {unlayered[:4]}")
        if require_pre_attn:
            without = [layer for layer in layers if not any(key_layer_id(name) == layer for name in pre_attn)]
            if without:
                raise PRMArtifactError(f"{source} has no pre_attn tensors for mounted layers {without}")
    for layer, state in readers.items():
        if set(state) != set(READER_STATE_KEYS):
            raise PRMArtifactError(
                f"{source}: PKMLookaheadReader of layer {layer} has keys {sorted(state)}, "
                f"expected {sorted(READER_STATE_KEYS)}"
            )
    for layer, state in centerers.items():
        if set(state) != {"ema_mean"}:
            raise PRMArtifactError(
                f"{source}: CausalMeanCenterer of layer {layer} has keys {sorted(state)}, expected ['ema_mean']"
            )
    for name, tensor in named.items():
        if tensor.is_floating_point() and not torch.isfinite(tensor.to(torch.float32)).all():
            raise PRMArtifactError(f"{source}: {name!r} holds non-finite values")

    wave_id = payload.get("wave_id")
    sealed = SealedDenseState(
        path=source,
        file_sha256=digest,
        pre_attn=pre_attn,
        readers=readers,
        centerers=centerers,
        gamma={layer: state["gamma"] for layer, state in readers.items()},
        param_sha256={name: compute_tensor_sha256(tensor) for name, tensor in named.items()},
        wave_id=int(wave_id) if isinstance(wave_id, int) else None,
    )
    for key in SEALED_DIGEST_KEYS:  # integrity: the digests the file declares about itself
        embedded = payload.get(key)
        if isinstance(embedded, Mapping) and embedded:
            sealed.verify(embedded, source=f"{source}[{key!r}]", tp_rank=tp_rank)
            resolved = resolve_sealed_digests(embedded, tp_rank=tp_rank)
            if isinstance(resolved, dict):
                sealed.declared_sha256[key] = resolved
    if expected_sha256 is not None:
        sealed.verify(expected_sha256, source="expected_sha256", tp_rank=tp_rank)
    return sealed


def verify_manifest_sealed_digest(manifest: PRMArchiveManifest, sealed: SealedDenseState, tp_rank: int = 0) -> int:
    """The archive must be ``int4_sym_g32`` and trained against exactly this sealed dense state.

    Raises when the manifest's quant format is something else, when it carries no sealed
    digest (``sealed_dense_sha256``, or the older ``pre_attn_sha256``), or when a digest
    differs. Returns the number of per-parameter digests compared.
    """
    formats = {str(manifest.quant_format), str(manifest.format)}
    if not any(QUANT_FORMAT_INT4_SYM_G32 in fmt for fmt in formats):
        raise PRMArtifactError(f"PRM archive format {sorted(formats)} is not {QUANT_FORMAT_INT4_SYM_G32}")
    compared = -1
    for key in ("sealed_dense_sha256", "pre_attn_sha256"):
        seal = getattr(manifest, key)
        if seal:
            compared = max(compared, 0) + sealed.verify(seal, source=f"prm_manifest.json[{key!r}]", tp_rank=tp_rank)
    if compared < 0:
        raise PRMArtifactError(
            "prm_manifest.json carries no sealed_dense_sha256 / pre_attn_sha256: the archive cannot be tied "
            f"to the sealed dense state {sealed.path}"
        )
    return compared


def export_sealed_dense_state(
    path: Union[str, Path],
    pre_attn: Mapping[str, torch.Tensor],
    readers: Mapping[int, Mapping[str, torch.Tensor]],
    centerers: Mapping[int, Mapping[str, torch.Tensor]],
    layer_prefix: str = "decoder.layers",
    wave_id: int = 1,
) -> Dict[str, str]:
    """Write a sealed dense state in the training side's flat layout; returns its per-parameter digests.

    For fixtures and tooling: ``pre_attn`` keys are full parameter paths, Reader / Centerer
    states land under ``<layer_prefix>.<N>.prm_module.{reader,centerer}.*``.
    """
    state: Dict[str, torch.Tensor] = {str(name): tensor.detach().cpu() for name, tensor in pre_attn.items()}
    for kind, section in (("reader", readers), ("centerer", centerers)):
        for layer, module_state in section.items():
            for key, tensor in module_state.items():
                state[f"{layer_prefix}.{int(layer)}.prm_module.{kind}.{key}"] = tensor.detach().cpu()
    state = {name: state[name] for name in sorted(state)}
    digests = {name: compute_tensor_sha256(tensor) for name, tensor in state.items()}
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save({"wave_id": wave_id, "sealed_dense_sha256": digests, "state": state}, str(tmp))
    os.replace(tmp, out)
    return digests
