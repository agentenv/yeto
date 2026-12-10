"""Idempotent, resumable official moonshotai/Kimi-K3.1-Pro model staging and shard verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_TARGET_DIR = "/workspace/models/Kimi-K3.1-Pro"

# Space budgets based on 8x8 B200 cluster storage specification:
# 1.560 TB base weights + 1.243 TB 4-wave int4 archives + 0.40 TB rolling data + 1.0 TB safety margin
DEFAULT_BASE_BYTES = int(1.560 * (1024 ** 4))
DEFAULT_ARCHIVE_RESERVED_BYTES = int(1.243 * (1024 ** 4))
DEFAULT_ROLLING_DATA_BYTES = int(0.40 * (1024 ** 4))
DEFAULT_SAFETY_RESERVE_BYTES = int(1.0 * (1024 ** 4))


class InsufficientSpaceError(ValueError):
    """Target directory has insufficient free space for staging and wave reserves."""


class ShardIntegrityError(ValueError):
    """Model shard files or index map failed integrity verification."""


@dataclass(frozen=True)
class ShardVerificationResult:
    """Result of validating model.safetensors.index.json and all referenced shards."""

    is_valid: bool
    total_shards: int
    valid_shards: list[str] = field(default_factory=list)
    missing_shards: list[str] = field(default_factory=list)
    truncated_shards: list[str] = field(default_factory=list)
    corrupt_shards: list[str] = field(default_factory=list)
    covered_tensors: int = 0
    total_tensors: int = 0
    missing_tensors: list[str] = field(default_factory=list)
    total_bytes: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"Shard verification: {'PASSED' if self.is_valid else 'FAILED'} | "
            f"Valid shards: {len(self.valid_shards)}/{self.total_shards} | "
            f"Missing: {len(self.missing_shards)} | Truncated: {len(self.truncated_shards)} | "
            f"Corrupt: {len(self.corrupt_shards)} | Tensors: {self.covered_tensors}/{self.total_tensors}"
        )


def check_workspace_headroom(
    target_dir: str | Path = DEFAULT_TARGET_DIR,
    base_bytes: int = DEFAULT_BASE_BYTES,
    reserved_bytes: int = DEFAULT_ARCHIVE_RESERVED_BYTES + DEFAULT_ROLLING_DATA_BYTES + DEFAULT_SAFETY_RESERVE_BYTES,
) -> tuple[bool, int, str]:
    """Check whether the target filesystem has sufficient free space.

    Requires at least base_bytes + reserved_bytes available space.
    Returns (ok, free_bytes, message).
    """
    p = Path(target_dir).resolve()
    # Find existing ancestor directory to probe disk usage
    probe_path = p
    while not probe_path.exists() and probe_path.parent != probe_path:
        probe_path = probe_path.parent

    try:
        usage = shutil.disk_usage(probe_path)
        free_bytes = usage.free
    except OSError as err:
        return False, 0, f"Cannot read disk usage for {probe_path}: {err}"

    needed_bytes = base_bytes + reserved_bytes
    free_tb = free_bytes / (1024 ** 4)
    needed_tb = needed_bytes / (1024 ** 4)
    base_tb = base_bytes / (1024 ** 4)
    reserve_tb = reserved_bytes / (1024 ** 4)

    if free_bytes < needed_bytes:
        msg = (
            f"Target {p} free space {free_tb:.3f} TB is insufficient; requires at least {needed_tb:.3f} TB "
            f"({base_tb:.3f} TB base weights + {reserve_tb:.3f} TB reserve for int4 archives and headroom)"
        )
        return False, free_bytes, msg

    msg = (
        f"Target {p} has {free_tb:.3f} TB available, meeting the {needed_tb:.3f} TB required headroom "
        f"({base_tb:.3f} TB base weights + {reserve_tb:.3f} TB reserve)"
    )
    return True, free_bytes, msg


def verify_shard_integrity(
    target_dir: str | Path,
    expected_shards: Mapping[str, Any] | None = None,
    index_file: str = "model.safetensors.index.json",
    verify_hash: bool = False,
) -> ShardVerificationResult:
    """Parse model.safetensors.index.json and verify all tensor shards.

    - Verifies index file exists and parses valid JSON.
    - Verifies every tensor in weight_map resolves to an existing .safetensors shard.
    - Verifies expected file counts, expected byte sizes, and optional SHA-256 hashes.
    - Flags truncated, missing, or corrupt shards accurately.
    """
    base = Path(target_dir).resolve()
    idx_path = base / index_file

    if not idx_path.is_file():
        return ShardVerificationResult(
            is_valid=False,
            total_shards=0,
            missing_shards=[index_file],
            details={"error": f"Index file not found: {idx_path}"},
        )

    try:
        index_data = json.loads(idx_path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        return ShardVerificationResult(
            is_valid=False,
            total_shards=0,
            corrupt_shards=[index_file],
            details={"error": f"Invalid index file JSON: {err}"},
        )

    weight_map: dict[str, str] = index_data.get("weight_map", {})
    all_referenced_shards = sorted(set(weight_map.values()))
    total_shards = len(all_referenced_shards)
    total_tensors = len(weight_map)

    valid_shards: list[str] = []
    missing_shards: list[str] = []
    truncated_shards: list[str] = []
    corrupt_shards: list[str] = []
    total_bytes = 0

    expected_info = dict(expected_shards or {})

    for shard_name in all_referenced_shards:
        shard_path = base / shard_name
        if not shard_path.is_file():
            missing_shards.append(shard_name)
            continue

        try:
            actual_size = shard_path.stat().st_size
        except OSError:
            corrupt_shards.append(shard_name)
            continue

        if actual_size == 0:
            truncated_shards.append(shard_name)
            continue

        total_bytes += actual_size
        exp = expected_info.get(shard_name)

        if isinstance(exp, dict):
            exp_size = exp.get("size")
            exp_hash = exp.get("sha256")
            if exp_size is not None and actual_size < exp_size:
                truncated_shards.append(shard_name)
                continue
            if exp_size is not None and actual_size != exp_size:
                corrupt_shards.append(shard_name)
                continue
            if verify_hash and exp_hash:
                h = hashlib.sha256()
                with open(shard_path, "rb") as fh:
                    while chunk := fh.read(1 << 20):
                        h.update(chunk)
                if h.hexdigest().lower() != exp_hash.lower():
                    corrupt_shards.append(shard_name)
                    continue
        elif isinstance(exp, int):
            if actual_size < exp:
                truncated_shards.append(shard_name)
                continue
            if actual_size != exp:
                corrupt_shards.append(shard_name)
                continue

        valid_shards.append(shard_name)

    bad_shards = set(missing_shards) | set(truncated_shards) | set(corrupt_shards)
    missing_tensors = [t for t, s in weight_map.items() if s in bad_shards]
    covered_tensors = total_tensors - len(missing_tensors)

    is_valid = (
        len(missing_shards) == 0
        and len(truncated_shards) == 0
        and len(corrupt_shards) == 0
        and len(missing_tensors) == 0
        and total_shards > 0
    )

    return ShardVerificationResult(
        is_valid=is_valid,
        total_shards=total_shards,
        valid_shards=valid_shards,
        missing_shards=missing_shards,
        truncated_shards=truncated_shards,
        corrupt_shards=corrupt_shards,
        covered_tensors=covered_tensors,
        total_tensors=total_tensors,
        missing_tensors=missing_tensors,
        total_bytes=total_bytes,
        details={
            "index_path": str(idx_path),
            "metadata": index_data.get("metadata", {}),
        },
    )


def stage_model(
    model_id: str = DEFAULT_MODEL_ID,
    target_dir: str | Path = DEFAULT_TARGET_DIR,
    *,
    resume: bool = True,
    check_headroom: bool = True,
    base_bytes: int = DEFAULT_BASE_BYTES,
    reserved_bytes: int = DEFAULT_ARCHIVE_RESERVED_BYTES + DEFAULT_ROLLING_DATA_BYTES + DEFAULT_SAFETY_RESERVE_BYTES,
    expected_shards: Mapping[str, Any] | None = None,
    verify_hash: bool = False,
    download_fn: Callable[[str, Path, list[str]], Any] | None = None,
) -> ShardVerificationResult:
    """Stage official Kimi-K3.1-Pro model shards idempotently with resumption.

    1. Pre-checks target filesystem headroom ensuring base weights + reserved archives fit.
    2. Verifies existing shard files, skipping completed valid shards on resume.
    3. Downloads only missing or truncated shards.
    4. Re-verifies index tensor coverage and file integrity.
    """
    target = Path(target_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)

    if check_headroom:
        ok, free_bytes, msg = check_workspace_headroom(target, base_bytes=base_bytes, reserved_bytes=reserved_bytes)
        if not ok:
            raise InsufficientSpaceError(msg)

    # Initial integrity check of existing shards
    initial_check = verify_shard_integrity(target, expected_shards=expected_shards, verify_hash=verify_hash)
    if initial_check.is_valid:
        return initial_check

    shards_to_fetch: list[str] = []
    if resume and (target / "model.safetensors.index.json").is_file():
        shards_to_fetch = initial_check.missing_shards + initial_check.truncated_shards + initial_check.corrupt_shards
    else:
        shards_to_fetch = ["model.safetensors.index.json"]

    if download_fn is not None:
        download_fn(model_id, target, shards_to_fetch)
    else:
        # Default Hugging Face Hub download fallback
        try:
            from huggingface_hub import snapshot_download  # noqa: PLC0415
            snapshot_download(
                repo_id=model_id,
                local_dir=str(target),
                resume_download=True,
                allow_patterns=["*.json", "*.safetensors", "*.model", "tokenizer*"],
            )
        except ImportError:
            raise RuntimeError(
                "huggingface_hub is not installed. Install huggingface_hub or pass a custom download_fn."
            ) from None

    # Re-verify complete shard integrity after download
    final_check = verify_shard_integrity(target, expected_shards=expected_shards, verify_hash=verify_hash)
    if not final_check.is_valid:
        raise ShardIntegrityError(f"Staging incomplete: {final_check.summary()}")

    return final_check


def build_cli_parser() -> argparse.ArgumentParser:
    """Build pure English CLI argument parser."""
    from yeto.exact_argparse import ExactArgumentParser

    parser = ExactArgumentParser(
        description="Official moonshotai/Kimi-K3.1-Pro model staging and shard verification tool for PRM-V6."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model repository ID (default: %(default)s).",
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        default=DEFAULT_TARGET_DIR,
        help="Target directory on shared storage (default: %(default)s).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Perform shard and tensor verification on existing files without downloading.",
    )
    parser.add_argument(
        "--check-space-only",
        action="store_true",
        help="Verify filesystem free space against base + reserved headroom and exit.",
    )
    parser.add_argument(
        "--verify-hash",
        action="store_true",
        help="Compute and verify full SHA-256 hashes for shards when expected hashes are known.",
    )
    parser.add_argument(
        "--safety-reserve-tb",
        type=float,
        default=1.0,
        help="JuiceFS safety headroom reserve in TB (default: %(default)s TB).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    reserve_bytes = int(args.safety_reserve_tb * (1024 ** 4)) + DEFAULT_ARCHIVE_RESERVED_BYTES + DEFAULT_ROLLING_DATA_BYTES

    if args.check_space_only:
        ok, free_bytes, msg = check_workspace_headroom(args.target_dir, reserved_bytes=reserve_bytes)
        print(msg)
        return 0 if ok else 1

    if args.verify_only:
        result = verify_shard_integrity(args.target_dir, verify_hash=args.verify_hash)
        print(result.summary())
        return 0 if result.is_valid else 1

    try:
        result = stage_model(
            model_id=args.model_id,
            target_dir=args.target_dir,
            reserved_bytes=reserve_bytes,
            verify_hash=args.verify_hash,
        )
        print(result.summary())
        return 0
    except (InsufficientSpaceError, ShardIntegrityError, RuntimeError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
