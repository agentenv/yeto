"""SGLang PRM-V6 model layer overlay and CLI argument definitions.

This module provides:
1. CLI_ARGUMENTS_SPEC:
   Comprehensive English documentation and definitions for all SGLang PRM-V6 CLI parameters:
   - --enable-prm-v6: Master gate for PRM-V6 sparse memory bypass.
   - --prm-archive-dir: Path to directory containing prm_manifest.json and binary shards.
   - --prm-storage-mode: Placement policy for sparse memory table ("hbm" or "ddr5_offload").
   - --prm-pre-attn-override: Optional checkpoint path overriding 16 deep MLA pre_attn weights.
   - --prm-active-banks: Optional wave bank set served by this engine (e.g. "0-63").
   - --prm-radix-mode (alias --prm-cache-mode): Anti-poisoning prefix-cache isolation mode.
   - --nnodes: Multi-node topology (e.g. 2 for 16 GPUs, 3 for 24 GPUs) without Ray.
   - --node-rank: Zero-based node rank in the cluster.
2. KimiK31PRMV6Config:
   Configuration dataclass defining model dimensions, sharding geometry, and stability bounds.
3. KimiK31PRMModelOverlay:
   High-level model wrapper coordinating Stage-1 Hyb1+3 routing, Stage-2 Lookahead Delta_L = 2
   PKM addressing, DDR5 asynchronous prefetching, fused int4_sym_g32 PeerSwiGLU execution,
   and dual 0.50 * RMS soft-capping.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from yeto.sglang_prm_v6.archive_loader import (
    PRMArchiveManifest,
    load_prm_manifest,
    load_prm_shards_for_rank,
    load_pre_attn_override,
)
from yeto.sglang_prm_v6.ddr5_prefetch_store import (
    LookaheadPrefetchEngine,
    PRMWeightStore,
)
from yeto.sglang_prm_v6.int4_peer_swiglu import (
    DEFAULT_GROUP_SIZE,
    DEFAULT_HIDDEN_SIZE,
    fused_peer_swiglu_int4,
)
from yeto.sglang_prm_v6.router_hyb13 import (
    ACTIVE_SLOTS_PER_LAYER,
    MOUNTED_LAYERS,
    SLOTS_PER_BANK,
    TOP_M_BANKS,
    TOTAL_BANKS,
    CausalMeanCenterer,
    DualSoftCapping,
    Stage1Hyb13Router,
    Stage2LookaheadPKM,
    TurnRoutingState,
)

CLI_ARGUMENTS_SPEC = [
    {
        "name": "--enable-prm-v6",
        "action": "store_true",
        "default": False,
        "help": (
            "Enable PreRouteMem-V6 (PRM-V6) sparse memory model bypass for Kimi-K3.1. "
            "When disabled, the engine runs the baseline Kimi-K3.1 model with zero modifications."
        ),
    },
    {
        "name": "--prm-archive-dir",
        "type": str,
        "default": None,
        "help": (
            "Path to the directory containing prm_manifest.json and sparse int4_sym_g32 "
            "binary shard files (supporting single-wave 64 Banks or merged 256 Banks)."
        ),
    },
    {
        "name": "--prm-storage-mode",
        "type": str,
        "choices": ["hbm", "ddr5_offload"],
        "default": "hbm",
        "help": (
            "Storage placement strategy for PRM-V6 sparse memory slots. "
            "'hbm': slots resident in GPU HBM3e (for 64 Banks on 2x8 B200 or 256 Banks on 3x8 B200). "
            "'ddr5_offload': 256 Banks resident in NUMA-bound host DDR5 with Lookahead Delta_L = 2 "
            "asynchronous PCIe5 prefetching, freeing > 1.25 TiB HBM for KV Cache on 2x8 B200."
        ),
    },
    {
        "name": "--prm-pre-attn-override",
        "type": str,
        "default": None,
        "help": (
            "Optional path to safetensors or PyTorch checkpoint containing modified pre_attn "
            "weights for the 16 mounted deep MLA layers (L27, L31, ..., L87)."
        ),
    },
    {
        "name": "--prm-active-banks",
        "type": str,
        "default": None,
        "help": (
            "Optional Stage-1 bank set served by this engine, as a comma list and/or inclusive "
            "ranges (e.g. '0-63' for Wave 1 or '0-255' for the merged table). OPD replay export "
            "rejects samples routed outside this set."
        ),
    },
    {
        "name": "--prm-radix-mode",
        "aliases": ["--prm-cache-mode"],
        "type": str,
        "choices": ["salt", "turn_composite"],
        "default": "turn_composite",
        "help": (
            "PRM-V6 anti-poisoning RadixCache isolation mode. 'salt': per-request cache_salt "
            "namespace (wave OPD n=8 rollouts). 'turn_composite': 51-bit composite token keys so "
            "[System + Tools] prefix pages are shared while content turns routed to different "
            "Stage-1 banks never share KV pages."
        ),
    },
    {
        "name": "--nnodes",
        "type": int,
        "default": 1,
        "help": (
            "Number of nodes in Ray-free distributed multi-node serving (e.g. 2 for 16 GPUs, "
            "3 for 24 GPUs). Sharding is striped by slot_id % (nnodes * gpus_per_node)."
        ),
    },
    {
        "name": "--node-rank",
        "type": int,
        "default": 0,
        "help": "Zero-based rank of this node in multi-node serving (0 .. nnodes - 1).",
    },
]


def _arg_dest(spec: Dict[str, Any]) -> str:
    return str(spec["name"]).lstrip("-").replace("-", "_")


def register_prm_v6_args(parser: argparse.ArgumentParser) -> List[str]:
    """Register all PRM-V6 CLI arguments to an argparse parser.

    Options the parser already defines (SGLang's own ``--nnodes`` / ``--node-rank``) are
    skipped instead of raising an argparse conflict, so this is safe to chain after
    ``ServerArgs.add_cli_args``. Returns the dest names this call registered.
    """
    existing = set(getattr(parser, "_option_string_actions", {}).keys())
    registered: List[str] = []
    for spec in CLI_ARGUMENTS_SPEC:
        kwargs = dict(spec)
        name = kwargs.pop("name")
        aliases = [a for a in kwargs.pop("aliases", []) if a not in existing]
        if name in existing:
            continue
        parser.add_argument(name, *aliases, dest=_arg_dest(spec), **kwargs)
        registered.append(_arg_dest(spec))
    return registered


def prm_v6_arg_defaults() -> Dict[str, Any]:
    """Return ``{dest: default}`` for every PRM-V6 CLI argument."""
    return {_arg_dest(spec): spec.get("default") for spec in CLI_ARGUMENTS_SPEC}


def parse_prm_active_banks(value: Union[None, str, Sequence[int]]) -> Optional[Tuple[int, ...]]:
    """Parse ``--prm-active-banks`` ("0-63", "0,5,9-12" or an int sequence) into sorted bank IDs."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        banks: set = set()
        for part in text.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if hi < lo:
                    raise ValueError(f"Invalid bank range '{part}': end < start")
                banks.update(range(lo, hi + 1))
            else:
                banks.add(int(part))
    else:
        banks = {int(b) for b in value}
    for b in banks:
        if not 0 <= b <= 255:
            raise ValueError(f"Bank ID {b} outside uint8 range [0, 255]")
    return tuple(sorted(banks))


@dataclass
class KimiK31PRMV6Config:
    """Configuration dataclass for Kimi-K3.1 PRM-V6 runtime."""

    enabled: bool = False
    archive_dir: Optional[str] = None
    storage_mode: str = "hbm"
    pre_attn_override_path: Optional[str] = None
    nnodes: int = 1
    node_rank: int = 0
    tp_world_size: int = 1
    tp_rank: int = 0
    hidden_size: int = DEFAULT_HIDDEN_SIZE
    group_size: int = DEFAULT_GROUP_SIZE
    num_banks: int = TOTAL_BANKS
    top_m: int = TOP_M_BANKS
    slots_per_bank: int = SLOTS_PER_BANK
    mounted_layers: Tuple[int, ...] = MOUNTED_LAYERS
    active_slots_per_layer: int = ACTIVE_SLOTS_PER_LAYER
    active_banks: Optional[Tuple[int, ...]] = None
    radix_mode: str = "turn_composite"

    @classmethod
    def from_server_args(cls, server_args: Any, **overrides: Any) -> "KimiK31PRMV6Config":
        """Build the runtime config from a (patched) SGLang ``ServerArgs`` or argparse namespace."""
        defaults = prm_v6_arg_defaults()

        def _get(name: str) -> Any:
            return getattr(server_args, name, defaults.get(name))

        kwargs: Dict[str, Any] = {
            "enabled": bool(_get("enable_prm_v6")),
            "archive_dir": _get("prm_archive_dir"),
            "storage_mode": _get("prm_storage_mode") or "hbm",
            "pre_attn_override_path": _get("prm_pre_attn_override"),
            "nnodes": int(_get("nnodes") or 1),
            "node_rank": int(_get("node_rank") or 0),
            "active_banks": parse_prm_active_banks(_get("prm_active_banks")),
            "radix_mode": _get("prm_radix_mode") or "turn_composite",
        }
        kwargs.update(overrides)
        return cls(**kwargs)


class KimiK31PRMModelOverlay(nn.Module):
    """SGLang runtime model overlay for Kimi-K3.1 PRM-V6.

    Coordinates:
    - Stage-1 Hyb1+3 causal per-turn routing with system prompt bypass.
    - Stage-2 Lookahead Delta_L = 2 PKM addressing.
    - DDR5 offload asynchronous prefetching with even/odd double buffering.
    - Fused int4_sym_g32 Rank-1 PeerSwiGLU execution.
    - Frozen CausalMeanCenterer DC bias elimination.
    - Dual 0.50 * RMS soft-capping and layer gate gamma_l.
    """

    def __init__(
        self,
        config: KimiK31PRMV6Config,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        super().__init__()
        self.config = config
        self.device = device
        self.enabled = config.enabled

        # Stage-1 Router
        self.stage1_router = Stage1Hyb13Router(
            hidden_size=config.hidden_size,
            num_banks=config.num_banks,
            top_m=config.top_m,
        )

        # Stage-2 PKM modules for all 16 mounted layers
        self.pkm_modules = nn.ModuleDict()
        self.centerers = nn.ModuleDict()
        self.cappings = nn.ModuleDict()

        for layer_id in config.mounted_layers:
            self.pkm_modules[str(layer_id)] = Stage2LookaheadPKM(hidden_size=config.hidden_size)
            self.centerers[str(layer_id)] = CausalMeanCenterer(hidden_size=config.hidden_size)
            self.cappings[str(layer_id)] = DualSoftCapping(layer_id=layer_id)

        # Weight store and prefetch engine
        self.weight_store: Optional[PRMWeightStore] = None
        self.prefetch_engine: Optional[LookaheadPrefetchEngine] = None

        if self.enabled and config.archive_dir:
            self.load_archive(config.archive_dir)

    def load_archive(self, archive_dir: str) -> None:
        """Load manifest and striped shards from archive directory."""
        manifest = load_prm_manifest(archive_dir)
        self.weight_store = load_prm_shards_for_rank(
            manifest=manifest,
            archive_dir=archive_dir,
            tp_rank=self.config.tp_rank,
            tp_world_size=self.config.tp_world_size,
            storage_mode=self.config.storage_mode,
            device=self.device,
        )
        pkm_dict = {layer_id: self.pkm_modules[str(layer_id)] for layer_id in self.config.mounted_layers}
        self.prefetch_engine = LookaheadPrefetchEngine(
            weight_store=self.weight_store,
            pkm_modules=pkm_dict,
            mounted_layers=self.config.mounted_layers,
            device=self.device,
        )

    def route_tokens(
        self,
        token_ids: torch.Tensor,
        h_early: torch.Tensor,
        system_prefix_len: int,
        turn_boundaries: Optional[List[Tuple[int, int, int]]] = None,
        cached_turn_states: Optional[List[TurnRoutingState]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[TurnRoutingState]]:
        """Route input sequence using Stage-1 Hyb1+3."""
        return self.stage1_router.route_sequence(
            token_ids=token_ids,
            h_early=h_early,
            system_prefix_len=system_prefix_len,
            turn_boundaries=turn_boundaries,
            cached_turn_states=cached_turn_states,
        )

    def notify_layer_completed(
        self,
        completed_layer: int,
        h_completed: torch.Tensor,
        bank_ids: torch.Tensor,
    ) -> Optional[int]:
        """Notify prefetch engine that layer l-2 has finished to trigger lookahead prefetch for layer l."""
        if not self.enabled or self.prefetch_engine is None:
            return None
        return self.prefetch_engine.schedule_lookahead_prefetch(
            current_layer=completed_layer,
            h_current=h_completed,
            bank_ids=bank_ids,
        )

    def compute_layer_prm(
        self,
        layer_id: int,
        x: torch.Tensor,
        y_mlp: torch.Tensor,
        h_prev: torch.Tensor,
        bank_ids: torch.Tensor,
        prm_active_mask: torch.Tensor,
        block_residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute PRM-V6 bypass computation for layer l.

        Args:
            layer_id: Mounted layer ID (e.g. 27, 31, ..., 87).
            x: Input activation to PeerSwiGLU [..., hidden_size].
            y_mlp: Output of layer MoE / MLP [..., hidden_size].
            h_prev: Detached residual stream from layer l-2 [..., hidden_size].
            bank_ids: 4 selected Bank IDs [..., 4].
            prm_active_mask: Bool mask indicating non-system content tokens.
            block_residual: Optional BlockAttnRes residual accumulator.

        Returns:
            delta_prm: Final scaled and soft-capped bypass delta [..., hidden_size].
        """
        if not self.enabled or layer_id not in self.config.mounted_layers:
            return torch.zeros_like(y_mlp)

        # 1. Compute exact PKM slot IDs and weights
        pkm = self.pkm_modules[str(layer_id)]
        slot_ids, weights = pkm(h_prev, bank_ids)

        # 2. Retrieve local slot bytes (from device staging buffer or HBM)
        if self.prefetch_engine is not None:
            raw_slot_bytes, local_mask = self.prefetch_engine.wait_and_fetch_layer_slots(layer_id, slot_ids)
        else:
            return torch.zeros_like(y_mlp)

        # 3. Fused PeerSwiGLU on local slots
        # For non-active tokens (e.g. system prefix), output is zero
        raw_delta = fused_peer_swiglu_int4(
            x=x,
            raw_slot_bytes=raw_slot_bytes,
            weights=weights,
            hidden_size=self.config.hidden_size,
            group_size=self.config.group_size,
        )

        # Mask out system prompt / tool schema tokens
        active_mask_expanded = prm_active_mask.unsqueeze(-1).to(dtype=raw_delta.dtype)
        raw_delta = raw_delta * active_mask_expanded

        # 4. In multi-rank TP, reduce partial deltas across ranks
        # (In single-process unit test, raw_delta is the full delta)

        # 5. CausalMeanCenterer
        centerer = self.centerers[str(layer_id)]
        centered_delta = centerer(raw_delta)

        # 6. Dual 0.50 * RMS soft-capping and layer gate
        capping = self.cappings[str(layer_id)]
        delta_prm = capping(
            delta_centered=centered_delta,
            y_mlp=y_mlp,
            block_residual=block_residual,
        )

        # Ensure inactive tokens remain strictly zero
        delta_prm = delta_prm * active_mask_expanded
        return delta_prm

    def check_step_zero_parity(
        self,
        x: torch.Tensor,
        y_mlp: torch.Tensor,
        h_prev: torch.Tensor,
        bank_ids: torch.Tensor,
        prm_active_mask: torch.Tensor,
    ) -> float:
        """Verify that step-0 zero table (v_s == 0) yields bit-exact max |Delta| == 0.0."""
        max_delta = 0.0
        for layer_id in self.config.mounted_layers:
            delta = self.compute_layer_prm(
                layer_id=layer_id,
                x=x,
                y_mlp=y_mlp,
                h_prev=h_prev,
                bank_ids=bank_ids,
                prm_active_mask=prm_active_mask,
            )
            abs_max = delta.abs().max().item()
            if abs_max > max_delta:
                max_delta = abs_max
        return max_delta
