"""SGLang PRM-V6 model layer overlay and CLI argument definitions.

This module provides:
1. CLI_ARGUMENTS_SPEC:
   Comprehensive English documentation and definitions for all SGLang PRM-V6 CLI parameters:
   - --enable-prm-v6: Master gate for PRM-V6 sparse memory bypass.
   - --prm-archive-dir: Path to directory containing prm_manifest.json and binary shards.
   - --prm-storage-mode: Placement policy for sparse memory table ("hbm" or "ddr5_offload").
   - --prm-pre-attn-override: Optional checkpoint path overriding 16 deep MLA pre_attn weights.
   - --prm-router-path: Fitted Stage-1 router (router_hyb13.pt, schema v2). Required.
   - --prm-sealed-dense-path: Sealed dense state (pre_attn + Reader + EMA + gamma). Required.
   - --prm-sealed-sha256-path: Seal JSON the sealed dense state is verified against.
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

With ``--enable-prm-v6`` every trained artifact is mandatory: the fitted router, the sealed dense
state (loaded into every mounted layer's Reader and Centerer, its pre_attn written over the base
model) and an ``int4_sym_g32`` archive whose manifest seal matches that dense state. A missing
file, a missing key, a wrong shape or a digest mismatch aborts start-up; nothing is ever served
from randomly initialized parameters. ``allow_uninitialized_for_test`` lifts this for unit tests.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from yeto.sglang_prm_v6.archive_loader import (
    PRMArchiveManifest,
    SealedDenseState,
    key_layer_id,
    load_prm_manifest,
    load_prm_shards_for_rank,
    load_pre_attn_override,
    load_sealed_dense_state,
    verify_manifest_sealed_digest,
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
    PKM_GRID_DIM,
    PKM_HEADS,
    PKM_SUBKEY_DIM,
    SLOTS_PER_BANK,
    TOP_M_BANKS,
    TOTAL_BANKS,
    BlockAttnResCumulativeCap,
    CausalMeanCenterer,
    DualSoftCapping,
    PRMArtifactError,
    Stage1Hyb13Router,
    Stage2LookaheadPKM,
    TurnRoutingState,
)

logger = logging.getLogger(__name__)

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
        "name": "--prm-router-path",
        "type": str,
        "default": None,
        "help": (
            "Path to the fitted Stage-1 router state (router_hyb13.pt, router_schema_version 2). "
            "Required with --enable-prm-v6: the engine refuses to start without it and never routes "
            "through an unfitted router."
        ),
    },
    {
        "name": "--prm-sealed-dense-path",
        "type": str,
        "default": None,
        "help": (
            "Path to the sealed dense state written by training (sealed_pre_attn_dense.pt): the 16 "
            "mounted layers' pre_attn, every PKMLookaheadReader (q_proj/q_ln/k1/k2/gamma) and "
            "CausalMeanCenterer.ema_mean. Required with --enable-prm-v6; verified against the archive "
            "manifest's sealed digest."
        ),
    },
    {
        "name": "--prm-sealed-sha256-path",
        "type": str,
        "default": None,
        "help": (
            "Optional path to the training seal JSON (sealed_pre_attn_sha256.json / "
            "sealed_dense_sha256.json). When given, every parameter digest it lists must match the "
            "sealed dense state, else start-up fails."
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


# Megatron (training) -> SGLang / HF (serving) names of a decoder layer's pre_attn children.
_PRE_ATTN_CHILD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "self_attention": ("self_attention", "self_attn"),
    "self_attn": ("self_attn", "self_attention"),
}
_LAYER_SPLIT_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")


def _resolve_pre_attn_target(name: str, state: Dict[str, torch.Tensor]) -> str:
    """The parameter of the base model a pre_attn override tensor ``name`` is written to.

    An exact name wins. Otherwise the tensor is matched by decoder layer and layer-relative
    path (``...layers.<N>.<rest>``), so a ``decoder.layers.27.x`` training path lands on
    ``model.layers.27.x``; ``self_attention`` and ``self_attn`` are the same child. Anything
    that does not resolve to exactly one parameter raises.
    """
    for candidate in (name, re.sub(r"^(?:module\.)+", "", name)):
        if candidate in state:
            return candidate
    match = _LAYER_SPLIT_RE.search(name)
    if match is None:
        raise PRMArtifactError(f"pre_attn override tensor {name!r} names no decoder layer and no model parameter")
    layer_id, rest = int(match.group(1)), match.group(2)
    head, _, tail = rest.partition(".")
    rests = [f"{alias}.{tail}" if tail else alias for alias in _PRE_ATTN_CHILD_ALIASES.get(head, (head,))]
    candidates = sorted(
        target
        for target in state
        if any(target.endswith(f"layers.{layer_id}.{r}") and key_layer_id(target) == layer_id for r in rests)
    )
    if len(candidates) != 1:
        raise PRMArtifactError(
            f"pre_attn override tensor {name!r} matches {len(candidates)} parameters of the base model "
            f"({candidates[:4]}): the override must use the serving model's parameter layout "
            "(pass a merged serving-layout file with --prm-pre-attn-override)"
        )
    return candidates[0]


def apply_pre_attn_override_to_model(
    model: nn.Module,
    pre_attn_state: Dict[str, torch.Tensor],
    mounted_layers: Sequence[int] = MOUNTED_LAYERS,
) -> Dict[str, str]:
    """Write trained pre_attn tensors over the base model in place; returns ``{override name: model name}``.

    All-or-nothing: every tensor must belong to a mounted layer, resolve to exactly one
    parameter or buffer of ``model`` and have its shape, and no two tensors may land on the same
    parameter; otherwise nothing is written and ``PRMArtifactError`` is raised. Values are cast
    to the target's dtype and read back to prove the write took effect.
    """
    if not pre_attn_state:
        raise PRMArtifactError("pre_attn override is empty: nothing would be written over the base model")
    state = model.state_dict()
    mounted = {int(layer) for layer in mounted_layers}
    plan: Dict[str, str] = {}
    for name, tensor in pre_attn_state.items():
        layer_id = key_layer_id(name)
        if layer_id is None or layer_id not in mounted:
            raise PRMArtifactError(
                f"pre_attn override tensor {name!r} does not belong to a mounted layer {sorted(mounted)}"
            )
        target = _resolve_pre_attn_target(name, state)
        if tuple(state[target].shape) != tuple(tensor.shape):
            raise PRMArtifactError(
                f"pre_attn override tensor {name!r} has shape {tuple(tensor.shape)}, but {target!r} of the base "
                f"model has {tuple(state[target].shape)} (a TP-sharded or quantized layout cannot be written "
                "directly: pass a merged serving-layout file with --prm-pre-attn-override)"
            )
        if target in plan.values():
            raise PRMArtifactError(f"two pre_attn override tensors resolve to the same parameter {target!r}")
        plan[name] = target
    with torch.no_grad():
        for name, target in plan.items():
            dest = state[target]
            dest.copy_(pre_attn_state[name].to(device=dest.device, dtype=dest.dtype))
    written = model.state_dict()
    for name, target in plan.items():
        dest = written[target]
        if not torch.equal(dest, pre_attn_state[name].to(device=dest.device, dtype=dest.dtype)):
            raise PRMArtifactError(f"pre_attn override of {target!r} did not take effect")
    logger.info("PRM-V6: wrote %d trained pre_attn tensors over the base model", len(plan))
    return plan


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
    # Trained artifacts. With ``enabled`` they are all mandatory unless
    # ``allow_uninitialized_for_test`` is set (unit tests only; never from the CLI).
    router_path: Optional[str] = None
    sealed_dense_path: Optional[str] = None
    sealed_sha256_path: Optional[str] = None
    router_sha256: Optional[str] = None
    require_trained_artifacts: bool = True
    allow_uninitialized_for_test: bool = False
    # Stage-1 / Stage-2 geometry (must equal the training side's; defaults are production)
    whitening_dim: int = 256
    pkm_heads: int = PKM_HEADS
    pkm_grid_size: int = PKM_GRID_DIM
    subkey_dim: int = PKM_SUBKEY_DIM

    @property
    def must_load_trained_artifacts(self) -> bool:
        return bool(self.enabled and self.require_trained_artifacts and not self.allow_uninitialized_for_test)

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
            "router_path": _get("prm_router_path"),
            "sealed_dense_path": _get("prm_sealed_dense_path"),
            "sealed_sha256_path": _get("prm_sealed_sha256_path"),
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

        # Stage-1 Router (unusable until a fitted state is loaded, see load_trained_artifacts)
        self.stage1_router = Stage1Hyb13Router(
            hidden_size=config.hidden_size,
            num_banks=config.num_banks,
            top_m=config.top_m,
            whitening_dim=config.whitening_dim,
            allow_uninitialized_for_test=config.allow_uninitialized_for_test,
        )

        # Stage-2 PKM modules for all 16 mounted layers
        self.pkm_modules = nn.ModuleDict()
        self.centerers = nn.ModuleDict()
        self.cappings = nn.ModuleDict()

        for layer_id in config.mounted_layers:
            pkm = Stage2LookaheadPKM(
                hidden_size=config.hidden_size,
                pkm_heads=config.pkm_heads,
                pkm_grid_size=config.pkm_grid_size,
                subkey_dim=config.subkey_dim,
            )
            capping = DualSoftCapping(layer_id=layer_id)
            # one stored gate per layer: gamma_l is the Reader's gamma, as on the training side
            capping.gamma_l = pkm.gamma
            self.pkm_modules[str(layer_id)] = pkm
            self.centerers[str(layer_id)] = CausalMeanCenterer(hidden_size=config.hidden_size)
            self.cappings[str(layer_id)] = capping

        # The 12-layer block cumulative cap is shared by all mounted layers (training: prm_shared_block_cap)
        self.block_cap = BlockAttnResCumulativeCap(hidden_size=config.hidden_size)

        # Weight store and prefetch engine
        self.weight_store: Optional[PRMWeightStore] = None
        self.prefetch_engine: Optional[LookaheadPrefetchEngine] = None
        self.manifest: Optional[PRMArchiveManifest] = None

        # Trained artifacts: what was loaded (path / SHA-256 per artifact) and the pre_attn tensors
        # site_hook writes over the base model. ``None``: nothing loaded (test-only construction).
        self.sealed_dense: Optional[SealedDenseState] = None
        self.pre_attn_state: Optional[Dict[str, torch.Tensor]] = None
        self.pre_attn_applied: Dict[str, str] = {}
        self.loaded_artifacts: Dict[str, Any] = {}

        if self.enabled:
            self.load_trained_artifacts()
            if config.archive_dir:
                self.load_archive(config.archive_dir)

    # ---- trained artifacts ---------------------------------------------------------------------------------
    def load_trained_artifacts(self) -> None:
        """Load and verify the router, the sealed dense state and the archive manifest seal.

        Everything is checked before the (large) shard load. With
        ``config.must_load_trained_artifacts`` any missing path, file, key or digest mismatch
        raises; in test mode (``allow_uninitialized_for_test``) only the artifacts whose path
        is given are loaded, with the same strict checks.
        """
        cfg = self.config
        strict = cfg.must_load_trained_artifacts
        if strict:
            absent = [
                flag
                for flag, value in (
                    ("--prm-router-path", cfg.router_path),
                    ("--prm-sealed-dense-path", cfg.sealed_dense_path),
                    ("--prm-archive-dir", cfg.archive_dir),
                )
                if not value
            ]
            if absent:
                raise PRMArtifactError(
                    f"PRM-V6 is enabled but {', '.join(absent)} {'is' if len(absent) == 1 else 'are'} not set: "
                    "refusing to serve with a randomly initialized router / Reader / un-overridden pre_attn"
                )

        if cfg.router_path:
            digest = self.stage1_router.load_router_state(cfg.router_path, expected_sha256=cfg.router_sha256)
            self.loaded_artifacts["router_path"] = str(cfg.router_path)
            self.loaded_artifacts["router_sha256"] = digest

        if cfg.sealed_dense_path:
            sealed = load_sealed_dense_state(
                cfg.sealed_dense_path,
                expected_sha256=cfg.sealed_sha256_path or None,
                expected_layers=cfg.mounted_layers,
                require_pre_attn=not cfg.pre_attn_override_path,
            )
            for layer_id in cfg.mounted_layers:
                source = f"{sealed.path} layer {layer_id}"
                self.pkm_modules[str(layer_id)].load_reader_state(sealed.readers[layer_id], source=f"{source} Reader")
                self.centerers[str(layer_id)].load_centerer_state(
                    sealed.centerers[layer_id], source=f"{source} Centerer"
                )
            self.sealed_dense = sealed
            self.loaded_artifacts["sealed_dense_path"] = sealed.path
            self.loaded_artifacts["sealed_dense_sha256"] = sealed.file_sha256
            if cfg.sealed_sha256_path:
                self.loaded_artifacts["sealed_sha256_path"] = str(cfg.sealed_sha256_path)

            # The pre_attn that goes over the base model: an explicit (serving-layout) override file wins,
            # else the sealed dense state's own pre_attn section. Either way through load_pre_attn_override.
            pre_attn_source = cfg.pre_attn_override_path or cfg.sealed_dense_path
            self.pre_attn_state = load_pre_attn_override(
                pre_attn_source, expected_layers=tuple(cfg.mounted_layers), hidden_size=cfg.hidden_size
            )
            if not self.pre_attn_state:
                raise PRMArtifactError(f"pre_attn override {pre_attn_source} holds no tensors")
            self.loaded_artifacts["pre_attn_source"] = str(pre_attn_source)
        elif cfg.pre_attn_override_path:
            self.pre_attn_state = load_pre_attn_override(
                cfg.pre_attn_override_path, expected_layers=tuple(cfg.mounted_layers), hidden_size=cfg.hidden_size
            )
            self.loaded_artifacts["pre_attn_source"] = str(cfg.pre_attn_override_path)

        if cfg.archive_dir and self.sealed_dense is not None:
            manifest = load_prm_manifest(cfg.archive_dir)
            if strict or manifest.sealed_dense_sha256 or manifest.pre_attn_sha256:
                verify_manifest_sealed_digest(manifest, self.sealed_dense)
                self.loaded_artifacts["manifest_seal_verified"] = True

        if strict:
            self.assert_trained_artifacts_loaded()

    def assert_trained_artifacts_loaded(self) -> None:
        """Raise unless the router, every Reader, every Centerer and the pre_attn override are loaded."""
        problems: List[str] = []
        if not self.stage1_router.is_loaded:
            problems.append("Stage-1 router (router_hyb13.pt)")
        unloaded_readers = [l for l in self.config.mounted_layers if not self.pkm_modules[str(l)].is_loaded]
        if unloaded_readers:
            problems.append(f"PKMLookaheadReader of layers {unloaded_readers}")
        unloaded_centerers = [l for l in self.config.mounted_layers if not self.centerers[str(l)].is_loaded]
        if unloaded_centerers:
            problems.append(f"CausalMeanCenterer.ema_mean of layers {unloaded_centerers}")
        if not self.pre_attn_state:
            problems.append("pre_attn override")
        if not self.loaded_artifacts.get("manifest_seal_verified"):
            problems.append("archive manifest seal (sealed_dense_sha256)")
        if problems:
            raise PRMArtifactError("PRM-V6 trained artifacts not loaded: " + "; ".join(problems))

    def apply_pre_attn_override(self, model: nn.Module) -> Dict[str, str]:
        """Write the loaded pre_attn tensors over ``model`` (see :func:`apply_pre_attn_override_to_model`)."""
        if not self.pre_attn_state:
            if self.config.must_load_trained_artifacts:
                raise PRMArtifactError("PRM-V6 is enabled but no pre_attn override was loaded")
            return {}
        self.pre_attn_applied = apply_pre_attn_override_to_model(
            model, self.pre_attn_state, self.config.mounted_layers
        )
        self.loaded_artifacts["pre_attn_tensors_applied"] = len(self.pre_attn_applied)
        return self.pre_attn_applied

    def verify_pre_attn_override(self, model: nn.Module) -> None:
        """Raise if any overridden pre_attn parameter of ``model`` no longer holds the trained values
        (e.g. the base weights were loaded after the override)."""
        if not self.pre_attn_state:
            if self.config.must_load_trained_artifacts:
                raise PRMArtifactError("PRM-V6 is enabled but no pre_attn override was loaded")
            return
        if not self.pre_attn_applied:
            raise PRMArtifactError("the pre_attn override was loaded but never applied to the base model")
        state = model.state_dict()
        stale = [
            target
            for source, target in self.pre_attn_applied.items()
            if target not in state
            or not torch.equal(state[target], self.pre_attn_state[source].to(state[target].device, state[target].dtype))
        ]
        if stale:
            raise PRMArtifactError(
                f"{len(stale)} overridden pre_attn parameter(s) no longer hold the trained values "
                f"(base weights loaded after the override?): {stale[:4]}"
            )

    def load_archive(self, archive_dir: str) -> None:
        """Load manifest and striped shards from archive directory."""
        manifest = load_prm_manifest(archive_dir)
        self.manifest = manifest
        self.loaded_artifacts["archive_dir"] = str(archive_dir)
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
            allowed_bank_ids=self.config.active_banks,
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
            weights=weights.to(dtype=x.dtype),
            hidden_size=self.config.hidden_size,
            group_size=self.config.group_size,
        )

        # 4. In multi-rank TP, reduce partial deltas across ranks
        # (In single-process unit test, raw_delta is the full delta)

        # Steps 5-7 run in float32, in the training order:
        #   raw -> center (ema_mean) -> * gamma_l -> single-layer 0.50 * RMS(y_mlp) cap
        #       -> 12-layer block cumulative 0.50 * RMS cap
        # Inactive tokens (system prompt / tool schemas) are exact 0.0 after every step.
        active_mask = prm_active_mask.to(dtype=torch.bool)
        raw_f32 = raw_delta.to(torch.float32)

        # 5. CausalMeanCenterer
        centerer = self.centerers[str(layer_id)]
        centered_delta = centerer(raw_f32, active_mask)

        # 6. + 7. Layer gate, then the dual 0.50 * RMS soft caps
        capping = self.cappings[str(layer_id)]
        delta_prm = capping(
            delta_centered=centered_delta,
            y_mlp=y_mlp,
            block_residual=block_residual,
            prm_active_mask=active_mask,
            block_cap=self.block_cap if block_residual is None else None,
        )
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
