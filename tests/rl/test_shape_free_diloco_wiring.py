"""Tests for shape-free full-parameter DiLoCo wiring (Tasks 1.1, 1.2, 1.3).

Covers:
1. ``yeto_miles_plugins.shape_free_hook`` parameter inspection (global layer/expert
   names, ``partition_dim``, packed ``partition_sizes`` for GDN/Mamba ``in_proj``
   and ``conv1d``, SwiGLU ``partition_stride``, ``expert`` / ``allreduce=False``)
   and bit-exact round-trip slice/reassemble across heterogeneous
   ``(TP=2, PP=2, EP=4)`` vs ``(TP=4, PP=1, EP=2)`` synthetic checkpoints.
2. ``yeto.rl.adapters.miles.full_parameter.{session,role_stream}`` wiring with
   default ``LAYOUT_SHAPE_BOUND`` zero-drift and ``LAYOUT_SHAPE_FREE`` CPU
   multi-island integration against the real Rust ``yeto-syncer`` binary
   (identical final global parameter tensors across differently shaped islands,
   and refusal of mismatched cross-island ``Granularity`` at syncer ``JOIN``).
3. ``yeto.rl.engine.shape_free_preflight`` & ``yeto.rl.engine.run_flags`` fail-closed
   preflight checks (``TP | tp_units``, ``EP | expert_classes | num_experts``,
   ``PP > 1 -> split_layers``, ``ETP == 1``, cross-island ``Granularity`` match).
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import secrets
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = Path(__file__).resolve().parents[1]
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from yeto.rl.adapters.miles.full_parameter.role_stream import (  # noqa: E402
    MilesFullParameterRoleStream,
    PluginShapeFreeAdapter,
    RoleStreamConfig,
    load_shape_free_hook,
    role_stream_session_contract_hash,
)
from yeto.rl.adapters.miles.full_parameter.session import (  # noqa: E402
    CONFIG_ATTRIBUTE,
    FullParameterSyncConfig,
    build_full_parameter_sync,
)
from yeto.rl.engine.full_parameter_stream import session_contract_hash  # noqa: E402
from yeto.rl.engine.shape_free_layout import (  # noqa: E402
    LAYOUT_SHAPE_BOUND,
    LAYOUT_SHAPE_FREE,
    GlobalParameter,
    Granularity,
    ShapeFreeLayoutError,
    local_from_global,
)
from yeto.rl.engine.shape_free_preflight import (  # noqa: E402
    IslandShapeSpec,
    ShapeFreePreflightError,
    parse_shape_free_granularity,
    resolve_layout_flags,
    shape_free_argv_flags,
    validate_fleet_shape_free,
    verify_cross_island_granularity,
)
from yeto.rl.local_learner import ComponentIdentity  # noqa: E402
from yeto.rl.trajectory_evidence import TrajectoryBatchEvidence  # noqa: E402

HOOK = load_shape_free_hook()

CARGO = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
HAS_CARGO = Path(CARGO).exists()

COMPONENT = ComponentIdentity("actor", "a" * 40, "c" * 64)
EXPERTS = 8
HIDDEN = 8
L = "module.module.decoder.layers"

# Synthetic hybrid GDN/Mamba + Attention + MoE model across 4 decoder layers.
# Packed partition_sizes on in_proj (z, x, B, C, dt) and conv1d (x, B, C) are
# divisible by tp_units=4 so both TP=2 and TP=4 split them cleanly.
DENSE_SPECS: dict[str, tuple[tuple[int, ...], int | None, tuple[int, ...] | None]] = {
    "module.module.embedding.word_embeddings.weight": ((16, HIDDEN), 0, None),
    "module.module.output_layer.weight": ((16, HIDDEN), 0, None),
    "module.module.decoder.final_layernorm.weight": ((HIDDEN,), None, None),
    # Layer 0 (PP stage 0 when PP=2): GDN/Mamba mixer with packed partition_sizes
    f"{L}.0.mixer.in_proj.weight": ((36, HIDDEN), 0, (12, 8, 8, 4, 4)),
    f"{L}.0.mixer.in_proj.layer_norm_weight": ((HIDDEN,), None, None),
    f"{L}.0.mixer.conv1d_weight": ((20, 1, 4), 0, (12, 4, 4)),
    f"{L}.0.mixer.conv1d_bias": ((20,), 0, (12, 4, 4)),
    f"{L}.0.mixer.A_log": ((8,), 0, None),
    f"{L}.0.mixer.out_proj.weight": ((HIDDEN, 12), 1, None),
    # Layer 1 (PP stage 0 when PP=2): Attention
    f"{L}.1.self_attention.linear_qkv.weight": ((24, HIDDEN), 0, None),
    f"{L}.1.self_attention.linear_qkv.layer_norm_weight": ((HIDDEN,), None, None),
    f"{L}.1.self_attention.linear_proj.weight": ((HIDDEN, 16), 1, None),
    # Layer 2 (PP stage 1 when PP=2): MoE with router, shared expert, and 8 routed experts
    f"{L}.2.mlp.router.weight": ((EXPERTS, HIDDEN), None, None),
    f"{L}.2.pre_mlp_layernorm.weight": ((HIDDEN,), None, None),
    f"{L}.2.mlp.shared_experts.linear_fc1.weight": ((16, HIDDEN), 0, None),
    f"{L}.2.mlp.shared_experts.linear_fc2.weight": ((HIDDEN, 16), 1, None),
    # Layer 3 (PP stage 1 when PP=2): second MoE layer
    f"{L}.3.mlp.router.weight": ((EXPERTS, HIDDEN), None, None),
    f"{L}.3.pre_mlp_layernorm.weight": ((HIDDEN,), None, None),
}
EXPERT_LAYERS = (2, 3)
EXPERT_SHAPES = {"linear_fc1": (8, HIDDEN), "linear_fc2": (HIDDEN, 4)}


def _expert_name(layer: int, proj: str, expert: int) -> str:
    return f"{L}.{layer}.mlp.experts.{proj}.weight{expert}"


def _layer_of(name: str) -> int | None:
    if not name.startswith(L + "."):
        return None
    return int(name[len(L) + 1 :].split(".")[0])


def _global_params() -> dict[str, GlobalParameter]:
    params: dict[str, GlobalParameter] = {}
    for name, (shape, dim, blocks) in DENSE_SPECS.items():
        params[name] = GlobalParameter(
            name, shape, False, dim, () if dim is None else (blocks or (shape[dim],))
        )
    for layer in EXPERT_LAYERS:
        for expert in range(EXPERTS):
            for proj, shape in EXPERT_SHAPES.items():
                ename = _expert_name(layer, proj, expert)
                params[ename] = GlobalParameter(ename, shape, True)
    return params


def _global_weights(seed: int, *, bf16_exact: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for name, param in _global_params().items():
        arr = rng.standard_normal(param.shape).astype(np.float32)
        if bf16_exact:
            arr = torch.from_numpy(arr).to(torch.bfloat16).to(torch.float32).numpy()
        out[name] = arr
    return out


class SyntheticMegatronRank:
    """Synthetic Megatron rank actor with torch Parameters & Megatron partition attrs."""

    def __init__(
        self,
        rank: int,
        *,
        world: int,
        tp: int,
        pp: int,
        ep: int,
        weights: dict[str, np.ndarray],
        model_dtype: torch.dtype = torch.float32,
        keep_fp32_masters: bool = False,
    ) -> None:
        per_stage = world // pp
        stage, inner = divmod(rank, per_stage)
        dp = per_stage // tp
        expert_dp = per_stage // ep
        tp_rank, dp_rank = inner % tp, inner // tp
        ep_rank = inner % ep
        base = stage * per_stage
        tp_ranks = tuple(base + dp_rank * tp + i for i in range(tp))
        dense_ranks = tuple(base + i * tp + tp_rank for i in range(dp))
        expert_ranks = tuple(base + ep_rank + i * ep for i in range(expert_dp))

        self.rank = rank
        self.pp = pp
        self.tp = tp
        self.ep = ep
        self.stage = stage
        self.shape_free_coords = HOOK.RankParallelCoordinates(
            global_rank=rank,
            tp_rank=tp_rank,
            tp_size=tp,
            pp_rank=stage,
            pp_size=pp,
            ep_rank=ep_rank,
            ep_size=ep,
            cp_rank=0,
            cp_size=1,
            dp_rank=dp_rank,
            dp_size=dp,
            etp_size=1,
            dense_ranks=dense_ranks,
            expert_ranks=expert_ranks,
            tensor_parallel_ranks=tp_ranks,
        )

        self._named: list[tuple[str, torch.nn.Parameter]] = []
        self.params_by_name: dict[str, torch.nn.Parameter] = {}
        self.master_params: dict[str, torch.Tensor] | None = {} if keep_fp32_masters else None

        params = _global_params()
        per_ep = EXPERTS // ep
        local_experts = set(range(ep_rank * per_ep, (ep_rank + 1) * per_ep))
        for name, gparam in sorted(params.items()):
            if not self._on_stage(name, stage):
                continue
            if gparam.expert:
                expert_idx = int(name.split(".weight")[-1])
                if expert_idx not in local_experts:
                    continue
            arr = local_from_global(gparam, weights[name], tp_rank, tp)
            fp32 = torch.from_numpy(arr.astype(np.float32).copy())
            param = torch.nn.Parameter(fp32.to(model_dtype).clone())
            if gparam.expert:
                param.allreduce = False
            elif gparam.split:
                param.tensor_model_parallel = True
                param.partition_dim = gparam.partition_dim
                param.partition_stride = 1
                if len(gparam.block_sizes) > 1:
                    param.partition_sizes = [b // tp for b in gparam.block_sizes]
            else:
                param.partition_dim = -1
            self._named.append((name, param))
            self.params_by_name[name] = param
            if self.master_params is not None:
                self.master_params[name] = fp32.clone()

    def _on_stage(self, name: str, stage: int) -> bool:
        if self.pp == 1:
            return True
        layer = _layer_of(name)
        if layer is None:
            return stage == (0 if "embedding" in name else self.pp - 1)
        return stage == (0 if layer < 2 else 1)

    def named_parameters(self):
        return list(self._named)

    def apply_delta(self, global_deltas: dict[str, np.ndarray]) -> None:
        """Apply a synthetic local training update consistently to this rank's slice."""

        params = _global_params()
        coords = self.shape_free_coords
        with torch.no_grad():
            for name, param in self._named:
                delta_local = local_from_global(
                    params[name], global_deltas[name], coords.tp_rank, coords.tp_size
                )
                delta_t = torch.from_numpy(delta_local.astype(np.float32))
                if self.master_params is not None:
                    self.master_params[name].add_(delta_t)
                    param.copy_(self.master_params[name].to(param.dtype))
                else:
                    param.add_(delta_t.to(param.dtype))


class SyntheticPluginGroup:
    """Upstream Miles trainer group executing ``run_plugin`` over synthetic Megatron ranks."""

    prefer_shape_free_plugin = True

    def __init__(
        self,
        *,
        world: int,
        tp: int,
        pp: int,
        ep: int,
        weights: dict[str, np.ndarray],
        model_dtype: torch.dtype = torch.float32,
        keep_fp32_masters: bool = False,
    ) -> None:
        self.ranks = [
            SyntheticMegatronRank(
                rank,
                world=world,
                tp=tp,
                pp=pp,
                ep=ep,
                weights=weights,
                model_dtype=model_dtype,
                keep_fp32_masters=keep_fp32_masters,
            )
            for rank in range(world)
        ]

    async def run_plugin(self, fn_path: str, kwargs: dict[str, Any] | None = None) -> list[Any]:
        module_name, attr_name = fn_path.rsplit(".", 1)
        fn = getattr(importlib.import_module(module_name), attr_name)
        call_kwargs = dict(kwargs or {})
        return [fn(rank, **call_kwargs) for rank in self.ranks]

    def apply_local_update(self, global_deltas: dict[str, np.ndarray]) -> None:
        for rank in self.ranks:
            rank.apply_delta(global_deltas)

    def local_tensors_by_rank(self, *, use_masters: bool = False) -> dict[int, dict[str, torch.Tensor]]:
        out: dict[int, dict[str, torch.Tensor]] = {}
        for rank in self.ranks:
            if use_masters and rank.master_params is not None:
                out[rank.rank] = rank.master_params
            else:
                out[rank.rank] = rank.params_by_name
        return out


# ===================================================================== Task 1.1 tests


def test_plugin_metadata_and_load_from_role_stream():
    loaded = load_shape_free_hook()
    assert loaded is HOOK
    meta = loaded.register_plugin()
    assert meta["capability"] == "shape_free_layout"
    assert meta["hooks"]["collect_rank_parameters"] == HOOK.COLLECT_RANK_PARAMETERS
    assert meta["hooks"]["install_owner_map"] == HOOK.INSTALL_OWNER_MAP
    assert meta["hooks"]["export_shape_free_fragments"] == HOOK.EXPORT_SHAPE_FREE_FRAGMENTS
    assert meta["hooks"]["apply_shape_free_fragments"] == HOOK.APPLY_SHAPE_FREE_FRAGMENTS


def test_plugin_import_and_register_are_stdlib_only():
    import os

    pkg_dir = REPO_ROOT / "packages" / "yeto-miles-plugins"
    code = (
        "import json, sys; "
        "import yeto_miles_plugins.shape_free_hook as h; "
        "meta = h.register_plugin(); "
        "assert meta['capability'] == 'shape_free_layout'; "
        "forbidden = [m for m in ('torch', 'numpy', 'yeto') "
        "if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)]; "
        "assert not forbidden, f'eagerly imported: {forbidden}'; "
        "print(json.dumps(meta, sort_keys=True))"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(pkg_dir)
    proc = subprocess.run(
        [sys.executable, "-S", "-c", f"import sys; sys.path.insert(0, {str(pkg_dir)!r}); {code}"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    # Also run WITHOUT -S (normal interpreter startup with site-packages enabled)
    proc_normal = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_normal.returncode == 0, f"stdout={proc_normal.stdout}\nstderr={proc_normal.stderr}"


def test_inspect_parameter_partition_packed_gdn_mamba_swiglu_and_fail_closed():
    # Packed GDN/Mamba in_proj
    in_proj = torch.nn.Parameter(torch.zeros(18, HIDDEN))
    in_proj.tensor_model_parallel = True
    in_proj.partition_dim = 0
    in_proj.partition_sizes = [6, 4, 4, 2, 2]
    lp = HOOK.inspect_parameter_partition(f"{L}.0.mixer.in_proj.weight", in_proj, tp_size=2)
    assert lp.partition_dim == 0
    assert lp.partition_sizes == (6, 4, 4, 2, 2)
    assert lp.expert is False

    # SwiGLU partition_stride=2 without explicit partition_sizes
    fc1 = torch.nn.Parameter(torch.zeros(16, HIDDEN))
    fc1.tensor_model_parallel = True
    fc1.partition_dim = 0
    fc1.partition_stride = 2
    lp_glu = HOOK.inspect_parameter_partition(f"{L}.1.mlp.linear_fc1.weight", fc1, tp_size=2)
    assert lp_glu.partition_sizes == (8, 8)

    # Expert parameter (allreduce=False)
    exp = torch.nn.Parameter(torch.zeros(8, HIDDEN))
    exp.allreduce = False
    lp_exp = HOOK.inspect_parameter_partition(_expert_name(2, "linear_fc1", 3), exp, tp_size=2)
    assert lp_exp.expert is True and lp_exp.partition_dim is None

    # PP layer_offset & EP expert_offset folding
    rewritten = HOOK.rewrite_global_parameter_name(
        f"{L}.0.mlp.experts.linear_fc1.weight1", layer_offset=2, expert_offset=4
    )
    assert rewritten == f"{L}.2.mlp.experts.linear_fc1.weight5"

    # Fail-closed: packed partition_sizes sum mismatch
    bad_pack = torch.nn.Parameter(torch.zeros(18, HIDDEN))
    bad_pack.tensor_model_parallel = True
    bad_pack.partition_dim = 0
    bad_pack.partition_sizes = [6, 4, 4]
    with pytest.raises(ShapeFreeLayoutError, match="sum to 14"):
        HOOK.inspect_parameter_partition(f"{L}.0.mixer.in_proj.weight", bad_pack, tp_size=2)

    # Fail-closed: expert with ETP != 1 or TP-split
    with pytest.raises(ShapeFreeLayoutError, match="ETP=2"):
        HOOK.inspect_parameter_partition(_expert_name(2, "linear_fc1", 0), exp, expert_tp_size=2)

    split_exp = torch.nn.Parameter(torch.zeros(8, HIDDEN))
    split_exp.allreduce = False
    split_exp.tensor_model_parallel = True
    split_exp.partition_dim = 0
    with pytest.raises(ShapeFreeLayoutError, match="ETP must be 1"):
        HOOK.inspect_parameter_partition(_expert_name(2, "linear_fc1", 0), split_exp)

    # Fail-closed: RankParallelCoordinates with ETP != 1
    with pytest.raises(ShapeFreeLayoutError, match="ETP == 1"):
        HOOK.RankParallelCoordinates(global_rank=0, tp_rank=0, tp_size=2, etp_size=2)


def test_rank_parameters_dict_round_trip():
    weights = _global_weights(11)
    rank = SyntheticMegatronRank(3, world=16, tp=2, pp=2, ep=4, weights=weights)
    rp = HOOK.collect_rank_parameters(rank)
    encoded = HOOK.rank_parameters_to_dict(rp)
    decoded = HOOK.rank_parameters_from_dict(encoded)
    assert decoded == rp
    in_proj = next(p for p in decoded.parameters if p.name.endswith("mixer.in_proj.weight"))
    assert in_proj.partition_sizes == (6, 4, 4, 2, 2)


@pytest.mark.parametrize(
    ("model_dtype", "keep_masters"),
    [(torch.float32, False), (torch.bfloat16, True)],
    ids=["fp32", "bf16_with_fp32_masters"],
)
def test_bit_exact_round_trip_slice_reassemble_hetero_tp2_pp2_ep4_vs_tp4_pp1_ep2(
    model_dtype: torch.dtype, keep_masters: bool
):
    granularity = Granularity(tp_units=4, expert_classes=8, dense_groups=8, split_layers=True)
    w_a = _global_weights(101, bf16_exact=(model_dtype == torch.bfloat16))
    w_b = _global_weights(202, bf16_exact=(model_dtype == torch.bfloat16))

    # Island A: 4x8 = 32 ranks (TP=2, PP=2, EP=4); Island B: 8x4 = 32 ranks (TP=4, PP=1, EP=2)
    group_a = SyntheticPluginGroup(
        world=32, tp=2, pp=2, ep=4, weights=w_a, model_dtype=model_dtype, keep_fp32_masters=keep_masters
    )
    group_b = SyntheticPluginGroup(
        world=32, tp=4, pp=1, ep=2, weights=w_b, model_dtype=model_dtype, keep_fp32_masters=keep_masters
    )

    rps_a = [HOOK.collect_rank_parameters(r) for r in group_a.ranks]
    rps_b = [HOOK.collect_rank_parameters(r) for r in group_b.ranks]

    plan_a = HOOK.build_shape_free_plan(
        rps_a, granularity, components=(COMPONENT,), minimum_fragments=4, max_fragment_bytes=4096
    )
    plan_b = HOOK.build_shape_free_plan(
        rps_b, granularity, components=(COMPONENT,), minimum_fragments=4, max_fragment_bytes=4096
    )

    # Identical global layout hash & fragment structure across heterogeneous topologies
    assert plan_a.layout.layout_hash == plan_b.layout.layout_hash
    assert plan_a.layout.fragments.num_fragments == plan_b.layout.fragments.num_fragments
    assert all("-of-" not in spec.shard_id for spec in plan_a.layout.specs)

    # Verify replicated dense params fan out to cross-TP holders (all ranks on the stage)
    norm_name = f"{L}.0.mixer.in_proj.layer_norm_weight"
    norm_frag = next(f.fragment_id for f in plan_b.fragments if any(m[0] == norm_name for m in f.members))
    assert plan_b.fragment_writers(norm_frag) == tuple(range(32))

    # Export from island-local owners
    tensors_a = group_a.local_tensors_by_rank(use_masters=keep_masters)
    tensors_b = group_b.local_tensors_by_rank(use_masters=keep_masters)
    exported_a: dict[int, bytes] = {}
    exported_b: dict[int, bytes] = {}
    for rank in group_a.ranks:
        exported_a.update(HOOK.export_rank_fragments(plan_a, rank.rank, tensors_a[rank.rank]))
    for rank in group_b.ranks:
        exported_b.update(HOOK.export_rank_fragments(plan_b, rank.rank, tensors_b[rank.rank]))
    assert set(exported_a) == set(exported_b) == set(range(plan_a.layout.fragments.num_fragments))

    # Merge canonical fragment payloads as the syncer does
    merged_frags: dict[int, bytes] = {}
    for fid in range(plan_a.layout.fragments.num_fragments):
        va = np.frombuffer(exported_a[fid], dtype="<f4")
        vb = np.frombuffer(exported_b[fid], dtype="<f4")
        merged_frags[fid] = np.ascontiguousarray((va + vb) / np.float32(2.0), dtype="<f4").tobytes()

    expected_global = {
        name: ((w_a[name] + w_b[name]) / np.float32(2.0)).astype(np.float32)
        for name in w_a
    }

    # Write merged outer bytes back to every holder (owner + DP + cross-TP replicas)
    HOOK.apply_merged_fragments(
        plan_a,
        group_a.local_tensors_by_rank(use_masters=False),
        merged_frags,
        master_tensors_by_rank=group_a.local_tensors_by_rank(use_masters=True) if keep_masters else None,
    )
    HOOK.apply_merged_fragments(
        plan_b,
        group_b.local_tensors_by_rank(use_masters=False),
        merged_frags,
        master_tensors_by_rank=group_b.local_tensors_by_rank(use_masters=True) if keep_masters else None,
    )

    # Reassemble & assert bit-exact equality (and bit-exact DP/TP replica parity)
    reassembled_a = HOOK.reassemble_global_tensors(
        plan_a, group_a.local_tensors_by_rank(use_masters=keep_masters), verify_replicas=True
    )
    reassembled_b = HOOK.reassemble_global_tensors(
        plan_b, group_b.local_tensors_by_rank(use_masters=keep_masters), verify_replicas=True
    )
    assert set(reassembled_a) == set(reassembled_b) == set(expected_global)
    for name, want in expected_global.items():
        assert reassembled_a[name].tobytes() == want.tobytes(), f"island A mismatch on {name}"
        assert reassembled_b[name].tobytes() == want.tobytes(), f"island B mismatch on {name}"
        assert reassembled_a[name].tobytes() == reassembled_b[name].tobytes(), f"A vs B mismatch on {name}"

    # Under bf16 model + fp32 masters, model tensors also match cast(merged_global, bf16) bit-exactly
    if keep_masters:
        for grp, pl in ((group_a, plan_a), (group_b, plan_b)):
            model_global = HOOK.reassemble_global_tensors(
                pl, grp.local_tensors_by_rank(use_masters=False), verify_replicas=True
            )
            for name, want in expected_global.items():
                want_bf16 = torch.from_numpy(want).to(torch.bfloat16).to(torch.float32).numpy()
                assert model_global[name].tobytes() == want_bf16.tobytes(), f"bf16 model mismatch on {name}"


# ===================================================================== Task 1.2 tests


def _base_role_config(
    *,
    learner_id: int,
    num_learners: int = 2,
    syncer_addr: tuple[str, int] = ("127.0.0.1", 29400),
    expected_fragments: int = 4,
    total_fragment_steps: int = 4,
    shape_free: Granularity | None = None,
    expected_layout_hash: str | None = None,
    syncer_profile_hash: str | None = None,
) -> RoleStreamConfig:
    return RoleStreamConfig(
        algorithm="grpo",
        role="actor",
        component=COMPONENT,
        syncer_addr=syncer_addr,
        learner_id=learner_id,
        learner_generation=0,
        learner_generations=(0,) * num_learners,
        total_fragment_steps=total_fragment_steps,
        expected_fragments=expected_fragments,
        expected_layout_hash=expected_layout_hash,
        local_horizon=1,
        optimizer_steps_per_round=1,
        training_contract_hash="1" * 64,
        syncer_profile_hash=syncer_profile_hash or ("2" * 64),
        pipeline_depth=expected_fragments,
        algorithm_spec_sha256="3" * 64,
        wan_streams=1,
        wait_timeout=30.0,
        poll_seconds=0.005,
        max_fragment_bytes=4096,
        max_chunk_bytes=2048,
        shape_free=shape_free,
    )


def test_default_layout_mode_is_shape_bound_zero_drift():
    cfg_role = _base_role_config(learner_id=0, shape_free=None)
    sync_cfg = FullParameterSyncConfig((cfg_role,), sweep=True)
    assert sync_cfg.layout_mode == LAYOUT_SHAPE_BOUND
    assert sync_cfg.granularity is None
    assert sync_cfg.effective_layout_mode == LAYOUT_SHAPE_BOUND
    assert sync_cfg.effective_granularity is None

    stream = MilesFullParameterRoleStream(cfg_role)
    assert stream.layout_mode == LAYOUT_SHAPE_BOUND
    assert stream._use_plugin_shape_free(SimpleNamespace(prefer_shape_free_plugin=True)) is False

    # Session contract hash for default shape-bound MUST match legacy session_contract_hash byte-for-byte
    from yeto.rl.adapters.miles.identity import backend_identity

    layout_h = "f" * 64
    got = role_stream_session_contract_hash(layout_h, cfg_role)
    want = session_contract_hash(
        layout_h, cfg_role, backend_identity_sha256=backend_identity().contract_sha256()
    )
    assert got == want

    # Fail-closed FullParameterSyncConfig validation
    with pytest.raises(ValueError, match="requires layout_mode='shape-free'"):
        FullParameterSyncConfig(
            (cfg_role,), sweep=True, layout_mode=LAYOUT_SHAPE_BOUND, granularity=Granularity(tp_units=4)
        )
    with pytest.raises(ValueError, match="layout_mode"):
        FullParameterSyncConfig((cfg_role,), sweep=True, layout_mode="bogus")


def test_session_contract_hash_shape_free_invariant_to_shape_and_sensitive_to_granularity():
    g4 = Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=True)
    g8 = Granularity(tp_units=8, expert_classes=8, dense_groups=4, split_layers=True)
    cfg_a = _base_role_config(learner_id=0, shape_free=g4)
    cfg_b = _base_role_config(learner_id=1, shape_free=g4)
    cfg_bad = _base_role_config(learner_id=1, shape_free=g8)

    # Identical global layout hash + same Granularity -> identical session contract across islands
    layout_h = "a" * 64
    assert role_stream_session_contract_hash(layout_h, cfg_a) == role_stream_session_contract_hash(
        layout_h, cfg_b
    )
    # Different Granularity -> ALWAYS distinct session contract (even if layout_hash matched)
    assert role_stream_session_contract_hash(layout_h, cfg_a) != role_stream_session_contract_hash(
        layout_h, cfg_bad
    )


def _start_real_syncer(
    binary: Path,
    tmp_path: Path,
    *,
    learners: int,
    fragments: int,
    total_steps: int,
    pipeline: int,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
) -> tuple[subprocess.Popen, int, str]:
    from process_groups import group_popen
    from syncer_port import bound_port
    from yeto.syncer_profile import SyncerSemanticProfile

    profile = SyncerSemanticProfile(
        learners=learners,
        quorum=learners,
        grace_ms=0,
        grace_gamma=0.8,
        grace_tau=2.0,
        pipeline=pipeline,
        min_round_interval_ms=0,
        sync_interval_steps=0.0,
        delta_correction="none",
        quorum_timeout_s=30,
        final_ack_timeout_s=30,
        total_steps=total_steps,
        policy_sweep_fragments=None,
        outer_lr=outer_lr,
        outer_momentum=outer_momentum,
        checkpoint_enabled=True,
        checkpoint_every=0,
        resume=False,
        mark_final_checkpoint=False,
        learner_budget_steps=None,
        max_base_lag=0,
        learner_weight="equal",
        require_profile_binding=True,
    )
    cmd = [
        str(binary),
        "--port", "0",
        "--learners", str(learners),
        "--quorum", str(learners),
        "--grace-ms", "0",
        "--max-base-lag", "0",
        "--pipeline", str(pipeline),
        "--sync-interval-steps", "0",
        "--delta-correction", "none",
        "--total-steps", str(total_steps),
        "--outer-lr", str(outer_lr),
        "--outer-momentum", str(outer_momentum),
        "--quorum-timeout-s", "30",
        "--final-ack-timeout-s", "30",
        "--learner-weight", "equal",
        "--checkpoint-path", str(tmp_path / "syncer.ckpt"),
        "--checkpoint-every", "0",
        "--event-tape", str(tmp_path / "syncer-tape.jsonl"),
        "--require-profile-binding",
    ]
    proc = group_popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    port = bound_port(proc, timeout=30.0)
    return proc, port, profile.sha256


@pytest.mark.skipif(not HAS_CARGO, reason="needs cargo to build real yeto-syncer")
def test_multi_island_real_syncer_shape_free_merge_identical_global_tensors(tmp_path, monkeypatch):
    from process_groups import kill_group
    from syncer_build import build_syncer

    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", f"shape-free-test-{secrets.token_hex(6)}")
    monkeypatch.setenv("YETO_RANK_HOST_REPORT", "0")
    monkeypatch.setenv("YETO_FULL_PARAMETER_OP_TIMING", "0")

    granularity = Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=True)
    init_weights = _global_weights(7)
    delta_0 = {k: (v * np.float32(0.05)).astype(np.float32) for k, v in _global_weights(17).items()}
    delta_1 = {k: (v * np.float32(0.05)).astype(np.float32) for k, v in _global_weights(27).items()}

    # Two heterogeneous islands:
    # Island 0: 16 ranks (TP=2, PP=2, EP=4); Island 1: 16 ranks (TP=4, PP=1, EP=2)
    group_0 = SyntheticPluginGroup(world=16, tp=2, pp=2, ep=4, weights=init_weights)
    group_1 = SyntheticPluginGroup(world=16, tp=4, pp=1, ep=2, weights=init_weights)

    # Probe fragment count cleanly via shape_free_hook
    probe_plan = HOOK.build_shape_free_plan(
        [HOOK.collect_rank_parameters(r) for r in group_0.ranks],
        granularity,
        components=(COMPONENT,),
        minimum_fragments=4,
        max_fragment_bytes=4096,
    )
    num_fragments = probe_plan.layout.fragments.num_fragments
    outer_lr, outer_mu = 0.7, 0.9

    binary = build_syncer()
    proc, port, profile_sha = _start_real_syncer(
        binary,
        tmp_path,
        learners=2,
        fragments=num_fragments,
        total_steps=num_fragments,
        pipeline=num_fragments,
        outer_lr=outer_lr,
        outer_momentum=outer_mu,
    )

    async def run_two_hetero_islands():
        streams: list[MilesFullParameterRoleStream] = []
        for learner_id, grp in ((0, group_0), (1, group_1)):
            role_cfg = _base_role_config(
                learner_id=learner_id,
                num_learners=2,
                syncer_addr=("127.0.0.1", port),
                expected_fragments=num_fragments,
                total_fragment_steps=num_fragments,
                shape_free=None,  # populated from FullParameterSyncConfig(layout_mode=shape-free)
                expected_layout_hash=None,
                syncer_profile_hash=profile_sha,
            )
            sync_cfg = FullParameterSyncConfig(
                (role_cfg,),
                sweep=True,
                layout_mode=LAYOUT_SHAPE_FREE,
                granularity=granularity,
            )
            miles_args = SimpleNamespace(**{CONFIG_ATTRIBUTE: sync_cfg})
            runner = SimpleNamespace(run=lambda coro: coro)
            sync_session = build_full_parameter_sync(miles_args, runner=runner, groups={"actor": grp})
            streams.append(sync_session.pairing.streams["actor"])

        s0, s1 = streams
        try:
            # 1. Both differently shaped islands JOIN the same syncer session
            await asyncio.gather(s0.initialize(group_0), s1.initialize(group_1))
            assert isinstance(s0.adapter, PluginShapeFreeAdapter)
            assert isinstance(s1.adapter, PluginShapeFreeAdapter)
            assert s0.adapter.layout.layout_hash == s1.adapter.layout.layout_hash
            assert s0._session_contract_hash(s0.adapter.layout.layout_hash) == s1._session_contract_hash(
                s1.adapter.layout.layout_hash
            )

            # 2. Divergent local training step on each island
            group_0.apply_local_update(delta_0)
            group_1.apply_local_update(delta_1)

            def _evidence(stream: MilesFullParameterRoleStream, rollout_id: int) -> Any:
                return SimpleNamespace(
                    rollout_id=rollout_id,
                    behavior_policy_hash=stream.current.policy_hash,
                    input_batch_hash=hashlib.sha256(f"batch-{stream.config.learner_id}-{rollout_id}".encode()).hexdigest(),
                    trajectory_ids=(f"traj-{stream.config.learner_id}-{rollout_id}",),
                    trained_tokens=16,
                )

            await asyncio.gather(
                s0.complete_local_round(rollout_id=1, trajectories=_evidence(s0, 1)),
                s1.complete_local_round(rollout_id=1, trajectories=_evidence(s1, 1)),
            )

            # 3. Push all ready fragment candidates to the real Rust syncer
            async def push_all(stream: MilesFullParameterRoleStream) -> int:
                pushed = 0
                for _ in range(400):
                    candidates = stream.ready_submission_candidates()
                    for cand in candidates:
                        stream.retain_candidate(cand)
                        sent = stream.push_candidate(cand)
                        if sent is not None:
                            pushed += 1
                    if pushed >= num_fragments:
                        break
                    await asyncio.sleep(0.01)
                return pushed

            p0, p1 = await asyncio.gather(push_all(s0), push_all(s1))
            assert p0 == num_fragments and p1 == num_fragments

            # 4. Wait for syncer outer merge & apply FINAL cut back to all DP/TP holders
            await asyncio.gather(s0.wait_and_apply_final(), s1.wait_and_apply_final())
            s0.acknowledge_final()
            s1.acknowledge_final()
            return s0.adapter.plan, s1.adapter.plan
        finally:
            s0.close()
            s1.close()

    try:
        plan_0, plan_1 = asyncio.run(run_two_hetero_islands())
    finally:
        kill_group(proc)
        proc.communicate(timeout=15)

    # 5. Reassemble global parameters on BOTH islands & verify bit-exact equality
    final_0 = HOOK.reassemble_global_tensors(plan_0, group_0.local_tensors_by_rank(), verify_replicas=True)
    final_1 = HOOK.reassemble_global_tensors(plan_1, group_1.local_tensors_by_rank(), verify_replicas=True)
    assert set(final_0) == set(final_1) == set(init_weights)

    for name in sorted(init_weights):
        assert final_0[name].tobytes() == final_1[name].tobytes(), (
            f"heterogeneous islands diverged on {name}"
        )
        # First outer step with delayed Nesterov (buf = g, theta += lr * (g + mu * g))
        g = 0.5 * (delta_0[name].astype(np.float64) + delta_1[name].astype(np.float64))
        expected = init_weights[name].astype(np.float64) + outer_lr * (g + outer_mu * g)
        np.testing.assert_allclose(final_0[name].astype(np.float64), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_CARGO, reason="needs cargo to build real yeto-syncer")
def test_real_syncer_rejects_mismatched_shape_free_granularity_at_join(tmp_path, monkeypatch):
    from process_groups import kill_group
    from syncer_build import build_syncer

    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", f"shape-free-mismatch-{secrets.token_hex(6)}")
    monkeypatch.setenv("YETO_RANK_HOST_REPORT", "0")
    monkeypatch.setenv("YETO_FULL_PARAMETER_OP_TIMING", "0")

    g_a = Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=True)
    g_b = Granularity(tp_units=8, expert_classes=8, dense_groups=4, split_layers=True)

    init_weights = _global_weights(31)
    # Build model with dims divisible by 8 so g_b is valid locally on island 1
    group_0 = SyntheticPluginGroup(world=16, tp=2, pp=2, ep=4, weights=init_weights)
    # Use a 2-rank TP=1 model without packed blocks not divisible by 8? No — wait:
    # check if DENSE_SPECS block sizes divide 8? in_proj has 4 -> does not divide 8;
    # vary dense_groups (4 vs 2) which is valid on BOTH islands and changes granularity!
    g_b = Granularity(tp_units=4, expert_classes=8, dense_groups=2, split_layers=True)
    group_1 = SyntheticPluginGroup(world=16, tp=4, pp=1, ep=2, weights=init_weights)

    plan_a = HOOK.build_shape_free_plan(
        [HOOK.collect_rank_parameters(r) for r in group_0.ranks],
        g_a,
        components=(COMPONENT,),
        minimum_fragments=4,
        max_fragment_bytes=1 << 20,
    )
    plan_b = HOOK.build_shape_free_plan(
        [HOOK.collect_rank_parameters(r) for r in group_1.ranks],
        g_b,
        components=(COMPONENT,),
        minimum_fragments=4,
        max_fragment_bytes=1 << 20,
    )
    assert plan_a.layout.layout_hash != plan_b.layout.layout_hash
    num_fragments = plan_a.layout.fragments.num_fragments

    binary = build_syncer()
    proc, port, profile_sha = _start_real_syncer(
        binary,
        tmp_path,
        learners=2,
        fragments=num_fragments,
        total_steps=num_fragments,
        pipeline=num_fragments,
    )

    async def attempt_mismatched_join():
        cfg_0 = _base_role_config(
            learner_id=0,
            num_learners=2,
            syncer_addr=("127.0.0.1", port),
            expected_fragments=num_fragments,
            total_fragment_steps=num_fragments,
            shape_free=g_a,
            syncer_profile_hash=profile_sha,
        )
        cfg_1 = _base_role_config(
            learner_id=1,
            num_learners=2,
            syncer_addr=("127.0.0.1", port),
            expected_fragments=plan_b.layout.fragments.num_fragments,
            total_fragment_steps=plan_b.layout.fragments.num_fragments,
            shape_free=g_b,
            syncer_profile_hash=profile_sha,
        )
        # Keep wait_timeout short so refusal surfaces immediately
        cfg_0 = RoleStreamConfig(**{**cfg_0.__dict__, "wait_timeout": 5.0})
        cfg_1 = RoleStreamConfig(**{**cfg_1.__dict__, "wait_timeout": 5.0})
        s0 = MilesFullParameterRoleStream(cfg_0)
        s1 = MilesFullParameterRoleStream(cfg_1)
        try:
            task0 = asyncio.create_task(s0.initialize(group_0))
            await asyncio.sleep(0.3)
            with pytest.raises(Exception, match="session mismatch|HELLO refused|layout_fingerprint"):
                await s1.initialize(group_1)
            task0.cancel()
            try:
                await task0
            except (asyncio.CancelledError, Exception):
                pass
        finally:
            s0.close()
            s1.close()

    try:
        asyncio.run(attempt_mismatched_join())
    finally:
        kill_group(proc)
        proc.communicate(timeout=15)


# ===================================================================== Task 1.3 tests


def test_run_flags_layout_mode_defaults_and_end_to_end_island_forwarding():
    import shlex

    from yeto import cli
    from yeto.launch.rl_island_task import _rl_layout_flags
    from yeto.rl.adapters.miles import island_entry

    launch_parser = cli.build_parser()._subparsers._group_actions[0].choices["launch"]
    island_parser = island_entry.build_parser()

    # Default is strictly shape-bound with None granularity and empty forwarded flags
    cli_defaults = launch_parser.parse_args(["--model", "demo/model", "--data", "demo.jsonl"])
    assert cli_defaults.rl_sync_layout == LAYOUT_SHAPE_BOUND
    assert resolve_layout_flags(cli_defaults) == (LAYOUT_SHAPE_BOUND, None)
    assert _rl_layout_flags(cli_defaults) == ""
    assert island_entry.shape_free_granularity(cli_defaults) is None

    # End-to-end forwarding: shape_free_argv_flags -> yeto launch parser ->
    # rl_island_task._rl_layout_flags -> island_entry.build_parser() ->
    # island_entry.shape_free_granularity (the real production reader!)
    want_gran = Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=True)
    sf_argv = shape_free_argv_flags(LAYOUT_SHAPE_FREE, want_gran)
    assert "--rl-sync-layout" in sf_argv and "shape-free" in sf_argv
    cli_sf = launch_parser.parse_args(["--model", "demo/model", "--data", "demo.jsonl", *sf_argv])
    assert resolve_layout_flags(cli_sf) == (LAYOUT_SHAPE_FREE, want_gran)

    forwarded = _rl_layout_flags(cli_sf)
    assert "--rl-sync-layout shape-free" in forwarded
    assert "--rl-sync-shape-free-tp-units 4" in forwarded
    assert "--rl-sync-shape-free-dense-groups 4" in forwarded
    assert "--rl-sync-shape-free-split-layers" in forwarded

    island_required = [
        "--model", "demo/model",
        "--model-revision", "a" * 40,
        "--data", "demo.jsonl",
        "--learner-id", "0",
        "--reward-function", "r",
        "--over-sampling-batch-size", "4",
        "--global-rounds", "1",
        "--groups-per-round", "1",
        "--samples-per-group", "2",
        "--rollout-max-response-len", "8",
        "--event-tape", "/tmp/tape.jsonl",
        "--inner-lr", "1e-5",
        "--seq-len", "64",
        "--seed", "1",
        "--reward-sha256", "b" * 64,
        "--source-sha256", "c" * 64,
        "--optimizer-steps", "1",
        "--completed-groups-path", "/tmp/ckpt.pt",
        "--actor-num-nodes", "1",
        "--actor-num-gpus-per-node", "8",
        "--miles-root", "/opt/miles",
    ]
    island_args = island_parser.parse_args([*island_required, *shlex.split(forwarded)])
    assert island_entry.shape_free_granularity(island_args) == want_gran
    assert resolve_layout_flags(island_args) == (LAYOUT_SHAPE_FREE, want_gran)

    # Also verify non-default expert_classes round-trips identically
    want_gran_2 = Granularity(tp_units=4, expert_classes=16, dense_groups=8, split_layers=False)
    cli_sf_2 = launch_parser.parse_args(
        ["--model", "demo/model", "--data", "demo.jsonl", *shape_free_argv_flags(LAYOUT_SHAPE_FREE, want_gran_2)]
    )
    island_args_2 = island_parser.parse_args([*island_required, *shlex.split(_rl_layout_flags(cli_sf_2))])
    assert island_entry.shape_free_granularity(island_args_2) == want_gran_2

    # Key=value and JSON granularity config parsing (used by run.json fleet.shape_free_granularity)
    kv = parse_shape_free_granularity("tp_units=4,expert_classes=8,dense_groups=2,split_layers=true")
    assert kv == Granularity(tp_units=4, expert_classes=8, dense_groups=2, split_layers=True)

    # Non-default granularity flags under shape-bound fail closed
    bad_args = SimpleNamespace(
        rl_sync_layout=LAYOUT_SHAPE_BOUND,
        rl_sync_shape_free_tp_units=4,
        rl_sync_shape_free_expert_classes=8,
        rl_sync_shape_free_dense_groups=8,
        rl_sync_shape_free_split_layers=False,
    )
    with pytest.raises(ValueError, match="require --rl-sync-layout shape-free"):
        resolve_layout_flags(bad_args)


def test_preflight_default_shape_bound_zero_drift():
    cfg = {
        "run": "legacy-fleet",
        "store": "s3://bucket/runs/legacy-fleet",
        "fleet": {
            "trainer_argv": ["--training-mode", "rl", "--tuning", "full", "--rl-sync-preset", "decoupled"]
        },
        "islands": [
            {"name": "east", "trainer": {"gpu": "modal:2x8xh100"}},
            {"name": "west", "trainer": {"gpu": "modal:2x8xh100"}},
        ],
    }
    report = validate_fleet_shape_free(cfg)
    assert report.ok
    assert report.layout_mode == LAYOUT_SHAPE_BOUND
    assert report.granularity is None
    assert report.summary_lines() == []
    assert shape_free_argv_flags(LAYOUT_SHAPE_BOUND, None) == []


def test_preflight_accepts_valid_heterogeneous_shape_free_fleet():
    cfg = {
        "run": "hetero-diloco",
        "store": "s3://bucket/runs/hetero-diloco",
        "fleet": {
            "layout_mode": "shape-free",
            "shape_free_granularity": {
                "tp_units": 4,
                "expert_classes": 8,
                "dense_groups": 4,
                "split_layers": True,
            },
            "num_experts": 16,
            "trainer_argv": ["--training-mode", "rl", "--tuning", "full", "--rl-sync-preset", "decoupled"],
        },
        "islands": [
            {
                "name": "b200-own",
                "trainer": {
                    "gpu": "ssh:4x8xb200",
                    "parallel": {"tp": 2, "pp": 2, "ep": 4, "cp": 1, "etp": 1},
                },
            },
            {
                "name": "h200-cloud",
                "trainer": {
                    "gpu": "modal:8x4xh200",
                    "parallel": {"tp": 4, "pp": 1, "ep": 2, "cp": 1, "etp": 1},
                },
            },
        ],
    }
    report = validate_fleet_shape_free(cfg)
    assert report.ok
    assert report.layout_mode == LAYOUT_SHAPE_FREE
    assert report.granularity == Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=True)
    lines = report.summary_lines()
    assert any("layout_mode=shape-free" in line and "tp_units=4" in line for line in lines)
    assert any("b200-own" in line and "TP=2, PP=2, EP=4" in line for line in lines)
    assert any("h200-cloud" in line and "TP=4, PP=1, EP=2" in line for line in lines)

    flags = shape_free_argv_flags(report.layout_mode, report.granularity)
    assert "--rl-sync-layout" in flags and "shape-free" in flags
    assert "--rl-sync-shape-free-split-layers" in flags


def test_preflight_fail_closed_constraints_name_offending_islands():
    gran = Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=False)

    # 1. TP does not divide tp_units
    with pytest.raises(ShapeFreePreflightError) as exc_tp:
        validate_fleet_shape_free(
            islands=[IslandShapeSpec(name="bad-tp-island", tp=3, pp=1, ep=2, world_size=12)],
            layout_mode="shape-free",
            granularity=gran,
            num_experts=16,
        )
    assert "bad-tp-island" in str(exc_tp.value)
    assert "TP=3" in str(exc_tp.value) and "tp_units=4" in str(exc_tp.value)

    # 2. EP does not divide expert_classes
    with pytest.raises(ShapeFreePreflightError) as exc_ep:
        validate_fleet_shape_free(
            islands=[IslandShapeSpec(name="bad-ep-island", tp=2, pp=1, ep=3, world_size=12)],
            layout_mode="shape-free",
            granularity=gran,
            num_experts=24,
        )
    assert "bad-ep-island" in str(exc_ep.value)
    assert "EP=3" in str(exc_ep.value) and "expert_classes=8" in str(exc_ep.value)

    # 3. expert_classes does not divide num_experts
    with pytest.raises(ShapeFreePreflightError) as exc_exp:
        validate_fleet_shape_free(
            islands=[IslandShapeSpec(name="bad-experts-island", tp=2, pp=1, ep=2, world_size=8)],
            layout_mode="shape-free",
            granularity=Granularity(tp_units=4, expert_classes=6, dense_groups=4, split_layers=False),
            num_experts=8,
        )
    assert "bad-experts-island" in str(exc_exp.value)
    assert "expert_classes=6" in str(exc_exp.value) and "num_experts=8" in str(exc_exp.value)

    # 4. PP > 1 without split_layers
    with pytest.raises(ShapeFreePreflightError) as exc_pp:
        validate_fleet_shape_free(
            islands=[IslandShapeSpec(name="pp-no-split", tp=2, pp=2, ep=4, world_size=16)],
            layout_mode="shape-free",
            granularity=gran,  # split_layers=False
            num_experts=16,
        )
    assert "pp-no-split" in str(exc_pp.value)
    assert "PP=2" in str(exc_pp.value) and "split_layers=true" in str(exc_pp.value)

    # 5. ETP != 1
    with pytest.raises(ShapeFreePreflightError) as exc_etp:
        validate_fleet_shape_free(
            islands=[IslandShapeSpec(name="etp-bad", tp=2, pp=1, ep=2, etp=2, world_size=8)],
            layout_mode="shape-free",
            granularity=gran,
            num_experts=16,
        )
    assert "etp-bad" in str(exc_etp.value)
    assert "ETP=2" in str(exc_etp.value) and "ETP == 1" in str(exc_etp.value)

    # 6. Cross-island Granularity mismatch
    g_a = Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=True)
    g_b = Granularity(tp_units=8, expert_classes=8, dense_groups=4, split_layers=True)
    with pytest.raises(ShapeFreePreflightError) as exc_gran:
        validate_fleet_shape_free(
            islands=[
                IslandShapeSpec(name="island-zero", tp=2, pp=2, ep=4, world_size=16, granularity=g_a),
                IslandShapeSpec(name="island-one", tp=4, pp=1, ep=2, world_size=16, granularity=g_b),
            ],
            layout_mode="shape-free",
            num_experts=16,
        )
    msg = str(exc_gran.value)
    assert "island-zero" in msg and "island-one" in msg and "tp_units" in msg
    assert verify_cross_island_granularity({"a": g_a, "b": g_b})

    # 7. Granularity present under shape-bound fails closed
    with pytest.raises(ShapeFreePreflightError, match="shape-bound"):
        validate_fleet_shape_free(
            {
                "fleet": {
                    "layout_mode": "shape-bound",
                    "shape_free_granularity": {"tp_units": 4},
                    "trainer_argv": [],
                },
                "islands": [{"name": "a", "trainer": {"gpu": "modal:1x8xh100"}}],
            }
        )

    # 8. raise_on_error=False returns structured report with problems
    rep = validate_fleet_shape_free(
        islands=[IslandShapeSpec(name="non-throwing", tp=3, pp=2, ep=3, etp=2, world_size=12)],
        layout_mode="shape-free",
        granularity=gran,
        raise_on_error=False,
    )
    assert not rep.ok
    assert len(rep.problems) >= 4
    assert all("non-throwing" in p for p in rep.problems)


def test_preflight_extracts_shapes_from_rl_island_placement_argv():
    cfg = {
        "fleet": {
            "layout_mode": "shape-free",
            "shape_free_granularity": {
                "tp_units": 4,
                "expert_classes": 8,
                "dense_groups": 4,
                "split_layers": True,
            },
            "num_experts": 16,
            "trainer_argv": [
                "--rl-island-placement",
                "0:tensor-parallel=2,pipeline-parallel=2,expert-parallel=4",
                "--rl-island-placement",
                "1:tensor-parallel=4,pipeline-parallel=1,expert-parallel=2",
            ],
        },
        "islands": [
            {"name": "own-b200", "trainer": {"gpu": "ssh:4x8xb200"}},
            {"name": "cloud-h200", "trainer": {"gpu": "modal:8x4xh200"}},
        ],
    }
    report = validate_fleet_shape_free(cfg)
    assert report.ok
    assert (report.islands[0].tp, report.islands[0].pp, report.islands[0].ep) == (2, 2, 4)
    assert (report.islands[1].tp, report.islands[1].pp, report.islands[1].ep) == (4, 1, 2)


@pytest.mark.skipif(not HAS_CARGO, reason="needs cargo to build real yeto-syncer")
def test_multi_island_real_syncer_shape_free_over_mtls(tmp_path, monkeypatch):
    from process_groups import group_popen, kill_group
    from syncer_build import build_syncer
    from syncer_port import bound_port
    from yeto.protocol import SyncerTlsConfig
    from yeto.syncer_profile import SyncerSemanticProfile
    from yeto.tls_pki import RunCa, default_syncer_server_name

    run_ca = RunCa.create(f"sf-mtls-{secrets.token_hex(4)}")
    sni = default_syncer_server_name(run_ca.run_id)
    tls_dir = tmp_path / "tls"
    server_files = run_ca.issue_leaf("syncer", "actor").write_files(
        tls_dir, ca_filename="ca.crt", cert_filename="syncer.crt", key_filename="syncer.key"
    )
    tls_0 = SyncerTlsConfig.from_material(run_ca.issue_leaf("learner", 0), server_name=sni)
    tls_1 = SyncerTlsConfig.from_material(run_ca.issue_leaf("learner", 1), server_name=sni)
    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", f"shape-free-mtls-{secrets.token_hex(6)}")
    monkeypatch.setenv("YETO_RANK_HOST_REPORT", "0")
    monkeypatch.setenv("YETO_FULL_PARAMETER_OP_TIMING", "0")

    granularity = Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=True)
    init_weights = _global_weights(41)
    delta_0 = {k: (v * np.float32(0.03)).astype(np.float32) for k, v in _global_weights(51).items()}
    delta_1 = {k: (v * np.float32(0.03)).astype(np.float32) for k, v in _global_weights(61).items()}

    group_0 = SyntheticPluginGroup(world=16, tp=2, pp=2, ep=4, weights=init_weights)
    group_1 = SyntheticPluginGroup(world=16, tp=4, pp=1, ep=2, weights=init_weights)
    probe_plan = HOOK.build_shape_free_plan(
        [HOOK.collect_rank_parameters(r) for r in group_0.ranks],
        granularity,
        components=(COMPONENT,),
        minimum_fragments=4,
        max_fragment_bytes=4096,
    )
    num_fragments = probe_plan.layout.fragments.num_fragments
    outer_lr, outer_mu = 0.7, 0.9

    profile = SyncerSemanticProfile(
        learners=2,
        quorum=2,
        grace_ms=0,
        grace_gamma=0.8,
        grace_tau=2.0,
        pipeline=num_fragments,
        min_round_interval_ms=0,
        sync_interval_steps=0.0,
        delta_correction="none",
        quorum_timeout_s=30,
        final_ack_timeout_s=30,
        total_steps=num_fragments,
        policy_sweep_fragments=None,
        outer_lr=outer_lr,
        outer_momentum=outer_mu,
        checkpoint_enabled=True,
        checkpoint_every=0,
        resume=False,
        mark_final_checkpoint=False,
        learner_budget_steps=None,
        max_base_lag=0,
        learner_weight="equal",
        require_profile_binding=True,
    )
    binary = build_syncer()
    cmd = [
        str(binary),
        "--port", "0",
        "--learners", "2",
        "--quorum", "2",
        "--grace-ms", "0",
        "--max-base-lag", "0",
        "--pipeline", str(num_fragments),
        "--sync-interval-steps", "0",
        "--delta-correction", "none",
        "--total-steps", str(num_fragments),
        "--outer-lr", str(outer_lr),
        "--outer-momentum", str(outer_mu),
        "--quorum-timeout-s", "30",
        "--final-ack-timeout-s", "30",
        "--learner-weight", "equal",
        "--checkpoint-path", str(tmp_path / "mtls-syncer.ckpt"),
        "--checkpoint-every", "0",
        "--event-tape", str(tmp_path / "mtls-syncer-tape.jsonl"),
        "--require-profile-binding",
        "--tls-mode", "mtls",
        "--tls-ca", str(server_files.ca_path),
        "--tls-cert", str(server_files.cert_path),
        "--tls-key", str(server_files.key_path),
        "--tls-run-id", run_ca.run_id,
    ]
    proc = group_popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    port = bound_port(proc, timeout=30.0)

    async def run_mtls_islands():
        class _MtlsRoleStream(MilesFullParameterRoleStream):
            def __init__(self, cfg: RoleStreamConfig, tls_cfg: SyncerTlsConfig) -> None:
                super().__init__(cfg)
                self._tls_cfg = tls_cfg

            def _new_client(self, layout, **kwargs):
                kwargs["tls_config"] = self._tls_cfg
                return super()._new_client(layout, **kwargs)

        s0 = _MtlsRoleStream(
            _base_role_config(
                learner_id=0,
                num_learners=2,
                syncer_addr=("127.0.0.1", port),
                expected_fragments=num_fragments,
                total_fragment_steps=num_fragments,
                shape_free=granularity,
                syncer_profile_hash=profile.sha256,
            ),
            tls_0,
        )
        s1 = _MtlsRoleStream(
            _base_role_config(
                learner_id=1,
                num_learners=2,
                syncer_addr=("127.0.0.1", port),
                expected_fragments=num_fragments,
                total_fragment_steps=num_fragments,
                shape_free=granularity,
                syncer_profile_hash=profile.sha256,
            ),
            tls_1,
        )
        try:
            await asyncio.gather(s0.initialize(group_0), s1.initialize(group_1))
            assert s0.client.tls_config is not None
            assert s1.client.tls_config is not None
            group_0.apply_local_update(delta_0)
            group_1.apply_local_update(delta_1)
            ev0 = SimpleNamespace(
                rollout_id=1,
                behavior_policy_hash=s0.current.policy_hash,
                input_batch_hash=hashlib.sha256(b"mtls-0").hexdigest(),
                trajectory_ids=("mtls-0",),
                trained_tokens=8,
            )
            ev1 = SimpleNamespace(
                rollout_id=1,
                behavior_policy_hash=s1.current.policy_hash,
                input_batch_hash=hashlib.sha256(b"mtls-1").hexdigest(),
                trajectory_ids=("mtls-1",),
                trained_tokens=8,
            )
            await asyncio.gather(
                s0.complete_local_round(rollout_id=1, trajectories=ev0),
                s1.complete_local_round(rollout_id=1, trajectories=ev1),
            )

            async def push_all(stream: MilesFullParameterRoleStream) -> int:
                pushed = 0
                for _ in range(400):
                    for cand in stream.ready_submission_candidates():
                        stream.retain_candidate(cand)
                        if stream.push_candidate(cand) is not None:
                            pushed += 1
                    if pushed >= num_fragments:
                        break
                    await asyncio.sleep(0.01)
                return pushed

            p0, p1 = await asyncio.gather(push_all(s0), push_all(s1))
            assert p0 == num_fragments and p1 == num_fragments
            await asyncio.gather(s0.wait_and_apply_final(), s1.wait_and_apply_final())
            s0.acknowledge_final()
            s1.acknowledge_final()
            return s0.adapter.plan, s1.adapter.plan
        finally:
            s0.close()
            s1.close()

    try:
        plan_0, plan_1 = asyncio.run(run_mtls_islands())
    finally:
        kill_group(proc)
        proc.communicate(timeout=15)

    final_0 = HOOK.reassemble_global_tensors(plan_0, group_0.local_tensors_by_rank(), verify_replicas=True)
    final_1 = HOOK.reassemble_global_tensors(plan_1, group_1.local_tensors_by_rank(), verify_replicas=True)
    for name in sorted(init_weights):
        assert final_0[name].tobytes() == final_1[name].tobytes(), f"mTLS islands diverged on {name}"
