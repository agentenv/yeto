"""End-to-end simulation combining heterogeneous shape-free full-parameter DiLoCo,
an SSH bare-metal bidirectional elastic pool (1T4R -> 2T3R -> 1T4R), and a simulated
cross-vendor external AMD MI355X sampler pool over yeto-fabric delta transport
under xhw_guard and unified breakers (Task 3.1).

CPU-only, deterministic, zero external cloud or GPU dependencies:
1. Two heterogeneous trainer islands:
   - Island 0 (own SSH B200 elastic cluster): 4x8 = 32 GPUs, TP=2, PP=2, EP=4, DP=8, ETP=1
   - Island 1 (cloud H200): 8x4 = 32 GPUs, TP=4, PP=1, EP=2, DP=8, ETP=1
   Both share Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=True)
   over a multi-layer MoE + packed GDN/Mamba (partition_sizes) model, compute identical
   global layout hashes via ``yeto_miles_plugins.shape_free_hook``, merge outer fragments,
   and converge to bit-identical global tensors across every rank/holder.
2. Own 5-node B200 SSH elastic cluster executes lossless 1T4R -> 2T3R -> 1T4R transitions
   using real NodeLeases, EnginePool.drain_engine (turn_cut), GPU VRAM zeroing checks,
   published policy checksum verification, and hysteresis + min_dwell_s damping.
3. External AMD MI355X sampler pool receives delta policy releases (release_delta +
   yeto-fabric dual-tier FabricStreamTuning / fallback on FabricStreamNonDeliveryError)
   under real XhwGuard and unified yeto.breakers monitoring. Disconnecting MI355X never
   halts local B200 training/sampling; reconnecting catches up cleanly to the newest release.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from yeto import breakers
from yeto.launch.island_spares import NodeRecords
from yeto.launch.node_inventory import Node, NodeList
from yeto.launch.node_lease import NodeLeases
from yeto.launch.ssh_convertible_pool import (
    DIRECTION_ROLLOUT_TO_TRAINER,
    DIRECTION_TRAINER_TO_ROLLOUT,
    DRAIN_MODE_TURN_CUT,
    LEASE_ROLE_ENGINE,
    LEASE_ROLE_TRAINER,
    SshConvertibleBackend,
    SshElasticConfig,
)
from yeto.rl import breaker as rl_breaker
from yeto.rl import fleet, up, up_fleet
from yeto.rl.engine.convertible import NodeClass, NodeSpec
from yeto.rl.engine.engine_pool import DOWN, UP, EnginePool
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.release_delta import apply_directory, encode_directory, file_sha256
from yeto.rl.engine.sampler_engine import Completion, EngineIdentity, EngineUnavailable, SamplingParams
from yeto.rl.engine.shape_free_layout import Granularity
from yeto.rl.engine.shape_free_preflight import IslandShapeSpec, validate_fleet_shape_free
from yeto.rl.engine.trainer_lifecycle import BacklogStats
from yeto.rl.engine.weight_stream_fabric import (
    CHANNEL_CLASS_BULK,
    CHANNEL_CLASS_CONTROL,
    FabricStreamNonDeliveryError,
    FabricStreamTuning,
)
from yeto.rl.engine.xhw_guard import XhwGuard, source_key
from yeto.rl.local_learner import ComponentIdentity


def _load_shape_free_hook():
    """Import packages/yeto-miles-plugins/yeto_miles_plugins/shape_free_hook.py cleanly."""
    plugin_root = Path(__file__).resolve().parents[2] / "packages" / "yeto-miles-plugins"
    if str(plugin_root) not in sys.path:
        sys.path.insert(0, str(plugin_root))
    import yeto_miles_plugins.shape_free_hook as hook  # type: ignore[import-not-found]

    return hook


# ---------------------------------------------------------------------------
# Synthetic Megatron parameter / rank sharding helpers (MoE + packed GDN)
# ---------------------------------------------------------------------------
class _FakeParam:
    """Minimal Megatron-like parameter carrying partition_dim, partition_sizes, and allreduce."""

    def __init__(
        self,
        array: np.ndarray,
        *,
        partition_dim: int | None = None,
        partition_sizes: tuple[int, ...] = (),
        expert: bool = False,
    ) -> None:
        self.data = np.array(array, dtype=np.float32, copy=True)
        self.shape = self.data.shape
        self.requires_grad = True
        self.tensor_model_parallel = partition_dim is not None
        self.partition_dim = partition_dim
        self.partition_sizes = tuple(partition_sizes)
        self.allreduce = not expert

    def detach(self) -> np.ndarray:
        return self.data


def _build_global_checkpoint(seed: int, *, num_layers: int = 2, num_experts: int = 16) -> dict[str, tuple[np.ndarray, dict[str, Any]]]:
    """Synthetic multi-layer MoE + packed GDN/Mamba checkpoint.

    Includes:
    - TP-split dense QKV projection (partition_dim=0, unpacked)
    - Packed GDN/Mamba ``in_proj`` (partition_dim=0, partition_sizes=(16, 16, 8, 8))
    - Replicated LayerNorm weight (partition_dim=None)
    - 16 MoE experts per layer (expert=True, partition_dim=None)
    """
    rng = np.random.default_rng(seed)
    tensors: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    for layer in range(num_layers):
        prefix = f"decoder.layers.{layer}"
        tensors[f"{prefix}.self_attention.linear_qkv.weight"] = (
            rng.standard_normal((32, 16)).astype(np.float32),
            {"partition_dim": 0, "partition_sizes": (), "expert": False},
        )
        tensors[f"{prefix}.mixer.in_proj.weight"] = (
            rng.standard_normal((48, 16)).astype(np.float32),
            {"partition_dim": 0, "partition_sizes": (16, 16, 8, 8), "expert": False},
        )
        tensors[f"{prefix}.input_layernorm.weight"] = (
            rng.standard_normal((16,)).astype(np.float32),
            {"partition_dim": None, "partition_sizes": (), "expert": False},
        )
        for e in range(num_experts):
            tensors[f"{prefix}.mlp.experts.linear_fc1.weight{e}"] = (
                rng.standard_normal((16, 8)).astype(np.float32),
                {"partition_dim": None, "partition_sizes": (), "expert": True},
            )
    return tensors


def _slice_for_rank(
    global_tensors: dict[str, tuple[np.ndarray, dict[str, Any]]],
    *,
    tp_rank: int,
    tp_size: int,
    pp_rank: int,
    pp_size: int,
    ep_rank: int,
    ep_size: int,
    num_layers: int,
    num_experts: int,
) -> dict[str, _FakeParam]:
    layers_per_stage = num_layers // pp_size
    layer_lo, layer_hi = pp_rank * layers_per_stage, (pp_rank + 1) * layers_per_stage
    experts_per_ep = num_experts // ep_size
    exp_lo, exp_hi = ep_rank * experts_per_ep, (ep_rank + 1) * experts_per_ep

    local: dict[str, _FakeParam] = {}
    for name, (arr, meta) in global_tensors.items():
        # Layer filter (PP)
        layer_idx = int(name.split("decoder.layers.", 1)[1].split(".", 1)[0])
        if not (layer_lo <= layer_idx < layer_hi):
            continue
        if meta["expert"]:
            exp_idx = int(name.rsplit("weight", 1)[1])
            if not (exp_lo <= exp_idx < exp_hi):
                continue
            local[name] = _FakeParam(arr, partition_dim=None, partition_sizes=(), expert=True)
            continue
        pdim = meta["partition_dim"]
        psizes = meta["partition_sizes"]
        if pdim is None:
            local[name] = _FakeParam(arr, partition_dim=None, partition_sizes=(), expert=False)
        elif psizes:
            # Packed blocks along partition_dim: each rank takes tp_rank-th slice of each block
            blocks = []
            offset = 0
            for block_sz in psizes:
                per_rank = block_sz // tp_size
                start = offset + tp_rank * per_rank
                blocks.append(arr[start : start + per_rank])
                offset += block_sz
            local_arr = np.concatenate(blocks, axis=0)
            local[name] = _FakeParam(
                local_arr,
                partition_dim=pdim,
                partition_sizes=tuple(b // tp_size for b in psizes),
                expert=False,
            )
        else:
            per_rank = arr.shape[pdim] // tp_size
            local_arr = arr[tp_rank * per_rank : (tp_rank + 1) * per_rank]
            local[name] = _FakeParam(local_arr, partition_dim=pdim, partition_sizes=(), expert=False)
    return local


def _instantiate_hetero_island(
    hook: Any,
    global_tensors: dict[str, tuple[np.ndarray, dict[str, Any]]],
    *,
    tp_size: int,
    pp_size: int,
    ep_size: int,
    dp_size: int,
    num_layers: int = 2,
    num_experts: int = 16,
) -> tuple[list[Any], dict[int, dict[str, np.ndarray]]]:
    """Instantiate all ranks of a Megatron island of shape (TP, PP, EP, DP) with ETP=1.

    Rank mapping (within each pipeline stage):
      global_rank = ((pp * dp_size + dp) * tp_size) + tp
      expert replica group partitions dp_size across ep_size (edp = dp_size // ep_size).
    """
    assert (dp_size * tp_size) % ep_size == 0
    # Expert parallel rank mapped across DP*TP ranks within a PP stage
    stage_ranks = dp_size * tp_size
    edp_size = stage_ranks // ep_size

    rank_params = []
    rank_tensors: dict[int, dict[str, np.ndarray]] = {}

    def _gid(pp: int, dp: int, tp: int) -> int:
        return pp * stage_ranks + dp * tp_size + tp

    for pp in range(pp_size):
        for dp in range(dp_size):
            for tp in range(tp_size):
                grank = _gid(pp, dp, tp)
                local_idx = dp * tp_size + tp
                ep_rank = local_idx % ep_size
                dense_ranks = tuple(_gid(pp, d, tp) for d in range(dp_size))
                tp_ranks = tuple(_gid(pp, dp, t) for t in range(tp_size))
                expert_ranks = tuple(
                    pp * stage_ranks + idx
                    for idx in range(stage_ranks)
                    if idx % ep_size == ep_rank
                )
                assert len(expert_ranks) == edp_size
                coords = hook.RankParallelCoordinates(
                    global_rank=grank,
                    tp_rank=tp,
                    tp_size=tp_size,
                    pp_rank=pp,
                    pp_size=pp_size,
                    ep_rank=ep_rank,
                    ep_size=ep_size,
                    cp_rank=0,
                    cp_size=1,
                    dp_rank=dp,
                    dp_size=dp_size,
                    etp_size=1,
                    dense_ranks=dense_ranks,
                    expert_ranks=expert_ranks,
                    tensor_parallel_ranks=tp_ranks,
                )
                sliced = _slice_for_rank(
                    global_tensors,
                    tp_rank=tp,
                    tp_size=tp_size,
                    pp_rank=pp,
                    pp_size=pp_size,
                    ep_rank=ep_rank,
                    ep_size=ep_size,
                    num_layers=num_layers,
                    num_experts=num_experts,
                )
                rp = hook.collect_rank_parameters(
                    actor=None,
                    coords=coords,
                    named_params=list(sliced.items()),
                )
                rank_params.append(rp)
                rank_tensors[grank] = {k: p.data for k, p in sliced.items()}
    return rank_params, rank_tensors


# ---------------------------------------------------------------------------
# Simulated engines, fabric transport, and SSH elastic fixtures
# ---------------------------------------------------------------------------
class _Clock:
    def __init__(self, t: float = 5000.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t


class _SimEngine:
    pool_member = True
    max_model_len = 8192

    def __init__(self, engine_id: str, *, card: str, engine_name: str, device_family: str, pool_zone: str) -> None:
        self.engine_id = engine_id
        self.pool_zone = pool_zone
        self.identity = EngineIdentity(
            engine=engine_name,
            engine_version="0.6.0",
            card_model=card,
            device_family=device_family,
            precision="bf16",
            quant_scheme="mxfp4" if card == "MI355X" else "none",
            topology="tp8",
        )
        self.served_version = 0
        self.served_checksum = "sha-v0"
        self.hold_gate = threading.Event()
        self.hold_gate.set()
        self.in_call = threading.Event()
        self._aborted = False
        self.offline = False

    def generate_tokens(self, prompts: Any, sampling: SamplingParams, *, stop_token_ids: Any = ()) -> list[list[Completion]]:
        if self.offline:
            raise EngineUnavailable(f"{self.engine_id}: external pool disconnected")
        self._aborted = False
        self.in_call.set()
        self.hold_gate.wait(timeout=5.0)
        if self._aborted or self.offline:
            raise EngineUnavailable(f"{self.engine_id}: aborted or offline")
        return [[Completion(
            text=f"{self.engine_id}@v{self.served_version}",
            token_ids=(11, 12, 13, 14),
            logprobs=(-0.05, -0.05, -0.05, -0.05),
            finish_reason="stop",
        )] for _ in prompts]

    def abort_generations(self) -> None:
        self._aborted = True
        self.hold_gate.set()


class _SimEngineControl:
    def __init__(self, engine_pool: EnginePool, engines: dict[str, _SimEngine], clock: _Clock) -> None:
        self.engine_pool = engine_pool
        self.engines = engines
        self.clock = clock
        self.stopped: list[str] = []
        self.started: list[str] = []

    def stop_engine_containers(self, node: Node, engine_id: str, *, timeout_s: float) -> tuple[bool, str]:
        self.clock.advance(1.0)
        self.stopped.append(f"yeto-engine-{engine_id}")
        return True, "stopped"

    def verify_gpu_idle(self, node: Node, *, timeout_s: float, max_mib: float) -> tuple[bool, str]:
        self.clock.advance(0.5)
        return True, "GPU idle (0 compute processes)"

    def start_engine_containers(self, node: Node, engine_id: str, *, timeout_s: float) -> tuple[bool, str]:
        self.clock.advance(1.5)
        self.started.append(f"yeto-engine-{engine_id}")
        return True, f"started yeto-engine-{engine_id}"

    def load_published_policy(
        self,
        node: Node,
        engine_id: str,
        version: int,
        *,
        manifest: dict[str, Any] | None = None,
        timeout_s: float,
    ) -> str | None:
        self.clock.advance(0.5)
        digest = (manifest or {}).get("engine_checksum") or (manifest or {}).get("sha256") or f"sha-v{version}"
        self.engines[engine_id].served_version = version
        self.engines[engine_id].served_checksum = str(digest)
        return str(digest)

    def register_engine_up(self, node: Node, engine_id: str, *, version: int, checksum: str | None = None) -> None:
        self.engine_pool.mark_up(engine_id)


class _SimTrainerControl:
    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.incarnations: list[tuple[str, str]] = []
        self.stopped: list[str] = []

    def start_trainer_member(
        self, node: Node, *, incarnation: int, rank: int, resume_checkpoint: str | None = None, timeout_s: float = 300.0
    ) -> str:
        self.clock.advance(2.0)
        cname = f"yeto-hetero-island0-inc{incarnation}-r{rank}"
        self.incarnations.append((node.name, cname))
        return cname

    def wait_safe_cut_point(self, node: Node, *, timeout_s: float = 300.0) -> dict[str, Any]:
        self.clock.advance(0.5)
        return {"step": 4, "checkpoint": "ckpt-step-4"}

    def stop_trainer_member(self, node: Node, *, container: str, timeout_s: float = 60.0) -> tuple[bool, str]:
        self.clock.advance(1.0)
        self.stopped.append(container)
        return True, "stopped"


def _write_release_weights(directory: Path, weights: dict[str, np.ndarray]) -> str:
    """Write a deterministic BF16 checkpoint directory and return its composite SHA-256."""
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for name in sorted(weights):
        arr_bf16 = weights[name].astype(np.float32).view(np.uint16)[1::2]  # deterministic bf16 word payload
        fname = f"{name.replace('.', '_')}.bin"
        fpath = directory / fname
        fpath.write_bytes(arr_bf16.tobytes())
        digest.update(fname.encode())
        digest.update(file_sha256(fpath).encode())
    return digest.hexdigest()


class _SimFabricDeltaDistributor:
    """Simulates yeto-fabric dual-tier delta distribution per pool_zone with object-store fallback."""

    def __init__(self, base_dir: Path, object_store: DirectoryObjectStore) -> None:
        self.tuning = FabricStreamTuning()
        self.object_store = object_store
        self.zone_offline: set[str] = set()
        self.zone_dirs: dict[str, Path] = {}
        self.zone_versions: dict[str, int] = {}
        self.zone_checksums: dict[str, str] = {}
        self.deliveries: list[dict[str, Any]] = []
        self._base_dir = base_dir
        self._delta_chain: list[tuple[int, Path, dict[str, Any], str]] = []  # (ver, delta_dir, entries, sha)

    def register_zone(self, pool_zone: str, mirror_dir: Path, initial_dir: Path, initial_sha: str) -> None:
        mirror_dir.mkdir(parents=True, exist_ok=True)
        for p in initial_dir.iterdir():
            (mirror_dir / p.name).write_bytes(p.read_bytes())
        self.zone_dirs[pool_zone] = mirror_dir
        self.zone_versions[pool_zone] = 0
        self.zone_checksums[pool_zone] = initial_sha

    def publish_delta(
        self,
        *,
        version: int,
        prev_dir: Path,
        new_dir: Path,
        delta_out: Path,
        new_sha: str,
    ) -> dict[str, Any]:
        # Verify dual-tier fabric channel selection (control vs bulk).
        assert self.tuning.select_channel_class("yeto.weight_stream.control") == CHANNEL_CLASS_CONTROL
        assert self.tuning.select_channel_class("yeto.weight_stream") == CHANNEL_CLASS_BULK

        encoded = encode_directory(prev_dir, new_dir, delta_out)
        self._delta_chain.append((version, delta_out, dict(encoded.entries), new_sha))
        # Persist release manifest in run store (for checksum validation + fallback).
        manifest = {"version": version, "engine_checksum": new_sha, "sha256": new_sha}
        self.object_store.write("policy-releases/LATEST.json", json.dumps(manifest).encode())

        # Deliver 1x per pool_zone over yeto-fabric; offline zones raise FabricStreamNonDeliveryError
        # without disrupting online zones and catch up later via object-store/delta replay!
        results: dict[str, str] = {}
        for zone, mirror_dir in sorted(self.zone_dirs.items()):
            if zone in self.zone_offline:
                err = FabricStreamNonDeliveryError(f"pool_zone {zone} offline", peer_id=zone)
                self.deliveries.append({"zone": zone, "version": version, "transport": "fabric", "ok": False, "error": str(err)})
                results[zone] = "deferred_offline"
                continue
            rebuilt = mirror_dir.parent / f"{zone}-v{version}"
            apply_directory(mirror_dir, [(delta_out, encoded.entries)], rebuilt)
            # Re-hash rebuilt directory to prove bit-exact delta reconstruction.
            got_sha = self._dir_sha(rebuilt)
            assert got_sha == new_sha
            self.zone_dirs[zone] = rebuilt
            self.zone_versions[zone] = version
            self.zone_checksums[zone] = got_sha
            self.deliveries.append({"zone": zone, "version": version, "transport": "yeto-fabric-delta", "ok": True, "checksum": got_sha})
            results[zone] = "delivered"
        return results

    def catch_up_zone(self, pool_zone: str) -> tuple[int, str]:
        """Recover an offline pool_zone by replaying missed delta chain & checking manifest."""
        assert pool_zone not in self.zone_offline
        cur_ver = self.zone_versions[pool_zone]
        pending = [(v, d, entries, sha) for v, d, entries, sha in self._delta_chain if v > cur_ver]
        if not pending:
            return cur_ver, self.zone_checksums[pool_zone]
        rebuilt = self.zone_dirs[pool_zone].parent / f"{pool_zone}-caughtup-v{pending[-1][0]}"
        apply_directory(self.zone_dirs[pool_zone], [(d, entries) for _v, d, entries, _s in pending], rebuilt)
        got_sha = self._dir_sha(rebuilt)
        expected_sha = pending[-1][3]
        assert got_sha == expected_sha
        self.zone_dirs[pool_zone] = rebuilt
        self.zone_versions[pool_zone] = pending[-1][0]
        self.zone_checksums[pool_zone] = got_sha
        self.deliveries.append({"zone": pool_zone, "version": pending[-1][0], "transport": "delta-catchup-fallback", "ok": True, "checksum": got_sha})
        return pending[-1][0], got_sha

    @staticmethod
    def _dir_sha(directory: Path) -> str:
        digest = hashlib.sha256()
        for p in sorted(directory.iterdir()):
            if p.is_file():
                digest.update(p.name.encode())
                digest.update(file_sha256(p).encode())
        return digest.hexdigest()


# ---------------------------------------------------------------------------
# End-to-End Integration Simulation (Task 3.1)
# ---------------------------------------------------------------------------
def test_e2e_hetero_shape_free_diloco_ssh_elastic_and_amd_mi355x_fabric(tmp_path):
    hook = _load_shape_free_hook()
    clock = _Clock(10000.0)

    # ------------------------------------------------------------------
    # 1. Preflight validation for heterogeneous shape-free fleet:
    #    Island 0: own SSH B200 elastic (4x8 = 32 GPUs, TP=2, PP=2, EP=4)
    #    Island 1: cloud H200 (8x4 = 32 GPUs, TP=4, PP=1, EP=2)
    # ------------------------------------------------------------------
    granularity = Granularity(tp_units=4, expert_classes=8, dense_groups=4, split_layers=True)
    preflight_report = validate_fleet_shape_free(
        islands=[
            IslandShapeSpec(name="own-b200-elastic", tp=2, pp=2, ep=4, dp=8, etp=1, world_size=32, num_experts=16),
            IslandShapeSpec(name="cloud-h200", tp=4, pp=1, ep=2, dp=8, etp=1, world_size=32, num_experts=16),
        ],
        layout_mode="shape-free",
        granularity=granularity,
        raise_on_error=True,
    )
    assert preflight_report.ok
    assert any("layout_mode=shape-free" in line for line in preflight_report.summary_lines())

    # ------------------------------------------------------------------
    # 2. Instantiate heterogeneous islands via shape_free_hook and verify
    #    identical global layout hash + bit-exact DiLoCo outer merge!
    # ------------------------------------------------------------------
    w0 = _build_global_checkpoint(seed=100, num_layers=4, num_experts=16)
    # Island 0 and Island 1 start from w0 and perform distinct local updates.
    w_island0 = {k: (arr + 0.02, meta) for k, (arr, meta) in w0.items()}
    w_island1 = {k: (arr - 0.01, meta) for k, (arr, meta) in w0.items()}
    expected_merged = {k: 0.5 * (w_island0[k][0] + w_island1[k][0]) for k in w0}

    rp0, tensors0 = _instantiate_hetero_island(
        hook, w_island0, tp_size=2, pp_size=2, ep_size=4, dp_size=8, num_layers=4
    )
    rp1, tensors1 = _instantiate_hetero_island(
        hook, w_island1, tp_size=4, pp_size=1, ep_size=2, dp_size=8, num_layers=4
    )
    assert len(rp0) == 32 and len(rp1) == 32

    components = [ComponentIdentity(role="actor", model_revision="a" * 40, config_hash="b" * 64)]
    plan0 = hook.build_shape_free_plan(rp0, granularity, components=components, minimum_fragments=4)
    plan1 = hook.build_shape_free_plan(rp1, granularity, components=components, minimum_fragments=4)

    # Global layout hash MUST be identical despite completely different TP/PP/EP shapes!
    assert plan0.layout.layout_hash == plan1.layout.layout_hash
    assert len(plan0.fragments) == len(plan1.fragments) >= 4

    # Export owned fragments on each island, perform outer DiLoCo average on global fragments,
    # and write merged bytes back to EVERY DP/TP/EP holder on BOTH islands!
    frags0: dict[int, bytes] = {}
    for rank in sorted(plan0.ranks):
        frags0.update(hook.export_rank_fragments(plan0, rank, tensors0[rank]))
    frags1: dict[int, bytes] = {}
    for rank in sorted(plan1.ranks):
        frags1.update(hook.export_rank_fragments(plan1, rank, tensors1[rank]))
    assert set(frags0) == set(frags1)

    merged_frags: dict[int, bytes] = {}
    for fid in sorted(frags0):
        a0 = np.frombuffer(frags0[fid], dtype="<f4")
        a1 = np.frombuffer(frags1[fid], dtype="<f4")
        assert a0.shape == a1.shape
        merged_frags[fid] = (0.5 * (a0 + a1)).astype("<f4").tobytes()

    hook.apply_merged_fragments(plan0, tensors0, merged_frags)
    hook.apply_merged_fragments(plan1, tensors1, merged_frags)

    reassembled0 = hook.reassemble_global_tensors(plan0, tensors0, verify_replicas=True)
    reassembled1 = hook.reassemble_global_tensors(plan1, tensors1, verify_replicas=True)
    assert set(reassembled0) == set(reassembled1) == set(expected_merged)
    for name, want in expected_merged.items():
        np.testing.assert_allclose(reassembled0[name], want, rtol=0.0, atol=1e-6)
        np.testing.assert_array_equal(reassembled0[name], reassembled1[name])

    # ------------------------------------------------------------------
    # 3. Own 5-node B200 SSH elastic pool (1T4R <-> 2T3R) + external
    #    AMD MI355X sampler pool + yeto-fabric delta transport
    # ------------------------------------------------------------------
    lease_dir = tmp_path / "lease-store"
    run_dir = tmp_path / "run-store"
    lease_obj = DirectoryObjectStore(lease_dir)
    run_obj = DirectoryObjectStore(run_dir)
    inv = NodeList(
        [
            Node(
                name=f"b200-{i}",
                host=f"ops@b200-{i}.local",
                device_family="cuda",
                cpu_arch="x86_64",
                card="B200",
                cards_per_node=8,
                hbm_gib=180.0,
                host_memory_gib=2048.0,
                fabric="ib",
                interface="bond0",
                address=f"198.51.100.{30 + i}",
                runtime="docker",
                docker_args=("--gpus", "all", "--device", "/dev/infiniband"),
                fabric_group="fg-b200-ib0",
            )
            for i in range(5)
        ],
        lease_store=f"file://{lease_dir}",
    )
    leases = NodeLeases(f"file://{lease_dir}", run_id="hetero/elastic", identity="id99", objects=lease_obj, clock=clock, monotonic=clock)
    records = NodeRecords(run_obj, run_id="hetero", shared=lease_obj, wall=clock)

    # Local SSH B200 rollout pool (pool_zone="ssh-local") and external cross-vendor AMD MI355X
    # sampler pool (pool_zone="ext-mi355x"), each with homogeneous EngineIdentity, feeding the
    # same trainer buffer & xhw_guard while sharing yeto-fabric delta distribution.
    sim_engines: dict[str, _SimEngine] = {}
    for i in range(1, 5):
        eid = f"eng-b200-{i}"
        sim_engines[eid] = _SimEngine(eid, card="B200", engine_name="sglang", device_family="nvidia", pool_zone="ssh-local")
    engine_pool = EnginePool(list(sim_engines.items()), clock=clock, sleep=lambda _s: None)

    mi355x_engine = _SimEngine(
        "ext-mi355x-0", card="MI355X", engine_name="vllm", device_family="amd", pool_zone="ext-mi355x"
    )
    sim_engines["ext-mi355x-0"] = mi355x_engine
    ext_mi355x_pool = EnginePool([("ext-mi355x-0", mi355x_engine)], clock=clock, sleep=lambda _s: None)

    for i in range(1, 5):
        assert leases.acquire(
            inv[i],
            metadata={"purpose": LEASE_ROLE_ENGINE, "preemptible": True, "engine_id": f"eng-b200-{i}", "run_id": "hetero"},
        ).ok
    assert leases.acquire(inv[0], metadata={"purpose": LEASE_ROLE_TRAINER, "preemptible": False, "run_id": "hetero"}).ok

    # Seed v0 checkpoint and register both pool_zones in the yeto-fabric delta distributor.
    v0_dir = tmp_path / "releases" / "v0"
    v0_sha = _write_release_weights(v0_dir, {k: arr for k, (arr, _m) in w0.items()})
    fabric = _SimFabricDeltaDistributor(tmp_path / "fabric", run_obj)
    fabric.register_zone("ssh-local", tmp_path / "mirrors" / "ssh-local", v0_dir, v0_sha)
    fabric.register_zone("ext-mi355x", tmp_path / "mirrors" / "ext-mi355x", v0_dir, v0_sha)

    specs = [
        NodeSpec("b200-0", NodeClass.TRAINER),
        *(NodeSpec(f"b200-{i}", NodeClass.CONVERTIBLE, capacity=1.0) for i in range(1, 5)),
    ]
    engine_ctrl = _SimEngineControl(engine_pool, sim_engines, clock)
    trainer_ctrl = _SimTrainerControl(clock)
    elastic = SshConvertibleBackend(
        run_id="hetero",
        island="island0",
        nodes=inv,
        node_specs=specs,
        leases=leases,
        engine_pool=engine_pool,
        engine_control=engine_ctrl,
        trainer_control=trainer_ctrl,
        records=records,
        registry_store=run_obj,
        release_store=run_obj,
        config=SshElasticConfig(
            min_trainers=1,
            max_trainers=2,
            min_rollout_nodes=1,
            drain_mode=DRAIN_MODE_TURN_CUT,
            drain_timeout_s=5.0,
            scale_up_backlog=5,
            scale_down_backlog=1,
            min_dwell_s=30.0,
        ),
        clock=clock,
        wall=clock,
    )
    assert elastic.topology_summary()["ratio"] == "1T4R"

    # ------------------------------------------------------------------
    # 4. Phase A: Backlog surges -> 1T4R -> 2T3R with in-flight failover,
    #    publish merged shape-free weights v1 over yeto-fabric delta to
    #    BOTH B200 local and AMD MI355X external pool, verify xhw_guard +
    #    18+ unified breakers!
    # ------------------------------------------------------------------
    sim_engines["eng-b200-1"].hold_gate.clear()
    inflight_out: dict[str, Any] = {}

    def _inflight_call():
        inflight_out["routed"] = engine_pool.generate_tokens_routed(
            [[1, 2, 3]], SamplingParams(n=1, max_tokens=8), affinity="traj-e2e-1"
        )

    th = threading.Thread(target=_inflight_call, daemon=True)
    th.start()
    assert sim_engines["eng-b200-1"].in_call.wait(timeout=2.0)

    def _clock_driver():
        for _ in range(30):
            if not th.is_alive():
                break
            clock.advance(1.0)
            threading.Event().wait(0.01)

    drv = threading.Thread(target=_clock_driver, daemon=True)
    drv.start()
    up_res = elastic.step(BacklogStats(batches=6, samples=48))
    th.join(timeout=5.0)
    drv.join(timeout=2.0)

    assert len(up_res) == 1 and up_res[0].ok and up_res[0].direction == DIRECTION_ROLLOUT_TO_TRAINER
    assert elastic.topology_summary()["ratio"] == "2T3R"
    assert "routed" in inflight_out  # 0 dropped trials!

    # Publish shape-free merged v1 via yeto-fabric delta to BOTH zones.
    v1_dir = tmp_path / "releases" / "v1"
    v1_sha = _write_release_weights(v1_dir, reassembled0)
    deliv_v1 = fabric.publish_delta(
        version=1, prev_dir=v0_dir, new_dir=v1_dir, delta_out=tmp_path / "deltas" / "v1", new_sha=v1_sha
    )
    assert deliv_v1 == {"ext-mi355x": "delivered", "ssh-local": "delivered"}
    sim_engines["ext-mi355x-0"].served_version = 1
    sim_engines["ext-mi355x-0"].served_checksum = v1_sha

    # Unified breakers resolution check (including trainer.xhw_guard & pool/run breakers).
    reg = breakers.default_registry()
    resolved_breakers = breakers.resolve(
        breakers.Sources(
            env={"YETO_RL_XHW_GUARD": "warn_abs_diff=0.10,act_abs_diff=0.15,action=quarantine,window=3,min_rounds=2"},
            run_config={"budget": {"usd": 500, "wall_h": 4}},
        )
    )
    assert len(reg) >= 18
    assert resolved_breakers.entry("trainer.xhw_guard").enabled is True
    assert resolved_breakers.entry("run.budget").params["usd"] == 500

    # Real XhwGuard tracking both NVIDIA B200 local pool and AMD MI355X external pool.
    b200_src = source_key({"sampler_id": "ssh-local", "engine": "sglang", "engine_version": "0.6.0", "card_model": "B200"})
    mi355x_src = source_key({"sampler_id": "ext-mi355x", "engine": "vllm", "engine_version": "0.6.0", "card_model": "MI355X"})
    guard = XhwGuard.from_env(
        {"YETO_RL_XHW_GUARD": "warn_abs_diff=0.10,act_abs_diff=0.15,warn_kl=0.03,act_kl=0.06,action=quarantine,window=3,min_rounds=2"}
    )
    assert guard is not None

    # Healthy heterogeneous rounds: both B200 and MI355X within expected cross-vendor bands.
    ev_h1 = guard.observe(1, {b200_src: 1000.0}, {"train_rollout_logprob_abs_diff": 0.025, "train_rollout_kl": 0.0015, "sc_is_clipped": 0.001})
    ev_h2 = guard.observe(2, {mi355x_src: 1000.0}, {"train_rollout_logprob_abs_diff": 0.085, "train_rollout_kl": 0.018, "sc_is_clipped": 0.004})
    assert ev_h1["sources"][b200_src]["level"] == "ok" and ev_h1["actions"] == {}
    assert ev_h2["sources"][mi355x_src]["level"] == "ok" and ev_h2["actions"] == {}

    # Evaluate RL breaker checks on synthetic healthy trainer + MI355X/B200 sampler tapes.
    breaker_report = rl_breaker.evaluate(
        [{"event": "rl_round", "rollout_id": 1, "train_rollout_logprob_abs_diff": 0.05, "train_rollout_kl": 0.01}],
        [{"event": "sampler_start", "device_family": "amd", "card_model": "MI355X"}],
        hardware="amd",
    )
    assert breaker_report["tripped"] == [] and breaker_report["hardware"] == "amd"
    assert all(c["level"] != "trip" for c in breaker_report["checks"])

    # Both local B200 and external MI355X pools generate trajectories concurrently on v1.
    ext_routed = ext_mi355x_pool.generate_tokens_routed(
        [[9, 8, 7]], SamplingParams(n=1, max_tokens=8), affinity="traj-mi355x-1"
    )
    assert ext_routed.route.engine_id == "ext-mi355x-0"
    assert ext_routed.completions[0][0].text == "ext-mi355x-0@v1"

    # Backlog drops after dwell -> 2T3R -> 1T4R, loading v1 and verifying checksum == v1_sha.
    clock.advance(40.0)
    down_res = elastic.step(BacklogStats(batches=1, samples=8), published_version=1)
    assert len(down_res) == 1 and down_res[0].ok and down_res[0].direction == DIRECTION_TRAINER_TO_ROLLOUT
    assert down_res[0].policy_checksum == v1_sha
    assert elastic.topology_summary()["ratio"] == "1T4R"

    # ------------------------------------------------------------------
    # 5. Phase B: External AMD MI355X pool disconnects (FabricStreamNonDeliveryError
    #    + EnginePool mark_down) AND drifts -> local SSH B200 cluster MUST keep
    #    training & sampling uninterrupted, execute another 1T4R -> 2T3R -> 1T4R,
    #    then MI355X reconnects cleanly and catches up to v2!
    # ------------------------------------------------------------------
    fabric.zone_offline.add("ext-mi355x")
    sim_engines["ext-mi355x-0"].offline = True
    ext_mi355x_pool.mark_down("ext-mi355x-0", "fabric_disconnect")
    assert ext_mi355x_pool.engine_states()["ext-mi355x-0"]["state"] == DOWN
    assert len(engine_pool.up_ids()) == 4  # all 4 local SSH B200 engines stay UP!

    # Local sampling continues seamlessly while MI355X is offline.
    local_routed = engine_pool.generate_tokens_routed(
        [[5, 6, 7]], SamplingParams(n=1, max_tokens=8), affinity="traj-during-outage"
    )
    assert local_routed.route.engine_id.startswith("eng-b200-")

    # SSH elastic cluster scales 1T4R -> 2T3R while MI355X is offline.
    clock.advance(40.0)
    up_res_2 = elastic.step(BacklogStats(batches=7, samples=56))
    assert len(up_res_2) == 1 and up_res_2[0].ok and elastic.topology_summary()["ratio"] == "2T3R"

    # Publish v2 (delta over v1): local SSH B200 receives immediately; MI355X deferred cleanly without error!
    v2_weights = {k: arr + 0.005 for k, arr in reassembled0.items()}
    v2_dir = tmp_path / "releases" / "v2"
    v2_sha = _write_release_weights(v2_dir, v2_weights)
    deliv_v2 = fabric.publish_delta(
        version=2, prev_dir=v1_dir, new_dir=v2_dir, delta_out=tmp_path / "deltas" / "v2", new_sha=v2_sha
    )
    assert deliv_v2 == {"ext-mi355x": "deferred_offline", "ssh-local": "delivered"}
    assert fabric.zone_versions["ssh-local"] == 2 and fabric.zone_versions["ext-mi355x"] == 1

    # Local SSH cluster returns 2T3R -> 1T4R on v2 with verified checksum v2_sha.
    clock.advance(40.0)
    down_res_2 = elastic.step(BacklogStats(batches=0, samples=0), published_version=2)
    assert len(down_res_2) == 1 and down_res_2[0].ok and down_res_2[0].policy_checksum == v2_sha
    assert elastic.topology_summary()["ratio"] == "1T4R"

    # Simulated MI355X reconnect: catches up from v1 -> v2 via delta fallback, verifies checksum, re-admits UP!
    fabric.zone_offline.remove("ext-mi355x")
    caught_ver, caught_sha = fabric.catch_up_zone("ext-mi355x")
    assert caught_ver == 2 and caught_sha == v2_sha
    sim_engines["ext-mi355x-0"].served_version = caught_ver
    sim_engines["ext-mi355x-0"].served_checksum = caught_sha
    sim_engines["ext-mi355x-0"].offline = False
    ext_mi355x_pool.mark_up("ext-mi355x-0")
    assert ext_mi355x_pool.engine_states()["ext-mi355x-0"]["state"] == UP
    recovered = ext_mi355x_pool.generate_tokens_routed(
        [[21, 22]], SamplingParams(n=1, max_tokens=8), affinity="traj-mi355x-recovered"
    )
    assert recovered.completions[0][0].text == "ext-mi355x-0@v2"
    assert len(engine_pool.up_ids()) == 4 and len(ext_mi355x_pool.up_ids()) == 1

    # Verify xhw_guard isolates ONLY a drifting MI355X source without starving local B200!
    guard_drift = XhwGuard.from_env(
        {"YETO_RL_XHW_GUARD": "warn_abs_diff=0.10,act_abs_diff=0.15,warn_kl=0.03,act_kl=0.06,action=quarantine,window=2,min_rounds=2"}
    )
    assert guard_drift is not None
    # Two single-source MI355X drift steps + B200 live in source_groups -> quarantines ONLY MI355X.
    guard_drift.observe(
        10,
        {mi355x_src: 1000.0},
        {"train_rollout_logprob_abs_diff": 0.24, "train_rollout_kl": 0.09, "sc_is_clipped": 0.05},
        source_groups={mi355x_src: 4, b200_src: 4},
    )
    ev_drift = guard_drift.observe(
        11,
        {mi355x_src: 1000.0},
        {"train_rollout_logprob_abs_diff": 0.26, "train_rollout_kl": 0.10, "sc_is_clipped": 0.06},
        source_groups={mi355x_src: 4, b200_src: 4},
    )
    assert ev_drift["actions"].get(mi355x_src, {}).get("action") == "quarantine"
    assert b200_src not in ev_drift["actions"]
