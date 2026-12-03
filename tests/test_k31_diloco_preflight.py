"""Launch checks of Kimi-K3.1 synced (decoupled DiLoCo) trainer islands (CPU, no Ray, no GPU).

OpenSpec ``k31-scale-chain-fixes`` group 9 (capability ``yeto/diloco-multinode-island-sync``):

* 9.1 the per-node host estimate of a synced island (``k31_checks.host_estimate``): the FP32
  sync anchors (all on node 0 today; on the owner nodes once the anchors move there), the
  in-flight broadcasts and the optimizer offload; refused through ``--preflight-memory``;
* 9.2 the expert partition check of the K3.1 split layout (``.experts.trainable.`` named by
  EP slot, mapped back through the selection's ``slot_order``);
* 9.3 optimizer offload over replicated masters (``dp_sharded_master_offload``), synced
  islands only;
* 9.4 the offline K3.1 fragment layout (``kimi_k31.layout``) against Miles' own owner rule
  (``full_parameter_state._local_layout`` on meta tensors, ``importorskip``) and the dry run;
* 9.5 the syncer host (8 B x trainable parameters over the shards of one host).
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeto.launch import diloco_preflight, k31_checks
from yeto.launch_preflight import PreflightError, host_memory_preflight
from yeto.rl.adapters.miles import pins
from yeto.rl.adapters.miles import run_config_rules as rules
from yeto.rl.adapters.miles.models.kimi_k31 import layout as k31_layout
from yeto.rl.adapters.miles.models.kimi_k31 import model as k31
from yeto.rl.adapters.miles.models.partial_experts import selection as sel
from yeto.rl.moe_layout import ExpertSubset, check_expert_partition

MOE_LAYERS = list(range(1, 93))
SPLIT_FLAGS = "--decoder-first-pipeline-num-layers 23 --decoder-last-pipeline-num-layers 24"
SPLIT = [23, 23, 23, 24]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("YETO_MILES_TRAIN_EXTRA_ARGV", SPLIT_FLAGS)
    monkeypatch.delenv("YETO_SAMPLE_BUFFER_MAX_INFLIGHT_BYTES", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)


def _selection(num_trainable: int, ep: int, layers=MOE_LAYERS) -> sel.ExpertSelection:
    return sel.ExpertSelection.synthetic("uniform", model="kimi_k31", num_experts=k31.NUM_EXPERTS,
                                         num_trainable=num_trainable, ep_size=ep, layers=list(layers))


def _args(tmp_path: Path | None = None, *, num_trainable: int = 128, ep: int = 16, cp: int = 2, synced: bool = True,
          offload: float = 1.0, **extra) -> SimpleNamespace:
    path = None
    if tmp_path is not None:
        path = tmp_path / f"selection.{num_trainable}.ep{ep}.json"
        _selection(num_trainable, ep).write(path)
    base = dict(training_mode="rl", tuning="full", rl_model_recipe="kimi_k31", rl_expert_selection=path,
                model="moonshotai/Kimi-K3.1-Pro", tensor_parallel=8, pipeline_parallel=4, context_parallel=cp,
                expert_parallel=ep, rl_optimizer_offload_fraction=offload, rl_sample_role="trainer",
                rl_sync_preset="full-parameter" if synced else None, rl_single_island_no_sync=not synced,
                island_env=None, modal_env=None, rl_node_inventory_nodes=None, preflight_memory=None,
                preflight_memory_margin=None, rl_backend="miles", fragments=8)
    base.update(extra)
    return SimpleNamespace(**base)


# ------------------------------------------------------------------ 9.1 host memory of a synced island

def test_a_buffer_trainer_record_carries_no_synced_terms():
    host = k31_checks.host_estimate(_args(synced=False), num_trainable=128, moe_layers=92, num_nodes=8,
                                    cards_per_node=8)
    assert "synced" not in host and "anchors" not in host["basis"]


def test_the_driver_path_puts_about_2_tb_on_node_0(monkeypatch):
    """The audit's case (YETO_FULL_PARAMETER_OWNER_NODE_SYNC=0, the driver path): every anchor on node 0."""
    monkeypatch.setenv("YETO_FULL_PARAMETER_OWNER_NODE_SYNC", "0")
    host = k31_checks.host_estimate(_args(), num_trainable=128, moe_layers=92, num_nodes=8, cards_per_node=8)
    synced = host["synced"]
    assert synced["anchor_placement"] == "node0" and host["busiest_node"] == 0
    # the audit: 4 B x 128 x 92 x 33,030,144 = 1.42 TiB of anchors on node 0, none elsewhere
    assert synced["trainable_params"] == 128 * 92 * k31.EXPERT_PARAMETERS
    assert synced["anchor_gib_per_node"][0] == pytest.approx(4 * 128 * 92 * k31.EXPERT_PARAMETERS / 2 ** 30, abs=0.1)
    assert synced["anchor_gib_per_node"][1:] == [0.0] * 7
    assert synced["inflight_broadcast_gib_per_node"] == [4.0] + [0.0] * 7  # pipeline 2 x 2 GiB
    # the audit's raw sum (anchors + 12 B x offload share + in-flight + node 0's extras): about 2.1 TB
    assert 2000 <= synced["audit_raw_gib_per_node"][0] <= 2150
    # the estimate the check uses keeps the measured host fit (58.6 + 1.918 x O) on the offload part
    fit = k31_checks.HOST_FIT[0] + k31_checks.HOST_FIT[1] * host["host_optimizer_gib_per_node"][0]
    assert host["nodes_gib"][0] == pytest.approx(fit + synced["anchor_gib_per_node"][0] + 4.0 + 64.0 + 8.0, abs=0.5)
    assert 2500 <= host["nodes_gib"][0] <= 2650


def test_owner_nodes_hold_their_own_anchors_by_default():
    """The default since #998 (owner_nodes): the 128-expert example per node, PP4 x TP8 x CP2 x EP16 on 8
    nodes, stages of 23/23/23/24 layers (two nodes a stage)."""
    assert k31_checks.SYNCED_ANCHOR_PLACEMENT == "owner"
    host = k31_checks.host_estimate(_args(), num_trainable=128, moe_layers=92, num_nodes=8, cards_per_node=8)
    synced = host["synced"]
    assert synced["anchor_placement"] == "owner"
    # 4 B x each node's owned experts: 22/22/22/23 MoE layers x 128 / 2 nodes
    per_layer = 4 * 64 * k31.EXPERT_PARAMETERS / 2 ** 30
    assert synced["anchor_gib_per_node"] == [pytest.approx(round(n * per_layer, 1), abs=0.1)
                                             for n in (22, 22, 23, 23, 23, 23, 24, 24)]
    assert synced["anchor_gib_per_node"] == [173.2, 173.2, 181.1, 181.1, 181.1, 181.1, 189.0, 189.0]
    assert sum(synced["anchor_gib_per_node"]) == pytest.approx(4 * 128 * 92 * k31.EXPERT_PARAMETERS / 2 ** 30, abs=1)
    # every node stages its own in-flight fragments (pipeline 2 x 2 GiB); node 0 also 4 forwarded
    # chunks of 256 MiB (YETO_FULL_PARAMETER_OWNER_PUT_INFLIGHT)
    assert synced["inflight_broadcast_gib_per_node"] == [5.0] + [4.0] * 7
    assert synced["node0_forward_gib"] == 1.0
    assert host["nodes_gib"] == [1305.7, 1232.7, 1285.9, 1285.9, 1285.9, 1285.9, 1339.1, 1339.1]
    assert host["busiest_node"] == 6
    assert synced["audit_raw_gib_per_node"] == [770.0, 697.0, 728.5, 728.5, 728.5, 728.5, 760.0, 760.0]


def test_the_forwarding_window_follows_the_island_env(monkeypatch):
    monkeypatch.setenv("YETO_FULL_PARAMETER_OWNER_PUT_INFLIGHT", "16")
    host = k31_checks.host_estimate(_args(), num_trainable=128, moe_layers=92, num_nodes=8, cards_per_node=8)
    assert host["synced"]["node0_forward_gib"] == 4.0
    assert host["synced"]["inflight_broadcast_gib_per_node"][0] == 8.0


def test_the_launch_constants_are_the_owner_node_modules():
    from yeto.rl.adapters.miles.full_parameter import owner_nodes
    from yeto.rl.engine.full_parameter_stream import RoleStreamConfig

    assert k31_checks.OWNER_NODE_SYNC_ENV == owner_nodes.OWNER_NODE_SYNC_ENV
    assert k31_checks.OWNER_PUT_INFLIGHT_ENV == owner_nodes.OWNER_PUT_INFLIGHT_ENV
    assert k31_checks.DEFAULT_OWNER_PUT_INFLIGHT == owner_nodes.DEFAULT_OWNER_PUT_INFLIGHT
    import dataclasses

    chunk = {f.name: f.default for f in dataclasses.fields(RoleStreamConfig)}["max_chunk_bytes"]
    assert k31_checks.SYNC_CHUNK_BYTES == chunk


def test_placement_can_be_given_explicitly():
    args = _args()
    node0 = k31_checks.host_estimate(args, num_trainable=128, moe_layers=92, num_nodes=8, cards_per_node=8,
                                     anchor_placement="node0")
    owner = k31_checks.host_estimate(args, num_trainable=128, moe_layers=92, num_nodes=8, cards_per_node=8)
    assert sum(owner["synced"]["anchor_gib_per_node"]) == pytest.approx(
        node0["synced"]["anchor_gib_per_node"][0], abs=1.0)
    assert owner["need_gib_per_node"] < node0["need_gib_per_node"]
    with pytest.raises(ValueError, match="anchor placement"):
        k31_checks.host_estimate(args, num_trainable=128, moe_layers=92, num_nodes=8, cards_per_node=8,
                                 anchor_placement="spread")


def _node(name: str, gib: float):
    from yeto.launch.node_inventory import Node

    return Node(name=name, host=name, device_family="cuda", cpu_arch="x86_64", card="B300", cards_per_node=8,
                hbm_gib=268.0, host_memory_gib=gib, roles=("trainer",))


def test_two_8_node_islands_of_256_experts_on_2048_gib_nodes_are_refused(tmp_path):
    """256 experts on an 8-node island (PP4 x TP8 x CP2 x EP16, full offload): even with the anchors on
    the owner nodes the busiest node (6, the last stage) needs about 2.6 TiB."""
    args = _args(tmp_path, num_trainable=256, ep=16, cp=2)
    args.rl_node_inventory_nodes = [_node(f"n{i}", 2048.0) for i in range(16)]
    # an ssh: trainer gets --island-env, not this shell's environment (launch.island_env_view)
    args.island_env = [f"YETO_MILES_TRAIN_EXTRA_ARGV={SPLIT_FLAGS}"]
    specs = [SimpleNamespace(cloud="ssh", num_nodes=8, gpus_per_node=8, gpu="B300") for _ in range(2)]
    islands = [{"learner_id": k, "role": "trainer"} for k in range(2)]
    with pytest.raises(PreflightError) as refused:
        host_memory_preflight(args, specs, islands, mode="error", out=io.StringIO())
    text = str(refused.value)
    assert "on node 6 of the island" in text and "synced island, node 6 parts (GiB)" in text
    assert "anchors on owner nodes" in text
    for part in ("optimizer offload (fit)", "FP32 sync anchors 378", "in-flight broadcasts 4"):
        assert part in text
    out = io.StringIO()
    host_memory_preflight(args, specs, [dict(i) for i in islands], mode="warn", out=out)
    assert "--preflight-memory warn: continuing anyway" in out.getvalue()


def test_the_driver_path_refusal_names_node_0_and_its_extras(tmp_path, monkeypatch):
    monkeypatch.setenv("YETO_FULL_PARAMETER_OWNER_NODE_SYNC", "0")
    args = _args(tmp_path, num_trainable=128, ep=16, cp=2)
    args.rl_node_inventory_nodes = [_node(f"n{i}", 2048.0) for i in range(8)]
    # an ssh: trainer gets --island-env, not this shell's environment (launch.island_env_view)
    args.island_env = [f"YETO_MILES_TRAIN_EXTRA_ARGV={SPLIT_FLAGS}", "YETO_FULL_PARAMETER_OWNER_NODE_SYNC=0"]
    spec = SimpleNamespace(cloud="ssh", num_nodes=8, gpus_per_node=8, gpu="B300")
    with pytest.raises(PreflightError) as refused:
        host_memory_preflight(args, [spec], [{"learner_id": 0, "role": "trainer"}], mode="error", out=io.StringIO())
    text = str(refused.value)
    assert "synced island, node 0 parts (GiB)" in text and "anchors all on node 0" in text
    assert "sample-buffer read-ahead" in text


def test_the_buffer_trainer_of_the_same_shape_is_not_charged_the_anchors(tmp_path):
    """The 16 x 8 own-cluster async GRPO example shape (256 experts, PP4 x TP8 x CP4 x EP32)."""
    args = _args(tmp_path, num_trainable=256, ep=32, cp=4, synced=False)
    args.rl_node_inventory_nodes = [_node(f"n{i}", 2048.0) for i in range(16)]
    spec = SimpleNamespace(cloud="ssh", num_nodes=16, gpus_per_node=8, gpu="B300")
    rec = {"learner_id": 0, "role": "trainer"}
    host_memory_preflight(args, [spec], [rec], mode="error", out=io.StringIO())
    assert rec["host_verdict"] in ("ok", "warn")


# ------------------------------------------------------------------ 9.2 expert ownership of the split layout

def _specs(num_trainable=16, ep=4, tp=1, cp=4, layers=(1, 2, 3)):
    selection = _selection(num_trainable, ep, layers)
    manifests = k31_layout.rank_manifests(moe_layers=layers, num_experts=k31.NUM_EXPERTS, num_trainable=num_trainable,
                                          tp=tp, pp=1, ep=ep, cp=cp, split=[max(layers) + 1],
                                          expert_shape=(8, 4))
    return selection, [spec for m in manifests for spec in m.parameter_specs()]


def test_the_split_layout_maps_slots_back_to_the_selected_experts():
    selection, specs = _specs()
    subset = k31.expert_subset(selection)
    partition = check_expert_partition(specs, subset=subset)
    assert partition is not None and partition.moe_layers == (1, 2, 3)
    assert sum(count for _, count in partition.experts_per_owner) == 16 * 3
    with pytest.raises(ValueError, match="needs the expert selection"):
        check_expert_partition(specs)


def test_a_duplicated_owner_names_the_expert_and_both_ranks():
    selection, specs = _specs()
    subset = k31.expert_subset(selection)
    dup = next(s for s in specs if s.name.endswith(".linear_fc1.weight0") and ".layers.1." in s.name)
    other = next(s.shard_id for s in specs if s.shard_id != dup.shard_id)
    copy = type(dup)(dup.role, dup.name, dup.shape, dup.dtype, dup.numel, other)
    expert = subset.original_id(1, 0)
    with pytest.raises(ValueError, match=f"expert {expert} of layer 1 .*listed by both '{dup.shard_id}' and '{other}'"):
        check_expert_partition([*specs, copy], subset=subset)


def test_a_missing_or_foreign_expert_is_refused():
    selection, specs = _specs()
    subset = k31.expert_subset(selection)
    gone = [s for s in specs if not (".layers.2." in s.name and s.name.endswith("weight1"))]
    with pytest.raises(ValueError, match="layer 2 linear_fc1 experts are not the 16 selected"):
        check_expert_partition(gone, subset=subset)
    # a frozen slot (local slot >= k_local) maps to an unselected expert
    frozen_slot = 16 // 4  # EP rank 0, first frozen local slot
    bad = [s if not s.name.endswith(".layers.3.mlp.experts.trainable.linear_fc1.weight0") else
           type(s)(s.role, s.name.replace("weight0", f"weight{frozen_slot}"), s.shape, s.dtype, s.numel, s.shard_id)
           for s in specs]
    with pytest.raises(ValueError, match="unexpected"):
        check_expert_partition(bad, subset=subset)


def test_the_island_builds_the_k31_subset(tmp_path):
    from yeto.rl.adapters.miles import island_entry

    path = tmp_path / "selection.json"
    selection = _selection(128, 8)
    selection.write(path)
    subset = island_entry._partial_experts_subset(SimpleNamespace(
        rl_expert_selection=str(path), rl_model_recipe="kimi_k31", parameter_mode="full"))
    assert isinstance(subset, ExpertSubset) and subset.slot_orders is not None
    assert subset.trainable[1] == frozenset(selection.trainable[1])
    assert island_entry._partial_experts_subset(SimpleNamespace(
        rl_expert_selection=str(path), rl_model_recipe="kimi_k31", parameter_mode="lora")) is None


# ------------------------------------------------------------------ 9.3 offload over replicated masters

def test_offload_at_pp4_tp8_cp2_dp1_needs_the_sharded_offload_feature(monkeypatch):
    gap = rules.full_parameter_offload_replica_gap(data_parallel=1, context_parallel=2, tensor_parallel=8,
                                                   expert_parallel=1)
    assert gap is not None and rules.DP_SHARDED_MASTER_OFFLOAD_FEATURE in gap
    assert "DP x CP = 1 x 2 = 2 ranks" in gap and "full_parameter_sharded_masters" in gap
    real = pins.pin_has
    monkeypatch.setattr(pins, "pin_has", lambda feature, commit=None: (
        feature == rules.DP_SHARDED_MASTER_OFFLOAD_FEATURE or real(feature, commit)))
    assert rules.full_parameter_offload_replica_gap(data_parallel=1, context_parallel=2, tensor_parallel=8,
                                                    expert_parallel=1) is None


def test_the_k31_recipe_checks_only_the_expert_groups():
    # experts only: EDP = 8 x 2 x 1 / 16 = 1 passes, EP 8 (EDP 2) is refused with the way out
    assert rules.full_parameter_offload_replica_gap(data_parallel=1, context_parallel=2, tensor_parallel=8,
                                                    expert_parallel=16, dense_trainable=False,
                                                    experts_trainable=True) is None
    gap = rules.full_parameter_offload_replica_gap(data_parallel=1, context_parallel=2, tensor_parallel=8,
                                                   expert_parallel=8, dense_trainable=False, experts_trainable=True)
    assert "EDP = TP x CP x DP / EP = 8 x 2 x 1 / 8 = 2" in gap and "--expert-parallel 16" in gap
    assert "drop --rl-optimizer-offload-fraction" in gap


def test_the_miles_config_refuses_it_for_the_sync_only():
    from yeto.rl.adapters.miles import config as mc
    from yeto.rl.engine import run_config as rc

    trainable = SimpleNamespace(parameter_mode="full")
    memory = rc.TrainMemoryConfig(optimizer_offload_fraction=1.0)
    parallel = SimpleNamespace(tensor_parallel=8, context_parallel=2, expert_parallel=8)
    with pytest.raises(mc.MilesConfigError, match="dp_sharded_master_offload"):
        mc._full_parameter_optimizer_attrs(trainable, memory, full_parameter_sync=True, parallel=parallel,
                                           experts_only=True)
    ok = SimpleNamespace(tensor_parallel=8, context_parallel=2, expert_parallel=16)
    assert mc._full_parameter_optimizer_attrs(trainable, memory, full_parameter_sync=True, parallel=ok,
                                              experts_only=True) == {}
    # a buffer trainer (no sync) keeps the distributed optimizer and its offload
    assert mc._full_parameter_optimizer_attrs(trainable, memory, full_parameter_sync=False, parallel=parallel,
                                              experts_only=True) == {}


def test_the_launch_check_spares_buffer_trainers(tmp_path):
    specs = [SimpleNamespace(num_nodes=8, gpus_per_node=8, total_gpus=64)]
    synced = _args(ep=8)
    with pytest.raises(ValueError, match="64-card synced trainer island: .*dp_sharded_master_offload"):
        diloco_preflight.check_offload_masters(synced, [synced], specs)
    diloco_preflight.check_offload_masters(_args(ep=16), [_args(ep=16)], specs)
    # the customer 6 x 8 and the own 16 x 8 async GRPO shapes are buffer trainers: never checked
    for shape in (dict(ep=8, cp=1, pipeline_parallel=6), dict(ep=32, cp=4)):
        buffer = _args(synced=False, **shape)
        diloco_preflight.check_offload_masters(buffer, [buffer], specs)


# ------------------------------------------------------------------ 9.4 the offline fragment layout

@pytest.mark.parametrize("num_trainable, ep, cp, expected", [(128, 16, 2, 752), (256, 32, 4, 1504)])
def test_offline_fragment_counts(num_trainable, ep, cp, expected):
    plan = k31_layout.plan_fragments(moe_layers=MOE_LAYERS, num_experts=k31.NUM_EXPERTS,
                                     num_trainable=num_trainable, tp=8, pp=4, ep=ep, cp=cp, dp=1, split=SPLIT,
                                     fragments=2)
    assert plan.fragments == plan.minimum == expected
    assert plan.trainable_numel == num_trainable * 92 * k31.EXPERT_PARAMETERS


def _miles_manifests(*, num_trainable, tp, pp, ep, cp, dp, split, layers, shape):
    """Every rank's owned specs from Miles' own ``_local_layout`` on meta tensors."""
    torch = pytest.importorskip("torch")
    fps = pytest.importorskip("miles.backends.megatron_utils.full_parameter_state")
    per_stage = tp * cp * dp
    n_local, k_local = k31.NUM_EXPERTS // ep, num_trainable // ep
    stages = k31_layout.stage_layers(layers, split)
    out = []
    for rank in range(pp * per_stage):
        pp_rank, r = divmod(rank, per_stage)
        ep_rank, edp_pos = r % ep, r // ep
        named = []
        for layer in stages[pp_rank]:
            for j in range(k_local):
                for proj, dims in (("linear_fc1", (2 * shape[0], shape[1])), ("linear_fc2", (shape[1], shape[0]))):
                    p = torch.nn.Parameter(torch.empty(dims, device="meta"))
                    p.main_param, p.allreduce = p, False
                    named.append((k31_layout.trainable_name(layer, proj, ep_rank * n_local + j), p))
        group = tuple(pp_rank * per_stage + ep_rank + ep * k for k in range(per_stage // ep))
        assert group[edp_pos] == rank
        tp_rank, cp_rank, dp_rank = r % tp, (r // tp) % cp, r // (tp * cp)
        topology = fps.FullParameterTopology(tp_rank=tp_rank, tp_size=tp, pp_rank=pp_rank, pp_size=pp,
                                             ep_rank=ep_rank, ep_size=ep, cp_rank=cp_rank, cp_size=cp,
                                             dp_rank=cp_rank + cp * dp_rank, dp_size=cp * dp)
        replication = fps.FullParameterReplication(global_rank=rank, dense_ranks=(rank,), expert_ranks=group)
        local = fps._local_layout(named, role="actor", topology=topology, replication=replication)
        out.append(local.specs)
    return out


@pytest.mark.parametrize("num_trainable, ep, cp", [(128, 16, 2), (128, 8, 2), (256, 32, 4)])
def test_the_offline_layout_is_miles_layout(num_trainable, ep, cp):
    """Miles' owner rule (one owner per expert data-parallel group, largest first) on fake ranks
    gives the same specs, and so the same fragments, as kimi_k31.layout (EDP 1 and EDP 2)."""
    from yeto.rl.local_learner import ParameterSpec

    shape = (k31.MOE_FFN_HIDDEN_SIZE, k31.MOE_LATENT_SIZE)
    miles = _miles_manifests(num_trainable=num_trainable, tp=8, pp=4, ep=ep, cp=cp, dp=1, split=SPLIT,
                             layers=MOE_LAYERS, shape=shape)
    ours = k31_layout.rank_manifests(moe_layers=MOE_LAYERS, num_experts=k31.NUM_EXPERTS,
                                     num_trainable=num_trainable, tp=8, pp=4, ep=ep, cp=cp, split=SPLIT)
    assert [{(s.shard_id, s.name, s.shape) for s in specs} for specs in miles] == [
        {(m.shard_id, name, shape) for name, shape in m.specs} for m in ours]
    selection = _selection(num_trainable, ep)
    specs = tuple(ParameterSpec(s.role, s.name, s.shape, "float32", s.numel, s.shard_id)
                  for rank in miles for s in rank)
    check_expert_partition(specs, subset=k31.expert_subset(selection))
    from yeto.rl.local_learner import ComponentIdentity, fit_owner_affine_layout

    fitted = fit_owner_affine_layout(algorithm="grpo", components=(ComponentIdentity("actor", "0" * 40, "0" * 64),),
                                     specs=specs, minimum_fragments=1, max_fragment_bytes=2 << 30)
    plan = k31_layout.plan_fragments(moe_layers=MOE_LAYERS, num_experts=k31.NUM_EXPERTS,
                                     num_trainable=num_trainable, tp=8, pp=4, ep=ep, cp=cp, dp=1, split=SPLIT,
                                     fragments=1)
    assert plan.ranks == len(miles) and plan.fragments == fitted.fragments.num_fragments


def test_miles_slot_layout_agrees_with_the_subset():
    permute = pytest.importorskip("miles_plugins.models.kimi_k3.permute")
    selection = _selection(128, 16)
    layout = permute.SlotLayout.from_selection(SimpleNamespace(
        layers_sha256=lambda: "x", ep_size=16, num_experts=k31.NUM_EXPERTS, num_trainable=128,
        layers={layer: SimpleNamespace(slot_order=list(selection.slot_orders[layer])) for layer in MOE_LAYERS}))
    subset = k31.expert_subset(selection)
    for layer in (1, 47, 92):
        miles = {i for r in range(16) for i in layout.trainable_original_ids(layer, r)}
        n_local = k31.NUM_EXPERTS // 16
        ours = {subset.original_id(layer, r * n_local + j) for r in range(16) for j in range(8)}
        assert miles == ours == set(selection.trainable[layer])


def test_a_mismatched_fragments_count_is_refused_with_the_right_one(tmp_path):
    args = _args(tmp_path, num_trainable=128, ep=16, cp=2, fragments=8, rl_sync_layout="shape-bound",
                 rl_sync_fragment_max_bytes=2 << 30, rl_sync_matrix_merge="avg")
    plan = diloco_preflight.k31_fragment_plan(args, world=64)
    assert plan["fragments"] == 752 and plan["exact"]
    spec = SimpleNamespace(num_nodes=8, gpus_per_node=8, total_gpus=64)
    with pytest.raises(ValueError, match="--fragments 8 does not match .* Set --fragments 752"):
        diloco_preflight.check_k31_fragments(args, [args], [spec])
    args.fragments = 752
    assert diloco_preflight.check_k31_fragments(args, [args], [spec])["fragments"] == 752
    # a buffer trainer has no fragments to check
    assert diloco_preflight.k31_fragment_plan(_args(tmp_path, synced=False), world=64) is None


# ------------------------------------------------------------------ 9.5 the syncer host

def test_256_experts_on_one_2_tb_syncer_shard_are_refused_with_the_shards_needed(tmp_path):
    args = _args(tmp_path, num_trainable=256, ep=32, cp=4, syncer_memory=2048, syncer_shards=1,
                 rl_sync_fragment_pipeline=2, rl_sync_fragment_max_bytes=2 << 30, rl_fleet_role=None)
    with pytest.raises(PreflightError) as refused:
        diloco_preflight.syncer_memory(args, [], num_learners=2)
    text = str(refused.value)
    resident = 8 * 256 * 92 * k31.EXPERT_PARAMETERS / 2 ** 30
    assert resident == pytest.approx(5796.0, abs=1.0)  # ~6.2 TB of params + momentum
    assert "--syncer-memory 2048 GB" in text and "raise --syncer-memory to at least" in text
    assert "would need --syncer-shards >= 4" in text
    args.preflight_memory = "warn"
    record = diloco_preflight.syncer_memory(args, [], num_learners=2, out=io.StringIO())
    assert record["verdict"] == "refuse" and record["min_syncer_memory_gb"] > 6000
    args.syncer_memory, args.preflight_memory = record["min_syncer_memory_gb"], None
    assert diloco_preflight.syncer_memory(args, [], num_learners=2, out=io.StringIO())["verdict"] in ("ok", "warn")


def test_the_syncer_check_skips_buffer_trainers_and_fleet_islands(tmp_path):
    assert diloco_preflight.syncer_memory(_args(tmp_path, synced=False), [], num_learners=1) is None
    args = _args(tmp_path, syncer_memory=32, rl_fleet_role="island")
    assert diloco_preflight.syncer_memory(args, [], num_learners=2) is None


# ------------------------------------------------------------------ 9.7 the docs name real flags

def test_every_flag_of_the_synced_island_docs_is_in_the_source():
    import re

    root = Path(__file__).resolve().parents[1]
    text = (root / "docs" / "MILES_RL.md").read_text()
    section = text.split("### Kimi-K3.1 synced islands (decoupled DiLoCo): launch checks", 1)[1]
    section = section.split("\n## ", 1)[0]
    flags = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]+", section))
    assert {"--fragments", "--syncer-memory", "--syncer-shards", "--preflight-memory"} <= flags
    source = "\n".join(path.read_text() for path in (root / "yeto").rglob("*.py"))
    assert [flag for flag in sorted(flags) if flag not in source] == []
    for name in ("dp_sharded_master_offload", "YETO_FULL_PARAMETER_OWNER_NODE_SYNC", "kimi_k31_full"):
        assert name in section
