"""K3.1 launch preflight at the own cluster's scale (k31-scale-chain-fixes PR-A), through
``yeto run up --dry-run`` as tests/test_k31_baremetal_run_up_dry_run.py runs the customer's
6 x 8 kit (fake ssh, fake NC pool, every command a dry run):

* 16 x 8 B300, PP4 x TP8 x CP2 x DP2 x EP16, 512 trainable experts, full optimizer offload,
  2048 GiB nodes: refused before anything is ordered; ``--preflight-memory warn`` lets it pass;
* the customer's 6 x 8 host estimate is the same with and without the model's config.json on
  the control host (no longer skipped without it, no longer ~20 TB with it);
* the host memory preflight refuses the 512-expert layout on 2048 GiB nodes by itself;
* a 16-node, 256-expert plan sets ``yeto preflight``'s host floor."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_k31_baremetal_run_up_dry_run as bm
from yeto.launch import k31_checks

ORIGINAL_FILL = bm._fill  # read once: a test monkeypatches bm._fill with the scaled fill

MODEL_CONFIG = {"model_type": "kimi_k31", "text_config": {
    "model_type": "kimi_k31", "num_hidden_layers": 93, "first_k_dense_replace": 1, "num_experts": 896,
    "num_experts_per_token": 16, "moe_intermediate_size": 3072, "routed_expert_hidden_size": 3584,
    "hidden_size": 7168, "intermediate_size": 33792, "vocab_size": 163840, "num_attention_heads": 96,
    "num_key_value_heads": 96, "head_dim": 128, "shared_expert_intermediate_size": 6144}}


def _arg(argv: list[str], flag: str, value: str) -> None:
    argv[argv.index(flag) + 1] = value


def _scaled_fill(nodes: int, trainable: int, *, extra: tuple[str, ...] = ()):
    """bm._fill, then the run config and the inventory grown to ``nodes`` x 8 B300 at PP4 with a
    ``trainable``-expert EP16 selection."""
    original = ORIGINAL_FILL

    def fill(tmp: Path) -> Path:
        from yeto.rl.adapters.miles.models.partial_experts.selection import ExpertSelection

        config = original(tmp)
        sel = tmp / f"expert_selection.{trainable}.ep16.json"
        ExpertSelection.synthetic("uniform", model="kimi_k31", num_experts=896, num_trainable=trainable, ep_size=16,
                                  layers=range(1, 93)).write(sel)
        old = ExpertSelection.load_file(tmp / "expert_selection.ep16.json").sha256
        new = ExpertSelection.load_file(sel).sha256
        for spec in tmp.glob("sampler-spec.*.json"):  # the sampler specs bind the selection by its sha256
            spec.write_text(spec.read_text().replace(old, new))
        doc = json.loads(config.read_text())
        argv = doc["trainer"]["argv"]
        _arg(argv, "--gpu", f"ssh:{nodes}x8xb300")
        _arg(argv, "--pipeline-parallel", "4")
        _arg(argv, "--rl-expert-selection", str(sel))
        argv += list(extra)
        config.write_text(json.dumps(doc, indent=1))
        inventory = tmp / "inventory.b300-6x8-baremetal.yaml"
        inventory.write_text(inventory.read_text() + "".join(
            f"  - {{<<: *b300, name: b300-{i}, host: ops@192.0.2.{20 + i}, address: 198.51.100.{20 + i}}}\n"
            for i in range(6, nodes)))
        return config

    return fill


def _host_need(lines: list[str]) -> float:
    (value,) = {float(m.group(1)) for line in lines if (m := re.search(r'"host_need_gib_per_node": ([\d.]+)', line))}
    return value


def test_the_16x8_512_expert_full_offload_layout_is_refused_and_warn_lets_it_pass(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bm, "_fill", _scaled_fill(16, 512))
    lines = bm._run_up(tmp_path, monkeypatch, capsys, rc_expected=2)
    assert "preflight failed: nothing ordered" in " ".join(lines)
    assert any(line.startswith("[yeto] launch preflight refused: [preflight] STOP: Kimi-K3.1 full form: stage 0 "
                               "of 24/23/23/23 layers peaks at about 230.5 GiB allocated per GPU, above the 213.4 "
                               "GiB budget") for line in lines)
    assert not any("provenance validation failed" in line for line in lines)
    assert bm.ReachableNodes.calls == []
    monkeypatch.setattr(bm, "_fill", _scaled_fill(16, 512, extra=("--preflight-memory", "warn")))
    (tmp_path / "warn").mkdir()
    lines = bm._run_up(tmp_path / "warn", monkeypatch, capsys)
    text = "\n".join(lines)
    assert "dry run: preflight ok, nothing ordered" in text
    assert "--preflight-memory warn: continuing anyway" in text  # the GPU and the host refusals, as warnings
    assert re.search(r"STOP: island 0 host memory \(Kimi-K3.1 full form\): ~2215 GiB", text)
    assert "--plan <TMP>/rl-up/bmkit/trainer-plan.json" in text
    plan = json.loads((tmp_path / "warn" / "rl-up" / "bmkit" / "trainer-plan.json").read_text())
    memory = plan["kimi_k31_full"]["memory"]
    assert memory["verdict"] == "over_es" and memory["host"]["edp"] == 2 and memory["scratch_need_gib"] > 2000


def test_the_customer_host_estimate_does_not_depend_on_the_model_config(tmp_path, monkeypatch, capsys):
    (tmp_path / "a").mkdir()
    without = bm._run_up(tmp_path / "a", monkeypatch, capsys)
    hub = tmp_path / "hf"
    snapshot = hub / "models--moonshotai--Kimi-K3.1-Pro" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps(MODEL_CONFIG))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    (tmp_path / "b").mkdir()
    with_config = bm._run_up(tmp_path / "b", monkeypatch, capsys)
    assert _host_need(without) == _host_need(with_config) == 1490.0
    for lines in (without, with_config):
        stripped = [line.strip() for line in lines]
        assert '"host_need_gib": 1490.0,' in stripped and '"host_verdict": "ok",' in stripped
        assert not any(re.search(r'"host_need_gib": \d{5}', line) for line in lines)
        # the generic GPU estimate leaves the K3.1 full form to kimi_k31_full (no ~1.5 TB advisory, no TP8 x PP32)
        assert '"estimated_by": "kimi_k31_full",' in stripped
        assert not any("model not calibrated" in line or "hint: model parallel" in line for line in lines)
        assert any(line.startswith("[preflight] island 0 B300: Kimi-K3.1 full form: estimated per pipeline stage")
                   for line in lines)


def test_the_host_memory_preflight_refuses_512_experts_on_2048_gib_nodes(tmp_path, monkeypatch, capsys):
    from yeto.gpu_spec import parse_gpu_spec
    from yeto.launch.node_inventory import load_inventory
    from yeto.launch_preflight import PreflightError, host_memory_preflight
    from yeto.rl.adapters.miles.models.partial_experts.selection import ExpertSelection

    monkeypatch.delenv(k31_checks.INFLIGHT_ENV, raising=False)
    sel = tmp_path / "sel.json"
    ExpertSelection.synthetic("uniform", model="kimi_k31", num_experts=896, num_trainable=512, ep_size=16,
                              layers=range(1, 93)).write(sel)
    inventory = tmp_path / "inventory.yaml"
    inventory.write_text((bm.K31 / "inventory.b300-6x8-baremetal.yaml").read_text() + "".join(
        f"  - {{<<: *b300, name: b300-{i}, host: ops@192.0.2.{20 + i}, address: 198.51.100.{20 + i}}}\n"
        for i in range(6, 16)))
    args = SimpleNamespace(training_mode="rl", rl_model_recipe="kimi_k31", tuning="full", rl_expert_selection=str(sel),
                           model="moonshotai/Kimi-K3.1-Pro", tensor_parallel=8, pipeline_parallel=4,
                           expert_parallel=16, context_parallel=2, rl_optimizer_offload_fraction=1.0,
                           island_env=[], modal_env=[], rl_node_inventory_nodes=load_inventory(str(inventory)))
    specs = parse_gpu_spec("ssh:16x8xb300")
    islands = [{"learner_id": 0}]
    with pytest.raises(PreflightError, match=r"STOP: island 0 host memory \(Kimi-K3.1 full form\): ~2215 GiB"):
        host_memory_preflight(args, specs, islands, mode="error", out=None)
    import io

    out = io.StringIO()
    host_memory_preflight(args, specs, islands, mode="warn", out=out)
    text = out.getvalue()
    assert "train fewer experts" in text and "--rl-optimizer-offload-fraction" in text and "derived:" in text
    assert islands[0]["host_verdict"] == "refuse"


def test_a_16_node_256_expert_plan_sets_the_cluster_preflight_host_floor(tmp_path, monkeypatch):
    from yeto.launch.preflight import cluster as cp
    from yeto.rl.adapters.miles.models.partial_experts.selection import ExpertSelection

    monkeypatch.delenv(k31_checks.INFLIGHT_ENV, raising=False)
    for var in cp.REQ_ENV.values():
        monkeypatch.delenv(var, raising=False)
    sel = tmp_path / "sel.json"
    ExpertSelection.synthetic("uniform", model="kimi_k31", num_experts=896, num_trainable=256, ep_size=32,
                              layers=range(1, 93)).write(sel)
    args = SimpleNamespace(rl_model_recipe="kimi_k31", tuning="full", rl_expert_selection=str(sel),
                           model="moonshotai/Kimi-K3.1-Pro", tensor_parallel=8, pipeline_parallel=4,
                           expert_parallel=32, context_parallel=4, seq_len=262144, rollout_max_response_len=262144,
                           rl_max_tokens_per_gpu=65536, rl_optimizer_offload_fraction=1.0, load_grace_minutes=None,
                           island_env=[], modal_env=[])
    record = k31_checks.check_full_form(args, [SimpleNamespace(gpu="B300", num_nodes=16, gpus_per_node=8)])
    need = record["memory"]["host_need_gib_per_node"]
    assert record["memory"]["host"]["edp"] == 1 and 1000 < need < 1554
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"kimi_k31_full": record}))
    req, sources = cp.requirements_for(cp.load_plan(plan), environ={})
    assert req.min_host_memory_gib == need != cp.Requirements().min_host_memory_gib
    assert sources["min_host_memory_gib"] == "plan" and req.min_scratch_free_gib == 2000.0


def test_the_node_scratch_check_takes_the_plan_floor_unless_the_inventory_sets_one(tmp_path, monkeypatch):
    """ssh_node_storage.check_preflight (the launch's own scratch check on every node) uses the
    floor the cluster preflight takes from the plan: 2780 GiB for 512 experts, not 2000."""
    from yeto.gpu_spec import parse_gpu_spec
    from yeto.launch import ssh_node_storage
    from yeto.launch.node_inventory import Node
    from yeto.launch.ssh_trainer_island import launch_scratch_floor
    from yeto.rl.adapters.miles.models.partial_experts.selection import ExpertSelection

    monkeypatch.delenv(k31_checks.INFLIGHT_ENV, raising=False)
    sel = tmp_path / "sel.json"
    ExpertSelection.synthetic("uniform", model="kimi_k31", num_experts=896, num_trainable=512, ep_size=16,
                              layers=range(1, 93)).write(sel)
    args = SimpleNamespace(rl_model_recipe="kimi_k31", tuning="full", rl_expert_selection=str(sel),
                           model="moonshotai/Kimi-K3.1-Pro", tensor_parallel=8, pipeline_parallel=4,
                           expert_parallel=16, context_parallel=2, rl_optimizer_offload_fraction=1.0,
                           island_env=[], modal_env=[], rl_checkpoint_store="s3://<bucket>/run")
    (island,) = parse_gpu_spec("ssh:16x8xb300")
    floor = launch_scratch_floor(args, island)
    # each node also keeps its share of the last published release (770 / 16 GiB, release_baseline)
    assert floor is not None and floor[0] == 2833.2 and "one cut stage" in floor[1]
    assert "each node's baseline share 48 GiB" in floor[1]
    off = launch_scratch_floor(SimpleNamespace(**vars(args), rl_release_no_flip_baseline=True), island)
    assert off[0] == 2780.3 and "baseline" not in off[1]
    # a store without an object API: node 0 writes the whole release and keeps all of it
    one = launch_scratch_floor(SimpleNamespace(**{**vars(args), "rl_checkpoint_store": "/shared/run"}), island)
    assert one[0] == 3627.1 and "node 0's baseline 770 GiB: one writer" in one[1]
    assert launch_scratch_floor(SimpleNamespace(rl_model_recipe=None), island) is None
    base = dict(name="b300-0", host="ops@b300-0", device_family="cuda", cpu_arch="x86_64", card="B300",
                cards_per_node=8, hbm_gib=288.0, host_memory_gib=2048.0, fabric="ib", interface="bond0",
                address="192.0.2.10", runtime="docker", scratch="/mnt/nvme/yeto")
    node = Node(**base)
    df = str(2500 * 1024 * 1024)  # 2500 GiB free, in KiB
    with pytest.raises(ssh_node_storage.ScratchError, match="2500 GiB free, the launch plan asks for .*2833 GiB"):
        ssh_node_storage.check_preflight(node, 0, df, plan_floor=floor)
    assert ssh_node_storage.check_preflight(node, 0, df) == pytest.approx(2500)  # no plan, no floor: as before
    explicit = Node(**base, scratch_min_free_gib=2000)
    assert ssh_node_storage.check_preflight(explicit, 0, df, plan_floor=floor) == pytest.approx(2500)
    assert ssh_node_storage.scratch_floor(explicit, floor) == (2000.0, "the inventory asks for")
