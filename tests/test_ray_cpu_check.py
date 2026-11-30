"""The Ray CPU need of a Miles island against its ssh: nodes' vCPUs (own-cluster rehearsal
F2: a one-card LoRA buffer trainer on a 4-vCPU g5.xlarge waited PENDING_CREATION until
the 1800 s stall timeout), at launch (the cluster preflight gate) and at ``yeto run up``
before anything is ordered."""

from __future__ import annotations

import io
import time
import types
from pathlib import Path

import pytest

from yeto.launch import ray_cpu_check as rc


def _args(**kw):
    base = dict(training_mode="rl", gpu="ssh:1x1xa10g", tuning="lora", rl_sample_role="trainer",
                rl_placement="colocated", rollout_num_gpus=0, rl_backend=None)
    return types.SimpleNamespace(**{**base, **kw})


def _node(name="a0", cards=1):
    return types.SimpleNamespace(name=name, cards_per_node=cards)


# ------------------------------------------------------------------ the form and the need
def test_the_one_card_lora_buffer_trainer_is_colocated_and_asks_for_4_2_slots():
    want = rc.need(_args(), [_node()])
    assert want.form == rc.COLOCATED and want.engines
    assert want.total == pytest.approx(4.2)  # 1 bundle + 3 controllers + router 0.2
    assert "router 0.2" in want.breakdown() and "TrainerController 1" in want.breakdown()


def test_the_trainer_only_forms_ask_for_no_router():
    full = rc.need(_args(tuning="full"), [_node()])
    assert full.form == rc.TRAINER_ONLY and full.total == pytest.approx(4.0)  # ran to the end on 4 vCPUs
    lora8 = rc.need(_args(gpu="ssh:1x8xa10g"), [_node(cards=8)])
    assert lora8.form == rc.TRAINER_ONLY and lora8.total == pytest.approx(11.0)
    # a LoRA trainer with dedicated rollout GPUs is not trainer-only
    assert rc.island_form(_args(gpu="ssh:1x8xa10g", rollout_num_gpus=2), 8) == rc.COLOCATED


def test_both_role_forms_and_the_unchecked_ones():
    assert rc.island_form(_args(rl_sample_role="both"), 1) == rc.COLOCATED
    assert rc.island_form(_args(rl_sample_role="both", rl_placement="fixed-partition", rollout_num_gpus=1),
                          2) == rc.FIXED_PARTITION
    assert rc.island_form(_args(rl_sample_role="sampler"), 1) is None
    assert rc.island_form(_args(rl_sample_role="convertible"), 1) is None
    assert rc.island_form(_args(training_mode="sft"), 1) is None
    assert rc.island_form(_args(rl_backend="verl"), 1) is None  # verl: its own floor and check
    assert rc.need(_args(), []) is None


# ------------------------------------------------------------------ the comparison
def test_four_vcpus_fail_the_colocated_trainer_and_pass_the_trainer_only_one():
    problem = rc.shortfall(rc.need(_args(), [_node()]), [("a0", 4)])
    assert problem is not None
    assert "4.2 CPU slots" in problem and "have 4 vCPUs (a0 4)" in problem and "0.2 short" in problem
    assert "PENDING_CREATION" in problem
    assert rc.shortfall(rc.need(_args(tuning="full"), [_node()]), [("a0", 4)]) is None
    fix = rc.fix(rc.need(_args(), [_node()]), 4)
    assert "at least 5 vCPUs in all (1 more)" in fix and "--tuning full" in fix


def test_the_sum_over_nodes_decides_and_an_unread_count_is_skipped():
    want = rc.RayCpuNeed(form=rc.COLOCATED, gpus=2)  # 5.2
    assert rc.shortfall(want, [("a", 3), ("b", 3)]) is None
    assert rc.shortfall(want, [("a", 3), ("b", None)]) is not None
    assert rc.shortfall(want, [("a", None)]) is None  # nothing read: no verdict
    assert rc.shortfall(None, [("a", 1)]) is None


def test_parse_nproc():
    assert rc.parse_nproc("4\n") == 4 and rc.parse_nproc("") is None and rc.parse_nproc("x 0") is None


def test_the_customer_b300_islands_always_fit():
    """The K3.1 customer trainer (examples/k31: ssh:6x8xb300, --tuning full, sample role
    trainer) asks 51 slots of 6 nodes of 224+ vCPUs; even the largest form on one B300
    node (colocated, 8 GPUs: 11.2) fits one node's 224."""
    nodes = [_node(f"b{i}", 8) for i in range(6)]
    want = rc.need(_args(gpu="ssh:6x8xb300", tuning="full"), nodes)
    assert want.form == rc.TRAINER_ONLY and want.total == pytest.approx(51.0)
    assert rc.shortfall(want, [(n.name, 224) for n in nodes]) is None
    assert rc.RayCpuNeed(form=rc.COLOCATED, gpus=8).total <= 224


def test_check_nodes_runs_nproc_only_with_a_need():
    ran = []

    def run(node, script):
        ran.append((node.name, script))
        return 0, "4\n"

    assert rc.check_nodes(None, [_node()], run) is None and not ran
    detail, fix = rc.check_nodes(rc.need(_args(), [_node()]), [_node()], run)
    assert ran == [("a0", "nproc")] and "0.2 short" in detail and "1 more" in fix
    assert rc.check_nodes(rc.need(_args(), [_node()]), [_node()], lambda n, s: (255, "")) is None


# ------------------------------------------------------------------ the launch gate
@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    from yeto import runs

    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    return tmp_path / "runs"


class _Nproc:
    """A FakeCluster whose ``nproc`` answers ``vcpus``."""

    def __init__(self, inner, vcpus):
        self.inner, self.vcpus = inner, vcpus

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def run(self, node, script, timeout=None, **kw):
        if script == "nproc":
            return types.SimpleNamespace(returncode=0, stdout=f"{self.vcpus}\n", stderr="")
        return self.inner.run(node, script, timeout=timeout, **kw)


def _gate(tmp_path, vcpus, **kw):
    from tests.test_cluster_preflight import FakeCluster, _inventory, b300
    from yeto.launch.preflight import gate

    ops = FakeCluster([b300(0), b300(1)])
    ops.NOW = time.time()
    args = types.SimpleNamespace(gpu="ssh:2x8xb300", rl_node_inventory=str(_inventory(tmp_path)),
                                 cluster_prefix="k31-bm", skip_preflight=False, dry_run=False,
                                 training_mode="rl", tuning="full", rl_sample_role="trainer",
                                 rl_placement="colocated", rollout_num_gpus=0, **kw)
    out = io.StringIO()
    return gate, (lambda: gate.launch_gate(args, ops=_Nproc(ops, vcpus), out=out)), out


def test_the_gate_refuses_a_launch_whose_ray_cpu_need_exceeds_the_nodes(tmp_path, runs_dir):
    gate, run, out = _gate(tmp_path, 8)  # 2 x 8 vCPUs < 16 bundles + 3 controllers
    with pytest.raises(ValueError, match="cluster ray_cpus"):
        run()
    text = out.getvalue()
    assert "[FAIL] cluster ray_cpus: the trainer-only Miles island asks the island Ray for 19 CPU slots" in text
    assert "use nodes with at least 19 vCPUs in all (3 more)" in text


def test_the_gate_output_is_unchanged_when_the_need_fits(tmp_path, runs_dir):
    """A fitting need adds no check, no line and no count (the customer B300 nodes)."""
    gate, run, out = _gate(tmp_path, 224)
    rec = run()
    (r,) = rec["reports"]
    assert r["ok"] and "ray_cpus" not in out.getvalue()
    _, run_without, out_without = _gate(tmp_path, 224, rl_backend="verl")  # not checked at all
    rec_without = run_without()
    assert rec_without["reports"][0]["counts"] == r["counts"]
    assert out_without.getvalue().splitlines()[1:] == out.getvalue().splitlines()[1:]


# ------------------------------------------------------------------ yeto run up, before ordering
def _run_up(tmp_path, argv, monkeypatch):
    from yeto.rl import up

    run = up.Run.__new__(up.Run)
    run.cfg = {"trainer": {"argv": argv}}
    lines = []
    monkeypatch.setattr(up, "_log", lines.append)
    return run, lines


class _Ops:
    def __init__(self, vcpus):
        self.vcpus, self.scripts = vcpus, []

    def run(self, node, script, timeout=None):
        self.scripts.append((node.name, script))
        return types.SimpleNamespace(returncode=0, stdout=f"{self.vcpus[node.name]}\n", stderr="")


def _launch_argv(inv, *extra):
    return ["--training-mode", "rl", "--gpu", "ssh:1x1xa10g", "--rl-node-inventory", str(inv),
            "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--data", "org/data", "--reward-function", "pkg.r:score",
            "--cluster-prefix", "ocal", "--rl-sample-role", "trainer", *extra]


def _a10g_inventory(tmp_path, n=1):
    import yaml

    nodes = [{"name": f"a{i}", "host": f"10.0.0.{i + 1}", "device_family": "cuda", "cpu_arch": "x86_64",
              "card": "a10g", "cards_per_node": 1, "hbm_gib": 24, "host_memory_gib": 16, "roles": ["trainer"],
              "runtime": "docker", "image": "docker:radixark/miles@sha256:" + "c" * 64,
              "docker_args": ["--gpus", "all"]} for i in range(n)]
    path = tmp_path / "inv.yaml"
    path.write_text(yaml.safe_dump({"nodes": nodes}))
    return path


def test_run_up_refuses_the_f2_layout_before_ordering(tmp_path, monkeypatch):
    inv = _a10g_inventory(tmp_path)
    run, lines = _run_up(tmp_path, _launch_argv(inv, "--tuning", "lora"), monkeypatch)
    ops = _Ops({"a0": 4})
    assert run.own_nodes_ray_cpus(ops=ops) is False
    assert ops.scripts == [("a0", "nproc")]
    (line,) = lines
    assert "[FAIL] ssh:1x1xa10g ray_cpus: the colocated Miles island asks the island Ray for 4.2" in line
    assert "nothing is ordered" in line and "--tuning full" in line


def test_run_up_passes_the_trainer_only_form_silently(tmp_path, monkeypatch):
    inv = _a10g_inventory(tmp_path)
    run, lines = _run_up(tmp_path, _launch_argv(inv, "--tuning", "full"), monkeypatch)
    assert run.own_nodes_ray_cpus(ops=_Ops({"a0": 4})) is True and lines == []


def test_run_up_checks_nothing_without_an_ssh_trainer(tmp_path, monkeypatch):
    run, lines = _run_up(tmp_path, ["--training-mode", "rl", "--gpu", "modal:1xa10g"], monkeypatch)
    ops = _Ops({})
    assert run.own_nodes_ray_cpus(ops=ops) is True and not ops.scripts and lines == []


def test_run_up_takes_the_largest_pooled_nodes(tmp_path, monkeypatch):
    """Islands that take their nodes at launch: the largest free ones decide (a small
    node in the pool does not refuse a launch that a large one would fit)."""
    from yeto.rl import up
    from yeto.launch.preflight import gate

    inv = _a10g_inventory(tmp_path, n=2)
    run, lines = _run_up(tmp_path, _launch_argv(inv, "--tuning", "lora"), monkeypatch)
    monkeypatch.setattr(gate, "pooled_nodes", lambda gpu, inventory: "pooled")
    assert run.own_nodes_ray_cpus(ops=_Ops({"a0": 4, "a1": 8})) is True and lines == []
    assert run.own_nodes_ray_cpus(ops=_Ops({"a0": 4, "a1": 4})) is False
    assert up  # imported for the patch target's module


def test_run_up_cluster_preflight_runs_the_check_before_ordering(tmp_path, monkeypatch):
    """``yeto run up``: after the node preflight and the egress check, a Ray CPU FAIL ends
    the preflight (nothing is ordered); a dry run checks only with --check-nodes."""
    from yeto.launch.preflight import gate
    from yeto.rl import up

    inv = _a10g_inventory(tmp_path)
    run, lines = _run_up(tmp_path, _launch_argv(inv, "--tuning", "lora"), monkeypatch)
    run.env, run.dir = {}, tmp_path
    marks, asked = [], []
    monkeypatch.setattr(gate, "commands_for_launch_argv", lambda argv, env: [["preflight", "--gpu", "ssh:x"]])
    monkeypatch.setattr(up.Run, "yeto", lambda self, *a: list(a), raising=False)
    monkeypatch.setattr(up.Run, "_cmd", lambda self, *a, **k: 0, raising=False)
    monkeypatch.setattr(up.Run, "mark", lambda self, *a, **k: marks.append(a), raising=False)
    monkeypatch.setattr(up.Run, "own_nodes_reach", lambda self, **k: True)
    monkeypatch.setattr(up.Run, "log_own_nodes_spend", lambda self: None)
    monkeypatch.setattr(up.Run, "own_nodes_ray_cpus", lambda self, **k: asked.append(k) or False)
    assert run._cluster_preflight(dry_run=False, check_nodes=False, egress=True) is False
    assert asked == [{"prefix": "cluster preflight: "}]
    assert run._cluster_preflight(dry_run=True, check_nodes=False, egress=True) is True and len(asked) == 1
    assert run._cluster_preflight(dry_run=True, check_nodes=True, egress=True) is False
    assert asked[-1] == {"prefix": "dry run: "}


def test_the_need_reads_the_ssh_islands_own_role(monkeypatch):
    """A mixed launch: the ssh: island's role (sample_roles.island_args of its index) decides
    its form, not the launch's; a role layout that does not resolve keeps the launch's."""
    from yeto.rl.engine import sample_roles

    seen = []

    def island_args(args, island, num):
        seen.append((island, num))
        return types.SimpleNamespace(**{**vars(args), "rl_sample_role": "trainer", "tuning": "full"})

    monkeypatch.setattr(sample_roles, "island_args", island_args)
    launch = _args(gpu="modal:1xa10g,ssh:1x1xa10g", rl_sample_role="both")
    assert rc.need(launch, [_node()], "ssh:1x1xa10g").form == rc.TRAINER_ONLY
    assert rc.need(launch, [_node()]).form == rc.TRAINER_ONLY
    assert seen == [(1, 2), (1, 2)]

    def refused(args, island, num):
        raise ValueError("no such island")

    monkeypatch.setattr(sample_roles, "island_args", refused)
    assert rc.need(launch, [_node()], "ssh:1x1xa10g").form == rc.COLOCATED  # the launch's role


def test_the_rollout_dump_replay_smoke_starts_no_router():
    """image adopt's trainer smoke (1-card LoRA, colocated, rollout-dump replay) is
    Miles' debug train-only mode: 4.0 slots, it fits a 4-vCPU g5.xlarge (phase F ran it)."""
    replay = _args(rl_sample_role=None, tuning="lora", gpu="ssh:1x1xa10g",
                   island_env=["YETO_TEST_MILES_LOAD_DEBUG_ROLLOUT_DATA=/tmp/yeto-image-adopt-rollout/{rollout_id}.pt"])
    want = rc.need(replay, [_node("a0", 1)])
    assert want.form == rc.TRAINER_ONLY and want.total == 4.0
    assert rc.shortfall(want, [("a0", 4)]) is None
    plain = _args(rl_sample_role=None, tuning="lora", gpu="ssh:1x1xa10g", island_env=[])
    assert rc.need(plain, [_node("a0", 1)]).form == rc.COLOCATED
