"""Our own 16 x 8 B300 K3.1 example (examples/own-cluster/run.own-b300-16x8-k31-262k.json,
inventory.own-b300-16x8-k31.yaml; 256 trainable experts, PP4 x TP8 x CP4 x EP32, 262k)
through ``yeto run up --dry-run`` with its placeholders filled by their defaults (2048 GiB a
node), on the customer bare-metal test's fakes (tests/test_k31_baremetal_run_up_dry_run.py:
ssh, the NC pool dry run and the sandbox status faked, the trainer's ``yeto launch
--dry-run`` run in this process).

* It passes with no memory or release-lag refusal or warning, on 16 nodes / 128 GPUs.
* The trainer plan carries the three estimates, and the preflight uses each one: the host
  memory need per node (``kimi_k31_full.memory.host_need_gib_per_node``) is the trainer
  island's host check and the cluster preflight's ``--plan`` floor, the GPU verdict is the
  one the launch judged, and ``k31_release_lag`` counts 16 uploading nodes (no delta).
* The same example with 512 trainable experts is refused by those checks (the negative case:
  the test fails if the example's expert count were raised to 512)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from test_k31_baremetal_run_up_dry_run import K31, ROOT, _fill, _run_up

OWN = ROOT / "examples" / "own-cluster"
RUN = "run.own-b300-16x8-k31-262k.json"
INVENTORY = "inventory.own-b300-16x8-k31.yaml"
NODES = 16
# a memory or release-lag refusal or warning of the launch / run up preflight: the K3.1 GPU
# estimate (k31_checks), the host memory check, the release lag (sample_roles)
MEMORY_OR_LAG = re.compile(r"(refus|STOP|warning|WARNING|WARN)[^\n]*(Kimi-K3\.1 full form|host memory|"
                           r"release lag|expandable segments|trails the trainer)", re.I)
# the generic GPU advisory of a model without a local config.json (memory_estimate), which
# the customer 6 x 8 dry run prints too; the K3.1 full form has its own estimate (above)
GENERIC_GPU_ADVISORY = ("[preflight] WARNING: GPU memory not estimated for island 0: model structure of "
                        "'moonshotai/Kimi-K3.1-Pro' unknown (no local or cached config.json)")


def _own_fill(num_trainable: int):
    def fill(tmp: Path) -> Path:
        run = _fill(tmp, run=RUN, sources=(K31, OWN), num_trainable=num_trainable, ep_size=32,
                    extra={f"<{INVENTORY}>": INVENTORY,
                           "<expert_selection.256.ep32.json>": "expert_selection.ep32.json"})
        text = run.read_text()
        assert "<" not in json.dumps(json.loads(text)), "an unfilled placeholder"
        return run
    return fill


def _dry_run(tmp_path, monkeypatch, capsys, num_trainable: int, rc_expected: int = 0):
    lines = _run_up(tmp_path, monkeypatch, capsys, rc_expected=rc_expected, fill=_own_fill(num_trainable))
    plans = list((tmp_path / "rl-up").rglob("trainer-plan.json"))
    plan = json.loads(plans[0].read_text()) if plans else None
    return lines, plan


def test_the_example_is_the_documented_layout():
    argv = json.loads((OWN / RUN).read_text())["trainer"]["argv"]

    def flag(name):
        return argv[argv.index(name) + 1]

    assert flag("--gpu") == "ssh:16x8xb300"
    assert (flag("--pipeline-parallel"), flag("--tensor-parallel"), flag("--context-parallel"),
            flag("--expert-parallel")) == ("4", "8", "4", "32")
    assert flag("--seq-len") == "262144" and int(flag("--rl-max-tokens-per-gpu")) == 262144 // 4
    assert flag("--inner-lr") == "1e-6" and "--rl-release-delta-full-every" not in argv
    assert flag("--rl-loss") == "score_centering" and flag("--rl-score-centering-is") == "tis"
    assert flag("--rl-rollout-top-logprobs-num") == "128"
    from yeto.launch.node_inventory import load_inventory

    nodes = load_inventory(str(OWN / INVENTORY))
    assert len(nodes) == NODES and {n.host_memory_gib for n in nodes} == {2048}
    assert all(n.cards_per_node == 8 and n.card == "B300" for n in nodes)


def test_the_16_node_example_passes_its_dry_run_with_every_estimate_used(tmp_path, monkeypatch, capsys):
    lines, plan = _dry_run(tmp_path, monkeypatch, capsys, 256)
    assert "dry run: preflight ok, nothing ordered" in lines
    flagged = [line for line in lines if MEMORY_OR_LAG.search(line)]
    assert flagged == [], "\n".join(flagged)
    memory_lines = [line for line in lines if re.search(r"(warning|WARN)[^\n]*memory", line, re.I)]
    assert set(memory_lines) <= {GENERIC_GPU_ADVISORY}, "\n".join(memory_lines)
    assert plan is not None, "the trainer's launch dry run wrote no plan"
    shape = plan["island_requests"][0]
    assert (shape["num_nodes"], shape["total_gpus"]) == (NODES, 128)
    full = plan["kimi_k31_full"]
    assert full["expert_selection"]["num_trainable"] == 256 and full["expert_selection"]["ep_size"] == 32
    memory = full["memory"]
    # the host need per node: the island's host check judged it against the 2048 GiB nodes
    need = memory["host_need_gib_per_node"]
    assert 0 < need < 2048 * 0.8
    island = shape["memory_estimate"]
    assert island["host_need_gib"] == pytest.approx(need) and island["host_verdict"] == "ok"
    assert island["host_memory_gib"] == 2048 and plan["total_gpus"] == 128
    # ... and is the cluster preflight's floor: run up passes it the plan
    preflight = next(line for line in lines if "run the trainer's cluster preflight" in line)
    assert "--plan" in preflight and "trainer-plan.json" in preflight
    from yeto.launch.preflight.cluster import plan_floors

    assert plan_floors(plan)["min_host_memory_gib"] == pytest.approx(need)
    # the GPU verdict the launch judged (a refused verdict stops the launch, see below)
    assert memory["verdict"] == "ok" and memory["pipeline_split"] and len(memory["pipeline_split"]) == 4
    # the release lag: every node uploads its share, no delta chain
    lag = plan["k31_release_lag"]
    assert (lag["num_trainable"], lag["trainer_nodes"], lag["upload_nodes"]) == (256, NODES, NODES)
    assert lag["delta"] is False and lag["by_node"] is True and lag["by_node_reason"] is None
    assert lag["over"] is False and lag["lag_versions"] <= lag["age_limit"] and lag["mode"] == "error"


def test_the_example_with_512_experts_is_refused(tmp_path, monkeypatch, capsys):
    """Negative case: the example raised to 512 trainable experts doubles the host optimizer
    state per node (about 2230 GiB with node 0's extra, over the 90 % line of a 2048 GiB node):
    the island's host check that passes the 256-expert example refuses it, nothing ordered."""
    lines, _plan = _dry_run(tmp_path, monkeypatch, capsys, 512, rc_expected=2)
    refusal = [line for line in lines if "dry run rejected: [preflight] STOP: island 0 host memory "
               "(Kimi-K3.1 full form)" in line]
    assert refusal and "of node own-b300-0's 2048 GiB" in refusal[0], "\n".join(lines[-40:])
    assert "preflight failed: nothing ordered (the reason is the preflight line above)" in lines
