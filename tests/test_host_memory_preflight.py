"""Host-memory preflight of ``yeto launch`` (and so of ``yeto run up``, which checks
every island's launch with a dry run): the image smoke's estimate and refusal line,
applied to every ssh: trainer island before anything is ordered."""

from __future__ import annotations

import io
from dataclasses import replace
from types import SimpleNamespace

import pytest

from yeto import launch_preflight as lp
from yeto import memory_estimate as me
from yeto.gpu_spec import parse_gpu_spec
from yeto.launch import image_smoke
from yeto.launch.node_inventory import parse_inventory

QWEN05 = "Qwen/Qwen2.5-0.5B-Instruct"


def _inventory(host_gib: float, *, card: str = "A10G", cards: int = 1, hbm: int = 24, nodes: int = 2):
    return parse_inventory({"nodes": [
        {"name": f"n{i}", "host": f"user@n{i}", "device_family": "cuda", "cpu_arch": "x86_64",
         "card": card, "cards_per_node": cards, "hbm_gib": hbm, "host_memory_gib": host_gib,
         "fabric": "tcp", "runtime": "docker", "roles": ["trainer"]} for i in range(nodes)]})


def _args(host_gib: float, *, tuning: str = "full", mode: str = "error", model: str = QWEN05,
          gpu: str = "ssh:1x1xa10g", **extra):
    """A decoupled buffer trainer island, as the long run's fleet launched it."""
    inv = _inventory(host_gib, **extra)
    return SimpleNamespace(training_mode="rl", model=model, tuning=tuning, gpu=gpu, seq_len=2048,
                           rollout_max_response_len=1024, rl_sample_role="trainer",
                           rl_buffer_shards="0:s0", preflight_memory=mode,
                           preflight_memory_margin=None, rl_node_inventory_nodes=inv)


def test_the_long_run_buffer_trainer_on_a_16_gib_node_is_refused():
    # calibration point: full-parameter Qwen2.5-0.5B, decoupled buffer trainer, 1 A10G on a
    # g5.xlarge (16 GiB, 14 usable) was OOM-killed at about its second step
    args = _args(16)
    with pytest.raises(lp.PreflightError) as error:
        lp.dry_run_memory(args, parse_gpu_spec(args.gpu))
    text = str(error.value)
    assert "STOP: island 0 host memory" in text and "host copies of the trained parameters" in text
    assert "13.7 GiB of node n0's 16 GiB (14.0 GiB usable)" in text
    assert "over the 90% line 12.6 GiB" in text and "no cloud resource was created" in text


def test_the_real_launch_refuses_it_too():
    args = _args(16)
    with pytest.raises(lp.PreflightError, match="host memory"):
        lp.memory_preflight(args, parse_gpu_spec(args.gpu), out=io.StringIO())


def test_warn_mode_continues_and_records_the_verdict():
    args = _args(16, mode="warn")
    out = io.StringIO()
    rec = lp.memory_preflight(args, parse_gpu_spec(args.gpu), out=out)["islands"][0]
    assert "--preflight-memory warn: continuing anyway" in out.getvalue()
    assert rec["host_verdict"] == "refuse" and rec["host_need_gib"] == pytest.approx(13.7)


def test_off_mode_skips_it():
    args = _args(16, mode="off")
    assert lp.dry_run_memory(args, parse_gpu_spec(args.gpu)) is None


def test_the_same_island_on_a_bigger_node_passes():
    args = _args(32)
    rec = lp.dry_run_memory(args, parse_gpu_spec(args.gpu))[0]
    assert rec["host_verdict"] == "ok" and rec["host_memory_gib"] == 32


def test_lora_fits_the_16_gib_node():
    args = _args(16, tuning="lora")
    rec = lp.dry_run_memory(args, parse_gpu_spec(args.gpu))[0]
    assert rec["host_verdict"] == "ok" and rec["host_need_gib"] < 9


def test_the_smallest_trainer_node_decides():
    args = _args(64)
    args.rl_node_inventory_nodes.append(replace(_inventory(16, nodes=1)[0], name="small", host="user@small"))
    with pytest.raises(lp.PreflightError, match="node small's 16 GiB"):
        lp.dry_run_memory(args, parse_gpu_spec(args.gpu))


def test_a_colocated_trainer_offloads_the_image_smokes_18_bytes_per_parameter():
    arch = me._resolve(QWEN05)[0]
    req = me.MemoryRequest(arch=arch, gpu="A10G", gpu_mem_gib=23.5, tokens=2048, tuning="full")
    gib, basis = me.host_state_gib_per_card(req)
    assert basis == "offloaded trainer state"
    assert gib == pytest.approx(18 * arch.params / me.GIB)
    buffer = me.MemoryRequest(arch=arch, gpu="A10G", gpu_mem_gib=23.5, tokens=2048, tuning="full",
                              colocated=False)
    assert me.host_state_gib_per_card(buffer)[0] == pytest.approx(me.HOST_COPY_BYTES * arch.params / me.GIB)


def test_an_unknown_model_gets_a_note_on_a_small_node_only():
    out = io.StringIO()
    args = _args(16, model="org/unknown-model")
    lp.host_memory_preflight(args, parse_gpu_spec(args.gpu), [{"learner_id": 0, "reason": "unknown"}],
                             mode="error", out=out)
    assert "host memory not estimated for island 0 on 16 GiB node n0" in out.getvalue()
    out = io.StringIO()
    big = _args(2048, model="org/unknown-model", card="B300", cards=8, hbm=268, gpu="ssh:1x8xb300")
    lp.host_memory_preflight(big, parse_gpu_spec(big.gpu), [{"learner_id": 0, "reason": "unknown"}],
                             mode="error", out=out)
    assert out.getvalue() == ""


def test_islands_without_an_inventory_are_not_checked():
    args = _args(16)
    args.rl_node_inventory_nodes = None
    args.gpu = "modal:1x1xa10g"
    rec = lp.dry_run_memory(args, parse_gpu_spec(args.gpu))[0]
    assert "host_verdict" not in rec


def test_the_verdict_is_the_image_smokes_line():
    assert image_smoke.host_memory_verdict(12.6, 16) == (14.0, "warn")
    assert image_smoke.host_memory_verdict(12.7, 16) == (14.0, "refuse")
    assert image_smoke.host_memory_verdict(11.0, 16) == (14.0, None)
    assert image_smoke.host_memory_verdict(5.0, 0) == (0.0, None)
