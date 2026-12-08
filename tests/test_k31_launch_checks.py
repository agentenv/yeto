"""Launch-time checks of the Kimi-K3.1 full form (yeto.launch.k31_checks)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from yeto.launch import k31_checks
from yeto.rl.adapters.miles.models.partial_experts.selection import main as selection_main


def _selection(tmp_path, *, trainable=64, ep=8, layers=92, name="sel.json"):
    out = tmp_path / name
    argv = ["--model", "kimi_k31", "--num-experts", "896", "--num-trainable", str(trainable),
            "--ep-size", str(ep), "--moe-layer-offset", "1", "--mode", "uniform",
            "--num-moe-layers", str(layers), "--output", str(out)]
    if layers != 92:
        argv.append("--skip-layer-check")
    assert selection_main(argv) == 0
    return out


def _args(selection, **kw):
    base = dict(rl_expert_selection=str(selection), expert_parallel=8, tensor_parallel=8,
                pipeline_parallel=6, context_parallel=1, seq_len=16384,
                rollout_max_response_len=12288, model="moonshotai/Kimi-K3.1-Pro",
                rl_model_recipe="kimi_k31", tuning="full")
    base.update(kw)
    return SimpleNamespace(**base)


def test_a_64_expert_selection_passes_and_reports_its_count(tmp_path):
    summary = k31_checks.check_expert_selection(_args(_selection(tmp_path)))
    assert summary["num_trainable"] == 64 and summary["moe_layers"] == 92
    assert summary["warnings"] == []


def test_a_forged_or_mismatched_selection_is_refused(tmp_path):
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps({"model": "kimi_k31", "experts": {}}))
    with pytest.raises(ValueError, match="not a valid selection"):
        k31_checks.check_expert_selection(_args(forged))
    tampered = json.loads(_selection(tmp_path).read_text())
    tampered["layers"]["1"]["trainable"][0], tampered["layers"]["1"]["trainable"][1] = (
        tampered["layers"]["1"]["trainable"][1], tampered["layers"]["1"]["trainable"][0])
    forged.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="not a valid selection"):
        k31_checks.check_expert_selection(_args(forged))
    with pytest.raises(ValueError, match="no such file"):
        k31_checks.check_expert_selection(_args(tmp_path / "missing.json"))
    with pytest.raises(ValueError, match="--expert-parallel 4"):
        k31_checks.check_expert_selection(_args(_selection(tmp_path), expert_parallel=4))


def test_selection_layers_are_checked_against_a_local_checkpoint(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"text_config": {
        "num_hidden_layers": 4, "first_k_dense_replace": 1, "num_experts": 896}}))
    cut = _selection(tmp_path, layers=3, name="cut.json")
    assert k31_checks.check_expert_selection(_args(cut, model=str(model)))["moe_layers"] == 3
    with pytest.raises(ValueError, match="does not match the checkpoint"):
        k31_checks.check_expert_selection(_args(_selection(tmp_path), model=str(model)))


def test_memory_estimate_warns_on_262k_and_on_overfull_gpus(tmp_path):
    args = _args(_selection(tmp_path), seq_len=262144, rollout_max_response_len=8192)
    short = k31_checks.memory_estimate(_args(_selection(tmp_path)), num_trainable=64,
                                       moe_layers=92, gpu="B300")
    assert short["warnings"] == [] and short["per_gpu_gib"] < short["budget_gib"]["no_expandable_segments"]
    fits = k31_checks.memory_estimate(args, num_trainable=64, moe_layers=92, gpu="B300")
    assert any("--rollout-max-response-len is 8192" in w for w in fits["warnings"])
    assert any("--context-parallel 1" in w for w in fits["warnings"])
    full = k31_checks.memory_estimate(args, num_trainable=128, moe_layers=92, gpu="B300")
    assert full["per_gpu_gib"] > fits["per_gpu_gib"]
    # PP6 TP8 CP1 at 262k: 32768 tokens/GPU, six microbatches of checkpoints on stage 0
    assert full["per_gpu_gib"] > full["budget_gib"]["expandable_segments"]
    assert any("even with expandable segments" in w for w in full["warnings"])


@pytest.mark.parametrize("point", k31_checks.MEMORY_CALIBRATION, ids=lambda p: p[0])
def test_stage_model_matches_every_measured_peak(point):
    """Allocated peaks of trainer-1m d1/a3/c1, mfu-16l a0b and the historical 524k PP3 run
    (the old estimate gave 52.1 GiB for a0b, measured 98.9)."""
    _name, layers, (a, b), in_flight, tokens, tp, ep, trainable, measured = point
    got = k31_checks.stage_memory(a, b, num_layers=layers, in_flight=in_flight, tokens_per_gpu=tokens,
                                  tp=tp, ep=ep, num_trainable=trainable)["peak_alloc"]
    assert abs(got - measured) / measured < 0.06


def _formal(**kw):
    base = dict(tensor_parallel=8, pipeline_parallel=3, expert_parallel=16, context_parallel=2,
                seq_len=262144, rollout_max_response_len=262144, rl_optimizer_offload_fraction=1.0,
                modal_env=["YETO_MILES_TRAIN_EXTRA_ARGV=--log-probs-chunk-size 16384 "
                           "--decoder-first-pipeline-num-layers 32 --decoder-last-pipeline-num-layers 32"])
    base.update(kw)
    return SimpleNamespace(**base)


def test_formal_262k_layout_uses_its_split_and_warns_on_the_thin_margin():
    est = k31_checks.memory_estimate(_formal(), num_trainable=128, moe_layers=92, gpu="B300")
    assert est["pipeline_split"] == [32, 29, 32] and est["tokens_per_gpu"] == 16384
    assert [s["in_flight"] for s in est["stages_gib"]] == [3, 2, 1]
    assert est["busiest_stage"] == 0 and 150 < est["per_gpu_gib"] < 170  # layout-mem: 160 central
    assert est["budget_gib"] == {"no_expandable_segments": 166.3, "expandable_segments": 213.4}
    assert any("watch nvidia-smi" in w and "without expandable segments" in w for w in est["warnings"])
    es = k31_checks.memory_estimate(
        _formal(modal_env=_formal().modal_env + ["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"]),
        num_trainable=128, moe_layers=92, gpu="B300")
    assert es["expandable_segments"] and es["warnings"] == []
    even = k31_checks.memory_estimate(_formal(modal_env=[]), num_trainable=128, moe_layers=92, gpu="B300")
    assert even["pipeline_split"] == [31, 31, 31]


def test_mfu16_two_node_layouts():
    """a0b: L16 TP8 x CP2 x EP16, 131072 tokens per CP rank, measured 89.8-98.9 GiB allocated."""
    a0b = k31_checks.memory_estimate(_formal(pipeline_parallel=1, modal_env=[], rl_max_tokens_per_gpu=131072),
                                     num_trainable=128, moe_layers=15, gpu="B300")
    assert 89.8 * 0.95 < a0b["per_gpu_gib"] < 98.9 * 1.05 and a0b["warnings"] == []
    s2 = k31_checks.memory_estimate(_formal(pipeline_parallel=1, modal_env=[], rl_max_tokens_per_gpu=131072),
                                    num_trainable=128, moe_layers=32, gpu="B300")
    assert 135 < s2["per_gpu_gib"] < 160  # s2-prep: about 170 GiB reserved


@pytest.mark.parametrize("layers, pp, first, last, split", [
    (93, 3, None, None, [31, 31, 31]), (93, 3, 32, 32, [32, 29, 32]), (93, 3, 33, None, [33, 30, 30]),
    (93, 6, 14, 15, [14, 16, 16, 16, 16, 15]), (16, 2, 7, None, [7, 9]), (16, 1, None, None, [16])])
def test_pipeline_split(layers, pp, first, last, split):
    assert k31_checks.pipeline_split(layers, pp, first, last) == split
    assert sum(split) == layers


def test_checkpoint_rows_count_the_attention_residual_bank():
    assert k31_checks.checkpoint_rows(0, 16) == 16 + 1 + 2   # bank generations of layers 0 and 12
    # stage from layer 32: the received bank (3 rows) + generations of 36, 48, 60, the packed entry 1 + 3
    assert k31_checks.checkpoint_rows(32, 61) == 29 + (3 + 4 + 5 + 6) + (1 + 3)


def test_a_cut_sizes_the_modal_disk_per_node_and_refuses_past_modals_limit(tmp_path, monkeypatch):
    from yeto.launch import modal_islands

    monkeypatch.setattr(k31_checks, "_model_config", lambda model: None)
    sel = _selection(tmp_path)
    args = _args(sel, rl_cut_every=2, modal_ephemeral_disk_gib=None)
    gib = modal_islands.modal_ephemeral_disk_gib(args, num_nodes=2)
    assert 1.3 * 1.5e12 / 2 ** 30 < gib <= modal_islands.MODAL_EPHEMERAL_DISK_MAX_GIB  # ~1.57 TB of shards a node
    with pytest.raises(ValueError, match="Modal's 3072 GiB"):
        modal_islands.modal_ephemeral_disk_gib(args, num_nodes=1)
    assert modal_islands.modal_ephemeral_disk_gib(_args(sel, rl_cut_every=2, modal_ephemeral_disk_gib=900),
                                                  num_nodes=1) == 900  # explicit wins
    with pytest.raises(ValueError, match="limit"):
        modal_islands.modal_ephemeral_disk_gib(_args(sel, modal_ephemeral_disk_gib=4000))


def test_full_form_record_reports_the_load_grace_and_warns_when_short(tmp_path, capsys):
    from types import SimpleNamespace as NS

    sel = _selection(tmp_path)
    spec = [NS(gpu="B300")]
    rec = k31_checks.check_full_form(_args(sel, load_grace_minutes=None), spec)
    assert rec["cost_guard"] == {"load_grace_minutes": 90.0, "warnings": []}
    rec = k31_checks.check_full_form(_args(sel, load_grace_minutes=45.0), spec)
    assert rec["cost_guard"]["warnings"] and "--load-grace-minutes 45" in capsys.readouterr().err


@pytest.mark.parametrize("lr, qat, shown", [(1e-6, "mxfp4", True), (1e-5, "mxfp4", True), (1e-4, "mxfp4", False),
                                             (1e-6, None, False)])
def test_mxfp4_qat_at_a_small_lr_prints_an_advisory_and_still_launches(tmp_path, capsys, lr, qat, shown):
    sel = _selection(tmp_path)
    args = _args(sel, load_grace_minutes=None, inner_lr=lr, rl_routed_expert_qat=qat)
    rec = k31_checks.check_full_form(args, [SimpleNamespace(gpu="B300")])
    err = capsys.readouterr().err
    advisory = k31_checks.qat_lr_advisory(args)
    assert (advisory is not None) == shown and rec is not None
    if not shown:
        assert "advisories" not in rec and "advisory" not in err
        return
    assert rec["advisories"] == [advisory] and f"[launcher] advisory: {advisory}" in err
    assert advisory.startswith(f"--inner-lr {lr:g} with --rl-routed-expert-qat mxfp4")
    for name in ("fp4_value_changed_frac", "rl_policy_released", "monitor.health_flips_floor", "flips_floor",
                 "0 of 4.0e9", "9.4e-4"):
        assert name in advisory
    # the other K3.1 recipes' forms (LoRA, the generic recipe) never print it
    assert k31_checks.qat_lr_advisory(SimpleNamespace(rl_model_recipe="generic", rl_routed_expert_qat="mxfp4",
                                                      inner_lr=1e-6)) is None


# --- k31-scale-chain-fixes PR-A: environment sources, GPU verdicts, host memory, scratch -------------
SPLIT_30_33 = "YETO_MILES_TRAIN_EXTRA_ARGV=--decoder-first-pipeline-num-layers 30 --decoder-last-pipeline-num-layers 33"


def test_island_env_view_merges_this_process_then_island_env_then_modal_env():
    from yeto.launch import island_env_view

    args = SimpleNamespace(island_env=["A=island", "B=island", "broken"], modal_env=["B=modal"])
    assert island_env_view(args, environ={"A": "local", "C": "local"}) == {"A": "island", "B": "modal", "C": "local"}
    assert island_env_view(args, ("B",), environ={}) == {"B": "modal"}
    assert island_env_view(SimpleNamespace(), environ={"A": "x"}) == {"A": "x"}
    # an ssh: trainer's inventory env (section 8 of the bare-metal runbook sets expandable segments
    # there): below --island-env, and only a key every trainer node sets alike
    nodes = [SimpleNamespace(roles=(), env={"ES": "on", "HCA": "a", "D": "x"}),
             SimpleNamespace(roles=("trainer",), env={"ES": "on", "HCA": "b"}),
             SimpleNamespace(roles=("sampler",), env={"ES": "off"})]
    inv = SimpleNamespace(rl_node_inventory_nodes=nodes, island_env=["D=island"])
    assert island_env_view(inv, environ={}) == {"ES": "on", "D": "island"}


def test_the_estimate_reads_island_env_alone_and_modal_env_wins_a_key_set_twice(monkeypatch):
    for key in k31_checks.ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    bare_metal = _formal(modal_env=[], island_env=["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", SPLIT_30_33])
    est = k31_checks.memory_estimate(bare_metal, num_trainable=128, moe_layers=92, gpu="B300")
    assert est["pipeline_split"] == [30, 30, 33] and est["expandable_segments"]
    assert est["verdict"] == k31_checks.VERDICT_OK  # against the expandable-segments budget (213 GiB)
    both = _formal(island_env=["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", SPLIT_30_33],
                   modal_env=["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False",
                              "YETO_MILES_TRAIN_EXTRA_ARGV=--decoder-first-pipeline-num-layers 32 "
                              "--decoder-last-pipeline-num-layers 32"])
    est = k31_checks.memory_estimate(both, num_trainable=128, moe_layers=92, gpu="B300")
    assert est["pipeline_split"] == [32, 29, 32] and not est["expandable_segments"]


# (verdict, trainable, PP) on TP8 CP2 EP16 at 262k (131072 tokens per CP rank), no expandable segments
VERDICT_CASES = [(k31_checks.VERDICT_OK, 128, 4), (k31_checks.VERDICT_THIN, 128, 3),
                 (k31_checks.VERDICT_OVER_NO_ES, 128, 2), (k31_checks.VERDICT_OVER_ES, 256, 2)]


@pytest.mark.parametrize("mode", ["error", "warn", "off"])
@pytest.mark.parametrize("verdict, trainable, pp", VERDICT_CASES, ids=[c[0] for c in VERDICT_CASES])
def test_check_full_form_follows_preflight_memory(tmp_path, capsys, monkeypatch, mode, verdict, trainable, pp):
    from yeto.launch_preflight import PreflightError

    for key in k31_checks.ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    sel = _selection(tmp_path, trainable=trainable, ep=16)
    args = _args(sel, expert_parallel=16, pipeline_parallel=pp, context_parallel=2, seq_len=262144,
                 rollout_max_response_len=262144, rl_max_tokens_per_gpu=131072, rl_optimizer_offload_fraction=1.0,
                 preflight_memory=mode, load_grace_minutes=None, modal_env=[], island_env=[])
    spec = [SimpleNamespace(gpu="B300", num_nodes=pp * 2, gpus_per_node=8)]
    refused = verdict in k31_checks.VERDICTS_REFUSED
    if refused and mode == "error":
        with pytest.raises(PreflightError, match="STOP: Kimi-K3.1 full form: stage .* GiB allocated per GPU"):
            k31_checks.check_full_form(args, spec)
        return
    rec = k31_checks.check_full_form(args, spec)
    err = capsys.readouterr().err
    assert rec["memory"]["verdict"] == verdict
    if refused and mode == "warn":
        assert "--preflight-memory warn: continuing anyway" in err
    elif verdict == k31_checks.VERDICT_THIN and mode != "off":
        assert "watch nvidia-smi" in err
    else:
        assert "allocated per GPU" not in err
    assert rec["memory"]["host_need_gib_per_node"] == rec["memory"]["host"]["need_gib_per_node"]


def test_the_16x8_512_expert_layout_is_over_even_with_expandable_segments():
    est = k31_checks.memory_estimate(_formal(pipeline_parallel=4, modal_env=[], rl_max_tokens_per_gpu=131072),
                                     num_trainable=512, moe_layers=92, gpu="B300")
    assert est["verdict"] == k31_checks.VERDICT_OVER_ES and 220 < est["per_gpu_gib"] < 240  # spec: ~231 > ~213


# trainer-1m fit points as host_estimate layouts: name -> (layers, trainable, TP, CP, EP)
HOST_LAYOUTS = {"c1-l4-tp4cp2-ep8": (4, 32, 4, 2, 8), "a3-l4-tp8cp1-ep8": (4, 64, 8, 1, 8),
                "d1-l16-tp8cp1-ep8": (16, 64, 8, 1, 8)}


@pytest.mark.parametrize("point", k31_checks.HOST_FIT_POINTS, ids=lambda p: p[0])
def test_host_estimate_backtests_the_measured_host_peaks(point, monkeypatch):
    name, o_gib, measured = point
    layers, trainable, tp, cp, ep = HOST_LAYOUTS[name]
    monkeypatch.delenv(k31_checks.INFLIGHT_ENV, raising=False)
    host = k31_checks.host_estimate(_formal(tensor_parallel=tp, context_parallel=cp, expert_parallel=ep,
                                            pipeline_parallel=1, modal_env=[]),
                                    num_trainable=trainable, moe_layers=layers - 1, num_nodes=1, cards_per_node=8)
    assert host["host_optimizer_gib_per_node"] == [pytest.approx(o_gib, abs=0.1)] and host["edp"] == 1
    assert abs(host["fit_gib"][0] - measured) / measured <= 0.05
    assert not host["derived"] and host["extrapolated"] == (o_gib > k31_checks.HOST_FIT_MAX_O_GIB)


def test_host_estimate_of_the_customer_6x8_layout_and_the_derived_edp_sharding(monkeypatch):
    monkeypatch.delenv(k31_checks.INFLIGHT_ENV, raising=False)
    host = k31_checks.host_estimate(_formal(modal_env=[]), num_trainable=128, moe_layers=92, num_nodes=6,
                                    cards_per_node=8)
    assert 1300 <= host["need_gib_per_node"] <= 1700 and host["busiest_node"] == 0
    from yeto.launch.image_smoke import HOST_BASE_GIB

    assert k31_checks.NODE0_BASE_GIB == HOST_BASE_GIB
    assert host["node0_extra_gib"] == {"sample_buffer_inflight": 64.0, "base": 8.0}
    assert host["extrapolated"] and not host["derived"] and host["warnings"] == []
    assert any("taken as 64 GiB" in note for note in host["notes"])
    # 16 x 8, PP4 x TP8 x CP2 x EP16: DP2, so EDP 2 halves each card's share of the state
    big = k31_checks.host_estimate(_formal(pipeline_parallel=4, modal_env=[]), num_trainable=512, moe_layers=92,
                                   num_nodes=16, cards_per_node=8)
    assert (big["data_parallel"], big["edp"], big["derived"]) == (2, 2, True)
    assert big["need_gib_per_node"] > 0.9 * 2046 and "not measured" in big["warnings"][0]
    capped = k31_checks.host_estimate(_formal(modal_env=[], island_env=[f"{k31_checks.INFLIGHT_ENV}=16GiB"]),
                                      num_trainable=128, moe_layers=92, num_nodes=6, cards_per_node=8)
    assert capped["nodes_gib"][0] == pytest.approx(host["nodes_gib"][0] - 48, abs=0.1)
    assert capped["busiest_node"] == 2  # node 0 no longer the busiest: stage 0 has the dense layer


def test_scratch_floor_follows_the_release_size():
    host = k31_checks.host_estimate(_formal(modal_env=[]), num_trainable=128, moe_layers=92, num_nodes=6,
                                    cards_per_node=8)
    assert abs(k31_checks.release_bytes(128, 92) / 207e9 - 1) < 0.05
    assert k31_checks.scratch_need(host, num_trainable=128, moe_layers=92)["need_gib"] == 2000.0
    big = k31_checks.host_estimate(_formal(pipeline_parallel=4, modal_env=[]), num_trainable=512, moe_layers=92,
                                   num_nodes=16, cards_per_node=8)
    scratch = k31_checks.scratch_need(big, num_trainable=512, moe_layers=92)
    assert scratch["need_gib"] > 2000 and "one cut stage" in scratch["basis"] and "2 releases" in scratch["basis"]


def test_scratch_counts_the_node_baseline_copy_where_it_lives(monkeypatch):
    """By node each node keeps its share of the last published release; one writer
    without a delta chain keeps the whole release on node 0; one writer with a delta
    chain keeps its delta base, one of the two staged releases already counted."""
    import re

    monkeypatch.delenv("YETO_RL_RELEASE_EXPORT", raising=False)
    host = k31_checks.host_estimate(_formal(modal_env=[]), num_trainable=128, moe_layers=92, num_nodes=6,
                                    cards_per_node=8)
    modes = (k31_checks.BASELINE_SHARE, k31_checks.BASELINE_WHOLE, k31_checks.BASELINE_DELTA_BASE,
             k31_checks.BASELINE_NONE)
    share, whole, delta, none = (k31_checks.scratch_need(host, num_trainable=128, moe_layers=92, baseline=m)
                                 for m in modes)

    def derived(scratch):
        return float(re.search(r"= (\d+)\) GiB", scratch["basis"]).group(1))

    release = share["release_gib"]
    assert share["node_copy_gib"] == pytest.approx(release / 6, abs=0.1)
    assert whole["node_copy_gib"] == pytest.approx(release, abs=0.1)
    assert delta["node_copy_gib"] == none["node_copy_gib"] == 0.0
    assert derived(share) - derived(none) == pytest.approx(release / 6 * 1.1, abs=1.0)
    assert derived(whole) - derived(none) == pytest.approx(release * 1.1, abs=1.0)
    assert derived(delta) == derived(none)
    assert "(2 releases x 192 GiB + each node's baseline share 32 GiB) x 1.1" in share["basis"]
    assert "(2 releases x 192 GiB + node 0's baseline 192 GiB: one writer) x 1.1" in whole["basis"]
    assert "2 releases x 192 GiB (one writer: node 0's baseline is its delta base, one of them) x 1.1" in delta["basis"]
    assert "baseline" not in none["basis"]
    assert {s["need_gib"] for s in (share, whole, delta, none)} == {2000.0}  # still under the old fixed floor

    def mode(nodes=6, **kw):
        args = SimpleNamespace(**{"rl_checkpoint_store": "s3://<bucket>/run", "island_env": [], "modal_env": [],
                                  **kw})
        return k31_checks.node_baseline(args, nodes)

    assert mode() == k31_checks.BASELINE_SHARE
    assert mode(nodes=1) == k31_checks.BASELINE_WHOLE
    assert mode(island_env=["YETO_RL_RELEASE_EXPORT=miles"]) == k31_checks.BASELINE_WHOLE
    assert k31_checks.node_baseline(SimpleNamespace(rl_checkpoint_store="/shared/run"), 6) == k31_checks.BASELINE_WHOLE
    # a delta chain by node: each node's share is its delta base; one writer's base is a staged release
    assert mode(rl_release_delta_full_every=8) == k31_checks.BASELINE_SHARE
    assert mode(rl_release_delta_full_every=8, rl_release_no_node_delta=True) == k31_checks.BASELINE_DELTA_BASE
    # --rl-release-no-flip-baseline: no copy, unless a delta chain needs it as its base
    assert mode(rl_release_no_flip_baseline=True) == k31_checks.BASELINE_NONE
    assert mode(nodes=1, rl_release_no_flip_baseline=True) == k31_checks.BASELINE_NONE
    assert mode(rl_release_no_flip_baseline=True, rl_release_delta_full_every=8) == k31_checks.BASELINE_SHARE
    assert mode(rl_release_no_flip_baseline=True, rl_release_delta_full_every=8,
                rl_release_no_node_delta=True) == k31_checks.BASELINE_DELTA_BASE


def test_the_selection_tool_lists_the_legal_trainable_counts(tmp_path, capsys):
    from yeto.rl.adapters.miles.models.partial_experts import selection as sel

    argv = ["--model", "kimi_k31", "--mode", "uniform", "--num-experts", "896", "--num-trainable", "448",
            "--output", str(tmp_path / "s.json")]
    assert selection_main([*argv, "--ep-size", "8"]) == 1
    err = capsys.readouterr().err
    assert "power of two" in err and all(str(k) in err for k in (64, 128, 256, 512))
    assert sel.legal_trainable_counts(896, 32) == [32, 64, 128, 256, 512]
    assert selection_main([*argv, "--ep-size", "32"]) == 1
    assert "legal values: 32, 64, 128, 256, 512" in capsys.readouterr().err


def test_an_ssh_trainer_counts_neither_this_shell_nor_modal_env(monkeypatch):
    """Task 11.10: expandable segments set only in the local shell (or only in --modal-env)
    never reach an ssh: trainer; the K3.1 estimate and the release-lag view say so alike."""
    from yeto.launch import island_env_view
    from yeto.rl.engine import sample_roles

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("YETO_RL_RELEASE_EXPORT", "miles")
    nodes = [SimpleNamespace(roles=("trainer",), env={"NCCL_IB_HCA": "mlx5"}),
             SimpleNamespace(roles=("trainer",), env={"NCCL_IB_HCA": "mlx5"})]
    ssh = SimpleNamespace(rl_node_inventory_nodes=nodes, island_env=["D=island"],
                          modal_env=["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"])
    assert island_env_view(ssh) == {"NCCL_IB_HCA": "mlx5", "D": "island"}
    assert sample_roles._launch_env(ssh) == island_env_view(ssh)  # one rule for both checks
    assert "YETO_RL_RELEASE_EXPORT" not in sample_roles._launch_env(ssh)
    by_gpu = SimpleNamespace(gpu="ssh:2x8xb300", modal_env=["X=modal"])
    assert island_env_view(by_gpu, ("PYTORCH_CUDA_ALLOC_CONF", "X")) == {}
    # a Modal trainer: --modal-env and (as before) this process's environment
    modal = SimpleNamespace(gpu="modal:1x8xb300", modal_env=["X=modal"])
    assert island_env_view(modal, ("PYTORCH_CUDA_ALLOC_CONF", "X")) == {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "X": "modal"}
    est_args = _formal(modal_env=[], island_env=[SPLIT_30_33])
    est_args.rl_node_inventory_nodes = nodes
    est = k31_checks.memory_estimate(est_args, num_trainable=128, moe_layers=92, gpu="B300")
    assert not est["expandable_segments"]  # only the local shell had it
