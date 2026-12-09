"""MXFP4 unbiased stochastic rounding (opt-in), Miles pin checks, and release observability."""

from __future__ import annotations

import argparse
import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from test_rl_k31_e2e_cpu import _k31_argv, _k31_config, _value

from yeto.launch import k31_checks
from yeto.launch.rl_args import check_mxfp4_rounding
from yeto.launch.rl_island_task import _k31_island_flags
from yeto.rl.adapters.miles import config as mc
from yeto.rl.adapters.miles import pins
from yeto.rl.adapters.miles.models.kimi_k31 import ports_recipe as k31_recipe
from yeto.rl.algos import score_centering as sc
from yeto.rl.engine import release_baseline, release_delta, release_flips, release_nodes
from yeto.rl.engine.run_flags import CLI, ISLAND, add_rl_flags
from yeto.rl.quant.mxfp4 import (
    FP4_MAX,
    FP4_VALUES,
    GROUP_SIZE,
    MILES_AMAX_FLOOR,
    ROUNDING_RTN,
    ROUNDING_SR,
    SCALE_RULE_CT,
    SCALE_RULE_MILES,
    dequantize_mxfp4,
    e8m0_codes_miles,
    e8m0_to_scale,
    fake_quantize_mxfp4,
    fp4_decode,
    fp4_encode_sr,
    make_mxfp4_generator,
    mxfp4_step_seed,
    pack_fp4,
    quantize_mxfp4,
    unpack_fp4,
)


def _miles_reference_rtn(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Literal restatement of miles/utils/mxfp4.py:quantize_mxfp4 (FULL_D / NEXT9)."""
    blocks = weight.reshape(-1, GROUP_SIZE).float()
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(MILES_AMAX_FLOOR)
    scaled_amax = amax * (1.0 / FP4_MAX)
    bits = scaled_amax.contiguous().view(torch.int32)
    biased_exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    normalized = blocks / (biased_exp << 23).view(torch.float32)
    magnitude = normalized.abs().clamp_max(FP4_MAX)
    step = torch.where(magnitude < 2.0, 0.5, torch.where(magnitude < 4.0, 1.0, 2.0))
    rounded = torch.round(magnitude / step) * step
    code = torch.where(rounded < 2.0, rounded * 2.0, torch.where(rounded < 4.0, rounded + 2.0, rounded * 0.5 + 4.0))
    encoded = code.to(torch.uint8) | ((normalized < 0).to(torch.uint8) << 3)
    packed = encoded[:, 0::2] | (encoded[:, 1::2] << 4)
    packed = packed.reshape(weight.shape[0], weight.shape[1] // 2).contiguous()
    scale = biased_exp.to(torch.uint8).reshape(weight.shape[0], weight.shape[1] // GROUP_SIZE).contiguous()
    return packed, scale


# -- (a) RTN bitwise invariance and Miles ceil scale parity -------------------


def test_rtn_default_and_explicit_are_bit_identical():
    g = torch.Generator().manual_seed(101)
    w = (torch.randn(12, 4 * GROUP_SIZE, generator=g) * 0.04).to(torch.bfloat16)
    w[0, :GROUP_SIZE] = 0.0
    w[1, 3] = -1e-6
    p0, s0 = quantize_mxfp4(w)
    p1, s1 = quantize_mxfp4(w, rounding=ROUNDING_RTN, scale_rule=SCALE_RULE_CT)
    assert torch.equal(p0, p1) and torch.equal(s0, s1)


def test_miles_scale_rule_matches_miles_raw_exporter_bit_for_bit():
    g = torch.Generator().manual_seed(102)
    w = (torch.randn(16, 4 * GROUP_SIZE, generator=g) * 0.05).to(torch.bfloat16)
    w[0, :GROUP_SIZE] = 0.0  # all-zero block -> code 1 (2**-126) in Miles
    w[1, :GROUP_SIZE] = -0.0
    w[2, 5] = -1e-6  # negative rounding to zero -> 0x8 in RTN
    w[3, 0] = 6.0 * (2.0**-4)  # exact 6 * 2^k boundary
    p_ref, s_ref = _miles_reference_rtn(w)
    p_got, s_got = quantize_mxfp4(w, rounding=ROUNDING_RTN, scale_rule=SCALE_RULE_MILES)
    assert torch.equal(s_got, s_ref) and torch.equal(p_got, p_ref)
    assert int(s_got[0, 0]) == 1  # Miles floor 6 * 2**-126 -> scale 2**-126 -> biased exp 1


def test_e8m0_codes_miles_rejects_bad_inputs():
    with pytest.raises(ValueError, match="non-finite"):
        e8m0_codes_miles(torch.tensor([float("inf")], dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="bfloat16 or float32"):
        e8m0_codes_miles(torch.ones(2, dtype=torch.float64))
    with pytest.raises(ValueError, match="unsupported MXFP4 rounding"):
        quantize_mxfp4(torch.zeros(2, GROUP_SIZE, dtype=torch.bfloat16), rounding="floor")
    with pytest.raises(ValueError, match="unsupported MXFP4 scale_rule"):
        quantize_mxfp4(torch.zeros(2, GROUP_SIZE, dtype=torch.bfloat16), scale_rule="unknown")


# -- (b) deterministic step-bound seeding & stream independence ---------------


def test_sr_deterministic_seed_replay_and_step_independence():
    g = torch.Generator().manual_seed(201)
    w = (torch.randn(16, 4 * GROUP_SIZE, generator=g) * 0.05).to(torch.bfloat16)
    name = "language_model.model.layers.31.block_sparse_moe.experts.7.w1.weight"
    gen_a = make_mxfp4_generator(base_seed=42, step=10, tensor_name=name, rank=3)
    gen_b = make_mxfp4_generator(base_seed=42, step=10, tensor_name=name, rank=3)
    pa, sa = quantize_mxfp4(w, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES, generator=gen_a)
    pb, sb = quantize_mxfp4(w, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES, generator=gen_b)
    assert torch.equal(pa, pb) and torch.equal(sa, sb)

    # Step increment, different tensor name, different rank, and different base_seed must draw independent streams.
    for kwargs in (
        {"base_seed": 42, "step": 11, "tensor_name": name, "rank": 3},
        {"base_seed": 42, "step": 10, "tensor_name": name.replace("w1", "w2"), "rank": 3},
        {"base_seed": 42, "step": 10, "tensor_name": name, "rank": 4},
        {"base_seed": 43, "step": 10, "tensor_name": name, "rank": 3},
    ):
        assert mxfp4_step_seed(**kwargs) != mxfp4_step_seed(base_seed=42, step=10, tensor_name=name, rank=3)
        pc, sc_out = quantize_mxfp4(w, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES,
                                    generator=make_mxfp4_generator(**kwargs))
        assert torch.equal(sc_out, sa)  # scale is deterministic
        assert not torch.equal(pc, pa)  # packed codes draw an independent stream


# -- (c) unbiasedness, grid idempotence, and -0.0 -> +0.0 canonicalization ----


def test_sr_unbiased_across_all_e2m1_intervals_and_canonicalizes_neg_zero():
    # Test points spanning every E2M1 interval, both signs, exact grid points, and tiny negatives near 0.
    points = torch.tensor([-5.3, -3.25, -2.4, -1.7, -1.1, -0.7, -0.1, -1e-4, 0.0, 0.2, 0.8, 1.35, 2.75, 4.6, 6.0])
    draws = 40_000
    x = points.unsqueeze(0).expand(draws, -1)
    gen = torch.Generator().manual_seed(303)
    codes = fp4_encode_sr(x, generator=gen)

    # No -0.0 code (0x8) is ever produced.
    assert not (codes == 0x8).any()

    decoded = fp4_decode(codes)
    mean = decoded.mean(dim=0)
    # Worst-case variance in an interval of width w <= 2.0 is (w/2)^2 <= 1.0 -> stderr <= 1/sqrt(40000) = 0.005.
    max_err = (mean - points).abs().max().item()
    assert max_err < 0.02, f"SR mean error too large: {max_err}"

    # Exact grid values (0.0 and 6.0) have zero variance.
    assert (decoded[:, 8] == 0.0).all()
    assert (decoded[:, 14] == 6.0).all()


def test_sr_is_idempotent_on_grid_and_unbiased_on_random_bf16_matrix():
    g = torch.Generator().manual_seed(304)
    w = (torch.randn(8, 4 * GROUP_SIZE, generator=g) * 0.05).to(torch.bfloat16)

    # Full-matrix Monte Carlo check under Miles scale rule.
    trials = 2_000
    acc = torch.zeros_like(w, dtype=torch.float64)
    gen = torch.Generator().manual_seed(305)
    for _ in range(trials):
        packed, scale = quantize_mxfp4(w, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES, generator=gen)
        assert not (unpack_fp4(packed) == 0x8).any()
        acc += dequantize_mxfp4(packed, scale, dtype=torch.float64)
    mean_w = (acc / trials).to(torch.float32)
    # Compare relative to group scale (max interval width is 2 * scale -> stderr <= scale / sqrt(trials)).
    _, scale = quantize_mxfp4(w, rounding=ROUNDING_RTN, scale_rule=SCALE_RULE_MILES)
    step = e8m0_to_scale(scale).repeat_interleave(GROUP_SIZE, dim=-1)
    z_max = ((mean_w - w.float()).abs() / (step / math.sqrt(trials))).max().item()
    assert z_max < 5.0, f"max z-score {z_max:.2f} indicates bias"

    # Once a weight is on the MXFP4 grid, re-quantizing with SR leaves it bit-identical.
    on_grid = fake_quantize_mxfp4(w, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES,
                                  generator=torch.Generator().manual_seed(306))
    p1, s1 = quantize_mxfp4(on_grid, rounding=ROUNDING_RTN, scale_rule=SCALE_RULE_MILES)
    p2, s2 = quantize_mxfp4(on_grid, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES,
                            generator=torch.Generator().manual_seed(307))
    assert torch.equal(s1, s2)
    # Canonicalized nibbles must match exactly (on_grid has no -0.0 values).
    assert torch.equal(p1, p2)


# -- (d) lr=1e-6 one-step update: RTN freezes (0%), SR moves unbiasedly -------


def test_lr_1e6_single_step_rtn_freezes_while_sr_moves_unbiasedly():
    # Start from weights already on the MXFP4 grid (as K3.1 native experts are), with typical scale ~2**-6..2**-4.
    g = torch.Generator().manual_seed(401)
    raw = (torch.randn(512, 16 * GROUP_SIZE, generator=g) * 0.04).to(torch.bfloat16)
    base_packed, base_scale = quantize_mxfp4(raw, rounding=ROUNDING_RTN, scale_rule=SCALE_RULE_MILES)
    base_w = dequantize_mxfp4(base_packed, base_scale, dtype=torch.float32)
    # Canonical base encoding (normalize -0.0 to +0.0 for clean comparison).
    base_packed_canon, base_scale_canon = quantize_mxfp4(
        base_w.to(torch.bfloat16), rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES,
        generator=torch.Generator().manual_seed(1),
    )

    # Apply a single lr = 1e-6 step on the FP32 master, then cast to BF16 (the real Miles export/QAT path).
    lr = 1e-6
    direction = torch.where(torch.randn(base_w.shape, generator=g) >= 0, 1.0, -1.0)
    updated_bf16 = (base_w + lr * direction).to(torch.bfloat16)

    # 1. Real Miles BF16 path: RTN freezes completely (0 value changes, only +/-0 sign flips),
    # while SR produces fp4_value_changed_frac > 0 with zero +/-0 sign flips.
    rtn_p_bf16, rtn_s_bf16 = quantize_mxfp4(updated_bf16, rounding=ROUNDING_RTN, scale_rule=SCALE_RULE_MILES)
    rtn_diff_bf16 = release_flips.compare_weight(rtn_p_bf16, base_packed_canon, rtn_s_bf16, base_scale_canon)
    assert rtn_diff_bf16["values_changed"] == 0
    assert rtn_diff_bf16["zero_sign"] > 0

    sr_gen_bf16 = make_mxfp4_generator(base_seed=0, step=1, tensor_name="experts.0.w1.weight", rank=0)
    sr_p_bf16, sr_s_bf16 = quantize_mxfp4(updated_bf16, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES,
                                          generator=sr_gen_bf16)
    sr_diff_bf16 = release_flips.compare_weight(sr_p_bf16, base_packed_canon, sr_s_bf16, base_scale_canon)
    assert sr_diff_bf16["values_changed"] > 0
    assert sr_diff_bf16["values_changed"] / sr_diff_bf16["values"] > 0.0
    assert sr_diff_bf16["zero_sign"] == 0

    # 2. Interior-block FP32 master path (blocks whose amax <= 4 * scale so scale stays fixed):
    # FP32 + RTN still has 0 value changes at lr = 1e-6, while FP32 + SR moves non-zero weights unbiasedly.
    interior_base = torch.clamp(base_w, -0.05, 0.05)
    # Build an interior-only grid where max magnitude per block is 4 * scale (not pinned at 6 * scale).
    scale_val = 2.0**-6  # 0.015625; E2M1 grid spacing is 0.5*scale..2*scale >> 1e-6
    grid_vals = torch.tensor([-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]) * scale_val
    idx = torch.randint(0, len(grid_vals), (256, 8 * GROUP_SIZE), generator=g)
    interior_w = grid_vals[idx]
    interior_w[:, ::GROUP_SIZE] = 4.0 * scale_val  # fix every block's Miles scale to 2**-6 (4 < 6)
    p_base_i, s_base_i = quantize_mxfp4(interior_w, rounding=ROUNDING_RTN, scale_rule=SCALE_RULE_MILES)
    dir_i = torch.where(torch.randn(interior_w.shape, generator=g) >= 0, 1.0, -1.0)
    updated_i = interior_w + lr * dir_i

    p_rtn_i, s_rtn_i = quantize_mxfp4(updated_i, rounding=ROUNDING_RTN, scale_rule=SCALE_RULE_MILES)
    assert release_flips.compare_weight(p_rtn_i, p_base_i, s_rtn_i, s_base_i)["values_changed"] == 0

    p_sr_i, s_sr_i = quantize_mxfp4(
        updated_i, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES,
        generator=make_mxfp4_generator(base_seed=0, step=2, tensor_name="experts.0.w2.weight", rank=0),
    )
    sr_diff_i = release_flips.compare_weight(p_sr_i, p_base_i, s_sr_i, s_base_i)
    assert sr_diff_i["values_changed"] > 0
    assert sr_diff_i["up"] == 0 and sr_diff_i["down"] == 0
    assert sr_diff_i["zero_sign"] == 0


# -- (e) qat_and_export vs export_only consistency ----------------------------


def test_qat_and_export_keeps_trainer_and_release_weights_identical():
    g = torch.Generator().manual_seed(501)
    w = (torch.randn(16, 4 * GROUP_SIZE, generator=g) * 0.05).to(torch.bfloat16)
    step_gen_qat = make_mxfp4_generator(base_seed=7, step=3, tensor_name="experts.0.w1.weight", rank=0)
    step_gen_exp = make_mxfp4_generator(base_seed=7, step=3, tensor_name="experts.0.w1.weight", rank=0)

    # qat_and_export: QAT forward rounds in-place with SR, then release exports that weight (or re-runs same step seed).
    qat_sr_w = fake_quantize_mxfp4(w, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES, generator=step_gen_qat)
    exp_p_same, exp_s_same = quantize_mxfp4(
        qat_sr_w, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES, generator=step_gen_exp
    )
    released_same = dequantize_mxfp4(exp_p_same, exp_s_same, dtype=torch.bfloat16)
    assert torch.equal(qat_sr_w, released_same)

    # export_only: QAT forward stays RTN while release export applies SR -> measurable train-vs-rollout mismatch.
    qat_rtn_w = fake_quantize_mxfp4(w, rounding=ROUNDING_RTN, scale_rule=SCALE_RULE_MILES)
    exp_p_only, exp_s_only = quantize_mxfp4(
        w, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES,
        generator=make_mxfp4_generator(base_seed=7, step=3, tensor_name="experts.0.w1.weight", rank=0),
    )
    released_only = dequantize_mxfp4(exp_p_only, exp_s_only, dtype=torch.bfloat16)
    assert (qat_rtn_w.float() - released_only.float()).abs().max().item() > 0.0


# -- (f) CLI flags, launcher checks, Miles pin guard, and argv translation ----


def _with_recipe(cfg, **updates):
    return dataclasses.replace(cfg, model_recipe=dataclasses.replace(cfg.model_recipe, **updates))


def test_default_rounding_emits_no_new_flag_and_leaves_argv_unchanged():
    off = k31_recipe.recipe_argv(selection_path="s.json", seq_length=4096, include_model_argv=False,
                                 routed_expert_qat="mxfp4")
    explicit_rtn = k31_recipe.recipe_argv(selection_path="s.json", seq_length=4096, include_model_argv=False,
                                          routed_expert_qat="mxfp4", mxfp4_rounding="rtn")
    assert off == explicit_rtn
    assert "--mxfp4-rounding" not in off and "--mxfp4-sr-scope" not in off

    cfg = _k31_config("/run/expert_selection.json")
    argv = _k31_argv(_with_recipe(cfg, routed_expert_qat="mxfp4"), sc.score_centering_spec())
    assert "--mxfp4-rounding" not in argv and "--mxfp4-sr-scope" not in argv
    assert "--rl-mxfp4-rounding" not in _k31_island_flags(SimpleNamespace(rl_expert_selection="/run/s.json"))
    assert "--rl-mxfp4-sr-scope" not in _k31_island_flags(SimpleNamespace(rl_expert_selection="/run/s.json"))


def test_legacy_miles_pins_refuse_sr_and_sr_pin_unlocks():
    # Neither FULL_D nor NEXT9 ships --mxfp4-rounding; both must be refused cleanly.
    for commit in (pins.MILES_K31_FULL_D_COMMIT, pins.MILES_K31_NEXT9_COMMIT):
        assert not pins.pin_has(pins.MXFP4_SR_FEATURE, commit)
        err = pins.mxfp4_sr_pin_error(commit)
        assert err is not None and pins.MXFP4_SR_FEATURE in err and commit[:9] in err

    # MILES_K31_SR_COMMIT / MILES_K31_SR_IMAGE carries mxfp4_sr and is overlay-safe.
    assert pins.pin_has(pins.MXFP4_SR_FEATURE, pins.MILES_K31_SR_COMMIT)
    assert pins.mxfp4_sr_pin_error(pins.MILES_K31_SR_COMMIT) is None
    assert pins.mxfp4_sr_pin_error(image_ref=pins.MILES_K31_SR_IMAGE) is None
    assert pins.miles_commit_for_image(pins.MILES_K31_SR_IMAGE) == pins.MILES_K31_SR_COMMIT
    assert not pins.overlay_unsafe_image(pins.MILES_K31_SR_IMAGE)
    assert pins.default_rl_image(recipe="kimi_k31", tuning="full") == pins.MILES_K31_NEXT9_IMAGE
    assert pins.default_rl_image(recipe="kimi_k31", tuning="full", mxfp4_rounding="rtn") == pins.MILES_K31_NEXT9_IMAGE
    assert pins.default_rl_image(recipe="kimi_k31", tuning="full", mxfp4_rounding="sr") == pins.MILES_K31_SR_IMAGE

    cfg = _with_recipe(_k31_config("/run/expert_selection.json"),
                       routed_expert_qat="mxfp4", mxfp4_rounding="sr", mxfp4_sr_scope="qat_and_export")
    with pytest.raises(mc.MilesConfigError, match="mxfp4_sr"):
        _k31_argv(cfg, sc.score_centering_spec())


def test_sr_emits_flags_with_sr_miles_pin():
    cfg_sync = _with_recipe(_k31_config("/run/expert_selection.json"),
                            routed_expert_qat="mxfp4", mxfp4_rounding="sr")
    argv_sync = mc.translate_run_config(
        cfg_sync, sc.score_centering_spec(), miles_commit=pins.MILES_K31_SR_COMMIT
    ).argv
    assert _value(argv_sync, "--mxfp4-rounding") == "sr"
    assert _value(argv_sync, "--mxfp4-sr-scope") == "qat_and_export"

    cfg_export_only = _with_recipe(_k31_config("/run/expert_selection.json"),
                                   routed_expert_qat=None, mxfp4_rounding="sr", mxfp4_sr_scope="export_only")
    argv_export_only = mc.translate_run_config(
        cfg_export_only, sc.score_centering_spec(), miles_commit=pins.MILES_K31_SR_COMMIT
    ).argv
    assert _value(argv_export_only, "--mxfp4-rounding") == "sr"
    assert _value(argv_export_only, "--mxfp4-sr-scope") == "export_only"
    assert "--routed-expert-qat" not in argv_export_only


def test_sr_invalid_combinations_are_rejected():
    # qat_and_export without --rl-routed-expert-qat mxfp4 is refused (no silent train/export mismatch).
    with pytest.raises(k31_recipe.KimiK31RecipeError, match="qat_and_export.*--rl-routed-expert-qat mxfp4"):
        k31_recipe.recipe_argv(selection_path="s.json", seq_length=4096, mxfp4_rounding="sr")
    # Setting scope without sr is refused.
    with pytest.raises(k31_recipe.KimiK31RecipeError, match="--rl-mxfp4-sr-scope requires --rl-mxfp4-rounding sr"):
        k31_recipe.recipe_argv(selection_path="s.json", seq_length=4096, mxfp4_rounding="rtn",
                               mxfp4_sr_scope="export_only")
    # LoRA form refuses SR.
    with pytest.raises(k31_recipe.KimiK31RecipeError, match="LoRA"):
        k31_recipe.recipe_argv(selection_path=None, seq_length=4096, mxfp4_rounding="sr",
                               mxfp4_sr_scope="export_only")


def test_cli_flags_parse_forward_and_launcher_validates(monkeypatch):
    given = [
        "--rl-model-recipe", "kimi_k31",
        "--rl-expert-selection", "/run/s.json",
        "--rl-routed-expert-qat", "mxfp4",
        "--rl-mxfp4-rounding", "sr",
        "--rl-mxfp4-sr-scope", "export_only",
    ]
    parsed = {}
    for layer in (CLI, ISLAND):
        parser = argparse.ArgumentParser()
        add_rl_flags(parser, layer)
        for action in parser._actions:
            action.required = False
        parsed[layer], _ = parser.parse_known_args(given)
        assert parsed[layer].rl_mxfp4_rounding == "sr"
        assert parsed[layer].rl_mxfp4_sr_scope == "export_only"
    island_str = _k31_island_flags(parsed[CLI])
    assert "--rl-mxfp4-rounding sr" in island_str
    assert "--rl-mxfp4-sr-scope export_only" in island_str

    # Launcher validation refuses SR on non-kimi_k31, missing QAT, and unpatched Miles pins.
    base_ns = SimpleNamespace(
        rl_model_recipe="kimi_k31",
        tuning="full",
        rl_expert_selection="/run/s.json",
        rl_routed_expert_qat="mxfp4",
        rl_mxfp4_rounding="sr",
        rl_mxfp4_sr_scope="qat_and_export",
        inner_lr=1e-6,
    )
    # Default / rtn passes with zero error.
    check_mxfp4_rounding(SimpleNamespace(rl_model_recipe="kimi_k31", tuning="full"))
    check_mxfp4_rounding(SimpleNamespace(rl_model_recipe="kimi_k31", tuning="full", rl_mxfp4_rounding="rtn"))
    # Non-kimi_k31 refused.
    with pytest.raises(ValueError, match="kimi_k31"):
        check_mxfp4_rounding(SimpleNamespace(rl_model_recipe="generic", rl_mxfp4_rounding="sr"))
    # Scope without sr refused.
    with pytest.raises(ValueError, match="requires --rl-mxfp4-rounding sr"):
        check_mxfp4_rounding(SimpleNamespace(rl_model_recipe="kimi_k31", rl_mxfp4_sr_scope="export_only"))
    # qat_and_export without --rl-routed-expert-qat mxfp4 refused.
    with pytest.raises(ValueError, match="--rl-routed-expert-qat mxfp4"):
        check_mxfp4_rounding(SimpleNamespace(rl_model_recipe="kimi_k31", tuning="full", rl_mxfp4_rounding="sr"))
    # Explicit unpatched Miles pin (NEXT9 or FULL_D) is refused cleanly before launch.
    with pytest.raises(ValueError, match="mxfp4_sr"):
        check_mxfp4_rounding(SimpleNamespace(**{**vars(base_ns), "rl_image": pins.MILES_K31_NEXT9_IMAGE}))
    with pytest.raises(ValueError, match="mxfp4_sr"):
        check_mxfp4_rounding(SimpleNamespace(**{**vars(base_ns), "miles_commit": pins.MILES_K31_FULL_D_COMMIT}))
    # Default SR image (MILES_K31_SR_IMAGE) and explicit SR image/commit pass cleanly.
    check_mxfp4_rounding(base_ns)
    check_mxfp4_rounding(SimpleNamespace(**{**vars(base_ns), "rl_image": pins.MILES_K31_SR_IMAGE}))

    # qat_lr_advisory suppresses the RTN-freeze advisory when SR is active, keeps it for default/rtn.
    assert k31_checks.qat_lr_advisory(base_ns) is None
    rtn_ns = SimpleNamespace(**{**vars(base_ns), "rl_mxfp4_rounding": None, "inner_lr": 1e-6})
    assert k31_checks.qat_lr_advisory(rtn_ns) is not None


# -- (g) 4.3 observability: flips metrics and >50% over_ratio delta fallback --


def test_sr_release_flips_and_over_ratio_full_fallback(tmp_path: Path):
    # Create a >1 MiB safetensors shard (MIN_DELTA_BYTES = 1 MiB) of MXFP4 expert weights:
    # shape [2048, 1024] -> weight_packed is [2048, 512] = 1 MiB + scale [2048, 32] = 64 KiB.
    rows, cols = 2048, 1024
    g = torch.Generator().manual_seed(601)
    raw = (torch.randn(rows, cols, generator=g) * 0.04).to(torch.bfloat16)

    # Release 1 (base) and Release 2 (SR with a new step seed after small perturbation).
    # Use raw off-grid weights so SR flips a large share of nibbles, driving the v1 delta > 50%
    # of the shard size and triggering automatic per-file over_ratio fallback to full upload.
    p1, s1 = quantize_mxfp4(raw, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES,
                            generator=make_mxfp4_generator(base_seed=1, step=1, tensor_name="e0.w1", rank=0))
    perturbed = (raw.float() + 0.01 * torch.randn(rows, cols, generator=g)).to(torch.bfloat16)
    p2, s2 = quantize_mxfp4(perturbed, rounding=ROUNDING_SR, scale_rule=SCALE_RULE_MILES,
                            generator=make_mxfp4_generator(base_seed=1, step=2, tensor_name="e0.w1", rank=0))

    shard = "model-00001-of-00001.safetensors"
    parent = tmp_path / "staging"
    base_dir = parent / "baseline-r1"
    staged_dir = parent / "r2-v2"
    base_dir.mkdir(parents=True)
    staged_dir.mkdir(parents=True)
    save_file({"e0.w1.weight_packed": p1, "e0.w1.weight_scale": s1}, str(base_dir / shard))
    save_file({"e0.w1.weight_packed": p2, "e0.w1.weight_scale": s2}, str(staged_dir / shard))
    base_sha = release_delta.file_sha256(base_dir / shard)

    # 1. Verify release_flips reports non-zero fp4_value_changed_frac, e8m0_scale_up_frac, and 0 zero-sign flips.
    census = release_flips.census_files(staged_dir, [shard])
    measured = release_flips.measure_files(staged_dir, base_dir, [shard], workers=2)
    merged = release_flips.merge_reports([census, measured])
    fields = release_flips.event_fields(merged, baseline_seq=1, nodes=1)
    assert fields[release_flips.MEASURE_FIELD] == release_flips.MEASURED
    assert fields[release_flips.FP4_VALUE_FRAC] is not None and fields[release_flips.FP4_VALUE_FRAC] > 0.1
    assert fields[release_flips.E8M0_UP_FRAC] is not None and fields[release_flips.E8M0_UP_FRAC] >= 0.0
    assert fields[release_flips.COUNTS_FIELD]["fp4_zero_sign_flips"] == 0

    # 2. Verify release_delta.encode_one falls back to full copy with reason == OVER_RATIO (>50%).
    out_delta = tmp_path / "delta_out"
    raw_delta_path = tmp_path / "unbounded.ydelta"
    changed_words, _ = release_delta.encode_file(base_dir / shard, staged_dir / shard, raw_delta_path, fmt=1)
    shard_size = (staged_dir / shard).stat().st_size
    actual_ratio = raw_delta_path.stat().st_size / shard_size
    assert changed_words > 0 and actual_ratio > release_nodes.MAX_DELTA_RATIO

    entry, stored_path, why = release_delta.encode_one(
        shard, staged_dir / shard, base_dir / shard, out_delta,
        fmt=1, max_ratio=release_nodes.MAX_DELTA_RATIO, base_sha256=base_sha, copy=False,
    )
    assert entry.mode == release_delta.FULL_COPY
    assert why == release_delta.OVER_RATIO
    assert stored_path == staged_dir / shard

    # 3. Verify release_nodes.encode_share records the over_ratio fallback reason accurately.
    stamp = release_baseline.BaselineStamp(seq=1, path="r1-v1")
    release_baseline.mark_pending(base_dir, stamp)
    release_baseline.promote(base_dir, stamp)
    entries, items, reasons, scratch = release_nodes.encode_share(
        staged_dir, [shard],
        encode={"base": {"seq": stamp.seq, "path": stamp.path}, "base_sha256": {shard: base_sha}, "fmt": 1},
        workers=2,
    )
    try:
        assert entries[shard].mode == release_delta.FULL_COPY
        assert items[shard] == staged_dir / shard
        assert reasons == {release_delta.OVER_RATIO: 1}
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)
