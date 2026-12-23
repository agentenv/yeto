"""Parity and guardrail tests for Miles generic upstream passthrough & homogeneous thin path.

Covers OpenSpec ``miles-upstream-overlay-and-probing`` Tasks 3.1, 3.2, 3.3:
- Single-definition registration of ``--rl-miles-upstream-passthrough``,
  ``--rl-miles-passthrough-argv``, ``--rl-homogeneous-thin-path``, and
  ``--rl-miles-verify-mode`` (with unknown-flag rejection across CLI & island parsers);
- Upstream-native models (``Qwen4-35B-A3B``, official ``Kimi-K3.1``, ``DeepSeek-V4.1``)
  accepted on ``RECIPE_GENERIC`` under passthrough without closed recipe enums;
- Unknown recipes rejected strictly when passthrough is NOT enabled;
- Homogeneous thin-path translation for ``2T3R`` and ``1T4R`` with native weight
  transfer modes (``p2p``, ``broadcast_packed``, ``gpu-delta``, ``disk-delta``)
  without requiring a cross-cloud release store;
- Unconditional rejection of ``FAULT_TOLERANCE_FLAGS`` and loud conflict errors
  for ``ADAPTER_OWNED_FLAGS`` (no silent overwrite);
- Exact zero-diff argv parity against reference pure upstream Miles
  ``Qwen4-35B-A3B`` 262k ``2T3R`` and ``1T4R`` B200 commands;
- Validation of ``examples/own-cluster/run.b200-qwen4-35b-262k-upstream.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_own_cluster_templates import kit  # noqa: F401 - reuse own-cluster dry-run fixture
from yeto import cli
from yeto.rl.adapters.miles import config as mc
from yeto.rl.adapters.miles import island_entry
from yeto.rl.adapters.verl import run_flags as verl_flags
from yeto.rl.engine import run_config as rc
from yeto.rl.engine import run_flags
from yeto.rl.engine.algorithm import AlgorithmSpec

REPO = Path(__file__).resolve().parents[2]
EXAMPLE_JSON = REPO / "examples" / "own-cluster" / "run.b200-qwen4-35b-262k-upstream.json"


# ---------------------------------------------------------------------------
# Reference pure upstream Miles Qwen4-35B-A3B 262k B200 commands
# ---------------------------------------------------------------------------


def _qwen4_35b_a3b_provider() -> SimpleNamespace:
    """Upstream Qwen4-35B-A3B (35B MoE, 3B active, GDN hybrid, 262k context) provider."""
    return SimpleNamespace(
        hidden_size=2048,
        num_attention_heads=16,
        num_query_groups=2,
        kv_channels=256,
        num_layers=40,
        ffn_hidden_size=6144,
        max_position_embeddings=262144,
        vocab_size=248320,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        position_embedding_type="rope",
        rotary_base=10000000,
        rotary_percent=0.25,
        gated_linear_unit=True,
        share_embeddings_and_output_weights=False,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        multi_latent_attention=False,
        # Upstream hybrid GDN attention; passthrough MUST NOT hijack into legacy qwen3_5!
        experimental_attention_variant="gated_delta_net",
        num_moe_experts=256,
        moe_ffn_hidden_size=512,
        moe_router_topk=8,
        moe_layer_freq=1,
        moe_shared_expert_intermediate_size=512,
    )


def _reference_pure_upstream_miles_qwen4_b200_argv(
    *,
    actor_num_nodes: int,
    rollout_num_gpus: int,
    transfer_mode: str,
    hf_checkpoint: str = "/models/Qwen4-35B-A3B",
    prompt_data: str = "/data/prompts.jsonl",
) -> tuple[str, ...]:
    """Reference pure upstream radixark/miles v0.2.1+ launch command for
    Qwen4-35B-A3B 262k on 5 x 8xB200 (2T3R or 1T4R, zero Yeto-only wrappers)."""
    return (
        "train.py",
        "--train-backend", "megatron",
        "--hf-checkpoint", hf_checkpoint,
        "--ref-load", hf_checkpoint,
        "--megatron-to-hf-mode", "bridge",
        "--model-name", "qwen4_35b_a3b",
        "--attention-dropout", "0.0",
        "--hidden-dropout", "0.0",
        "--num-layers", "40",
        "--hidden-size", "2048",
        "--num-attention-heads", "16",
        "--num-query-groups", "2",
        "--kv-channels", "256",
        "--ffn-hidden-size", "6144",
        "--max-position-embeddings", "262144",
        "--seq-length", "262144",
        "--normalization", "RMSNorm",
        "--norm-epsilon", "1e-06",
        "--position-embedding-type", "rope",
        "--rotary-base", "10000000",
        "--rotary-percent", "0.25",
        "--vocab-size", "248320",
        "--actor-num-nodes", str(actor_num_nodes),
        "--actor-num-gpus-per-node", "8",
        "--num-gpus-per-node", "8",
        "--rollout-num-gpus-per-engine", "8",
        "--rollout-num-gpus", str(rollout_num_gpus),
        "--update-weight-transfer-mode", transfer_mode,
        "--no-offload-train",
        "--sglang-mem-fraction-static", "0.85",
        "--tensor-model-parallel-size", "4",
        "--pipeline-model-parallel-size", "1",
        "--context-parallel-size", "2",
        "--expert-model-parallel-size", "8",
        "--expert-tensor-parallel-size", "1",
        "--prompt-data", prompt_data,
        "--input-key", "messages",
        "--label-key", "label",
        "--metadata-key", "metadata",
        "--rollout-seed", "42",
        "--num-rollout", "100",
        "--rollout-batch-size", "16",
        "--n-samples-per-prompt", "8",
        "--over-sampling-batch-size", "16",
        "--num-steps-per-rollout", "1",
        "--global-batch-size", "128",
        "--balance-data",
        "--max-seq-len", "262144",
        "--rollout-max-response-len", "262144",
        "--custom-rm-path", "yeto.rl.gsm8k_reward.score",
        "--advantage-estimator", "grpo",
        "--lr", "1e-06",
        "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32",
        "--attention-backend", "flash",
        "--bf16",
        "--no-load-optim",
        "--no-load-rng",
        "--no-save-optim",
        "--no-save-rng",
        "--finetune",
        "--seed", "42",
        "--pin-rollout-manager-to-head",
        "--lr-decay-style", "constant",
        "--lr-decay-iters", "100",
        "--lr-warmup-iters", "0",
        "--min-lr", "0",
        "--adam-eps", "1e-07",
        "--apply-chat-template",
        "--sequence-parallel",
        "--distributed-timeout-minutes", "60",
        "--recompute-granularity", "full",
        "--recompute-method", "uniform",
        "--recompute-num-layers", "1",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu", "131072",
        "--log-probs-chunk-size", "16384",
        "--sglang-tp-size", "8",
        "--sglang-dp-size", "1",
        "--sglang-ep-size", "8",
        "--sglang-attention-backend", "fa3",
        "--sglang-chunked-prefill-size", "32768",
        "--group-query-attention",
        "--swiglu",
        "--untie-embeddings-and-output-weights",
        "--disable-bias-linear",
        "--qk-layernorm",
        "--num-experts", "256",
        "--moe-ffn-hidden-size", "512",
        "--moe-router-topk", "8",
        "--moe-layer-freq", "1",
        "--moe-shared-expert-intermediate-size", "512",
        "--qkv-format", "thd",
        "--attention-output-gate",
        "--apply-layernorm-1p",
        "--moe-token-dispatcher-type", "flex",
        "--moe-flex-dispatcher-backend", "deepep",
        "--moe-permute-fusion",
        "--moe-router-dtype", "fp32",
        "--moe-router-load-balancing-type", "none",
        "--cross-entropy-loss-fusion",
        "--micro-batch-size", "1",
        "--update-weight-buffer-size", "536870912",
    )


def _qwen4_b200_learner_args(
    *,
    actor_num_nodes: int = 2,
    rollout_num_gpus: int = 24,
    transfer_mode: str = "gpu-delta",
    extra_passthrough: tuple[str, ...] = (),
    **overrides,
) -> argparse.Namespace:
    passthrough_entries = [
        "--model-name qwen4_35b_a3b --qkv-format thd --attention-output-gate --apply-layernorm-1p",
        (
            "--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep "
            "--moe-permute-fusion --moe-router-dtype fp32 --moe-router-load-balancing-type none "
            "--cross-entropy-loss-fusion --micro-batch-size 1"
        ),
        f"--update-weight-transfer-mode {transfer_mode} --update-weight-buffer-size 536870912",
        *extra_passthrough,
    ]
    base = dict(
        model="Qwen/Qwen4-35B-A3B",
        model_revision="a" * 40,
        parameter_mode="full",
        rl_model_recipe="generic",
        rl_miles_upstream_passthrough=True,
        rl_homogeneous_thin_path=True,
        rl_miles_verify_mode="upstream_probed",
        rl_miles_passthrough_argv=passthrough_entries,
        rl_placement="fixed-partition",
        rl_single_island_no_sync=True,
        rl_sample_role="both",
        actor_num_nodes=actor_num_nodes,
        actor_num_gpus_per_node=8,
        rl_island_gpus_per_node=8,
        rollout_num_gpus=rollout_num_gpus,
        rollout_num_gpus_per_engine=8,
        tensor_parallel=4,
        pipeline_parallel=1,
        context_parallel=2,
        expert_parallel=8,
        rl_training_attention_backend="flash",
        sglang_deterministic_inference=False,
        sglang_mem_fraction_static=0.85,
        sglang_tp_size=8,
        sglang_dp_size=1,
        sglang_ep_size=8,
        sglang_attention_backend="fa3",
        sglang_chunked_prefill_size=32768,
        inner_lr=1e-6,
        rl_lr_schedule="constant",
        rl_adam_eps=1e-7,
        groups_per_round=16,
        samples_per_group=8,
        over_sampling_batch_size=16,
        optimizer_steps=1,
        rollout_max_response_len=262144,
        seq_len=262144,
        global_rounds=100,
        rl_activation_recompute=True,
        rl_max_tokens_per_gpu=131072,
        rl_log_probs_chunk_size=16384,
        rl_gradient_accumulation_fusion=True,
        rl_distributed_timeout_minutes=60,
        lora_r=16,
        lora_targets="attention",
        seed=42,
        learner_id=0,
        reward_function="yeto.rl.gsm8k_reward:score",
        custom_generate_function_path=None,
        use_session_server=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _parsed_ns_for(launch: mc.MilesLaunchArgs) -> SimpleNamespace:
    """Simulated parsed Miles namespace matching ``launch.placement`` for validate_parsed_args."""
    p = launch.placement
    return SimpleNamespace(
        indep_dp=False,
        use_fault_tolerance=False,
        ft_components=[],
        api_server_port=None,
        mini_ft_controller_enable=False,
        enable_witness=False,
        fully_async=False,
        colocate=p.kind == "colocated",
        actor_num_nodes=p.trainer_shape()[0],
        actor_num_gpus_per_node=p.trainer_shape()[1],
        rollout_num_gpus=p.rollout_gpus,
        rollout_num_gpus_per_engine=p.gpus_per_engine,
        debug_rollout_only=False,
        debug_train_only=p.trainer_only,
        rollout_external=False,
        eval_num_gpus=0,
        use_session_server=False,
        partial_rollout=False,
        yeto_placement_map=p.placement_map_arg,
    )


# ---------------------------------------------------------------------------
# Task 3.1: Flag registration & trainer-backend-contract compliance
# ---------------------------------------------------------------------------


def test_passthrough_flags_defined_once_across_all_parsers():
    expected = {
        "--rl-miles-upstream-passthrough": ("rl_miles_upstream_passthrough", False),
        "--rl-miles-passthrough-argv": ("rl_miles_passthrough_argv", None),
        "--rl-homogeneous-thin-path": ("rl_homogeneous_thin_path", False),
        "--rl-miles-verify-mode": ("rl_miles_verify_mode", "pin_locked"),
    }
    all_flags = run_flags.rl_flags()
    for opt, (dest, default) in expected.items():
        matches = [f for f in all_flags if f.option == opt]
        assert len(matches) == 1, f"{opt} must be defined exactly once"
        assert matches[0].dest == dest
        assert run_flags.rl_option(dest, run_flags.CLI) == opt
        assert run_flags.rl_option(dest, run_flags.ISLAND) == opt

    launch_parser = cli.build_parser()._subparsers._group_actions[0].choices["launch"]
    island_parser = island_entry.build_parser()
    verl_parser = verl_flags.build_parser()

    cli_ns = launch_parser.parse_args(["--model", "Qwen/Qwen4-35B-A3B", "--data", "d.jsonl"])
    for _opt, (dest, default) in expected.items():
        assert getattr(cli_ns, dest) == default

    cli_enabled = launch_parser.parse_args([
        "--model", "Qwen/Qwen4-35B-A3B",
        "--data", "d.jsonl",
        "--rl-miles-upstream-passthrough",
        "--rl-homogeneous-thin-path",
        "--rl-miles-verify-mode", "upstream_probed",
        "--rl-miles-passthrough-argv", "--model-name qwen4_35b_a3b",
        "--rl-miles-passthrough-argv", "--update-weight-transfer-mode gpu-delta",
    ])
    assert cli_enabled.rl_miles_upstream_passthrough is True
    assert cli_enabled.rl_homogeneous_thin_path is True
    assert cli_enabled.rl_miles_verify_mode == "upstream_probed"
    assert cli_enabled.rl_miles_passthrough_argv == [
        "--model-name qwen4_35b_a3b",
        "--update-weight-transfer-mode gpu-delta",
    ]

    # Island parser (Miles) and verl parser both know these flags and reject typos.
    for parser in (launch_parser, island_parser, verl_parser):
        opts = {o for a in parser._actions for o in a.option_strings}
        assert set(expected) <= opts

    with pytest.raises(SystemExit) as exc:
        launch_parser.parse_args(["--model", "m", "--data", "d", "--rl-miles-verify-mode", "invalid"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        launch_parser.parse_args(["--model", "m", "--data", "d", "--rl-miles-upstream-passthru"])
    assert exc.value.code == 2

    # Neutral schema keeps zero backend tokens.
    neutral_src = (REPO / "yeto/rl/engine/run_flags.py").read_text(encoding="utf-8")
    assert re.findall(r"miles|sglang|megatron", neutral_src, re.IGNORECASE) == []


# ---------------------------------------------------------------------------
# Task 3.1: Generic passthrough accepts upstream-native models; strict otherwise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_id, upstream_name, extra_provider",
    [
        ("Qwen/Qwen4-35B-A3B", "qwen4_35b_a3b", {}),
        (
            "moonshotai/Kimi-K3.1-Pro",
            "kimi_k31",
            {
                "multi_latent_attention": True,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_head_dim": 128,
                "qk_pos_emb_head_dim": 64,
                "v_head_dim": 128,
            },
        ),
        (
            "deepseek-ai/DeepSeek-V4.1",
            "deepseek_v41",
            {
                "multi_latent_attention": True,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_head_dim": 128,
                "qk_pos_emb_head_dim": 64,
                "v_head_dim": 128,
            },
        ),
    ],
)
def test_passthrough_on_generic_accepts_upstream_native_models_without_closed_enums(
    model_id: str, upstream_name: str, extra_provider: dict
):
    provider = SimpleNamespace(**{**vars(_qwen4_35b_a3b_provider()), **extra_provider})
    args = _qwen4_b200_learner_args(
        model=model_id,
        rl_miles_passthrough_argv=[
            f"--model-name {upstream_name}",
            "--update-weight-transfer-mode gpu-delta",
        ],
    )
    cfg = rc.resolve_rl_run_config(
        args,
        model_path=f"/models/{upstream_name}",
        prompt_path="/data/prompts.jsonl",
        provider=provider,
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    assert cfg.model_recipe.name == rc.RECIPE_GENERIC
    assert cfg.model_recipe.gdn.gated_delta_net is False
    assert cfg.upstream_passthrough.enabled is True
    assert cfg.upstream_passthrough.homogeneous_thin_path is True
    assert cfg.upstream_passthrough.verify_mode == "upstream_probed"
    assert cfg.sample_buffer is None

    launch = mc.translate_run_config(cfg, AlgorithmSpec())
    argv = list(launch.argv)
    assert argv[argv.index("--model-name") + 1] == upstream_name
    assert argv[argv.index("--update-weight-transfer-mode") + 1] == "gpu-delta"
    assert "--qkv-format" not in argv  # not forced to legacy qwen3_5 bshd
    mc.validate_parsed_args(_parsed_ns_for(launch), launch, num_cells=lambda _a: 1)


def test_unknown_recipe_rejected_when_passthrough_disabled():
    args = _qwen4_b200_learner_args(
        rl_model_recipe="qwen4_35b_a3b",
        rl_miles_upstream_passthrough=False,
        rl_homogeneous_thin_path=False,
        rl_miles_passthrough_argv=None,
    )
    with pytest.raises(ValueError, match="unknown --rl-model-recipe 'qwen4_35b_a3b'"):
        rc.resolve_rl_run_config(
            args,
            model_path="/models/Qwen4-35B-A3B",
            prompt_path="/data/prompts.jsonl",
            provider=_qwen4_35b_a3b_provider(),
            target_modules=[],
            yeto_policy_sync=False,
            verify_ref_load=False,
        )

    # Also rejected directly at Miles LEAF_POLICY when RLRunConfig carries an unknown recipe.
    valid_args = _qwen4_b200_learner_args()
    cfg = rc.resolve_rl_run_config(
        valid_args,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    bad_cfg = dataclasses.replace(
        cfg,
        model_recipe=dataclasses.replace(cfg.model_recipe, name="unknown_upstream_recipe"),
        upstream_passthrough=rc.UpstreamPassthroughConfig(),
    )
    with pytest.raises(mc.UnmappedConfigError, match="unknown model recipe 'unknown_upstream_recipe'"):
        mc.translate_run_config(bad_cfg, AlgorithmSpec())


def test_passthrough_requires_generic_recipe_and_opt_in_flag():
    # Closed recipe + passthrough is rejected loudly.
    args = _qwen4_b200_learner_args(rl_model_recipe="kimi_k31")
    with pytest.raises(ValueError, match="requires --rl-model-recipe generic"):
        rc.resolve_rl_run_config(
            args,
            model_path="/models/kimi",
            prompt_path="/data/prompts.jsonl",
            provider=_qwen4_35b_a3b_provider(),
            target_modules=[],
            yeto_policy_sync=False,
            verify_ref_load=False,
        )

    # Passthrough argv without enabling passthrough is rejected.
    with pytest.raises(ValueError, match="--rl-miles-passthrough-argv requires --rl-miles-upstream-passthrough"):
        rc.resolve_upstream_passthrough(
            SimpleNamespace(
                rl_miles_upstream_passthrough=False,
                rl_miles_passthrough_argv=["--micro-batch-size 1"],
            )
        )

    # Homogeneous thin path without enabling passthrough is rejected.
    with pytest.raises(ValueError, match="--rl-homogeneous-thin-path requires --rl-miles-upstream-passthrough"):
        rc.resolve_upstream_passthrough(
            SimpleNamespace(
                rl_miles_upstream_passthrough=False,
                rl_homogeneous_thin_path=True,
            )
        )


# ---------------------------------------------------------------------------
# Task 3.2 & 3.3: Zero-diff parity for 2T3R and 1T4R B200 Qwen4-35B-A3B 262k
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label, actor_num_nodes, rollout_num_gpus, transfer_mode",
    [
        ("2T3R-gpu-delta", 2, 24, "gpu-delta"),
        ("1T4R-broadcast_packed", 1, 32, "broadcast_packed"),
        ("2T3R-p2p", 2, 24, "p2p"),
        ("1T4R-disk-delta", 1, 32, "disk-delta"),
    ],
)
def test_zero_diff_parity_against_pure_upstream_miles_qwen4_35b_262k_b200(
    label: str, actor_num_nodes: int, rollout_num_gpus: int, transfer_mode: str
):
    args = _qwen4_b200_learner_args(
        actor_num_nodes=actor_num_nodes,
        rollout_num_gpus=rollout_num_gpus,
        transfer_mode=transfer_mode,
    )
    cfg = rc.resolve_rl_run_config(
        args,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    assert cfg.sample_buffer is None  # no cross-cloud release store required
    assert cfg.parallel.visible_gpus_per_node == 8
    assert cfg.parallel.dedicated_rollout_gpus == rollout_num_gpus

    launch = mc.translate_run_config(cfg, AlgorithmSpec())
    # Yeto observation hooks and safety guarantees stay active on the real launch argv.
    assert set(mc.YETO_OBSERVATION_HOOK_FLAGS) <= set(launch.argv)
    assert not (set(launch.argv) & mc.FAULT_TOLERANCE_FLAGS)
    assert launch.placement.kind == "fixed-partition"
    assert launch.placement.trainer_shape() == (actor_num_nodes, 8)
    assert launch.placement.rollout_gpus == rollout_num_gpus
    assert launch.placement.total_gpus == 40
    mc.validate_parsed_args(_parsed_ns_for(launch), launch, num_cells=lambda _a: 1)

    # Zero diff on every training/Megatron/SGLang/placement/weight-sync flag vs pure upstream Miles!
    yeto_core = mc.strip_yeto_observation_hooks(launch.argv)
    reference = _reference_pure_upstream_miles_qwen4_b200_argv(
        actor_num_nodes=actor_num_nodes,
        rollout_num_gpus=rollout_num_gpus,
        transfer_mode=transfer_mode,
    )
    assert yeto_core[0] == reference[0] == "train.py"
    yeto_map = mc.canonical_miles_flag_map(yeto_core)
    ref_map = mc.canonical_miles_flag_map(reference)
    assert yeto_map == ref_map, f"[{label}] diff vs pure upstream Miles reference"
    assert yeto_core == reference, f"[{label}] exact argv sequence diverged from pure upstream reference"


def test_homogeneous_thin_path_infers_node_width_for_multi_node_2t3r_and_1t4r():
    """Even when rl_island_gpus_per_node is omitted on 8-GPU nodes, 2T3R & 1T4R derive 8 GPUs/node."""
    for actor_nodes, rollout_gpus in ((2, 24), (1, 32)):
        args = _qwen4_b200_learner_args(
            actor_num_nodes=actor_nodes,
            rollout_num_gpus=rollout_gpus,
            rl_island_gpus_per_node=None,
        )
        cfg = rc.resolve_rl_run_config(
            args,
            model_path="/models/Qwen4-35B-A3B",
            prompt_path="/data/prompts.jsonl",
            provider=_qwen4_35b_a3b_provider(),
            target_modules=[],
            yeto_policy_sync=False,
            verify_ref_load=False,
        )
        assert cfg.parallel.visible_gpus_per_node == 8
        assert cfg.parallel.island_gpus_per_node == 8
        launch = mc.translate_run_config(cfg, AlgorithmSpec())
        assert launch.placement.trainer_shape() == (actor_nodes, 8)
        assert launch.placement.rollout_gpus == rollout_gpus


def test_homogeneous_thin_path_refuses_cross_cloud_sample_buffer_and_bad_transfer_mode():
    args = _qwen4_b200_learner_args(rl_sample_role="trainer", rl_resume_store="/tmp/store")
    with pytest.raises(ValueError, match="without a cross-cloud release store"):
        rc.resolve_rl_run_config(
            args,
            model_path="/models/Qwen4-35B-A3B",
            prompt_path="/data/prompts.jsonl",
            provider=_qwen4_35b_a3b_provider(),
            target_modules=[],
            yeto_policy_sync=False,
            verify_ref_load=False,
        )

    bad_mode_args = _qwen4_b200_learner_args(transfer_mode="unsupported-wire")
    cfg = rc.resolve_rl_run_config(
        bad_mode_args,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    with pytest.raises(mc.MilesConfigError, match="unsupported homogeneous thin-path --update-weight-transfer-mode"):
        mc.translate_run_config(cfg, AlgorithmSpec())


# ---------------------------------------------------------------------------
# Task 3.2: Guardrails — FT flags & ADAPTER_OWNED_FLAGS conflict rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ft_flag",
    [
        "--indep-dp",
        "--use-fault-tolerance",
        "--ft-components rollout",
        "--api-server-port 8080",
        "--api-server-port=8080",
        "--mini-ft-controller-enable",
        "--enable-witness",
        "--save-local-weight-checksum",
        "--delay-split-train-data-by-dp",
    ],
)
def test_fault_tolerance_flags_unconditionally_rejected_in_passthrough_mode(ft_flag: str):
    args = _qwen4_b200_learner_args(extra_passthrough=(ft_flag,))
    cfg = rc.resolve_rl_run_config(
        args,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    with pytest.raises(mc.FaultToleranceArgsError):
        mc.translate_run_config(cfg, AlgorithmSpec())


@pytest.mark.parametrize(
    "owned_flag",
    [
        "--colocate",
        "--actor-num-nodes 4",
        "--actor-num-gpus-per-node 4",
        "--rollout-num-gpus 8",
        "--rollout-num-gpus-per-engine 4",
        "--rollout-function-path pkg.custom.rollout",
        "--buffer-filter-path pkg.custom.filter",
        "--fully-async",
        "--debug-train-only",
        "--debug-rollout-only",
        "--advantage-estimator ppo",
        "--kl-coef 0.5",
        "--lr-decay-style cosine",
        "--custom-config-path /tmp/override.yaml",
        "--clip-grad 1.0",
    ],
)
def test_adapter_owned_flags_conflicts_fail_loudly_in_passthrough_mode(owned_flag: str):
    args = _qwen4_b200_learner_args(extra_passthrough=(owned_flag,))
    cfg = rc.resolve_rl_run_config(
        args,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    with pytest.raises(mc.MilesConfigError):
        mc.translate_run_config(cfg, AlgorithmSpec())


def test_weight_transfer_mode_rejected_without_homogeneous_thin_path_and_on_conflicts():
    # Without --rl-homogeneous-thin-path, --update-weight-transfer-mode stays adapter-owned.
    args = _qwen4_b200_learner_args(rl_homogeneous_thin_path=False)
    cfg = rc.resolve_rl_run_config(
        args,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    with pytest.raises(mc.MilesConfigError, match="--update-weight-transfer-mode"):
        mc.translate_run_config(cfg, AlgorithmSpec())

    # Conflicting duplicate --update-weight-transfer-mode fails loudly.
    dup_args = _qwen4_b200_learner_args(
        transfer_mode="gpu-delta",
        extra_passthrough=("--update-weight-transfer-mode broadcast_packed",),
    )
    dup_cfg = rc.resolve_rl_run_config(
        dup_args,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    with pytest.raises(mc.MilesConfigError, match="conflicting --update-weight-transfer-mode"):
        mc.translate_run_config(dup_cfg, AlgorithmSpec())

    # LoRA fixed-partition forces broadcast; requesting gpu-delta fails loudly.
    lora_args = _qwen4_b200_learner_args(
        parameter_mode="lora",
        actor_num_nodes=1,
        actor_num_gpus_per_node=8,
        rollout_num_gpus=8,
        transfer_mode="gpu-delta",
    )
    lora_cfg = rc.resolve_rl_run_config(
        lora_args,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    with pytest.raises(mc.MilesConfigError, match="conflicts with LoRA fixed partition"):
        mc.translate_run_config(lora_cfg, AlgorithmSpec())


@pytest.mark.parametrize(
    "conflicting_flag",
    [
        "--tensor-model-parallel-size 2",
        "--offload-train",
        "--sglang-mem-fraction-static 0.4",
        "--adam-eps 1e-8",
        "--no-gradient-accumulation-fusion",
    ],
)
def test_passthrough_conflicting_core_flags_fail_loudly_no_silent_overwrite(conflicting_flag: str):
    args = _qwen4_b200_learner_args(extra_passthrough=(conflicting_flag,))
    cfg = rc.resolve_rl_run_config(
        args,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    with pytest.raises(mc.MilesConfigError):
        mc.translate_run_config(cfg, AlgorithmSpec())


# ---------------------------------------------------------------------------
# Task 3.3: Example config validation
# ---------------------------------------------------------------------------


def test_b200_qwen4_35b_262k_upstream_example_config_is_valid_and_zero_diff():
    assert EXAMPLE_JSON.is_file()
    doc = json.loads(EXAMPLE_JSON.read_text(encoding="utf-8"))
    assert doc["topology_mode"] == "homogeneous_thin_path"
    assert "store" not in doc  # no cross-cloud release store required
    assert set(doc["homogeneous_profiles"]) == {"2T3R", "1T4R"}
    assert doc["trainer"]["usd_per_h"] == 0

    # Fill standard own-cluster template placeholders (compatible with test_own_cluster_templates.py).
    filled_text = EXAMPLE_JSON.read_text(encoding="utf-8")
    for key, val in (
        ("<run>", "b200-qwen4-run"),
        ("<model-revision>", "a" * 40),
        ("<prompts.jsonl>", "/data/prompts.jsonl"),
        ("<trainer-image>", "ghcr.io/radixark/miles-yeto-overlay@sha256:" + "1" * 64),
        ("<inventory.own-b200-5x8.yaml>", str(REPO / "examples/own-cluster/inventory.own-b200-5x8.yaml")),
    ):
        filled_text = filled_text.replace(key, val)
    assert "<" not in json.dumps(json.loads(filled_text)), "unexpected unfilled placeholder"

    filled = json.loads(filled_text)
    argv = filled["trainer"]["argv"]
    assert "--rl-checkpoint-store" not in argv
    assert not (set(argv) & mc.FAULT_TOLERANCE_FLAGS)

    # Parses cleanly through the real `yeto launch` CLI parser (unknown flags rejected).
    launch_parser = cli.build_parser()._subparsers._group_actions[0].choices["launch"]
    parsed = launch_parser.parse_args(argv)
    assert parsed.model == "Qwen/Qwen4-35B-A3B"
    assert parsed.rl_model_recipe == "generic"
    assert parsed.rl_miles_upstream_passthrough is True
    assert parsed.rl_homogeneous_thin_path is True
    assert parsed.rl_miles_verify_mode == "upstream_probed"
    assert parsed.rl_placement == "fixed-partition"
    assert parsed.rollout_num_gpus == 24
    assert parsed.rollout_num_gpus_per_engine == 8
    assert parsed.rl_single_island_no_sync is True

    # Translate the example's exact CLI values for 2T3R and 1T4R and assert zero diff vs reference!
    for profile_name, profile in filled["homogeneous_profiles"].items():
        passthrough = list(parsed.rl_miles_passthrough_argv)
        if profile_name == "1T4R":
            passthrough = [
                p.replace("gpu-delta", profile["weight_transfer_mode"]) for p in passthrough
            ]
        learner_ns = argparse.Namespace(
            **{
                **vars(parsed),
                "parameter_mode": parsed.tuning,
                "actor_num_nodes": profile["actor_num_nodes"],
                "actor_num_gpus_per_node": profile["actor_num_gpus_per_node"],
                "rl_island_gpus_per_node": 8,
                "rollout_num_gpus": profile["rollout_num_gpus"],
                "rollout_num_gpus_per_engine": profile["rollout_num_gpus_per_engine"],
                "groups_per_round": parsed.rollout_batch_size,
                "samples_per_group": parsed.n_samples_per_prompt,
                "optimizer_steps": parsed.rl_optimizer_steps,
                "global_rounds": parsed.total_steps,
                "learner_id": 0,
                "rl_miles_passthrough_argv": passthrough,
            }
        )
        cfg = rc.resolve_rl_run_config(
            learner_ns,
            model_path="/models/Qwen4-35B-A3B",
            prompt_path="/data/prompts.jsonl",
            provider=_qwen4_35b_a3b_provider(),
            target_modules=[],
            yeto_policy_sync=False,
            verify_ref_load=False,
        )
        launch = mc.translate_run_config(cfg, AlgorithmSpec())
        yeto_core = mc.strip_yeto_observation_hooks(launch.argv)
        ref = _reference_pure_upstream_miles_qwen4_b200_argv(
            actor_num_nodes=profile["actor_num_nodes"],
            rollout_num_gpus=profile["rollout_num_gpus"],
            transfer_mode=profile["weight_transfer_mode"],
        )
        assert mc.canonical_miles_flag_map(yeto_core) == mc.canonical_miles_flag_map(ref)
        assert yeto_core == ref


def _extract_plan_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"^\{$", text, re.M):
        try:
            doc, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(doc, dict) and "island_requests" in doc:
            return doc
    raise AssertionError(f"no launch dry-run plan JSON found in output:\n{text[-2000:]}")


def _parse_island_entry_from_command(learner_command: str) -> argparse.Namespace:
    line = next(
        (ln for ln in learner_command.splitlines() if "yeto.rl.adapters.miles.island_entry" in ln),
        "",
    )
    assert line, f"island_entry invocation missing from learner_command:\n{learner_command}"
    tokens = shlex.split(line)
    idx = tokens.index("yeto.rl.adapters.miles.island_entry")
    island_argv: list[str] = []
    for tok in tokens[idx + 1 :]:
        if tok in ("|", "||", "&&", ";") or tok.startswith(">") or tok == "2>&1":
            break
        island_argv.append("0" if tok == "$LEARNER_ID" else tok)
    return island_entry.parse_args(island_argv)


@pytest.mark.parametrize(
    "profile_name, rollout_gpus, actor_nodes, transfer_mode",
    [
        ("2T3R", 24, 2, "gpu-delta"),
        ("1T4R", 32, 1, "broadcast_packed"),
    ],
)
def test_example_launch_dry_run_end_to_end_round_trips_through_island_entry(
    kit, capsys, profile_name: str, rollout_gpus: int, actor_nodes: int, transfer_mode: str  # noqa: F811
):
    """End-to-end production path: `yeto launch <example trainer.argv> --dry-run` ->
    plan `learner_command` -> `island_entry.parse_args` -> `resolve_rl_run_config` ->
    `translate_run_config` -> zero-diff parity vs pure upstream Miles reference."""
    doc = json.loads(kit.files["run.b200-qwen4-35b-262k-upstream.json"].read_text(encoding="utf-8"))
    argv = list(doc["trainer"]["argv"])
    if profile_name == "1T4R":
        argv[argv.index("--rl-rollout-gpus") + 1] = str(rollout_gpus)
        argv = [tok.replace("gpu-delta", transfer_mode) for tok in argv]

    try:
        exit_code = int(cli.main(["launch", *argv, "--dry-run"]) or 0)
    except SystemExit as stop:
        exit_code = int(stop.code or 0)
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert exit_code == 0, combined[-3000:]

    plan = _extract_plan_json(combined)
    (island_req,) = plan["island_requests"]
    assert island_req["num_nodes"] == 5
    assert island_req["gpus_per_node"] == 8
    assert island_req["total_gpus"] == 40

    parsed = _parse_island_entry_from_command(island_req["learner_command"])
    assert parsed.rl_model_recipe == "generic"
    assert parsed.rl_miles_upstream_passthrough is True
    assert parsed.rl_homogeneous_thin_path is True
    assert parsed.rl_miles_verify_mode == "upstream_probed"
    assert parsed.actor_num_nodes == actor_nodes
    assert parsed.actor_num_gpus_per_node == 8
    assert parsed.rollout_num_gpus == rollout_gpus
    assert parsed.rl_island_gpus_per_node == 8
    assert parsed.rl_miles_passthrough_argv and any(
        f"--update-weight-transfer-mode {transfer_mode}" in entry
        for entry in parsed.rl_miles_passthrough_argv
    )

    cfg = rc.resolve_rl_run_config(
        parsed,
        model_path="/models/Qwen4-35B-A3B",
        prompt_path="/data/prompts.jsonl",
        provider=_qwen4_35b_a3b_provider(),
        target_modules=[],
        yeto_policy_sync=False,
        verify_ref_load=False,
    )
    launch = mc.translate_run_config(cfg, AlgorithmSpec())
    yeto_core = mc.strip_yeto_observation_hooks(launch.argv)
    ref = _reference_pure_upstream_miles_qwen4_b200_argv(
        actor_num_nodes=actor_nodes,
        rollout_num_gpus=rollout_gpus,
        transfer_mode=transfer_mode,
    )
    assert mc.canonical_miles_flag_map(yeto_core) == mc.canonical_miles_flag_map(ref)
    assert yeto_core == ref


def test_launcher_forwards_single_switch_passthrough_argv_without_argparse_error(kit, capsys):  # noqa: F811
    """A single-token switch entry like `--moe-permute-fusion` round-trips cleanly."""
    doc = json.loads(kit.files["run.b200-qwen4-35b-262k-upstream.json"].read_text(encoding="utf-8"))
    argv = [*doc["trainer"]["argv"], "--rl-miles-passthrough-argv=--manual-gc"]
    try:
        exit_code = int(cli.main(["launch", *argv, "--dry-run"]) or 0)
    except SystemExit as stop:
        exit_code = int(stop.code or 0)
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert exit_code == 0, combined[-3000:]
    plan = _extract_plan_json(combined)
    parsed = _parse_island_entry_from_command(plan["island_requests"][0]["learner_command"])
    assert "--manual-gc" in parsed.rl_miles_passthrough_argv

