"""Ports Miles argv of the DeepSeek-V4.1-Flash LoRA recipe.

Model arguments: Miles ``scripts/models/deepseek-v4.1.py`` (trainer image Miles
693d7cb74c); trainer flags: ``scripts/run_deepseek_v4_1.py`` (``--train-mode lora``).
The trainer runs Miles' own V4.1 implementation (``--dsv4-impl miles``, the
``get_dsv41_spec`` plugin spec, bshd or packed thd), reads the BF16 HF checkpoint through the
``deepseekv41`` mbridge converter (``--megatron-to-hf-mode raw``) and trains a
native LoRA adapter (``canonical_lora``; Miles
``lora/native/registry.py`` ``deepseek_v41``) on the attention projections
(``wq_a/wq_b/wkv/wo_a/wo_b``) and optionally the shared and routed experts.
The router (``--moe-router-freeze-gate``, ``--freeze-e-score-correction-bias``), the
compressor, the indexer and engram stay frozen. Full uniform recompute is always
on (the recipe's validated memory layout).

Only DeepSeek-V4.1-Flash geometry is accepted (5120 hidden, 64 heads, 384 routed
experts top-6, 129280 vocab); the layer count and the CSA compress ratios follow
the checkpoint (a cut-down smoke model passes fewer layers).
"""

from __future__ import annotations

from collections.abc import Sequence

from yeto.rl.adapters.miles.models.glm5_next import _flag_groups

MODEL_TYPE = "deepseek_v41"
MODEL_NAME = "deepseekv41"  # Miles --model-name (mbridge plugin)
MEGATRON_TO_HF_MODE = "raw"
SPEC = ("miles_plugins.models.deepseek_v4_1.deepseek_v4_1", "get_dsv41_spec")

NUM_LAYERS = 40
HIDDEN_SIZE = 5120
NUM_ATTENTION_HEADS = 64
NUM_EXPERTS = 384
TOPK = 6
VOCAB_SIZE = 129280
MOE_FFN_HIDDEN_SIZE = 2304
# Miles scripts/models/deepseek-v4.1.py COMPRESS_RATIOS (40 layers)
COMPRESS_RATIOS: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20

# yeto --lora-targets -> (Miles --target-modules groups)
TARGET_MODULES: dict[str, tuple[str, ...]] = {
    "attention": ("attn",),
    "auto": ("attn",),
    "attention-shared-expert": ("attn", "mlp"),
    "all-linear": ("attn", "mlp"),
}
SHARED_OUTER_FLAG = "--experts-shared-outer-loras"
EXCLUDE_MODULES = "*.ffn.experts.*"


class DeepseekV41RecipeError(ValueError):
    """The requested run violates a DeepSeek-V4.1 recipe constraint."""


def target_modules(lora_targets: str | None) -> tuple[str, ...]:
    try:
        return TARGET_MODULES[str(lora_targets)]
    except KeyError:
        raise DeepseekV41RecipeError(
            f"--lora-targets {lora_targets}: the deepseek_v41 recipe adapts attention "
            "(attention/auto), also the shared expert (attention-shared-expert), or both "
            "shared and routed experts (all-linear)") from None


def adapts_routed_experts(lora_targets: str | None) -> bool:
    return lora_targets == "all-linear"


def extra_lora_argv(lora_targets: str | None) -> tuple[str, ...]:
    if adapts_routed_experts(lora_targets):
        return (SHARED_OUTER_FLAG,)
    if lora_targets == "attention-shared-expert":
        return ("--exclude-modules", EXCLUDE_MODULES)
    return ()


def check_geometry(*, hidden_size: int, num_attention_heads: int, num_experts: int,
                   router_topk: int, vocab_size: int) -> None:
    got = {"hidden_size": hidden_size, "num_attention_heads": num_attention_heads,
           "num_experts": num_experts, "router_topk": router_topk, "vocab_size": vocab_size}
    want = {"hidden_size": HIDDEN_SIZE, "num_attention_heads": NUM_ATTENTION_HEADS,
            "num_experts": NUM_EXPERTS, "router_topk": TOPK, "vocab_size": VOCAB_SIZE}
    bad = {k: (got[k], want[k]) for k in want if int(got[k]) != want[k]}
    if bad:
        raise DeepseekV41RecipeError(
            "the deepseek_v41 recipe carries DeepSeek-V4.1-Flash model arguments; the checkpoint "
            "differs in " + ", ".join(f"{k}={g} (want {w})" for k, (g, w) in bad.items()))


def compress_ratios_for(num_layers: int, ratios: Sequence[int] | None = None) -> tuple[int, ...]:
    if ratios is not None:
        out = tuple(int(r) for r in ratios)
    elif int(num_layers) == NUM_LAYERS:
        out = COMPRESS_RATIOS
    else:
        out = COMPRESS_RATIOS[: int(num_layers)]
    if len(out) != int(num_layers):
        raise DeepseekV41RecipeError(f"{len(out)} compress ratios for {num_layers} layers")
    return out


def make_vocab_size_divisible_by(tensor_parallel: int) -> int:
    """Miles run_deepseek_v4_1.py: 64, or 256 // TP when 129280 is not a multiple of 64 * TP
    (TP8 -> 32)."""
    tp = int(tensor_parallel)
    return 256 // tp if VOCAB_SIZE % (64 * tp) else 64


def model_argv(*, num_layers: int = NUM_LAYERS, compress_ratios: Sequence[int] | None = None,
               tensor_parallel: int = 1) -> list[str]:
    """Miles ``scripts/models/deepseek-v4.1.py`` ``model_args`` for ``num_layers``."""
    layers = int(num_layers)
    if layers < 1:
        raise DeepseekV41RecipeError(f"num_layers {layers} must be positive")
    ratios = compress_ratios_for(layers, compress_ratios)
    return [
        "--disable-bias-linear",
        "--num-layers", str(layers),
        "--hidden-size", str(HIDDEN_SIZE),
        "--ffn-hidden-size", str(MOE_FFN_HIDDEN_SIZE),
        "--num-attention-heads", str(NUM_ATTENTION_HEADS),
        "--normalization", "RMSNorm",
        "--position-embedding-type", "rope",
        "--norm-epsilon", "1e-20",
        "--swiglu",
        "--untie-embeddings-and-output-weights",
        "--vocab-size", str(VOCAB_SIZE),
        "--make-vocab-size-divisible-by", str(make_vocab_size_divisible_by(tensor_parallel)),
        "--hidden-dropout", "0.0",
        "--attention-dropout", "0.0",
        "--multi-latent-attention",
        "--q-lora-rank", "1280",
        "--kv-lora-rank", "512",
        "--qk-head-dim", "512",
        "--qk-pos-emb-head-dim", "64",
        "--v-head-dim", "512",
        "--qk-layernorm",
        "--rotary-scaling-factor", "16",
        "--rotary-base", "10000",
        "--original-max-position-embeddings", "65536",
        "--beta-fast", "32",
        "--beta-slow", "1",
        "--attention-softmax-in-fp32",
        "--no-rope-fusion",
        "--num-experts", str(NUM_EXPERTS),
        "--moe-layer-freq", "[" + ",".join(["1"] * layers) + "]",
        "--moe-ffn-hidden-size", str(MOE_FFN_HIDDEN_SIZE),
        "--moe-router-topk", str(TOPK),
        "--moe-shared-expert-intermediate-size", str(MOE_FFN_HIDDEN_SIZE),
        "--moe-router-pre-softmax",
        "--moe-router-score-function", "sqrtsoftplus",
        "--moe-router-enable-expert-bias",
        "--moe-router-load-balancing-type", "seq_aux_loss",
        "--moe-token-dispatcher-type", "alltoall",
        "--moe-aux-loss-coeff", "0",
        "--moe-grouped-gemm",
        "--moe-router-topk-scaling-factor", "1.5",
        "--num-residual-streams", "4",
        "--mhc-sinkhorn-iterations", "20",
        "--csa-compress-ratios", "[" + ",".join(str(r) for r in ratios) + "]",
        "--csa-compress-rotary-base", "160000",
        "--o-groups", "8",
        "--o-lora-rank", "1024",
        "--moe-n-hash-layers", "0",
        "--csa-window-size", "128",
        "--dsa-indexer-n-heads", "32",
        "--dsa-indexer-head-dim", "128",
        "--dsa-indexer-topk", "512",
        "--spec", *SPEC,
        "--activation-func-clamp-value", "10",
        "--no-bias-swiglu-fusion",
    ]


# scripts/run_deepseek_v4_1.py misc/lora args of the trainer (no engine flags)
RECIPE_ARGV: tuple[str, ...] = (
    "--megatron-to-hf-mode", MEGATRON_TO_HF_MODE,
    "--model-name", MODEL_NAME,
    "--dsv4-impl", "miles",
    "--moe-router-freeze-gate",
    "--freeze-e-score-correction-bias",
    "--transformer-impl", "transformer_engine",
    "--no-skip-actor-forward-only",
    "--log-probs-backend", "fused_lm_head",
    "--data-pad-size-multiplier", "128",
    "--train-gc-freeze",
    "--manual-gc",
    "--no-gradient-accumulation-fusion",
    "--recompute-granularity", "full",
    "--recompute-method", "uniform",
    "--recompute-num-layers", "1",
)

# generic-argv flags the Miles model arguments do not carry (Megatron derives them)
DROPPED_FLAGS = frozenset({"--num-query-groups", "--kv-channels", "--max-position-embeddings",
                           "--rotary-percent", "--add-qkv-bias", "--group-query-attention",
                           "--rope-type", "--lora-base-cpu-backup", "--rollout-external"})
# recompute granularities the recipe replaces (it always runs full uniform recompute)
_RECOMPUTE = frozenset({"--recompute-granularity", "--recompute-method", "--recompute-num-layers",
                        "--recompute-modules"})


class _AutoLayoutArgv(list[str]):
    """A recipe whose default layout can change when merged with the trainer's batching flags."""


def _layout(qkv_format: str | None, dynamic: bool, replay: bool) -> str:
    if qkv_format not in (None, "bshd", "thd"):
        raise DeepseekV41RecipeError(f"--qkv-format must be bshd or thd, got {qkv_format!r}")
    if dynamic and qkv_format == "bshd":
        raise DeepseekV41RecipeError("--use-dynamic-batch-size requires thd and conflicts with --qkv-format bshd")
    if dynamic and replay:
        raise DeepseekV41RecipeError(
            "--use-dynamic-batch-size is incompatible with indexer replay (--enable-indexer-replay)")
    return qkv_format or ("thd" if dynamic else "bshd")


def recipe_argv(*, num_layers: int = NUM_LAYERS, compress_ratios: Sequence[int] | None = None,
                tensor_parallel: int = 1, context_parallel: int = 1, lora_targets: str | None = None,
                qkv_format: str | None = None, observe_entropy: bool = True,
                use_dynamic_batch_size: bool = False, enable_indexer_replay: bool = False) -> list[str]:
    """Unspecified layout means bshd for fixed batches and thd for packed batches."""
    if lora_targets is not None:
        target_modules(lora_targets)
    layout = _layout(qkv_format, use_dynamic_batch_size, enable_indexer_replay)
    result = [*model_argv(num_layers=num_layers, compress_ratios=compress_ratios,
                         tensor_parallel=tensor_parallel), *RECIPE_ARGV, *extra_lora_argv(lora_targets),
              "--qkv-format", layout]
    if context_parallel > 1:
        # Miles rejects zigzag CP for the DeepSeek V4 family.
        result.extend(("--allgather-cp", "--sequence-parallel"))
    if use_dynamic_batch_size:
        result.append("--use-dynamic-batch-size")
    if enable_indexer_replay:
        result.append("--use-indexer-replay")
    if observe_entropy:
        # Miles gates actor forward scoring and train/entropy_loss separately.
        result.extend(("--use-rollout-entropy", "--observe-training-entropy"))
    return _AutoLayoutArgv(result) if qkv_format is None else result


def apply_recipe(argv: Sequence[str], recipe: Sequence[str]) -> list[str]:
    """``argv`` (``argv[0]`` the script) without every flag the recipe sets, the
    flags it drops and any other recompute setting, then the recipe."""
    groups = list(_flag_groups(argv[1:]))
    explicit = None
    for group in groups:
        name, sep, value = group[0].partition("=")
        if sep and (name in _RECOMPUTE or name in ("--qkv-format", "--micro-batch-size")):
            group[:1] = [name, value]
        if group[0] == "--qkv-format":
            if len(group) != 2 or explicit is not None:
                raise DeepseekV41RecipeError("expected a single --qkv-format bshd or thd")
            explicit = group[1]
        if group[0] == "--enable-indexer-replay":
            group[0] = "--use-indexer-replay"
        if group[0] == "--recompute-granularity" and group[1:] != ["full"]:
            raise DeepseekV41RecipeError(
                "the deepseek_v41 recipe runs full recompute and requires --recompute-granularity full")
    flags = {group[0] for group in groups} | set(recipe)
    if "--use-rollout-indexer-replay" in flags and "--allgather-cp" in flags:
        raise DeepseekV41RecipeError(
            "--use-rollout-indexer-replay is incompatible with --allgather-cp (context parallelism > 1)")
    dynamic = "--use-dynamic-batch-size" in flags
    replay = bool(flags & {"--use-indexer-replay", "--use-rollout-indexer-replay"})
    auto_layout = isinstance(recipe, _AutoLayoutArgv)
    # An explicit trainer override takes precedence over these performance defaults.
    defaults = {"--log-probs-backend", "--data-pad-size-multiplier"}
    provided = {group[0].partition("=")[0] for group in groups}
    recipe = [token for group in _flag_groups(recipe) if group[0] not in defaults & provided for token in group]
    # Let the recipe override all copies, including the rewritten --enable alias.
    if "--use-indexer-replay" in flags and "--use-indexer-replay" not in recipe:
        recipe.append("--use-indexer-replay")
    if "--qkv-format" in recipe:
        pos = recipe.index("--qkv-format") + 1
        if not auto_layout:
            if explicit is not None and explicit != recipe[pos]:
                raise DeepseekV41RecipeError(f"conflicting --qkv-format values: {explicit} and {recipe[pos]}")
            explicit = recipe[pos]
        recipe[pos] = _layout(explicit, dynamic, replay)
        if recipe[pos] == "thd" and replay:
            for group in groups:
                if group[0] == "--micro-batch-size" and group[1:] != ["1"]:
                    raise DeepseekV41RecipeError("thd indexer replay requires --micro-batch-size 1")
    override = {group[0] for group in _flag_groups(recipe)} | DROPPED_FLAGS | _RECOMPUTE
    if SHARED_OUTER_FLAG in recipe and any(
            g[0] == "--exclude-modules" and EXCLUDE_MODULES in g[1:]
            or g[0] == f"--exclude-modules={EXCLUDE_MODULES}" for g in _flag_groups(recipe)):
        raise DeepseekV41RecipeError(f"{SHARED_OUTER_FLAG} conflicts with --exclude-modules {EXCLUDE_MODULES}")
    override |= {"--exclude-modules", SHARED_OUTER_FLAG}
    kept = [token for group in groups if group[0].partition("=")[0] not in override for token in group]
    return [*argv[:1], *kept, *recipe]


__all__ = ["COMPRESS_RATIOS", "DROPPED_FLAGS", "EXCLUDE_MODULES", "MEGATRON_TO_HF_MODE", "MODEL_NAME",
           "MODEL_TYPE", "RECIPE_ARGV", "SPEC", "TARGET_MODULES", "DeepseekV41RecipeError",
           "SHARED_OUTER_FLAG", "adapts_routed_experts", "extra_lora_argv",
           "apply_recipe", "check_geometry", "compress_ratios_for", "make_vocab_size_divisible_by",
           "model_argv", "recipe_argv", "target_modules"]
