"""Export a committed RL-AVG checkpoint as a standard PEFT adapter."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from typing import Any
from pathlib import Path

import torch

from yeto.exact_argparse import ExactArgumentParser
from ..export import parse_checkpoint, validate_against_layout
from ..tensor_io import apply_fragment
from .engine.selection import RL_MATRIX_MERGES
from .core import (
    CanonicalLoraState,
    CanonicalTensorSpec,
    build_rl_fragment_layout,
    canonical_layout_hash,
    canonical_lora_config_hash,
    canonical_state,
    policy_tensor_hash,
    tensors_from_flat,
)


def _rl_model_factory(config):
    """Use the model class declared by the pinned checkpoint when available."""

    import transformers

    if type(config).__module__.startswith("transformers_modules."):
        # a remote-code config (the checkpoint's auto_map) builds the remote model: a native
        # class of the same architecture name may read the config differently (Nemotron-3
        # Nano's remote layers_block_type "mamba" is no native NemotronH mixer: KeyError)
        return transformers.AutoModelForCausalLM
    for architecture in getattr(config, "architectures", None) or ():
        factory = getattr(transformers, architecture, None)
        if factory is not None:
            return factory
    return transformers.AutoModelForCausalLM


def _rl_model_from_config(config, *, trust_remote_code: bool):
    import transformers

    factory = _rl_model_factory(config)
    if factory is transformers.AutoModelForCausalLM:
        return factory.from_config(
            config,
            trust_remote_code=trust_remote_code,
        )
    return factory._from_config(config)


# Output projections only.  Megatron-Bridge's CanonicalLoRA sizes its split
# ``linear_q`` adapter as ``kv_channels * num_attention_heads`` and ignores
# ``attention_output_gate`` (Qwen3.5 / Qwen3.6 ``attn_output_gate``), whose
# ``q_proj`` carries the gate in a 2x-wide output.  PEFT predicts
# ``q_proj.lora_B[2 * heads * head_dim, r]`` while Megatron exports
# ``[heads * head_dim, r]`` (A-T3-3, codex-smoke-20261003-5), and the split-QKV
# wrapper's forward would add a narrower adapter output to the fused qkv.  The
# wrapper also requires q, k and v together, so gated attention keeps LoRA off
# the whole qkv projection and trains ``o_proj`` plus the GDN ``out_proj``.
_GATED_ATTENTION_TARGETS = r".*\.(o_proj|out_proj)$"


def attention_output_gated(config) -> bool:
    """True for HF configs whose attention multiplies by a learned output gate."""

    text = getattr(config, "text_config", None) or config
    return bool(getattr(text, "attn_output_gate", False))


# Mamba hybrids (Nemotron-H): PEFT refuses LoRA on a Mamba mixer's ``out_proj`` and
# ``conv1d`` for these model types (``peft.tuners.tuners_utils._check_lora_target_modules_mamba``;
# nemotron_h joined the set in PEFT 0.20, 0.21 has the same sets). HF's fused Mamba-2 path (``mamba_split_conv1d_scan_combined``) reads
# ``out_proj.weight`` directly, so an adapter there never runs outside Megatron, and an
# exported adapter that names it does not load in PEFT. The mixer's ``in_proj`` stays.
_MAMBA_MODEL_TYPES = frozenset({"falcon_h1", "mamba", "mamba2", "falcon_mamba", "nemotron_h"})
_MAMBA_LORA_EXCLUDED = frozenset({"out_proj", "conv1d"})
# PEFT's own default target_modules for nemotron_h
# (TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING): the attention projections. The
# generic attention preset also matches ``out_proj`` (Qwen3.5's GDN), here the Mamba mixer's.
_MAMBA_ATTENTION_TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj)$"


def mamba_hybrid(config) -> bool:
    """A model type whose Mamba mixers PEFT keeps LoRA off ``out_proj`` / ``conv1d``."""

    text = getattr(config, "text_config", None) or config
    return getattr(text, "model_type", None) in _MAMBA_MODEL_TYPES


def _mamba_all_linear_modules(model) -> list[str]:
    """PEFT's ``all-linear`` (every ``nn.Linear`` but the output head) without the
    Mamba mixers' ``out_proj``: attention q/k/v/o, Mamba ``in_proj``, the MLPs."""

    import torch

    output = getattr(model, "get_output_embeddings", lambda: None)()
    return sorted(
        name for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and module is not output
        and name.rsplit(".", 1)[-1] not in _MAMBA_LORA_EXCLUDED
    )


def _without_mamba_excluded(specs) -> tuple[CanonicalTensorSpec, ...]:
    return tuple(
        spec for spec in specs
        if spec.name.rsplit(".lora_", 1)[0].rsplit(".", 1)[-1] not in _MAMBA_LORA_EXCLUDED
    )


def target_modules(choice: str, config) -> str:
    """Reuse Yeto's model-driven public LoRA target semantics.

    ``attention`` is narrowed to the output projections for gated-attention
    models because the Megatron engine cannot represent LoRA on their q/k/v
    (see ``_GATED_ATTENTION_TARGETS``), and to PEFT's q/k/v/o default on a
    Mamba hybrid (``_MAMBA_ATTENTION_TARGETS``).
    """

    from ..learner import _ATTENTION_TARGETS, resolve_lora_targets

    if choice == "attention" and attention_output_gated(config):
        return _GATED_ATTENTION_TARGETS
    resolved = resolve_lora_targets(choice, config)
    if resolved == _ATTENTION_TARGETS and mamba_hybrid(config):
        return _MAMBA_ATTENTION_TARGETS
    return resolved


def _deepseek_v4_clone_expert_lora_specs(
    config,
    *,
    rank: int,
) -> tuple[CanonicalTensorSpec, ...]:
    """Synthesize PEFT's per-expert contract for fused E288 expert modules.

    Transformers exposes DeepSeek V4's routed experts as one fused
    ``DeepseekV4Experts`` module, so walking ``named_modules()`` cannot discover
    the logical ``experts.<id>.(gate|up|down)_proj`` leaves used by
    Megatron-Bridge and SGLang.  The expanded checkpoint contract fixes the
    geometry, making those canonical tensor names and shapes deterministic.
    """

    from yeto.rl.adapters.miles.models.deepseek_v4.expert_clone import (
        NUM_LAYERS,
        ORIGINAL_EXPERTS,
        TOTAL_EXPERTS,
        contract_from_config,
    )

    if rank <= 0:
        raise ValueError("LoRA rank must be positive")
    contract = contract_from_config(config)
    if contract is None:
        raise ValueError(
            "attention-routed-experts requires an expanded E288 clone contract"
        )
    model_type = str(getattr(config, "model_type", ""))
    architectures = tuple(getattr(config, "architectures", None) or ())
    if model_type != "deepseek_v4" or "DeepseekV4ForCausalLM" not in architectures:
        raise ValueError(
            "attention-routed-experts requires the pinned DeepSeek V4 architecture"
        )
    hidden_size = int(getattr(config, "hidden_size", 0) or 0)
    expert_size = int(getattr(config, "moe_intermediate_size", 0) or 0)
    if (hidden_size, expert_size) != (4096, 2048):
        raise ValueError(
            "expanded DeepSeek V4 LoRA requires hidden_size=4096 and "
            "moe_intermediate_size=2048"
        )

    shapes = {
        ("gate_proj", "A"): (rank, hidden_size),
        ("gate_proj", "B"): (expert_size, rank),
        ("up_proj", "A"): (rank, hidden_size),
        ("up_proj", "B"): (expert_size, rank),
        ("down_proj", "A"): (rank, expert_size),
        ("down_proj", "B"): (hidden_size, rank),
    }
    specs = []
    for layer in range(NUM_LAYERS):
        for expert in range(ORIGINAL_EXPERTS, TOTAL_EXPERTS):
            for (projection, side), shape in shapes.items():
                name = (
                    "base_model.model.model.layers."
                    f"{layer}.mlp.experts.{expert}.{projection}."
                    f"lora_{side}.weight"
                )
                specs.append(
                    CanonicalTensorSpec(
                        name,
                        shape,
                        "float32",
                        shape[0] * shape[1],
                    )
                )
    return tuple(sorted(specs))


def derive_peft_lora_specs(
    model: str,
    revision: str | None,
    *,
    rank: int,
    targets: str | Sequence[str],
    trust_remote_code: bool = False,
    routed_experts: bool = False,
) -> tuple[CanonicalTensorSpec, ...]:
    """Build PEFT's actual LoRA tensor contract without allocating weights.

    ``routed_experts``: ``all-linear`` on a mixture-of-experts model also adapts
    the routed experts, one adapter per expert, as Megatron-Bridge exports them
    (Miles islands); the specs come from :func:`yeto.rl.lora_layout.routed_expert_lora_specs`
    on the same empty-weights model (PEFT's Transformers-5 target conversion
    rewrites such a target list, see there). The other ``nn.Linear`` targets of
    that layout get PEFT's pairs without running PEFT, so the layout is the same
    under every PEFT version.
    """

    from accelerate import init_empty_weights
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        model,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    from .lora_layout import adapts_routed_experts, routed_expert_lora_specs

    fused_experts = routed_experts and adapts_routed_experts(targets, config)
    choice = targets if isinstance(targets, str) else "list"
    clone_expert_mode = targets == "attention-routed-experts"
    expert_specs = (
        _deepseek_v4_clone_expert_lora_specs(config, rank=rank)
        if clone_expert_mode
        else ()
    )
    if clone_expert_mode:
        # Only ask PEFT to discover attention leaves.  Routed experts are a
        # fused module in Transformers 5 and are synthesized above.
        targets = target_modules("attention", config)
    elif isinstance(targets, str) and targets in {
        "auto",
        "attention",
        "all-linear",
    }:
        targets = target_modules(targets, config)
    with init_empty_weights():
        base = _rl_model_from_config(
            config,
            trust_remote_code=trust_remote_code,
        )
        mamba = mamba_hybrid(config)
        if fused_experts:
            specs = routed_expert_lora_specs(base, rank=rank, config=config)
            return _without_mamba_excluded(specs) if mamba else specs
        if mamba and targets == "all-linear":
            targets = _mamba_all_linear_modules(base)
        if isinstance(targets, str) and targets != "all-linear":
            pattern = re.compile(targets)
            targets = sorted(
                name for name, _ in base.named_modules() if pattern.fullmatch(name)
            )
            if not targets:
                from .lora_layout import linear_leaf_names

                raise ValueError(
                    f"--lora-targets {choice} matches no module of this {config.model_type!r} model "
                    f"(its linear layers: {', '.join(linear_leaf_names(base))}); use --lora-targets "
                    "all-linear, or add the model's attention projection names to the attention preset")
        if routed_experts and not expert_specs:
            # the Megatron-Bridge layout of a Miles island: PEFT's pairs and matching
            # rules without running the installed PEFT (lora_layout.linear_target_modules)
            from .lora_layout import linear_lora_specs, linear_target_modules

            modules = linear_target_modules(base, targets)
            if modules is not None:
                return tuple(sorted(linear_lora_specs(base, modules, rank=rank)))
        adapter = get_peft_model(
            base,
            LoraConfig(
                r=rank,
                lora_alpha=rank,
                target_modules=targets,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    state = get_peft_model_state_dict(adapter)
    if not state:
        raise ValueError("PEFT found no LoRA tensors for the requested model")
    peft_specs = tuple(
        CanonicalTensorSpec(
            name,
            tuple(int(dim) for dim in tensor.shape),
            "float32",
            tensor.numel(),
        )
        for name, tensor in sorted(state.items())
    )
    names = {spec.name for spec in peft_specs}
    overlap = names.intersection(spec.name for spec in expert_specs)
    if overlap:
        raise RuntimeError(f"duplicate synthesized expert LoRA tensors: {sorted(overlap)[:4]}")
    return tuple(sorted((*peft_specs, *expert_specs)))


def _checkpoint_specs(model, revision, checkpoint, *, rank, targets, trust_remote_code,
                      sync_preset, fragments, matrix_merge) -> tuple[CanonicalTensorSpec, ...]:
    """The PEFT specs a checkpoint was trained under.

    ``all-linear`` on a mixture-of-experts model has two layouts: a Miles island
    adapts every routed expert (``routed_experts``), other backends keep PEFT's
    own selection. The one whose layout the checkpoint records is used; the
    caller's checks then reject a checkpoint that matches neither.
    """

    def derive(routed_experts: bool):
        return derive_peft_lora_specs(model, revision, rank=rank, targets=targets,
                                      trust_remote_code=trust_remote_code, routed_experts=routed_experts)

    def recorded(specs) -> str | None:
        if sync_preset == "strict-avg":
            return canonical_layout_hash(specs)
        if sync_preset == "decoupled" and fragments >= 2:
            from ..protocol import layout_fingerprint

            return layout_fingerprint(build_rl_fragment_layout(specs, fragments, matrix_merge=matrix_merge)).hex()
        return None

    specs = derive(True)
    if checkpoint.layout_hash is None or recorded(specs) == checkpoint.layout_hash:
        return specs
    try:
        fallback = derive(False)
    except ValueError:  # PEFT cannot build its own selection on this model (e.g. fused experts)
        return specs
    return fallback if recorded(fallback) == checkpoint.layout_hash else specs


def adapter_targets(specs: Sequence[CanonicalTensorSpec]) -> list[str]:
    targets = {
        spec.name.rsplit(".lora_", 1)[0].rsplit(".", 1)[-1]
        for spec in specs
    }
    return sorted(targets)


def write_peft_adapter(
    state: CanonicalLoraState,
    output_dir: str | Path,
    *,
    base_model: str,
    model_revision: str | None,
    rank: int,
) -> None:
    """Write the two standard PEFT adapter files."""

    from peft import LoraConfig
    from peft.utils import CONFIG_NAME
    from safetensors.torch import save_file

    output = Path(output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    weights = output / "adapter_model.safetensors"
    temporary = output / "adapter_model.safetensors.tmp"
    save_file(dict(state.tensors), temporary)
    os.replace(temporary, weights)

    config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        target_modules=adapter_targets(state.specs),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        inference_mode=True,
        base_model_name_or_path=base_model,
        revision=model_revision,
    )
    with tempfile.TemporaryDirectory(dir=output) as temporary_dir:
        config.save_pretrained(temporary_dir)
        os.replace(Path(temporary_dir) / CONFIG_NAME, output / CONFIG_NAME)


def export_rl_checkpoint(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    model: str,
    model_revision: str,
    rank: int,
    lora_targets: str = "auto",
    trust_remote_code: bool = False,
    sync_preset: str = "strict-avg",
    fragments: int = 1,
    pipeline: int = 1,
    local_horizon: int = 1,
    matrix_merge: str = "avg",
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
    benchmark_learner_budget_steps: int | None = None,
    algorithm_spec: Any = None,
    unverified_mechanisms: Sequence[str] = (),
    event_tape_incomplete: bool = False,
) -> CanonicalLoraState:
    """Export the authoritative RL checkpoint as a PEFT adapter.

    The engine (``rl_engine: ports``) is recorded in ``yeto_rl_provenance.json``.

    ``algorithm_spec``
    (an ``AlgorithmSpec``, a mapping or a JSON string) is recorded as its
    canonical JSON ``algorithm_spec`` plus ``algorithm_spec_sha256`` -- the
    same values as the run's ``rl_engine_selected`` event; unverified
    mechanisms admitted for the run are recorded as
    ``rl/unverified_mechanisms`` and mark the artifact.
    """

    from ..models import resolve

    algorithm = None
    if algorithm_spec is not None:
        from .engine.algorithm import AlgorithmSpec

        if isinstance(algorithm_spec, str):
            algorithm_spec = json.loads(algorithm_spec)
        algorithm = (
            algorithm_spec
            if isinstance(algorithm_spec, AlgorithmSpec)
            else AlgorithmSpec.from_dict(algorithm_spec)
        )

    model = resolve(model)
    checkpoint = parse_checkpoint(checkpoint_path)
    specs = _checkpoint_specs(
        model,
        model_revision,
        checkpoint,
        rank=rank,
        targets=lora_targets,
        trust_remote_code=trust_remote_code,
        sync_preset=sync_preset,
        fragments=fragments,
        matrix_merge=matrix_merge,
    )
    canonical_hash = canonical_layout_hash(specs)
    if sync_preset == "strict-avg":
        if fragments != 1 or len(checkpoint.fragments) != 1:
            raise ValueError("RL checkpoint must contain exactly one fragment")
        version, params, _ = checkpoint.fragments[0]
        if version != checkpoint.global_step:
            raise ValueError("RL checkpoint fragment version is not committed")
        if checkpoint.layout_hash is None:
            raise ValueError("RL checkpoint does not contain a canonical layout hash")
        if checkpoint.layout_hash != canonical_hash:
            raise ValueError(
                "RL checkpoint canonical layout hash does not match exporter"
            )
        tensors = tensors_from_flat(params, specs)
    elif sync_preset == "decoupled":
        if fragments < 2 or not 1 <= pipeline <= fragments or local_horizon < 2:
            raise ValueError("invalid decoupled RL export configuration")
        if (
            benchmark_learner_budget_steps is not None
            and benchmark_learner_budget_steps < 1
        ):
            raise ValueError("benchmark learner budget must be positive")
        if benchmark_learner_budget_steps is None and checkpoint.global_step % fragments:
            raise ValueError("decoupled RL checkpoint is not a complete fragment sweep")
        layout = build_rl_fragment_layout(specs, fragments, matrix_merge=matrix_merge)
        if checkpoint.layout_hash is None:
            raise ValueError("RL checkpoint does not contain a sync layout fingerprint")
        validate_against_layout(checkpoint, layout)
        versions = tuple(version for version, _, _ in checkpoint.fragments)
        terminal_versions = set(
            range(checkpoint.global_step - fragments + 1, checkpoint.global_step + 1)
        )
        valid_versions = (
            versions
            == tuple(
                range(
                    checkpoint.global_step - fragments + 1,
                    checkpoint.global_step + 1,
                )
            )
            if benchmark_learner_budget_steps is None
            else set(versions) == terminal_versions
            and all(
                version > 0 and (version - 1) % fragments == fragment_id
                for fragment_id, version in enumerate(versions)
            )
        )
        if not valid_versions:
            raise ValueError("decoupled RL checkpoint fragment versions are incomplete")
        tensors = {
            spec.name: torch.zeros(spec.shape, dtype=torch.float32)
            for spec in specs
        }
        for fragment, (_, params, _) in zip(layout.fragments, checkpoint.fragments):
            apply_fragment(fragment, params, tensors)
        version = checkpoint.global_step
    else:
        raise ValueError(f"unknown RL sync preset {sync_preset!r}")
    targets = adapter_targets(specs)
    state = canonical_state(
        version,
        tensors,
        base_model_revision=model_revision,
        lora_config_hash=canonical_lora_config_hash(
            rank=rank,
            target_modules=targets,
        ),
        layout_hash=canonical_hash,
    )
    write_peft_adapter(
        state,
        output_dir,
        base_model=model,
        model_revision=model_revision,
        rank=rank,
    )
    provenance = None
    if sync_preset == "decoupled":
        provenance = {
            "sync_preset": sync_preset,
            "fragments": fragments,
            "pipeline": pipeline,
            "local_horizon": local_horizon,
            "total_sweeps": (
                checkpoint.global_step // fragments
                if benchmark_learner_budget_steps is None
                else None
            ),
            "total_fragment_steps": checkpoint.global_step,
            "benchmark_learner_budget_steps": benchmark_learner_budget_steps,
            "outer_lr": outer_lr,
            "outer_momentum": outer_momentum,
            "final_fragment_versions": [
                version for version, _, _ in checkpoint.fragments
            ],
            "policy_hash": policy_tensor_hash(state),
            "canonical_layout_hash": canonical_hash,
            "sync_layout_fingerprint": checkpoint.layout_hash,
            "checkpoint_sha256": checkpoint.sha256,
        }
        if matrix_merge != "avg":
            provenance["matrix_merge"] = matrix_merge
    provenance = {
        **(provenance or {"sync_preset": sync_preset, "policy_hash": policy_tensor_hash(state)}),
        "rl_engine": "ports",
    }
    if algorithm is not None:
        provenance["algorithm_spec"] = algorithm.canonical_json()
        provenance["algorithm_spec_sha256"] = algorithm.sha256()
    if event_tape_incomplete:
        provenance["event_tape_incomplete"] = True
    if unverified_mechanisms:
        provenance["rl/unverified_mechanisms"] = sorted(set(unverified_mechanisms))
        provenance["contains_unverified_mechanisms"] = True
    path = Path(output_dir).expanduser() / "yeto_rl_provenance.json"
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(provenance, sort_keys=True, separators=(",", ":"))
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return state


def parse_args(argv=None):
    parser = ExactArgumentParser(
        prog="yeto-rl-export",
        description="Export a committed Yeto RL checkpoint as a PEFT adapter.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--lora-r", type=int, required=True)
    parser.add_argument(
        "--lora-targets",
        choices=[
            "auto",
            "attention",
            "attention-routed-experts",
            "all-linear",
        ],
        default="auto",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--sync-preset",
        choices=["strict-avg", "decoupled"],
        default="strict-avg",
    )
    parser.add_argument("--fragments", type=int, default=1)
    parser.add_argument("--pipeline", type=int, default=1)
    parser.add_argument("--local-horizon", type=int, default=1)
    parser.add_argument(
        "--matrix-merge",
        choices=RL_MATRIX_MERGES,
        default="avg",
        help="decoupled: the run's --rl-sync-matrix-merge (part of the layout fingerprint)",
    )
    parser.add_argument("--outer-lr", type=float, default=0.7,
                        help="decoupled: the run's outer lr, recorded in the provenance")
    parser.add_argument("--outer-momentum", type=float, default=0.9,
                        help="decoupled: the run's outer momentum, recorded in the provenance")
    parser.add_argument(
        "--rl-algorithm-spec",
        default=None,
        help="ports: the run's AlgorithmSpec JSON (recorded with its hash)",
    )
    parser.add_argument(
        "--rl-unverified-mechanism",
        action="append",
        default=None,
        help="ports: an unverified mechanism the run admitted (repeatable)",
    )
    parser.add_argument(
        "--rl-event-tape",
        default=None,
        help=(
            "ports: take the algorithm spec and unverified mechanisms from the "
            "island tape's rl_engine_selected event (e.g. a --rl-single-island-no-sync run)"
        ),
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="with --rl-event-tape: accept an incomplete tape (provenance is marked)",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def algorithm_from_event_tape(path, *, allow_incomplete: bool = False) -> tuple[str, tuple[str, ...]]:
    """(canonical spec JSON, unverified mechanisms) of one island tape.

    Every ``rl_engine_selected`` event must agree and match its hash. A tape
    without ``rl_learner_finalized`` (or with a ``.incomplete`` marker from
    the launcher) is refused unless ``allow_incomplete``.
    """

    from .engine.algorithm import AlgorithmSpec
    from .event_echo import tape_is_complete

    if not allow_incomplete and not tape_is_complete(path):
        raise ValueError(
            f"event tape {path} is incomplete (no rl_learner_finalized record or an "
            ".incomplete marker); pass --allow-incomplete to export it marked as such"
        )

    seen = set()
    for line in Path(path).expanduser().read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") != "rl_engine_selected":
            continue
        spec, digest = event.get("rl/algorithm_spec"), event.get("rl/algorithm_spec_sha256")
        if not isinstance(spec, str) or AlgorithmSpec.from_dict(json.loads(spec)).sha256() != digest:
            raise ValueError("rl_engine_selected event has no valid algorithm spec/hash")
        seen.add((spec, tuple(sorted(event.get("rl/unverified_mechanisms") or ()))))
    if len(seen) != 1:
        raise ValueError(f"expected one algorithm in {path}, found {len(seen)}")
    return seen.pop()


def main(argv=None) -> None:
    args = parse_args(argv)
    algorithm_spec = (
        Path(args.rl_algorithm_spec).read_text(encoding="utf-8")
        if args.rl_algorithm_spec
        else None
    )
    unverified = list(args.rl_unverified_mechanism or ())
    incomplete = False
    if args.rl_event_tape:
        if algorithm_spec is not None or unverified:
            raise SystemExit("--rl-event-tape replaces --rl-algorithm-spec/--rl-unverified-mechanism")
        algorithm_spec, unverified = algorithm_from_event_tape(
            args.rl_event_tape, allow_incomplete=args.allow_incomplete
        )
        if args.allow_incomplete:
            from .event_echo import tape_is_complete

            incomplete = not tape_is_complete(args.rl_event_tape)
    state = export_rl_checkpoint(
        args.checkpoint,
        args.output_dir,
        model=args.model,
        model_revision=args.model_revision,
        rank=args.lora_r,
        lora_targets=args.lora_targets,
        trust_remote_code=args.trust_remote_code,
        sync_preset=args.sync_preset,
        fragments=args.fragments,
        pipeline=args.pipeline,
        local_horizon=args.local_horizon,
        matrix_merge=args.matrix_merge,
        outer_lr=args.outer_lr,
        outer_momentum=args.outer_momentum,
        algorithm_spec=algorithm_spec,
        unverified_mechanisms=unverified,
        **({"event_tape_incomplete": True} if incomplete else {}),
    )
    if args.sync_preset == "decoupled":
        print(
            "exported committed RL cut at outer fragment step "
            f"{state.policy_version} to {args.output_dir}"
        )
    else:
        print(f"exported committed RL policy v{state.policy_version} to {args.output_dir}")


if __name__ == "__main__":
    main()
