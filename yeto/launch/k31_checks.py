"""Launch-time checks of a Kimi-K3.1 full-parameter (partial-experts) run.

Both run before any cloud resource (``yeto launch`` and ``--dry-run``):

* :func:`check_expert_selection` loads ``--rl-expert-selection`` through the
  same validator the selection tool's ``--validate`` uses and checks it against
  the launch (model, ``--expert-parallel``, the checkpoint's MoE layers when its
  ``config.json`` is readable). The trainable count must be a power of two that
  EP divides, below the experts per layer (:func:`legal_trainable_counts`;
  64, 128, 256 and 512 of 896 are the usual forms).
* :func:`memory_estimate` is the per-GPU allocated peak of every pipeline
  stage of the full form (weights, full-recompute checkpoints with the
  attention-residual bank, one layer's recompute + backward working set),
  calibrated on measured runs (``MEMORY_CALIBRATION``, within about 6 %), and
  its ``verdict`` against what runs on the GPU. :func:`check_full_form` refuses
  a busiest stage over the budget (``--preflight-memory error``, the default),
  or only warns (``warn``), or skips the check (``off``).
* :func:`host_estimate` is the host memory of every trainer node: the fp32
  master and Adam state the optimizer offload keeps on the host (sharded over
  the expert data-parallel group), through the fit of the measured host peaks
  (``HOST_FIT``), plus node 0's sample-buffer read-ahead and Ray head. It needs
  no ``config.json``; the launch's host-memory preflight
  (``launch_preflight.host_memory_preflight``) and ``yeto preflight --plan``
  read it, and the node scratch floor (:func:`scratch_need`) follows from it.
* :func:`qat_lr_advisory`: routed-expert MXFP4 QAT at a learning rate whose updates stay
  inside the MXFP4 grid; an advisory in the plan and on stderr, never a refusal.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

# bytes per trainable parameter: bf16 weight + fp32 grad + fp32 master/m/v (DP 1: no sharding)
TRAINABLE_BYTES = 2 + 4 + 12
# MXFP4: 4-bit values + one 8-bit scale per 32 values
MXFP4_BYTES = 4.25 / 8
# non-expert parameters of one K3.1 decoder layer (attention + shared expert), rough
NON_EXPERT_PER_LAYER = 0.33e9
LONG_CONTEXT = 65536


def _model_config(model: str) -> dict[str, Any] | None:
    path = Path(os.path.expanduser(str(model)))
    candidates = [path / "config.json"] if path.is_dir() else []
    if not candidates:
        try:
            from ..memory_estimate import _hf_cache_configs

            candidates = [Path(p) for p in _hf_cache_configs(str(model))]
        except Exception:  # noqa: BLE001 - the cache lookup is best effort
            candidates = []
    for candidate in candidates:
        try:
            return json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return None


def _text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    text = cfg.get("text_config")
    return text if isinstance(text, dict) else cfg


def check_expert_selection(args) -> dict[str, Any] | None:
    """Validate ``--rl-expert-selection`` against the launch; returns a summary."""
    path = getattr(args, "rl_expert_selection", None)
    if not path:
        return None
    from ..rl.engine import backends

    k31 = backends.module("kimi_k31_model", "miles")
    sel = backends.module("expert_selection", "miles")

    hint = ("generate one with python -m yeto.rl.adapters.miles.models.partial_experts.selection "
            "--model kimi_k31 --num-trainable 64 --ep-size <EP> ... and check it with --validate")
    ep = int(getattr(args, "expert_parallel", 0) or 0)
    try:
        selection = sel.ExpertSelection.load_file(os.path.expanduser(str(path)))
    except FileNotFoundError:
        raise ValueError(f"--rl-expert-selection {path}: no such file; {hint}") from None
    except (sel.SelectionError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"--rl-expert-selection {path} is not a valid selection: {exc}; {hint}") from None
    if getattr(selection, "layout", "slot_order") != "slot_order":
        raise ValueError(f"--rl-expert-selection {path} has layout {selection.layout!r}; the kimi_k31 recipe "
                         f"permutes experts into EP slots and needs a slot_order selection; {hint}")
    if selection.model != k31.MODEL_TYPE:
        raise ValueError(f"--rl-expert-selection is for model {selection.model!r}, not {k31.MODEL_TYPE!r}")
    legal = sel.legal_trainable_counts(selection.num_experts, ep or selection.ep_size)
    if selection.num_trainable not in legal:
        raise ValueError(
            f"--rl-expert-selection trains {selection.num_trainable} experts per layer; with "
            f"{selection.num_experts} experts and EP {ep or selection.ep_size} the trainable count must be "
            f"a power of two that EP divides, below {selection.num_experts}: "
            f"{', '.join(map(str, legal)) or 'none'}; {hint}")
    if ep and selection.ep_size != ep:
        raise ValueError(
            f"--rl-expert-selection was built for EP {selection.ep_size} but the launch uses "
            f"--expert-parallel {ep}; re-derive the slot order with the selection tool "
            f"(--input {path} --ep-size {ep})")
    cfg = _model_config(getattr(args, "model", ""))
    warnings: list[str] = []
    if cfg is not None:
        text = _text_config(cfg)
        total = text.get("num_experts", text.get("n_routed_experts"))
        layers = text.get("num_hidden_layers")
        dense = int(text.get("first_k_dense_replace", 1) or 0)
        if total is not None and int(total) != selection.num_experts:
            raise ValueError(
                f"--rl-expert-selection covers {selection.num_experts} experts per layer; the "
                f"checkpoint has {total}")
        if layers is not None:
            try:
                selection.check_layers(range(dense, int(layers)))
            except sel.SelectionError as exc:
                raise ValueError(f"--rl-expert-selection does not match the checkpoint: {exc}") from None
    else:
        if selection.num_experts != k31.NUM_EXPERTS or len(selection.trainable) != k31.NUM_MOE_LAYERS:
            warnings.append(
                f"--rl-expert-selection covers {len(selection.trainable)} MoE layers x "
                f"{selection.num_experts} experts; Kimi-K3.1-Pro has {k31.NUM_MOE_LAYERS} x {k31.NUM_EXPERTS}. "
                "The model's config.json is not readable here, so the layer check runs on the island")
    return {
        "sha256": selection.sha256,
        "num_trainable": selection.num_trainable,
        "num_experts": selection.num_experts,
        "ep_size": selection.ep_size,
        "moe_layers": len(selection.trainable),
        "warnings": warnings,
    }


# --- per-GPU memory model of the full form (calibrated, see memory_estimate) ----------------------
# non-expert bytes of one layer per GPU, GiB = replicated + split / TP. Measured layer_static of
# trainer-1m d1 (TP8) and c1 (TP4, its expert bytes taken out); the split part follows 1 / TP.
_NON_EXPERT_TP8 = {"dense": 0.2741, "kda": 0.2433, "mla": 0.2311, "emb": 0.2734}
_NON_EXPERT_TP4 = {"dense": 0.5464, "kda": 0.3770, "mla": 0.3124, "emb": 0.5469}
# One layer's recompute + backward working set (MoE dispatch/GEMMs, attention, indexer, the loss
# phase) per 32768 tokens per GPU, linear in tokens per GPU; the frozen experts' bf16 dequantised
# copy of that layer is added on top. RESIDUAL: what every stage holds beyond weights, checkpoints
# and that working set (CUDA/NCCL tensors, CP gathers, p2p buffers, small persistents). Both fitted
# min-max over the allocated peaks in MEMORY_CALIBRATION (max error 5.8 %).
TRANSIENT_GIB_PER_32K = 70.0
RESIDUAL_GIB = 19.5
ATTN_RES_BLOCK = 12  # attn_res_block_size: layer l % 12 == 0 starts a new bank generation
# B300 as torch sees it, and what is not torch's (CUDA context, NCCL): measured (trainer-1m)
B200_VISIBLE_GIB = round(183359 / 1024, 2)  # ~179.06 GiB (183359 MiB visible to torch)
TORCH_VISIBLE_GIB = {"B300": 267.68, "B200": B200_VISIBLE_GIB}
NON_TORCH_GIB = 22.3
# the highest allocated peak that ran WITHOUT expandable segments on a B300 (d1: nvidia-smi 264.4 /
# 267.7), as a fraction of the torch-visible memory; with expandable segments the allocator keeps
# about ES_SLACK_GIB above the allocated peak (historical 524k run: reserved - allocated 16.7-21.6)
NO_ES_ALLOC_FRACTION = 166.3 / 267.68
ES_SLACK_GIB = 17.0
ES_MARGIN_GIB = 15.0
THIN_MARGIN = 0.90  # warn from this fraction of the no-ES budget on (model error up to ~6 %)
# memory_estimate()["verdict"]: the busiest stage against the budgets. check_full_form refuses
# the two "over" verdicts under --preflight-memory error; "thin" only warns.
VERDICT_OK = "ok"
VERDICT_THIN = "thin"                # within THIN_MARGIN of the budget that applies
VERDICT_OVER_NO_ES = "over_no_es"    # over the no-ES budget, expandable segments off
VERDICT_OVER_ES = "over_es"          # over the budget even with expandable segments
VERDICT_UNKNOWN = "unknown"          # no budget known for the GPU
VERDICTS_REFUSED = (VERDICT_OVER_NO_ES, VERDICT_OVER_ES)
# (name, num_layers, stage layers [a, b), in-flight microbatches, tokens/GPU, TP, EP, trainable,
#  measured allocated peak GiB): trainer-1m d1/a3/c1, mfu-16l a0b (rank 8, real routing), the
#  historical 524k/CP2 PP3 32/28/33 run (balanced mock routing)
MEMORY_CALIBRATION = (
    ("hist-524k-stage0", 93, (0, 32), 3, 32768, 8, 16, 128, 224.5),
    ("hist-524k-stage1", 93, (32, 60), 2, 32768, 8, 16, 128, 209.5),
    ("hist-524k-stage2", 93, (60, 93), 1, 32768, 8, 16, 128, 209.6),
    ("d1-l16-tp8cp1-ep8", 16, (0, 16), 1, 32768, 8, 8, 64, 165.84),
    ("a0b-l16-tp8cp2-ep16", 16, (0, 16), 1, 16384, 8, 16, 128, 98.92),
    ("a3-l4-tp8cp1-ep8", 4, (0, 4), 1, 32768, 8, 8, 64, 105.61),
    ("c1-l4-tp4cp2-ep8", 4, (0, 4), 1, 32768, 4, 8, 32, 102.8),
)


def _layer_kind(layer: int, num_layers: int) -> str:
    """K3.1 layer layout: layer 0 dense, every 4th (and the last) MLA + DSA, the rest KDA."""
    if layer == 0:
        return "dense"
    return "mla" if (layer + 1) % 4 == 0 or layer == num_layers - 1 else "kda"


def _non_expert_gib(kind: str, tp: int) -> float:
    split = (_NON_EXPERT_TP4[kind] - _NON_EXPERT_TP8[kind]) * 8
    return _NON_EXPERT_TP8[kind] - split / 8 + split / tp


def checkpoint_rows(a: int, b: int) -> float:
    """Checkpointed rows (units of one hidden state of a microbatch) a stage of layers a..b-1
    keeps per in-flight microbatch under full recompute: one hidden per layer, every attention-
    residual bank generation still referenced, and, past the first stage, the received packed
    [prefix, bank] input plus its unpacked bank copy."""
    gens, entry = [], 0.0
    rows_in = math.ceil(a / ATTN_RES_BLOCK)
    if a > 0:
        entry = 1 + rows_in
        gens.append(rows_in)
    gens += [layer // ATTN_RES_BLOCK + 1 for layer in range(a, b) if layer % ATTN_RES_BLOCK == 0]
    return (b - a) + sum(gens) + entry


def stage_memory(a: int, b: int, *, num_layers: int, in_flight: int, tokens_per_gpu: float, tp: int,
                 ep: int, num_trainable: int, trainable_bytes: float = 6.0,
                 num_experts: int = 896, expert_params: int = 33_030_144,
                 hidden: int = 7168) -> dict[str, float]:
    """Allocated peak (GiB) of one pipeline stage holding layers a..b-1 of a ``num_layers`` model."""
    gib = 1024 ** 3
    frozen = (num_experts - num_trainable) / ep
    weights = 0.0
    for layer in range(a, b):
        kind = _layer_kind(layer, num_layers)
        weights += _non_expert_gib(kind, tp)
        if kind != "dense":
            weights += (frozen * expert_params * MXFP4_BYTES
                        + num_trainable / ep * expert_params * trainable_bytes) / gib
    weights += _non_expert_gib("emb", tp) * ((a == 0) + (b == num_layers))
    row = tokens_per_gpu * hidden * 2 / gib
    checkpoints = in_flight * checkpoint_rows(a, b) * row
    transient = TRANSIENT_GIB_PER_32K * tokens_per_gpu / 32768 + frozen * expert_params * 2 / gib
    peak = weights + checkpoints + transient + RESIDUAL_GIB
    return {"layers": b - a, "in_flight": in_flight, "weights": weights, "checkpoints": checkpoints,
            "transient": transient, "residual": RESIDUAL_GIB, "peak_alloc": peak}


def pipeline_split(num_layers: int, pp: int, first: int | None = None,
                   last: int | None = None) -> list[int]:
    """Layers per stage: Megatron's first / last stage layer counts (``first``, ``last``) with
    equal middle stages, else an even split (the remainder on the first stages)."""
    if pp <= 1:
        return [num_layers]
    if first is not None or last is not None:
        if pp == 2:
            first = first if first is not None else num_layers - last
            return [first, num_layers - first]
        f = first if first is not None else 0
        l_ = last if last is not None else 0
        unknown = (first is None) + (last is None)
        middle_stages = pp - 2 + unknown
        rest = num_layers - f - l_
        each = rest // middle_stages if middle_stages else 0
        split = ([f] if first is not None else []) + [each] * middle_stages + ([l_] if last is not None else [])
        split[-1 if last is None else -2] += rest - each * middle_stages
        return split
    base, extra = divmod(num_layers, pp)
    return [base + (1 if s < extra else 0) for s in range(pp)]


INFLIGHT_ENV = "YETO_SAMPLE_BUFFER_MAX_INFLIGHT_BYTES"  # batch_reader.MAX_INFLIGHT_BYTES_ENV
ENV_KEYS = ("YETO_MILES_TRAIN_EXTRA_ARGV", "PYTORCH_CUDA_ALLOC_CONF", INFLIGHT_ENV,
            "YETO_FULL_PARAMETER_OWNER_NODE_SYNC", "YETO_FULL_PARAMETER_OWNER_PUT_INFLIGHT")


def _env_settings(args) -> dict[str, str]:
    """The trainer environment the launch sets (``launch.island_env_view``: an ``ssh:``
    trainer's inventory env, then --island-env; any other trainer's this process's env, then
    --island-env, then --modal-env K=V; the later wins, as on the island)."""
    from . import island_env_view

    return island_env_view(args, ENV_KEYS)


def _split_flags(raw: str) -> tuple[int | None, int | None]:
    import shlex

    try:
        tokens = shlex.split((raw or "").replace(",", " "))
    except ValueError:
        return None, None
    found: dict[str, int] = {}
    for i, token in enumerate(tokens):
        name, sep, value = token.partition("=")
        if name in ("--decoder-first-pipeline-num-layers", "--decoder-last-pipeline-num-layers"):
            value = value if sep else (tokens[i + 1] if i + 1 < len(tokens) else "")
            try:
                found[name] = int(value)
            except ValueError:
                pass
    return (found.get("--decoder-first-pipeline-num-layers"),
            found.get("--decoder-last-pipeline-num-layers"))


def torch_visible_gib(gpu: str | None) -> float | None:
    if not gpu:
        return None
    key = str(gpu).upper()
    if key in TORCH_VISIBLE_GIB:
        return TORCH_VISIBLE_GIB[key]
    from ..memory_estimate import gpu_capacity_gib

    capacity = gpu_capacity_gib(gpu)
    # B300: catalog 282.2, torch sees 267.68 (0.948); the same share assumed elsewhere
    return None if capacity is None else capacity * 267.68 / 282.24


def memory_estimate(args, *, num_trainable: int, moe_layers: int, gpu: str | None) -> dict[str, Any]:
    """Per-GPU allocated peak of the K3.1 full form on every pipeline stage.

    Model (trainer-1m MODEL.md, the stage model of extrapolate.py): measured non-expert bytes per
    layer and TP, MXFP4 frozen + bf16 trainable experts (with their grads and the device share of
    the Adam state), full-recompute checkpoints (one hidden per layer plus the attention-residual
    bank rows, times the 1F1B microbatches in flight on the stage), one layer's recompute + backward
    working set and a residual, both fitted on MEMORY_CALIBRATION (max error 5.8 %). The busiest
    stage is compared with what runs on the GPU: without expandable segments the highest allocated
    peak seen to run on a B300 (166.3 GiB of 267.7), with them the visible memory less the non-torch
    share, the allocator slack and a margin."""
    tp = max(1, int(getattr(args, "tensor_parallel", 1) or 1))
    pp = max(1, int(getattr(args, "pipeline_parallel", 1) or 1))
    ep = max(1, int(getattr(args, "expert_parallel", 1) or 1))
    cp = max(1, int(getattr(args, "context_parallel", 1) or 1))
    seq = int(getattr(args, "seq_len", 0) or 0)
    response = int(getattr(args, "rollout_max_response_len", 0) or 0)
    per_cp_rank = int(getattr(args, "rl_max_tokens_per_gpu", 0) or 0) or seq / cp
    tokens_per_gpu = per_cp_rank / tp  # sequence parallel over TP
    num_layers = moe_layers + 1  # first_k_dense_replace = 1
    env = _env_settings(args)
    first, last = _split_flags(env.get("YETO_MILES_TRAIN_EXTRA_ARGV", ""))
    split = pipeline_split(num_layers, pp, first, last)
    # --rl-optimizer-offload-fraction F keeps F of the FP32 master/m/v on the host;
    # --rl-precision-aware-optimizer: bf16 main grads (2 bytes) and bf16 moments on the device
    offload = min(1.0, max(0.0, float(getattr(args, "rl_optimizer_offload_fraction", 0.0) or 0.0)))
    precision_aware = bool(getattr(args, "rl_precision_aware_optimizer", False))
    trainable_bytes = 2 + (2 if precision_aware else 4) + (6 if precision_aware else 12) * (1.0 - offload)
    stages, a = [], 0
    for s, layers in enumerate(split):
        stages.append(stage_memory(a, a + layers, num_layers=num_layers, in_flight=pp - s,
                                   tokens_per_gpu=tokens_per_gpu, tp=tp, ep=ep,
                                   num_trainable=num_trainable, trainable_bytes=trainable_bytes))
        a += layers
    busiest = max(range(len(stages)), key=lambda i: stages[i]["peak_alloc"])
    peak = stages[busiest]["peak_alloc"]
    visible = torch_visible_gib(gpu)
    es_on = "expandable_segments:true" in env.get("PYTORCH_CUDA_ALLOC_CONF", "").replace(" ", "").lower()
    budgets = None
    warnings = []
    verdict = VERDICT_UNKNOWN  # no budget for this GPU
    shape = (f"Kimi-K3.1 full form ({num_trainable} trainable experts/layer, {tokens_per_gpu:.0f} tokens "
             f"per GPU, TP{tp} PP{pp} ({'/'.join(map(str, split))}) EP{ep} CP{cp})")
    if visible is not None:
        budgets = {"no_expandable_segments": visible * NO_ES_ALLOC_FRACTION,
                   "expandable_segments": visible - NON_TORCH_GIB - ES_SLACK_GIB - ES_MARGIN_GIB}
        no_es, with_es = budgets["no_expandable_segments"], budgets["expandable_segments"]
        where = f"stage {busiest} peaks at about {peak:.0f} GiB allocated per GPU"
        verdict = VERDICT_OK
        if peak > with_es:
            verdict = VERDICT_OVER_ES
            warnings.append(
                f"{shape}: {where}, above what fits on {gpu} even with expandable segments "
                f"({with_es:.0f} GiB); raise --context-parallel or --pipeline-parallel, rebalance the "
                "split, lower --seq-len, or train fewer experts")
        elif peak > no_es and not es_on:
            verdict = VERDICT_OVER_NO_ES
            warnings.append(
                f"{shape}: {where}, above the {no_es:.0f} GiB that ran on {gpu} without expandable "
                "segments; set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (--island-env or "
                "--modal-env) or shrink the stage")
        elif peak > THIN_MARGIN * (with_es if es_on else no_es):
            verdict = VERDICT_THIN
            limit = with_es if es_on else no_es
            warnings.append(
                f"{shape}: {where}, {limit - peak:+.0f} GiB from the {limit:.0f} GiB budget "
                f"({'with' if es_on else 'without'} expandable segments; the model is within about 6 %); "
                "watch nvidia-smi on that stage and stop before it runs out")
    if seq >= LONG_CONTEXT and response and response * 4 < seq:
        warnings.append(
            f"--seq-len {seq} budgets memory for {seq} tokens but --rollout-max-response-len is "
            f"{response}; size the response length from the sequence length (prompt + response "
            "<= seq-len)")
    if seq >= LONG_CONTEXT and cp == 1:
        warnings.append(
            f"--seq-len {seq} with --context-parallel 1 keeps the whole sequence on every TP group; "
            "the checkpoint and working-set terms above grow linearly with it")
    from ..rl.engine import backends

    k31 = backends.module("kimi_k31_model", "miles")
    moe_on_busiest = sum(1 for layer in range(sum(split[:busiest]), sum(split[:busiest + 1]))
                         if _layer_kind(layer, num_layers) != "dense")
    host_optimizer = moe_on_busiest * num_trainable / ep * k31.EXPERT_PARAMETERS * (12 * offload) / 1024 ** 3
    rnd = lambda v: round(v, 1)  # noqa: E731
    return {
        "host_optimizer_gib_per_gpu": rnd(host_optimizer),
        "estimated": True,
        "rough": False,
        "calibrated": True,
        "per_gpu_gib": rnd(peak),
        "busiest_stage": busiest,
        "pipeline_split": split,
        "tokens_per_gpu": int(tokens_per_gpu),
        "stages_gib": [{k: (rnd(v) if isinstance(v, float) else v) for k, v in st.items()} for st in stages],
        "capacity_gib": None if visible is None else rnd(visible),
        "budget_gib": None if budgets is None else {k: rnd(v) for k, v in budgets.items()},
        "expandable_segments": es_on,
        "verdict": verdict,
        "parts_gib": {k: rnd(stages[busiest][k]) for k in ("weights", "checkpoints", "transient", "residual")},
        "assumptions": [
            "per_gpu_gib is the torch allocated peak of the busiest pipeline stage (not nvidia-smi: "
            "add the allocator's reserve and about 22 GiB of CUDA/NCCL)",
            "1F1B: stage s holds PP - s microbatches of checkpoints",
            "the working set is linear in tokens per GPU (calibrated at TP4/TP8, 16384-32768 tokens)",
            "layer kinds follow the full K3.1 layout by index (a cut model's attention layers may differ)",
            "no activation offload, no CUDA graphs",
        ],
        "warnings": warnings,
    }


# --- host memory of the full form (trainer-1m host memory section, measured) ---------------------
# Host peak of a trainer node ~ HOST_FIT[0] + HOST_FIT[1] x O GiB, O the node's host optimizer state
# (12 B x trainable parameters x --rl-optimizer-offload-fraction): fitted on c1, a3 and d1 (one node,
# DP 1, so EDP 1), within 4.1 %. Beyond HOST_FIT_MAX_O_GIB of O the fit is extrapolated.
HOST_FIT = (58.6, 1.918)
HOST_FIT_MAX_O_GIB = 354.4
# (name, O GiB, measured host peak GiB) of those runs
HOST_FIT_POINTS = (("c1-l4-tp4cp2-ep8", 35.4, 126.5), ("a3-l4-tp8cp1-ep8", 70.9, 186.9),
                   ("d1-l16-tp8cp1-ep8", 354.4, 738.3))
# node 0 also reads the sample buffer ahead (YETO_SAMPLE_BUFFER_MAX_INFLIGHT_BYTES; unset: the
# recommended 262k cap is assumed, batch_reader.RECOMMENDED_262K_INFLIGHT_BYTES) and runs the Ray head
DEFAULT_INFLIGHT_GIB = 64.0
# Ray head, the trainer processes and the launcher's containers: image_smoke.HOST_BASE_GIB (not imported:
# image_smoke reaches this module back through modal_islands; a test keeps the two equal)
NODE0_BASE_GIB = 8.0
# the node scratch floor: what an inventory without scratch_min_free_gib gets, at least the
# preflight's old fixed floor; a cut stage is the node's optimizer state, a release is staged twice,
# and the writing nodes keep their files of the last published release as their baseline
# (release_baseline: node_baseline)
SCRATCH_FLOOR_GIB = 2000.0
SCRATCH_RELEASE_COPIES = 2
SCRATCH_SLACK = 1.1
# opt-in --rl-release-direct-stream: bounded per-node trainer send buffer (encode workers + inflight chunks;
# 256 MiB at the default 8 MiB chunk size, capped at 1024 MiB)
DIRECT_STREAM_TRAINER_BUFFER_MIB = 256
DIRECT_STREAM_TRAINER_BUFFER_MAX_MIB = 1024
DIRECT_STREAM_BUFFER_CHUNKS = 24


def direct_stream_trainer_buffer_mib(args) -> int:
    """Bounded per-node host send buffer (MiB) when ``--rl-release-direct-stream`` is enabled (0 when off)."""
    if not getattr(args, "rl_release_direct_stream", False):
        return 0
    chunk_mib = max(1, int(getattr(args, "rl_release_stream_chunk_mib", 8) or 8))
    return min(DIRECT_STREAM_TRAINER_BUFFER_MAX_MIB,
               max(DIRECT_STREAM_TRAINER_BUFFER_MIB, DIRECT_STREAM_BUFFER_CHUNKS * chunk_mib))


def archive_pending_copies(args) -> int:
    """Queued async archive snapshots per node when ``--rl-release-direct-stream`` runs with
    ``--rl-release-store-archive`` set to ``async`` (0 when direct stream is off, or archive is
    ``sync`` / ``off``)."""
    if not getattr(args, "rl_release_direct_stream", False):
        return 0
    archive = getattr(args, "rl_release_store_archive", None) or "async"
    if archive != "async":
        return 0
    return max(0, int(getattr(args, "rl_release_archive_max_pending", 2) or 0))


# --- synced (decoupled DiLoCo / full-parameter sync) trainer islands: what the sync holds on the host --
# Where the island's authoritative fragments (the anchor of every fragment, 4 B x its parameters) sit:
#   "owner" (default): each anchor sits on the node of its owner rank (#998,
#            yeto.rl.adapters.miles.full_parameter.owner_nodes: node-affine stores and delta tasks), so a
#            node holds 4 B x the parameters its own ranks own and stages only the in-flight broadcast
#            fragments it owns; node 0 also holds the chunks it forwards to the owner nodes, at most
#            YETO_FULL_PARAMETER_OWNER_PUT_INFLIGHT (default 4) chunks of 256 MiB at a time;
#   "node0": the driver path (YETO_FULL_PARAMETER_OWNER_NODE_SYNC=0): the island driver ray.put()s every
#            anchor and every staged broadcast into node 0's object store.
SYNCED_ANCHOR_PLACEMENTS = ("node0", "owner")
SYNCED_ANCHOR_PLACEMENT = "owner"
SYNCED_ANCHOR_BYTES = 4  # FP32 anchor per trainable parameter
SYNCED_DEFAULT_PIPELINE = 2  # run_flags.FULL_PARAMETER_ASYNC_DEFAULT_PIPELINE (--rl-sync-fragment-pipeline)
SYNCED_DEFAULT_FRAGMENT_BYTES = 2 << 30  # --rl-sync-fragment-max-bytes default (rl_args)
# owner_nodes.OWNER_NODE_SYNC_ENV / OWNER_PUT_INFLIGHT_ENV / DEFAULT_OWNER_PUT_INFLIGHT (an adapter module:
# the launch layer does not import it; a test keeps the values equal) and the stream's chunk bound
# (full_parameter_stream.RoleStreamConfig.max_chunk_bytes)
OWNER_NODE_SYNC_ENV = "YETO_FULL_PARAMETER_OWNER_NODE_SYNC"
OWNER_PUT_INFLIGHT_ENV = "YETO_FULL_PARAMETER_OWNER_PUT_INFLIGHT"
DEFAULT_OWNER_PUT_INFLIGHT = 4
SYNC_CHUNK_BYTES = 256 << 20


def synced_anchor_placement(env: dict[str, str]) -> str:
    """The placement the island runs with: ``node0`` when the owner-node path is turned off."""
    off = env.get(OWNER_NODE_SYNC_ENV, "auto").strip().lower() in ("0", "off", "false", "no")
    return "node0" if off else SYNCED_ANCHOR_PLACEMENT


def _owner_put_inflight(env: dict[str, str]) -> int:
    try:
        return max(1, int(env.get(OWNER_PUT_INFLIGHT_ENV, DEFAULT_OWNER_PUT_INFLIGHT)))
    except ValueError:
        return DEFAULT_OWNER_PUT_INFLIGHT


def synced_full_parameter_island(args) -> bool:
    """A trainer island behind the full-parameter sync (``--tuning full`` with the
    ``full-parameter`` preset, not ``--rl-single-island-no-sync``): it keeps an FP32 anchor
    of every fragment and stages broadcasts on the host. A buffer trainer (no sync) never is."""
    from ..rl.engine.selection import FULL_PARAMETER_SYNC_PRESET

    return (getattr(args, "tuning", None) == "full"
            and getattr(args, "rl_sync_preset", None) == FULL_PARAMETER_SYNC_PRESET
            and not getattr(args, "rl_single_island_no_sync", False)
            and getattr(args, "rl_sample_role", None) != "sampler")


def _synced_terms(args, owned_params: list[float], *, placement: str, env: dict[str, str]) -> dict[str, Any]:
    """Per node GiB the full-parameter sync adds on a synced island's hosts: the anchors and
    the in-flight broadcasts (``--rl-sync-fragment-pipeline`` fragments of at most
    ``--rl-sync-fragment-max-bytes``), placed per ``placement`` (SYNCED_ANCHOR_PLACEMENTS).
    ``owner``: a node that owns parameters stages its own in-flight fragments (at most the
    pipeline's, and no more than it owns), node 0 also the chunks it forwards."""
    if placement not in SYNCED_ANCHOR_PLACEMENTS:
        raise ValueError(f"anchor placement {placement!r}: expected one of {SYNCED_ANCHOR_PLACEMENTS}")
    gib = 1024 ** 3
    pipeline = max(1, int(getattr(args, "rl_sync_fragment_pipeline", None) or SYNCED_DEFAULT_PIPELINE))
    fragment = int(getattr(args, "rl_sync_fragment_max_bytes", None) or SYNCED_DEFAULT_FRAGMENT_BYTES)
    inflight = pipeline * fragment / gib
    nodes = len(owned_params)
    forward = 0.0
    if placement == "node0":
        whole = sum(owned_params) * SYNCED_ANCHOR_BYTES / gib
        anchor = [whole if n == 0 else 0.0 for n in range(nodes)]
        staged = [inflight if n == 0 else 0.0 for n in range(nodes)]
    else:
        anchor = [p * SYNCED_ANCHOR_BYTES / gib for p in owned_params]
        staged = [min(inflight, a) for a in anchor]  # only the fragments the node owns
        if nodes > 1:  # node 0 forwards the chunks of the other nodes' fragments
            forward = _owner_put_inflight(env) * SYNC_CHUNK_BYTES / gib
            staged[0] += forward
    return {"anchor_placement": placement, "anchor_gib_per_node": anchor, "inflight_broadcast_gib_per_node": staged,
            "pipeline": pipeline, "fragment_max_bytes": fragment, "node0_forward_gib": forward,
            "trainable_params": int(round(sum(owned_params)))}


def release_bytes(num_trainable: int, moe_layers: int, expert_params: int = 33_030_144) -> float:
    """Bytes of one K3.1 policy release: the trainable experts in MXFP4 (4.25 bits a value; the
    release carries no other trainable tensor). 128 experts x 92 layers: 206.6 GB (measured 207).
    The formula is the release lag estimate's (``yeto.rl.engine.sample_roles.release_bytes``)."""
    from ..rl.engine.sample_roles import release_bytes as release_size

    return release_size(num_trainable, moe_layers, expert_params)


def _inflight_gib(env: dict[str, str]) -> tuple[float, bool]:
    """(GiB, assumed) of node 0's sample-buffer read-ahead cap; unset, 0 or unreadable: the default."""
    from ..rl.engine.batch_reader import inflight_bytes_limit

    try:
        limit = inflight_bytes_limit(env)
    except ValueError:
        limit = None
    return (DEFAULT_INFLIGHT_GIB, True) if not limit else (limit / 1024 ** 3, False)


def host_estimate(args, *, num_trainable: int, moe_layers: int, num_nodes: int,
                  cards_per_node: int, anchor_placement: str | None = None) -> dict[str, Any]:
    """Host memory (GiB) of every node of a K3.1 full-form trainer of ``num_nodes`` x
    ``cards_per_node`` cards; no ``config.json`` needed (``kimi_k31.model`` constants).

    Card r sits on pipeline stage r // (world / PP) (Megatron rank order tp-cp-ep-dp-pp) and holds
    num_trainable / EP trainable experts of each MoE layer of its stage. Megatron's distributed
    optimizer shards their fp32 master and Adam moments over the expert data-parallel group,
    EDP = TP x CP x DP / EP ranks, and --rl-optimizer-offload-fraction F of that sits on the host:
    O(node) = sum over its cards of MoE layers x num_trainable / EP x expert params x 12 B x F / EDP
    (6 B with --rl-precision-aware-optimizer). Need(node) = HOST_FIT through O, node 0 plus the
    sample-buffer read-ahead cap and NODE0_BASE_GIB. The EDP sharding is derived from
    Megatron's distributed optimizer, not measured (every fit point ran EDP 1).

    A synced island (:func:`synced_full_parameter_island`: the full-parameter sync, e.g. a
    decoupled DiLoCo learner) also holds the sync's FP32 anchors (4 B x trainable parameter)
    and its in-flight broadcasts (pipeline x fragment bound) on the host, placed per
    ``anchor_placement`` (None: :func:`synced_anchor_placement`); they add to Need(node) and the
    record gains ``synced`` (also the audit's raw sum: anchor + O + in-flight, no fit). A
    buffer trainer's record is unchanged."""
    from ..rl.engine import backends

    k31 = backends.module("kimi_k31_model", "miles")
    tp = max(1, int(getattr(args, "tensor_parallel", 1) or 1))
    pp = max(1, int(getattr(args, "pipeline_parallel", 1) or 1))
    ep = max(1, int(getattr(args, "expert_parallel", 1) or 1))
    cp = max(1, int(getattr(args, "context_parallel", 1) or 1))
    nodes, cards = max(1, int(num_nodes)), max(1, int(cards_per_node))
    world = nodes * cards
    dp = max(1, world // (tp * pp * cp))
    edp = max(1, tp * cp * dp // ep)
    num_layers = moe_layers + 1  # first_k_dense_replace = 1
    env = _env_settings(args)
    split = pipeline_split(num_layers, pp, *_split_flags(env.get("YETO_MILES_TRAIN_EXTRA_ARGV", "")))
    starts = [sum(split[:s]) for s in range(len(split))]
    moe_per_stage = [sum(1 for layer in range(a, a + n) if _layer_kind(layer, num_layers) != "dense")
                     for a, n in zip(starts, split)]
    offload = min(1.0, max(0.0, float(getattr(args, "rl_optimizer_offload_fraction", 0.0) or 0.0)))
    state_bytes = 6 if getattr(args, "rl_precision_aware_optimizer", False) else 12
    gib = 1024 ** 3
    per_stage_ranks = max(1, world // pp)
    card_state = [moe_per_stage[min(pp - 1, r // per_stage_ranks)] * num_trainable / ep
                  * k31.EXPERT_PARAMETERS * state_bytes / edp / gib for r in range(world)]
    state = [sum(card_state[n * cards:(n + 1) * cards]) for n in range(nodes)]  # whole state, F = 1
    host_o = [s * offload for s in state]
    inflight, assumed = _inflight_gib(env)
    fit = [HOST_FIT[0] + HOST_FIT[1] * o for o in host_o]
    need = [f + (inflight + NODE0_BASE_GIB if n == 0 else 0.0) for n, f in enumerate(fit)]
    synced = None
    if synced_full_parameter_island(args):
        # the parameters each node's ranks own (one owner per EDP group): card_state / state bytes / EDP
        owned = [sum(card_state[c] for c in range(n * cards, (n + 1) * cards)) * gib / state_bytes
                 for n in range(nodes)]
        synced = _synced_terms(args, owned, placement=anchor_placement or synced_anchor_placement(env), env=env)
        extra = [a + b for a, b in zip(synced["anchor_gib_per_node"], synced["inflight_broadcast_gib_per_node"])]
        need = [v + e for v, e in zip(need, extra)]
        synced["audit_raw_gib_per_node"] = [
            o + e + (inflight + NODE0_BASE_GIB if n == 0 else 0.0) for n, (o, e) in enumerate(zip(host_o, extra))]
    stream_buf_mib = direct_stream_trainer_buffer_mib(args)
    stream_buf_gib = stream_buf_mib / 1024.0
    if stream_buf_mib > 0:
        need = [v + stream_buf_gib for v in need]
    busiest = max(range(nodes), key=lambda n: need[n])
    notes, warnings = [], []
    if edp > 1:
        notes.append(f"derived: the optimizer state is sharded over EDP {edp} (TP{tp} x CP{cp} x DP{dp} / EP{ep}) "
                     "as Megatron's distributed optimizer does; every measured point ran EDP 1")
        warnings.append(
            f"Kimi-K3.1 host memory: EDP {edp} shards the host optimizer state ({max(host_o):.0f} GiB per node "
            "after sharding); derived from Megatron's distributed optimizer, not measured: sample "
            "/proc/meminfo on node 0 in the first steps")
    if max(host_o) > HOST_FIT_MAX_O_GIB:
        notes.append(f"extrapolated: {max(host_o):.0f} GiB of host optimizer state per node is beyond the "
                     f"largest measured point ({HOST_FIT_MAX_O_GIB:g} GiB)")
    if assumed:
        notes.append(f"{INFLIGHT_ENV} unset (or 0): node 0's sample-buffer read-ahead is taken as "
                     f"{DEFAULT_INFLIGHT_GIB:g} GiB")
    rnd = lambda v: round(v, 1)  # noqa: E731
    record = {
        "need_gib_per_node": rnd(need[busiest]),
        "busiest_node": busiest,
        "nodes_gib": [rnd(v) for v in need],
        "host_optimizer_gib_per_node": [rnd(v) for v in host_o],
        "optimizer_state_gib_per_node": [rnd(v) for v in state],
        "fit_gib": [rnd(v) for v in fit],
        "node0_extra_gib": {"sample_buffer_inflight": rnd(inflight), "base": NODE0_BASE_GIB},
        "offload_fraction": offload,
        "edp": edp,
        "data_parallel": dp,
        "pipeline_split": split,
        "derived": edp > 1,
        "extrapolated": max(host_o) > HOST_FIT_MAX_O_GIB,
        "basis": (f"{HOST_FIT[0]:g} + {HOST_FIT[1]:g} x O GiB (O = {state_bytes} B x trainable params on the node x "
                  f"offload {offload:g} / EDP {edp}); node 0 + {inflight:g} GiB sample-buffer read-ahead "
                  f"+ {NODE0_BASE_GIB:g} GiB"),
        "notes": notes,
        "warnings": warnings,
    }
    if synced is not None:
        for key in ("anchor_gib_per_node", "inflight_broadcast_gib_per_node", "audit_raw_gib_per_node"):
            synced[key] = [rnd(v) for v in synced[key]]
        synced["basis"] = (f"+ {SYNCED_ANCHOR_BYTES} B x {synced['trainable_params']:,} trainable parameters of FP32 "
                           f"anchors ({'all on node 0' if synced['anchor_placement'] == 'node0' else 'on the owner nodes'})"
                           f" + {synced['pipeline']} in-flight broadcast fragments of at most "
                           f"{synced['fragment_max_bytes'] / 1024 ** 3:g} GiB"
                           + (f" on their owner nodes, node 0 + {synced['node0_forward_gib']:g} GiB of forwarded chunks"
                              if synced['anchor_placement'] == 'owner' else ""))
        record["synced"] = synced
        record["basis"] += " " + synced["basis"]
    if stream_buf_mib > 0:
        record["direct_stream_buffer_gib"] = round(stream_buf_gib, 3)
        record["basis"] += f" + {stream_buf_gib:g} GiB direct-stream send buffer per node ({stream_buf_mib} MiB)"
    return record


# what a trainer node's baseline copy of the last published release adds to its scratch (node_baseline)
BASELINE_SHARE, BASELINE_WHOLE, BASELINE_DELTA_BASE, BASELINE_NONE = "share", "whole", "delta_base", "none"


def node_baseline(args, nodes: int) -> str:
    """Where the trainer keeps its baseline copy of the last published release
    (``yeto.rl.engine.release_baseline``) and so what it adds to a node's scratch: every
    node writes its share (:data:`BASELINE_SHARE`: the release over the nodes; with a
    delta chain it is also the node's delta base, ``release_nodes``); one node
    writes the whole release (``sample_roles.release_writer_reason``) without a delta chain
    (:data:`BASELINE_WHOLE`) or with one (:data:`BASELINE_DELTA_BASE`: nothing more, node
    0's baseline is its delta base, one of the two staged releases);
    ``--rl-release-no-flip-baseline`` without a delta chain keeps none
    (:data:`BASELINE_NONE`)."""
    from yeto.rl.engine.sample_roles import release_writer_reason

    delta = int(getattr(args, "rl_release_delta_full_every", 0) or 0) > 0
    if not delta and getattr(args, "rl_release_no_flip_baseline", False):
        return BASELINE_NONE
    if release_writer_reason(args, nodes) is None:
        return BASELINE_SHARE
    return BASELINE_DELTA_BASE if delta else BASELINE_WHOLE


def _trainer_nodes(host: dict[str, Any]) -> int:
    return max(1, len(host.get("nodes_gib") or host["optimizer_state_gib_per_node"]))


def scratch_need(host: dict[str, Any], *, num_trainable: int, moe_layers: int,
                 baseline: str = BASELINE_SHARE, archive_pending_copies: int = 0,
                 archive_share_whole: bool = False) -> dict[str, Any]:
    """The node scratch floor of an inventory without ``scratch_min_free_gib``: one cut
    stage (the node's whole optimizer state, ``host["optimizer_state_gib_per_node"]``),
    SCRATCH_RELEASE_COPIES staged releases (:func:`release_bytes`) and the baseline copy
    (``node_copy_gib``, :func:`node_baseline`: a node's share, the whole release, or
    nothing more), plus any queued async archive snapshots when ``--rl-release-direct-stream``
    runs with ``--rl-release-store-archive`` set to ``async`` (``archive_pending_copies``),
    with SCRATCH_SLACK, at least SCRATCH_FLOOR_GIB."""
    release = release_bytes(num_trainable, moe_layers) / 1024 ** 3
    cut = max(host["optimizer_state_gib_per_node"])
    copy = {BASELINE_SHARE: release / _trainer_nodes(host), BASELINE_WHOLE: release}.get(baseline, 0.0)
    pending = max(0, int(archive_pending_copies))
    archive_unit = (release if (archive_share_whole or baseline in (BASELINE_WHOLE, BASELINE_DELTA_BASE))
                    else release / _trainer_nodes(host))
    archive_gib = pending * archive_unit
    derived = cut + (SCRATCH_RELEASE_COPIES * release + copy + archive_gib) * SCRATCH_SLACK
    need = max(SCRATCH_FLOOR_GIB, derived)
    staged = f"{SCRATCH_RELEASE_COPIES} releases x {release:.0f} GiB"
    releases = {BASELINE_SHARE: f"({staged} + each node's baseline share {copy:.0f} GiB)",
                BASELINE_WHOLE: f"({staged} + node 0's baseline {copy:.0f} GiB: one writer)",
                BASELINE_DELTA_BASE: f"{staged} (one writer: node 0's baseline is its delta base, one of them)",
                }.get(baseline, staged)
    if pending > 0:
        releases = f"({releases} + {pending} async archive pending x {archive_unit:.0f} GiB = {archive_gib:.0f} GiB)"
    record: dict[str, Any] = {
        "need_gib": round(need, 1), "release_gib": round(release, 1), "cut_stage_gib": round(cut, 1),
        "node_copy_gib": round(copy, 1),
        "basis": (f"max({SCRATCH_FLOOR_GIB:g}, one cut stage {cut:.0f} GiB + {releases} x {SCRATCH_SLACK:g} "
                  f"= {derived:.0f}) GiB ({num_trainable} trainable experts x {moe_layers} MoE layers)"),
    }
    if pending > 0:
        record["archive_queue_gib"] = round(archive_gib, 1)
        record["archive_max_pending"] = pending
    return record


def _launch_selection(args) -> dict[str, Any] | None:
    """The selection summary of a K3.1 full-form launch (a valid ``slot_order``
    ``--rl-expert-selection``), else None (an invalid selection: the launch checks refuse it
    with their own message)."""
    if getattr(args, "rl_model_recipe", None) != "kimi_k31" or getattr(args, "tuning", None) != "full":
        return None
    try:
        return check_expert_selection(args)
    except ValueError:
        return None


def host_estimate_for_launch(args, spec) -> dict[str, Any] | None:
    """:func:`host_estimate` of the trainer island ``spec`` of a K3.1 full-form launch, else None."""
    summary = _launch_selection(args)
    if summary is None:
        return None
    return host_estimate(args, num_trainable=summary["num_trainable"], moe_layers=summary["moe_layers"],
                         num_nodes=int(getattr(spec, "num_nodes", 1) or 1),
                         cards_per_node=int(getattr(spec, "gpus_per_node", 1) or 1))


def _archive_share_whole(args, nodes: int) -> bool:
    from yeto.rl.engine.sample_roles import release_writer_reason

    return release_writer_reason(args, nodes) is not None


def scratch_need_for_launch(args, spec) -> dict[str, Any] | None:
    """:func:`scratch_need` of the trainer island ``spec`` of a K3.1 full-form launch (the floor
    its dry-run plan carries as ``scratch_need_gib``), else None."""
    summary = _launch_selection(args)
    host = host_estimate_for_launch(args, spec) if summary is not None else None
    if host is None:
        return None
    nodes = _trainer_nodes(host)
    pending = archive_pending_copies(args)
    return scratch_need(host, num_trainable=summary["num_trainable"], moe_layers=summary["moe_layers"],
                        baseline=node_baseline(args, nodes), archive_pending_copies=pending,
                        archive_share_whole=bool(pending and _archive_share_whole(args, nodes)))


# --rl-routed-expert-qat mxfp4 with --inner-lr at or below this: stored Kimi-K3.1 releases at
# lr 1e-6 and 1e-5 changed none of 4.0e9 decoded MXFP4 values (offline, 2026-12-08)
QAT_FROZEN_LR = 1e-5


def qat_lr_advisory(args) -> str | None:
    """The advisory of a K3.1 run that trains its routed experts with MXFP4 QAT at
    ``--inner-lr`` <= :data:`QAT_FROZEN_LR`, else None. It never refuses the launch."""
    if getattr(args, "rl_model_recipe", None) != "kimi_k31" or getattr(args, "rl_routed_expert_qat", None) != "mxfp4":
        return None
    if getattr(args, "rl_mxfp4_rounding", None) == "sr":
        return None
    lr = getattr(args, "inner_lr", None)
    if lr is None or float(lr) > QAT_FROZEN_LR:
        return None
    return (f"--inner-lr {float(lr):g} with --rl-routed-expert-qat mxfp4: at lr <= {QAT_FROZEN_LR:g} the released "
            "MXFP4 experts are expected not to change for hundreds of steps: the fp32 master's updates stay below "
            "half a quantization step, so the samplers and the QAT forward keep the same values. Measured on stored "
            "Kimi-K3.1 releases: 0 of 4.0e9 values changed at lr 1e-6 and 1e-5; one step at lr 2.5e-5 changed "
            "9.4e-4 of them, one at 3e-4 0.5-0.7 %. Watch fp4_value_changed_frac of rl_policy_released (the "
            "dashboard's MXFP4 flips chart) and the monitor.health_flips_floor alert (yeto breaker check: "
            "flips_floor). The run starts as configured")


def _refusal(estimate: dict[str, Any], gpu: str | None) -> str:
    """The text of a refused busiest stage: its estimate, the budget, what to change."""
    budget = estimate["budget_gib"] or {}
    stage = estimate["busiest_stage"]
    if estimate["verdict"] == VERDICT_OVER_ES:
        what = (f"above the {budget['expandable_segments']:g} GiB budget of {gpu} even with expandable "
                "segments; raise --context-parallel or --pipeline-parallel, rebalance the split "
                "(--decoder-first/last-pipeline-num-layers in YETO_MILES_TRAIN_EXTRA_ARGV), lower --seq-len "
                "or --rl-max-tokens-per-gpu, or train fewer experts")
    else:
        what = (f"above the {budget['no_expandable_segments']:g} GiB that ran on {gpu} without expandable "
                f"segments (with them: {budget['expandable_segments']:g} GiB); set "
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (--island-env or --modal-env) or shrink "
                "the stage")
    return (f"Kimi-K3.1 full form: stage {stage} of {'/'.join(map(str, estimate['pipeline_split']))} "
            f"layers peaks at about {estimate['per_gpu_gib']:g} GiB allocated per GPU, {what}")


def check_full_form(args, specs) -> dict[str, Any] | None:
    """Selection check + memory estimates of a K3.1 ``--tuning full`` launch.

    Refuses (``PreflightError``) a busiest stage over the GPU budget under
    ``--preflight-memory error`` (the default; ``warn``: a warning, ``off``: not checked), prints
    every other warning to stderr and returns the record the dry-run plan carries
    (``kimi_k31_full``; ``memory.host_need_gib_per_node`` is the host floor ``yeto preflight
    --plan`` reads; ``advisories``: :func:`qat_lr_advisory`, also on stderr)."""
    import sys

    if getattr(args, "rl_model_recipe", None) != "kimi_k31" or getattr(args, "tuning", None) != "full":
        return None
    summary = check_expert_selection(args)
    if summary is None:
        return None
    from ..launch_preflight import PreflightError, memory_config

    mode, _margin = memory_config(args)
    gpu = specs[0].gpu if specs else None
    estimate = memory_estimate(args, num_trainable=summary["num_trainable"],
                               moe_layers=summary["moe_layers"], gpu=gpu)
    if estimate["verdict"] in VERDICTS_REFUSED and mode != "off":
        text = _refusal(estimate, gpu)
        if mode == "error":
            raise PreflightError(f"[preflight] STOP: {text}\n[preflight]   no cloud resource was created; "
                                 "switch: --preflight-memory {error,warn,off}")
        estimate["warnings"] = [w for w in estimate["warnings"] if not w.startswith("Kimi-K3.1 full form (")]
        estimate["warnings"].insert(0, f"{text} (--preflight-memory warn: continuing anyway)")
    elif mode == "off":
        estimate["warnings"] = [w for w in estimate["warnings"] if not w.startswith("Kimi-K3.1 full form (")]
    host_warnings: list[str] = []
    if specs:
        host = host_estimate(args, num_trainable=summary["num_trainable"], moe_layers=summary["moe_layers"],
                             num_nodes=int(getattr(specs[0], "num_nodes", 1) or 1),
                             cards_per_node=int(getattr(specs[0], "gpus_per_node", 1) or 1))
        nodes = _trainer_nodes(host)
        pending = archive_pending_copies(args)
        scratch = scratch_need(host, num_trainable=summary["num_trainable"], moe_layers=summary["moe_layers"],
                               baseline=node_baseline(args, nodes), archive_pending_copies=pending,
                               archive_share_whole=bool(pending and _archive_share_whole(args, nodes)))
        estimate.update(host_need_gib_per_node=host["need_gib_per_node"], host=host,
                        scratch_need_gib=scratch["need_gib"], scratch=scratch)
        host_warnings = host["warnings"]
    from ..cost.guard import K31_FULL_LOAD_GRACE_MINUTES, default_load_grace_minutes

    given = getattr(args, "load_grace_minutes", None)
    grace = float(given) if given is not None else default_load_grace_minutes(args)
    load_warnings = []
    if grace < K31_FULL_LOAD_GRACE_MINUTES and not getattr(args, "no_cost_guard", False):
        load_warnings.append(
            f"--load-grace-minutes {grace:g}: a Kimi-K3.1 full-parameter trainer loads silently for "
            f"about 30-50 min before its first trained round; the cost guard's idle rule may stop it "
            f"(default for this recipe {K31_FULL_LOAD_GRACE_MINUTES:g})")
    record = {"expert_selection": summary, "memory": estimate,
              "cost_guard": {"load_grace_minutes": grace, "warnings": load_warnings}}
    advisory = qat_lr_advisory(args)
    if advisory is not None:
        record["advisories"] = [advisory]
    for message in (*summary["warnings"], *estimate["warnings"], *host_warnings, *load_warnings):
        print(f"[launcher] warning: {message}", file=sys.stderr)
    if advisory is not None:
        print(f"[launcher] advisory: {advisory}", file=sys.stderr)
    return record


def check_prm_v6_training_admission(
    *,
    recipe: str,
    total_gpus: int = 64,
    gpu: str = "B200",
    effective_host_ram_gib: float | None = None,
    active_banks: int = 64,
) -> dict[str, Any]:
    """Validate PRM-V6 training cluster admission on B200.

    Admitted:
    - 64-GPU PRM-V6 training (recipe == "kimi_k31_prm_v6", total_gpus >= 64, gpu == "B200").
    - Requires effective host RAM >= 1086 GiB (830 GiB SparseAdamW + 256 GiB OS/NCCL).
    - If active_banks > 64 (e.g. attempting 256 banks all at once requiring 3.31 TB > effective host RAM),
      it is rejected immediately.
    """
    if recipe != "kimi_k31_prm_v6":
        raise ValueError(f"recipe must be 'kimi_k31_prm_v6' for PRM-V6 admission, got {recipe!r}")

    if total_gpus < 64:
        raise ValueError(
            f"PRM-V6 4-wave CPT+OPD training requires 64 GPUs (8x8 B200 cluster), got {total_gpus} GPUs"
        )

    min_ram_gib = 1086.0
    if effective_host_ram_gib is not None and effective_host_ram_gib < min_ram_gib:
        raise ValueError(
            f"PRM-V6 training requires at least {min_ram_gib:.0f} GiB effective host RAM "
            f"(830 GiB SparseAdamW + 256 GiB OS/NCCL), node has {effective_host_ram_gib:.1f} GiB"
        )

    if active_banks > 64:
        all_banks_ram_gib = 3310.0
        if effective_host_ram_gib is not None and effective_host_ram_gib < all_banks_ram_gib:
            raise ValueError(
                f"PRM-V6 training attempted {active_banks} active banks requiring {all_banks_ram_gib:.0f} GiB "
                f"host RAM, which exceeds effective host RAM {effective_host_ram_gib:.1f} GiB; "
                "must partition into 4 waves of 64 banks"
            )

    return {
        "status": "admitted",
        "recipe": recipe,
        "total_gpus": total_gpus,
        "gpu": gpu,
        "active_banks": active_banks,
        "effective_host_ram_gib": effective_host_ram_gib,
    }


def check_prm_v6_serving_admission(
    *,
    recipe: str = "kimi_k31_prm_v6",
    gpu: str = "B200",
    nnodes: int = 2,
    gpus_per_node: int = 8,
    serving_mode: str = "hbm",
    active_banks: int = 64,
    effective_host_ram_gib: float | None = None,
) -> dict[str, Any]:
    """Validate PRM-V6 SGLang serving admission on B200.

    Strictly rejects:
    - Single-node 1x8 B200 (1.43 TiB HBM < 1.56 TB base weights).

    Admitted:
    - Multi-node nnodes >= 2:
      - 2x8 B200 with 64-bank hbm
      - 2x8 B200 with 256-bank ddr5_offload
      - 3x8 B200 with 256-bank hbm
    """
    if nnodes < 2:
        node_hbm_gib = gpus_per_node * B200_VISIBLE_GIB
        raise ValueError(
            f"PRM-V6 K3.1 serving on B200 strictly requires multi-node cluster (nnodes >= 2); "
            f"single node 1x{gpus_per_node} B200 ({node_hbm_gib:.1f} GiB) cannot fit 1.56 TB base weights"
        )

    total_hbm_gib = nnodes * gpus_per_node * B200_VISIBLE_GIB

    if active_banks == 256 and serving_mode == "hbm" and nnodes < 3:
        raise ValueError(
            f"PRM-V6 serving with all 256 banks in pure HBM requires at least 3 nodes (3x8 B200, ~4297 GiB HBM) "
            f"to fit 1.56 TB base + 1.24 TB 256-bank weights + KV cache; got {nnodes} nodes ({total_hbm_gib:.1f} GiB). "
            "Use nnodes >= 3 or switch to serving_mode='ddr5_offload'"
        )

    if serving_mode == "ddr5_offload":
        if effective_host_ram_gib is not None and effective_host_ram_gib < 1500.0:
            raise ValueError(
                f"PRM-V6 serving_mode='ddr5_offload' requires at least 1500 GiB effective host RAM "
                f"for 256 bank offload, node has {effective_host_ram_gib:.1f} GiB"
            )

    return {
        "status": "admitted",
        "recipe": recipe,
        "gpu": gpu,
        "nnodes": nnodes,
        "gpus_per_node": gpus_per_node,
        "total_hbm_gib": total_hbm_gib,
        "serving_mode": serving_mode,
        "active_banks": active_banks,
    }


__all__ = ["B200_VISIBLE_GIB", "SYNCED_ANCHOR_PLACEMENT", "SYNCED_ANCHOR_PLACEMENTS", "archive_pending_copies",
           "check_expert_selection", "check_full_form", "check_prm_v6_serving_admission",
           "check_prm_v6_training_admission", "direct_stream_trainer_buffer_mib",
           "host_estimate", "host_estimate_for_launch", "memory_estimate", "node_baseline", "qat_lr_advisory",
           "release_bytes", "scratch_need", "scratch_need_for_launch", "synced_full_parameter_island"]
