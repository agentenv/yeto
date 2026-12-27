#!/usr/bin/env python3
"""Yeto: efficient, low-cost post-training across clouds/regions via SkyPilot.

Example:
    yeto launch \
        --gpu aws:8xa100@us-east-2,aws:8xa100@us-east-1,aws:8xa100@us-west-2 \
        --model deepseek4flash \
        --data armand0e/claude-fable-5-claude-code \
        --loss-function cross_entropy

`launch` follows SkyPilot's UX: it detaches — by default
(`--controller head`) the run is handed to one small on-demand head VM
that hosts both the syncer and the fleet controller, so this machine is
not needed after submission; `--controller local` instead runs a
detached worker on this machine. Either way the CLI streams the run's
log and Ctrl-C detaches instead of killing anything. Re-attach with
`yeto logs <run>`, inspect with `yeto status`, stop with
`yeto down <run>`. Runs are named by `--cluster-prefix`. Bare flags
(`yeto --gpu ...`) still work and are treated as `yeto launch ...`.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time

from yeto.names import name_arg
from . import runs
from .exact_argparse import ExactArgumentParser
from .loss_names import LOSS_FUNCTIONS  # not .losses: that imports torch
from .rl.engine.run_flags import CLI, add_rl_flags
from .launch.syncer_region import default_syncer_region
from .status_metrics import render_tape_summary

SUBCOMMANDS = (
    "launch",
    "shape",
    "merge",
    "rl",
    "sample-diffusion",
    "status",
    "dashboard",
    "logs",
    "down",
    "stop-run",
    "_worker",
    "_head",
    "cost",
    "cleanup",
    "breaker",
    "island",
    "_reaper",
)




class _DefaultLR(float):
    """The --inner-lr default (an SFT learning rate): its type tells an unset flag
    from an explicit 3e-4 (yeto.launch.rl_args refuses it for full-parameter RL)."""


class _DefaultLoraAlpha(int):
    """Distinguish the SFT default from an explicit alpha when resuming Miles LoRA."""


DEFAULT_INNER_LR = _DefaultLR(3e-4)

def _add_launch_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--gpu",
        default=None,
        help="comma-separated learner clusters: cloud:[NODESx]COUNTxGPU[@region], "
        "e.g. aws:4x8xa100@us-east-2,gcp:8xa100@us-central1. Omit to plan the "
        "fleet automatically from --budget and/or --flops (yeto shape)",
    )
    p.add_argument(
        "--budget",
        type=float,
        default=None,
        help="auto-fleet only: $/hr budget for the planner (rejects --gpu)",
    )
    p.add_argument(
        "--flops",
        type=float,
        default=None,
        help="auto-fleet only: target effective TFLOPs for the planner (rejects --gpu)",
    )
    p.add_argument(
        "--confirm",
        action="store_true",
        help="auto-fleet only: launch the planned fleet without asking",
    )
    p.add_argument("--model", required=True, help="model alias (see yeto/models.py: gemma4, qwen35-9b, llama31-8b, gptoss-120b, flux, sd35, ...) or any HF id")
    p.add_argument(
        "--model-kind",
        choices=["auto", "causal-lm", "diffusion"],
        default="auto",
        help="training loop selector; auto infers diffusion for diffusion aliases, "
        "otherwise uses the causal-LM learner",
    )
    from .launch_preflight import add_cli_args as _add_preflight_args

    _add_preflight_args(p)  # launch-preflight-guards 1.2 / 2.4 / 3.1
    rl = p.add_argument_group("Miles RL")
    add_rl_flags(rl, CLI)  # yeto/rl/engine/run_flags.py is the single definition
    from yeto.rl.engine import backends as _rl_backends
    _rl_backends.module("elastic_hook", _rl_backends.DEFAULT_BACKEND).add_recommend_arguments(rl)  # elastic hook
    p.add_argument(
        "--output",
        default=None,
        help="where the fine-tuned model lands: any sky-supported object "
        "store URI (s3://, gs://, r2://, oci://, ...) or hf://org/repo "
        "(the head uploads and then TERMINATES ITSELF — a "
        "fully self-cleaning run), or a local path / omitted (artifact "
        "stays on the head, which is kept up)",
    )
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument(
        "--data",
        help="fine-tuning data: HF dataset id, local path (dir/file of "
        "jsonl/json/parquet or a save_to_disk dir), or a cloud URI "
        "(s3://, gs://, r2://, ...) — non-HF sources are shipped to learners "
        "via SkyPilot file mounts; rows are messages-format chat traces",
    )
    data.add_argument(
        "--data-mix",
        default=None,
        metavar="SPEC",
        help="RL with --rl-data-split dispense: several prompt data sets "
        "with weights, 'a.jsonl=0.7,org/ds@rev=0.3' (local paths or HF ids with "
        "an optional @revision). The launcher writes them into one prompt file "
        "(the run's --data); the dispenser interleaves them so that any prefix of "
        "the rows given out is within one row of the weights",
    )
    p.add_argument(
        "--data-format",
        choices=["auto", "openai", "sharegpt", "alpaca"],
        default="auto",
        help="causal-LM row schema; auto detects standard OpenAI messages, "
        "ShareGPT conversations, or Alpaca instruction/input/output rows",
    )
    p.add_argument(
        "--model-revision",
        default=None,
        help="HF model branch/tag/commit (resolved to an immutable commit before launch)",
    )
    p.add_argument(
        "--data-revision",
        default=None,
        help="HF dataset branch/tag/commit (resolved to an immutable commit before launch)",
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="deliberately execute code from the pinned model repository (off by default)",
    )
    def loss_spec(value: str) -> str:
        if value in LOSS_FUNCTIONS or value.startswith(("custom:", "pickle:")):
            return value
        raise argparse.ArgumentTypeError(
            f"expected one of {LOSS_FUNCTIONS} or custom:<file.py>[:<fn>]"
        )

    p.add_argument(
        "--loss-function",
        type=loss_spec,
        default="cross_entropy",
        help=f"one of {'|'.join(LOSS_FUNCTIONS)}, or custom:<file.py>[:<fn>] "
        "defining fn(logits, input_ids, weights) -> (summed_loss, num_tokens). "
        "num_tokens must count positive shifted target weights. "
        "Diffusion launches default cross_entropy to flow_matching in the "
        "learner task. Custom callables use legacy by-value pickle transport "
        "and therefore require --allow-unsafe-pickled-loss",
    )
    p.add_argument(
        "--allow-unsafe-pickled-loss",
        action="store_true",
        help="allow legacy custom/callable pickle transport (arbitrary code execution)",
    )
    p.add_argument("--loss-sha256", default=None, help=argparse.SUPPRESS)
    p.add_argument("--source-sha256", default=None, help=argparse.SUPPRESS)

    tune = p.add_argument_group("fine-tuning")
    tune.add_argument("--tuning", choices=["lora", "full"], default="lora")
    tune.add_argument(
        "--base-quantization",
        choices=["none", "nf4"],
        default="none",
        help="frozen-base storage for LoRA; nf4 enables bitsandbytes QLoRA "
        "on CUDA and requires --shard ddp",
    )
    tune.add_argument(
        "--shard",
        choices=["ddp", "fsdp"],
        default="ddp",
        help="torch backend multi-GPU strategy; fsdp shards the frozen base "
        "across the learner's GPUs/nodes (synced full tuning needs ddp) so the model no "
        "longer has to fit on one GPU",
    )
    tune.add_argument(
        "--island-backend",
        choices=["torch", "megatron"],
        default="torch",
        help="per-island trainer: 'torch' (FSDP2/DDP; any bf16 model that "
        "fits the island) or 'megatron' (Megatron-Core expert/tensor/pipeline "
        "parallelism, for large MoE whose experts must be sharded across the "
        "island). Both speak the same DiLoCo adapter sync to the syncer",
    )
    tune.add_argument(
        "--expert-parallel",
        type=int,
        default=None,
        help="megatron backend: expert-parallel degree. Unset means: the SFT learner "
        "fills the island (gpus_per_island / (tensor-parallel x pipeline-parallel)), "
        "the RL verl-Megatron island uses 1 (every expert on every trainer card)",
    )
    tune.add_argument("--tensor-parallel", type=int, default=1, help="megatron backend: TP degree")
    tune.add_argument("--pipeline-parallel", type=int, default=1, help="megatron backend: PP degree")
    tune.add_argument("--context-parallel", type=int, default=1,
                      help="RL ports (Miles) trainer: context-parallel degree (for long sequences); "
                           "the trainer world is TP x PP x CP x DP")
    tune.add_argument(
        "--train-on",
        choices=["assistant", "all"],
        default="assistant",
        help="which tokens carry loss: assistant-message tokens only (default) or every token",
    )
    tune.add_argument(
        "--assistant-mask-mode",
        choices=["native", "legacy"],
        default="native",
        help="assistant-only masking: require the tokenizer's exact native "
        "assistant mask (default), or explicitly use the legacy synthetic "
        "<|role|> compatibility format",
    )
    tune.add_argument(
        "--seed",
        type=int,
        default=0,
        help="causal-LM root seed; shared for model/adapter initialization, "
        "then deterministically separated by learner and rank for training",
    )
    tune.add_argument("--lora-r", type=int, default=16)
    tune.add_argument("--lora-alpha", type=int, default=_DefaultLoraAlpha(32))
    tune.add_argument(
        "--lora-targets",
        choices=[
            "auto",
            "attention",
            "attention-shared-expert",
            "attention-routed-experts",
            "all-linear",
        ],
        default="auto",
        help="adapter placement: attention-only, V4.1 attention + shared expert, expanded-V4 "
        "attention+routed-expert clones, every linear, or auto "
        "(attention for ordinary MoE and Kimi-K3.1 — router and routed experts "
        "stay frozen; all-linear must be named explicitly)",
    )
    parent = tune.add_mutually_exclusive_group()
    parent.add_argument(
        "--resume-from",
        default=None,
        help="continue the exact recipe recorded by a local/cloud Yeto LoRA artifact",
    )
    parent.add_argument(
        "--branch-from",
        default=None,
        help="start a new run from a local/cloud PEFT adapter and record lineage",
    )
    tune.add_argument(
        "--adapter-sha256",
        default=None,
        help="required attestation for a cloud --resume-from/--branch-from artifact",
    )
    tune.add_argument("--seq-len", type=int, default=2048)
    tune.add_argument(
        "--attention-backend",
        choices=["auto", "sdpa", "flash-attn-2"],
        default="auto",
        help="causal attention implementation: let Transformers choose, "
        "force PyTorch SDPA, or require pinned FlashAttention 2",
    )
    tune.add_argument(
        "--kernel-backend",
        choices=["native", "liger", "chunked"],
        default="native",
        help="causal SFT loss kernel: native (default), the pinned, "
        "binary-mask-only instance-scoped Liger fused-linear-CE lane "
        "(CUDA, --tuning lora --shard ddp), or chunked: a device-agnostic "
        "linear+CE that never materializes full-sequence logits "
        "(any device including Ascend, --shard ddp); model layers remain native",
    )
    tune.add_argument(
        "--gradient-checkpointing",
        choices=["auto", "on", "off"],
        default="auto",
        help="learner activation recomputation; 'auto' (default) enables it "
        "when the loaded base occupies more than half of VRAM; long-context "
        "runs on small models usually need 'on'",
    )
    tune.add_argument(
        "--loss-chunk-tokens",
        type=int,
        default=4096,
        help="tokens per logits chunk for --kernel-backend chunked; peak "
        "loss memory is about chunk * vocab * 12 bytes",
    )

    def int_or_auto(value: str):
        # duplicated from yeto/autobatch.py: importing it would pull torch
        # into the CLI path.
        return value if value == "auto" else int(value)

    tune.add_argument(
        "--micro-batch-size",
        type=int_or_auto,
        default="auto",
        help="per-GPU micro batch; with 'auto' (default), --grad-accum is the "
        "requested per-rank effective sequence batch and the probe chooses "
        "its largest fitting divisor",
    )
    tune.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="accumulation steps with an explicit micro batch; with 'auto', "
        "the requested per-rank effective sequence batch",
    )
    tune.add_argument("--inner-lr", type=float, default=DEFAULT_INNER_LR)
    tune.add_argument("--max-rows", type=int, default=None, help="cap dataset rows per learner")
    tune.add_argument(
        "--tokenize",
        choices=["stream", "preload"],
        default="stream",
        help="stream: async tokenization in DataLoader workers (default); preload: all upfront",
    )
    tune.add_argument(
        "--stream-workers",
        type=int,
        default=2,
        help="tokenizer worker processes per learner rank (stream mode)",
    )

    diffusion = p.add_argument_group("diffusion")
    diffusion.add_argument(
        "--diffusion-adapter",
        default=None,
        help="diffusion only: optional module:factory or file.py:factory hook "
        "for repos whose training step is not covered by the generic "
        "diffusers denoiser path",
    )
    diffusion.add_argument(
        "--diffusion-adapter-sha256", default=None, help=argparse.SUPPRESS
    )
    diffusion.add_argument(
        "--cache-latents",
        action="store_true",
        help="diffusion only: read cached VAE latents from --latent-column "
        "instead of encoding media in the training loop (off by default; "
        "Yeto no longer provides a built-in cache precompute step)",
    )
    diffusion.add_argument(
        "--cache-text-embeds",
        action="store_true",
        help="diffusion only: read cached text embeddings from "
        "--text-embeds-column instead of encoding prompts in the training loop "
        "(off by default; Yeto no longer provides a built-in cache precompute step)",
    )
    diffusion.add_argument("--image-column", default="image", help="diffusion raw media column")
    diffusion.add_argument("--video-column", default="video", help="diffusion raw video column")
    diffusion.add_argument("--prompt-column", default="prompt", help="diffusion prompt column")
    diffusion.add_argument("--latent-column", default="latents", help="diffusion cached latent column")
    diffusion.add_argument("--text-embeds-column", default="prompt_embeds", help="diffusion cached prompt-embedding column")
    diffusion.add_argument("--text-attention-mask-column", default="prompt_attention_mask", help="diffusion cached text attention-mask column")
    diffusion.add_argument("--pooled-text-embeds-column", default="pooled_prompt_embeds", help="diffusion cached pooled-embedding column")
    diffusion.add_argument("--height", type=int, default=None, help="diffusion image/video height override")
    diffusion.add_argument("--width", type=int, default=None, help="diffusion image/video width override")
    diffusion.add_argument(
        "--resize-mode",
        choices=["stretch", "center-crop"],
        default="stretch",
        help="diffusion raw media resize policy when height and width are set",
    )
    diffusion.add_argument("--num-frames", type=int, default=None, help="diffusion video frame count for bucketed datasets")
    diffusion.add_argument("--fps", type=float, default=None, help="diffusion video frame rate for model conditioning")
    diffusion.add_argument("--bucket-by-shape", action="store_true", help="diffusion only: batch rows by (frames, height, width)")
    diffusion.add_argument(
        "--diffusion-seed",
        type=int,
        default=None,
        help="diffusion only: reproducible model initialization, data order, timestep sampling, and noise",
    )
    diffusion.add_argument(
        "--diffusion-loss-weighting",
        choices=["none", "linear", "sigma", "snr", "min-snr"],
        default="none",
        help="diffusion only: optional timestep weighting for flow-matching MSE",
    )
    diffusion.add_argument(
        "--diffusion-min-snr-gamma",
        type=float,
        default=5.0,
        help="diffusion only: gamma for --diffusion-loss-weighting min-snr",
    )

    sync = p.add_argument_group("async sync")
    sync.add_argument("--total-steps", type=int, default=64,
                      help="outer steps T (one fragment each). RL: the islands' --global-rounds, i.e. sync rounds; with --rl-sync-preset full-parameter (asynchronous rounds) each island trains T x --fragments local steps")
    sync.add_argument("--fragments", type=int, default=8, help="fragments P (= sync interval H)")
    sync.add_argument("--quorum", type=int, default=1, help="minimum learners per outer step (K)")
    sync.add_argument(
        "--syncer-shards",
        type=int,
        default=1,
        help="split the syncer head into N processes by fragment range "
        "(each owns ~1/N of the parameters, momentum and checkpoint; "
        "islands route each fragment to its owner). 1 = one syncer. "
        "SFT torch causal-LM learners, or RL --rl-sync-preset full-parameter "
        "with --rl-sync-full-parameter-rounds async (actor only)",
    )
    sync.add_argument(
        "--syncer-weighted-fold",
        choices=("buffered", "streaming"),
        default="buffered",
        help="rounds with a quorum below all learners or token weights: "
        "buffered keeps every push until the round closes; streaming adds "
        "each push to a running weighted sum on arrival (less head memory, "
        "equal to buffered up to f32 rounding)",
    )
    sync.add_argument(
        "--external-learners",
        type=int,
        default=0,
        help="extra learner slots for machines the launcher cannot provision "
        "(e.g. a Mac running yeto.mlx.learner). The syncer waits for "
        "cloud learners + this many manual joins; the launch log prints the "
        "join command with the reserved --learner-id values",
    )
    sync.add_argument(
        "--grace-ms",
        type=int,
        default=1000,
        help="cap on the post-quorum grace window; the actual wait adapts "
        "per round to the learners' compute slack",
    )
    sync.add_argument(
        "--grace-gamma",
        type=float,
        default=0.8,
        help="safety margin on the adaptive grace slack (γ < 1)",
    )
    sync.add_argument(
        "--grace-tau",
        type=float,
        default=2.0,
        help="compute-overlap budget for the grace window, in inner steps (τ)",
    )
    sync.add_argument(
        "--sync-interval-steps",
        type=float,
        default=24.0,
        help="target sync interval H (inner steps per fragment between "
        "merges); the syncer adapts its round pacing to the measured "
        "learner step time. Never binds where WAN latency already spaces "
        "rounds wider. 0 disables",
    )
    sync.add_argument(
        "--pipeline",
        type=int,
        default=2,
        help="fragment sync rounds in flight at once (Decoupled DiLoCo's "
        "'two fragments in flight' at τ=2); 1 = serial rounds. Clamped to "
        "--fragments",
    )
    sync.add_argument(
        "--delta-correction",
        choices=["heloco", "none"],
        default="heloco",
        help="pre-merge correction of learner deltas against the outer "
        "momentum (HeLoCo, arXiv 2606.00271); shrinks/reorients stale "
        "deltas that oppose the global trajectory",
    )
    sync.add_argument("--outer-lr", type=float, default=0.7)
    sync.add_argument("--outer-momentum", type=float, default=0.9)
    sync.add_argument(
        "--outer-delayed-nesterov-period",
        type=int,
        default=None,
        metavar="N",
        help="Delayed Nesterov outer optimizer: update the outer momentum only every N syncs "
        "with the mean of their outer gradients; unset or 1 = plain Nesterov",
    )
    sync.add_argument(
        "--fragment-pattern",
        choices=["binpack", "strided"],
        default="binpack",
        help="fragment grouping: size-balanced bin-packing or depth-interleaved "
        "transformer layers (Streaming DiLoCo strided pattern)",
    )
    sync.add_argument(
        "--merge-alpha",
        type=float,
        default=0.5,
        help="local weight when a learner applies a broadcast fragment "
        "(0 = overwrite, 0.5 = keep half the in-flight local progress)",
    )
    sync.add_argument(
        "--wire-dtype",
        choices=["bf16", "f32", "q4"],
        default="bf16",
        help="WAN tensor encoding; q4 sends pushes as 4-bit E3M0 block-quantized "
        "deltas (~4x less learner egress; broadcasts stay bf16)",
    )
    sync.add_argument("--wan-streams", type=int, default=4, help="parallel TCP streams per learner")
    sync.add_argument(
        "--wan-stream-schedule",
        choices=("rr", "adaptive"),
        default="rr",
        help="full-parameter RL islands: rr = round-robin chunks over the streams; "
        "adaptive = send each chunk to the stream with the earliest estimated "
        "finish (backlog / measured rate), so slow streams carry less",
    )
    sync.add_argument(
        "--wan-stall-timeout",
        type=float,
        default=0.0,
        help="full-parameter RL islands: drop and redial the connection group when "
        "one stream holds bytes with no progress for this many seconds (also sets "
        "TCP_USER_TIMEOUT); the fragment is pushed again on the replayed PULL. 0 = off",
    )
    sync.add_argument(
        "--wan-probe-min-mbps",
        type=float,
        default=0.0,
        help="Miles RL islands: before loading the model, measure the upload rate to the "
        "actor syncer over --wan-streams connections; below this MB/s the island exits "
        "(code 75) and the launcher requests another container (--wan-probe-relaunches). 0 = off",
    )
    sync.add_argument(
        "--wan-probe-min-down-mbps",
        type=float,
        default=0.0,
        help="like --wan-probe-min-mbps, for the download rate from the syncer. 0 = off",
    )
    sync.add_argument("--wan-probe-mib", type=int, default=256,
                      help="bytes per direction of the link probe, in MiB")
    sync.add_argument(
        "--wan-probe-relaunches",
        type=int,
        default=2,
        help="containers the launcher may request again per island after a rejected link "
        "probe (also under --no-island-relaunch: the island never joined the session)",
    )

    infra = p.add_argument_group("infrastructure")
    infra.add_argument(
        "--spot",
        action="store_true",
        default=True,
        help="use spot instances for learners (default)",
    )
    infra.add_argument(
        "--on-demand",
        dest="spot",
        action="store_false",
        help="use on-demand instances for learners instead of spot",
    )
    infra.add_argument(
        "--spot-without-volume",
        action="store_true",
        help="RL spot islands on sky clouds: no per-island bucket volume for completed "
        "rollout groups (a preemption loses them). For clouds without a store credential, "
        "e.g. a single no-sync island whose run does not resume after a preemption",
    )
    infra.add_argument(
        "--modal-gpu-exact",
        action="store_true",
        help="Modal islands: request the exact GPU type (H100! -- Modal otherwise "
        "may upgrade H100 to H200) and fail at container start unless "
        "nvidia-smi reports it; use for bitwise comparisons",
    )
    infra.add_argument(
        "--modal-gpu-name",
        default=None,
        metavar="MODEL",
        help="Modal islands: fail at container start unless every GPU nvidia-smi reports "
        "is this model (e.g. 'NVIDIA A10': Modal A10G containers are an A10 or an A10G); "
        "use when runs must compare on one GPU model",
    )
    infra.add_argument(
        "--modal-retries",
        type=int,
        default=None,
        metavar="N",
        help="Modal islands: function retries after a failed island (default: the Modal "
        "runner's 10); acceptance runs use 0 so a learner exit is final",
    )
    infra.add_argument(
        "--modal-tape-volume",
        default=None,
        metavar="NAME",
        help="Modal islands: mirror each container's ~/yeto-output tape files into this "
        "Modal Volume (subdir <app>/l<learner>/rank<r>, committed every 30 s and at exit) "
        "and pull them into the local run dir (modal-tape/) when the run ends; default off",
    )
    infra.add_argument(
        "--modal-model-volume",
        default=None,
        metavar="NAME",
        help="Modal RL islands: mount this Modal Volume read-only at /mnt/yeto-models (the "
        "model-store path) and serve --model@--model-revision from its hf/<name>/<rev[:8]>/ "
        "snapshot (MANIFEST.json must carry that revision and all_ok); default off",
    )
    infra.add_argument(
        "--modal-memory-gib",
        type=int,
        default=None,
        metavar="GIB",
        help="Modal islands: container memory request = limit in GiB (default 32 GiB per GPU)",
    )
    infra.add_argument(
        "--modal-ephemeral-disk-gib",
        type=int,
        default=None,
        metavar="GIB",
        help="Modal islands: container disk in GiB (Ray spills its object store here). "
        "Default: full-parameter RL sizes it from the model (5 f32 model copies + the "
        "bf16 snapshot + 64 GiB, 512..3072 GiB); other runs keep Modal's default",
    )
    infra.add_argument(
        "--modal-cpu",
        type=int,
        default=None,
        metavar="N",
        help="Modal islands: container CPU cores (default 4 per GPU)",
    )
    infra.add_argument(
        "--modal-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Modal islands: extra container environment (repeatable), e.g. NCCL_DEBUG=INFO; "
        "applied after --island-env",
    )
    infra.add_argument(
        "--island-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="every --gpu island (Modal, sky, ssh:): extra environment of the island's job "
        "(repeatable), e.g. trainer switches such as YETO_MILES_TRAIN_EXTRA_ARGV=...; not for "
        "secrets (a sky task shows its envs). On an ssh: island it comes after the inventory's "
        "per-node env; on Modal --modal-env comes after it",
    )
    infra.add_argument(
        "--modal-sandbox-secret",
        default=None,
        metavar="NAME",
        help="Modal islands, Modal Sandbox task provider: attach the named Modal Secret "
        "(it must hold YETO_SANDBOX_MODAL_TOKEN_ID/SECRET) to the island function instead "
        "of shipping the sandbox token from the launching environment; the island setup "
        "fails closed when either variable is missing. Refused for non-Modal islands",
    )
    infra.add_argument(
        "--modal-store-secret",
        default=None,
        metavar="NAME",
        help="Modal islands with an s3:// --rl-checkpoint-store: attach the named Modal Secret "
        "(AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_ENDPOINT_URL / AWS_REGION for an "
        "S3-compatible store such as R2) to the island function instead of shipping the store "
        "credentials from the launching environment. In a launch that mixes clouds the other "
        "islands get the launcher's store credential; refused when no island is on Modal",
    )
    infra.add_argument(
        "--rl-object-store-endpoint",
        default=None,
        metavar="URL",
        help="S3-compatible endpoint of an s3:// --rl-checkpoint-store (R2, MinIO), for the head "
        "and every island; default: AWS_ENDPOINT_URL from the environment, the endpoint_url of "
        "--rl-object-store-profile, else AWS S3",
    )
    infra.add_argument(
        "--rl-object-store-profile",
        default=None,
        metavar="NAME",
        help="AWS profile (~/.aws) of an s3:// --rl-checkpoint-store: the head reads with it, and its "
        "key, endpoint_url and region go to every island (a Modal island with --modal-store-secret reads the Secret instead); "
        "default: YETO_RL_STORE_S3_PROFILE",
    )
    infra.add_argument(
        "--modal-timeout-s",
        type=int,
        default=None,
        metavar="S",
        help="Modal islands: function timeout in seconds (default: 24 h); the Modal-side "
        "hard stop of a run",
    )
    infra.add_argument(
        "--modal-launcher-relaunch",
        action="store_true",
        help="with --modal-retries 0: Modal never re-runs a failed island container, but "
        "the launcher still relaunches it (same learner id, within --recover-timeout); "
        "for kill/resume tests. --no-island-relaunch still wins",
    )
    infra.add_argument("--disk-size", type=int, default=512, help="learner disk (GB)")
    infra.add_argument(
        "--learner-cpus",
        default=None,
        help="vCPU hint per learner node (e.g. '8+') to steer instance selection",
    )
    infra.add_argument(
        "--learner-instance-type",
        default=None,
        help="pin learner nodes to an exact instance type (e.g. gr6.4xlarge)",
    )
    infra.add_argument(
        "--learner-image",
        default=None,
        help="override the machine image for learner nodes: a cloud image id "
        "(ami-..., GCP image path), a sky tag (skypilot:gpu-ubuntu-2204), a "
        "docker: image, or comma-separated region=id pairs for multi-region "
        "fleets (e.g. us-east-2=ami-aaa,us-west-2=ami-bbb). Escape hatch for "
        "stale default images, e.g. pre-Blackwell drivers on p6",
    )
    infra.add_argument(
        "--syncer-region",
        default=default_syncer_region(),
        help="syncer VM placement: 'region' (AWS) or 'cloud/region', e.g. gcp/us-central1 "
        "(default us-west-2; a synced launch whose Modal/AWS islands all pin one @region "
        "follows them there, printed; setting this flag opts out)",
    )
    infra.add_argument("--syncer-memory", type=int, default=32, help="syncer RAM (GB)")
    infra.add_argument(
        "--syncer-disk-gib",
        type=int,
        default=None,
        help="syncer/head VM disk size in GiB (default: the cloud default). A full-parameter "
        "head writes checkpoints of params + momentum in f32 (8 bytes per parameter)",
    )
    infra.add_argument(
        "--syncer-instance-type",
        default=None,
        help="syncer/head VM instance type (default: the cheapest that meets --syncer-memory; "
        "on AWS that can be an arm64 type)",
    )
    infra.add_argument(
        "--syncer-disk-tier",
        choices=("low", "medium", "high", "ultra", "best"),
        default=None,
        help="syncer/head VM disk tier (default: the cloud default); higher tiers write "
        "large checkpoints faster",
    )
    infra.add_argument(
        "--syncer-public-addr",
        default=None,
        help="HOST:PORT at which Modal islands can reach the syncer when its "
        "own address is private (e.g. a tunnel); only needed with modal: "
        "entries in --gpu under --controller local",
    )
    infra.add_argument(
        "--syncer-tls",
        choices=("plain", "mtls"),
        default=None,
        help="syncer transport security mode: 'plain' (default, TCP + HMAC) or "
        "'mtls' (TLS 1.3 mutual authentication with per-run ephemeral CA and "
        "role-bound leaf certificates); also configurable via YETO_SYNCER_TLS",
    )
    infra.add_argument(
        "--syncer-transport",
        choices=("direct", "outbound-fabric"),
        default=None,
        help="syncer network transport mode: 'direct' (default, inbound listener) or "
        "'outbound-fabric' (zero inbound ports; dials --syncer-outbound-gateway over "
        "TLS 1.3 mTLS + Yamux; forces mTLS); also configurable via YETO_SYNCER_TRANSPORT",
    )
    infra.add_argument(
        "--syncer-outbound-gateway",
        default=None,
        help="HOST:PORT of the yeto-fabric gateway mTLS listener dialed by the syncer "
        "under --syncer-transport outbound-fabric (also YETO_SYNCER_OUTBOUND_GATEWAY)",
    )
    infra.add_argument(
        "--syncer-outbound-gateway-admin",
        default=None,
        help="read-only HTTP admin base URL (e.g. http://127.0.0.1:8444) of the "
        "yeto-fabric gateway polled at /healthz and /nodes to verify outbound syncer "
        "registration (also YETO_SYNCER_OUTBOUND_GATEWAY_ADMIN)",
    )
    infra.add_argument(
        "--syncer-outbound-service",
        default=None,
        help="allowlisted service name registered by the syncer on the yeto-fabric "
        "gateway under --syncer-transport outbound-fabric (default: syncer-actor / "
        "syncer-critic in RL, syncer in SFT)",
    )
    infra.add_argument(
        "--syncer-outbound-server-name",
        default=None,
        help="TLS SNI server name verified against the yeto-fabric gateway certificate "
        "under --syncer-transport outbound-fabric (default: localhost)",
    )
    infra.add_argument(
        "--syncer-outbound-node-id",
        default=None,
        help="explicit node identifier registered on the yeto-fabric gateway under "
        "--syncer-transport outbound-fabric (must match the syncer leaf certificate SAN id)",
    )
    infra.add_argument(
        "--controller",
        choices=["head", "local"],
        default="head",
        help="where the run's controller lives: 'head' (default) provisions "
        "one small on-demand VM that hosts both the syncer and the fleet "
        "controller, so this machine is not needed after submission; "
        "'local' runs a detached worker on this machine plus a separate "
        "syncer VM (this machine must stay up for the whole run)",
    )
    infra.add_argument("--cluster-prefix", default="yeto", type=name_arg("--cluster-prefix", template=True),
                       help="cluster name prefix; also the run's name")
    infra.add_argument("--keep", action="store_true", help="do not tear down clusters at the end")
    infra.add_argument(
        "--keep-abandoned", action="store_true",
        help="leave a learner cluster up when the controller abandons it (default: tear it down, even with --keep)",
    )
    infra.add_argument(
        "--island-lifecycle", choices=["auto", "on", "off"], default="auto",
        help="keep each trainer island's state in the run store (fleet/trainers/<k>/state.json), adopt the "
        "islands that still run after a launcher restart (no new order, same incarnation) and stop one "
        "island on its own fleet/trainers/<k>/STOP: "
        "'auto' (default) for an RL launch of two or more trainer islands, 'on' for any launch with a run "
        "store, 'off' never",
    )
    infra.add_argument(
        "--retry-until-up",
        action="store_true",
        help="keep retrying learner provisioning until capacity is found",
    )
    infra.add_argument(
        "--no-island-relaunch",
        action="store_true",
        help="never relaunch a failed island (any cloud): the fleet controller tears it "
        "down on its first failure (same as --recover-timeout 0); implied by "
        "--modal-retries 0. The syncer is still recovered",
    )
    infra.add_argument(
        "--rl-deterministic-stop",
        action="store_true",
        help="launch.deterministic_stop for a single trainer island (a fleet has it on): an island a "
        "trainer breaker (e.g. no new group within trainer.sample_wait), a strict check or the syncer's "
        "refusal stopped exits 11 and is neither retried by its provider (Modal) nor relaunched; "
        "trainer.nan / trainer.policy_hash get one relaunch on a new machine. Off (the single-trainer "
        "default): such an exit is retried and relaunched like any failure",
    )
    infra.add_argument(
        "--recover-timeout",
        type=int,
        default=1200,
        help="seconds to keep re-provisioning a failed/preempted learner before "
        "tearing it down and continuing with the remaining fleet (0 tears the "
        "learner down on its first failure; the syncer is always recovered)",
    )
    infra.add_argument(
        "--spare-max-wait-s",
        type=float,
        default=None,
        help="a resident ssh: trainer island that lost a node waits at most this long for a free spare "
        "(with trainer-spare nodes) or for the lost node's health to pass again (without) before it is "
        "given up (default 86400: 24 h)",
    )
    infra.add_argument(
        "--controller-poll",
        type=int,
        default=30,
        help="fleet-controller health poll interval (seconds)",
    )
    infra.add_argument(
        "--rollout-pool",
        action="append",
        default=[],
        metavar="POOL_JSON",
        help="a sampler pool config (NC, Daytona, Sky or Modal) driven in this launcher's "
        "fleet controller (repeatable; one RolloutController for all of them)",
    )
    from .launch import trainer_loop as _trainer_loop

    _trainer_loop.add_arguments(infra)
    from .cost.report import add_launch_arguments as _add_cost_launch_arguments

    _add_cost_launch_arguments(p)
    p.add_argument(
        "--breakers",
        default=None,
        metavar="FILE",
        help="a breakers: section (bare, or a whole run config) for this launch: its launch "
        "and trainer entries are written back into these flags; a flag that disagrees with it "
        "refuses the launch (yeto breaker show --breakers FILE prints the effective values)",
    )

    # W&B telemetry. One group per fleet (this run's name), one run per
    # island plus one for the syncer's event tape; see docs/WANDB.md.
    from .wandb_logger import add_arguments as add_wandb_arguments

    add_wandb_arguments(p)


def parse_args(argv=None):
    """Parse launch flags only (kept for callers that predate subcommands)."""
    p = ExactArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_launch_args(p)
    return p.parse_args(argv)


def _add_diffusion_sample_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gpu", required=True, help="single GPU cluster, e.g. aws:1xt4@us-west-2")
    p.add_argument("--adapter-dir", required=True, help="local directory or cloud URI with a Yeto diffusion adapter artifact")
    p.add_argument(
        "--output",
        default=None,
        help="local directory or remote URI for generated samples; omitted keeps them under ~/yeto-output",
    )
    source = p.add_argument_group("sample source")
    source.add_argument("--prompt", default=None, help="single prompt to sample")
    source.add_argument("--data", default=None, help="HF/local/cloud prompt dataset for batch sampling")
    source.add_argument("--prompt-column", default="prompt")
    source.add_argument("--seed-column", default=None)
    source.add_argument("--max-rows", type=int, default=None)

    model = p.add_argument_group("diffusion")
    model.add_argument("--model", default=None, help="optional base model override")
    model.add_argument(
        "--model-revision",
        default=None,
        help="base-model branch/tag/commit (resolved before loading)",
    )
    model.add_argument(
        "--data-revision",
        default=None,
        help="prompt-dataset branch/tag/commit (resolved before loading)",
    )
    model.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="deliberately execute code from the pinned model repository",
    )
    model.add_argument("--source-sha256", default=None, help=argparse.SUPPRESS)
    for provenance_flag in (
        "model-requested-identifier",
        "model-requested-revision",
        "data-requested-identifier",
        "data-requested-revision",
    ):
        model.add_argument(
            f"--{provenance_flag}", default=None, help=argparse.SUPPRESS
        )
    model.add_argument(
        "--diffusion-adapter",
        default=None,
        help="optional module:factory or file.py:factory hook for non-standard artifacts",
    )
    model.add_argument(
        "--diffusion-adapter-sha256", default=None, help=argparse.SUPPRESS
    )
    model.add_argument(
        "--allow-unattested-legacy-adapter",
        action="store_true",
        help="allow reviewed adapter code for a legacy artifact with no recorded digest",
    )
    model.add_argument("--dtype", choices=["auto", "bf16", "fp16", "f32"], default="auto")
    model.add_argument("--num-inference-steps", type=int, default=30)
    model.add_argument("--guidance-scale", type=float, default=None)
    model.add_argument("--height", type=int, default=None)
    model.add_argument("--width", type=int, default=None)
    model.add_argument("--num-frames", type=int, default=None)
    model.add_argument("--seed", type=int, default=None)
    model.add_argument("--fps", type=int, default=8)

    infra = p.add_argument_group("infrastructure")
    infra.add_argument("--spot", action="store_true", default=True, help="use a spot instance (default)")
    infra.add_argument("--on-demand", dest="spot", action="store_false", help="use on-demand instead of spot")
    infra.add_argument("--disk-size", type=int, default=256, help="sampler disk (GB)")
    infra.add_argument("--learner-cpus", default=None, help="vCPU hint for the sampler node")
    infra.add_argument("--learner-instance-type", default=None, help="pin sampler node to an instance type")
    infra.add_argument("--learner-image", default=None, help="override the sampler machine image")
    infra.add_argument("--cluster-prefix", default="yeto-sample", type=name_arg("--cluster-prefix"),
                       help="cluster name prefix")
    infra.add_argument("--keep", action="store_true", help="do not tear down the sampler cluster")
    infra.add_argument("--retry-until-up", action="store_true", help="keep retrying provisioning until capacity is found")
    infra.add_argument("--controller-poll", type=int, default=30, help="job status poll interval (seconds)")


def _add_local_rl_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--env", default="cybergym", choices=["cybergym", "mock"])
    p.add_argument("--task", default="vulnerability_analysis")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--budget", type=float, default=10.0)
    p.add_argument("--output")
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--server-host", default="127.0.0.1")
    p.add_argument("--server-port", type=int, default=8666)


def build_parser() -> argparse.ArgumentParser:
    # full option names only (sub-parsers inherit the class): a prefix such as
    # --rollout-num-gpus never silently sets --rollout-num-gpus-per-engine
    p = ExactArgumentParser(
        prog="yeto",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(
        dest="command",
        metavar="{launch,shape,merge,rl,sample-diffusion,engine-sampler-modal,status,"
        "dashboard,logs,down,stop-run,preflight,cluster,adapt,model}",
    )

    launch = sub.add_parser(
        "launch",
        help="submit a detached training run and stream its log",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_launch_args(launch)

    shape = sub.add_parser(
        "shape",
        help="compute the best fleet plan for a model and budget",
        description="Maximize effective training FLOPs under a $/hr budget, "
        "AWS spot quotas, and spot placement scores; prints the plan and the "
        "matching `yeto launch` line. Signals are fetched in parallel and "
        "cached for 1 hour.",
    )
    shape.add_argument("--model", required=True, help="model alias or HF id")
    shape.add_argument("--budget", type=float, default=None, help="fleet budget in $/hr (includes head VM)")
    shape.add_argument(
        "--flops",
        type=float,
        default=None,
        help="target effective TFLOPs: minimize cost to reach it (combine "
        "with --budget for 'cheapest plan reaching the target under a cap')",
    )
    shape.add_argument("--tuning", choices=["lora", "full"], default="lora")
    shape.add_argument("--seq-len", type=int, default=2048)
    shape.add_argument(
        "--training-mode",
        choices=["sft", "rl"],
        default="sft",
        help="rl prices fixed RL islands (actor + rollout GPUs, container "
        "image, spot only where checkpoint storage is verified) instead of "
        "sizing islands from the memory model",
    )
    shape.add_argument(
        "--parameter-mode",
        choices=["lora", "full"],
        default="lora",
        help="RL only: lora colocates rollout with the actor; full gives "
        "rollout its own GPUs on the same single node",
    )
    shape.add_argument("--actor-gpus", type=int, default=8, help="RL only: actor GPUs per node")
    shape.add_argument("--actor-nodes", type=int, default=1, help="RL only: nodes per island (lora mode)")
    shape.add_argument("--rollout-num-gpus", type=int, default=0, help="RL only: dedicated rollout GPUs (full mode)")
    shape.add_argument("--data", default=None, help="HF dataset id (fills the launch line; required with --apply)")
    shape.add_argument(
        "--apply",
        action="store_true",
        help="launch the computed plan immediately (hands off to `yeto launch`)",
    )
    shape.add_argument("--json", action="store_true", help="emit the plan as JSON instead of text")
    shape.add_argument(
        "--regions",
        default=None,
        help="comma-separated cloud:region entries, e.g. "
        "aws:us-east-1,nebius:eu-north1,verda:FIN-03; a bare region means "
        "aws; 'cloud:all' lifts the limit for one cloud and 'all' for every "
        "cloud (default: aws limited to us-east-1,us-east-2,us-west-1,"
        "us-west-2, other clouds unlimited; a modal:<region> entry pins "
        "Modal containers to that area at Modal's region surcharge)",
    )
    shape.add_argument(
        "--price-margin",
        type=float,
        default=0.15,
        help="headroom applied to catalog spot prices when enforcing the "
        "budget (they are estimates and move)",
    )
    shape.add_argument(
        "--head-cost",
        type=float,
        default=0.40,
        help="assumed $/hr for the head VM in budget math",
    )
    shape.add_argument(
        "--gpus",
        default=None,
        help="comma-separated GPU allowlist in sky names (e.g. A100,A100-80GB,H100); default: all known",
    )
    shape.add_argument(
        "--min-score",
        type=int,
        default=7,
        help="require spot placement score strictly greater than this "
        "(0 keeps fetching scores but stops gating on them)",
    )
    shape.add_argument(
        "--skip-capacity-check",
        action="store_true",
        help="plan on quota + price alone with NO placement-score API calls "
        "(useful when the daily score-config budget is exhausted; the plan "
        "is not verified against spot obtainability)",
    )
    shape.add_argument(
        "--strict-capacity-check",
        action="store_true",
        help="reject shapes whose placement score cannot be fetched instead "
        "of assuming the best score with a warning (the default)",
    )
    shape.add_argument(
        "--clouds",
        default=None,
        help="comma-separated clouds to plan across (default: aws, plus "
        "every registered cloud whose credentials are present — runpod, "
        "nebius, verda, modal; AWS credentials are only needed when aws "
        "is in the list)",
    )
    shape.add_argument("--max-islands", type=int, default=16, help="cap on learner islands (syncer fan-out)")
    shape.add_argument(
        "--weights-gb",
        type=float,
        default=None,
        help="override the model weight size estimate (bf16 GB)",
    )
    shape.add_argument("--no-cache", action="store_true", help="bypass the 1h signal cache")

    merge = sub.add_parser(
        "merge",
        help="merge a causal-LM PEFT adapter into its base model for deployment",
    )
    merge.add_argument("--adapter-dir", required=True)
    merge.add_argument("--output-dir", required=True)
    merge.add_argument("--model", default=None, help="base override; defaults to artifact provenance")
    merge.add_argument("--model-revision", default=None)
    merge.add_argument("--trust-remote-code", action="store_true")
    merge.add_argument("--device", default="cpu")
    merge.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp16", "f32"],
        default="auto",
    )
    merge.add_argument(
        "--max-shard-size",
        default="5GB",
        help="maximum SafeTensors shard size, e.g. 2GB or 500MB",
    )

    local_rl = sub.add_parser(
        "rl",
        help="run the experimental single-process CyberGym PPO path",
    )
    _add_local_rl_args(local_rl)

    sample = sub.add_parser(
        "sample-diffusion",
        help="run diffusion adapter sampling on a SkyPilot GPU task",
    )
    _add_diffusion_sample_args(sample)

    engine_sampler = sub.add_parser(
        "engine-sampler-modal",
        help="start one engine sampler island (SGLang) on Modal that writes its own buffer shard",
    )
    _add_engine_sampler_modal_args(engine_sampler)

    from .cost.report import add_parsers as _add_cost_parsers

    _add_cost_parsers(sub)
    from .breakers.cli import add_parser as _add_breaker_parser

    _add_breaker_parser(sub)
    from .island_cli import add_parser as _add_island_parser

    _add_island_parser(sub)
    from .rl.model_registry.cli import add_model_parser as _add_model_parser
    from .rl.model_registry.cli import add_parser as _add_adapt_parser

    _add_adapt_parser(sub)
    _add_model_parser(sub)
    reaper = sub.add_parser("_reaper")
    reaper.add_argument("run")
    reaper.add_argument("pid", type=int)

    status = sub.add_parser("status", help="table of known runs")
    status.add_argument(
        "--tape",
        default=None,
        help="also summarize a syncer event tape JSONL file",
    )

    from .dashboard.cli import add_parser as _add_dashboard_parser

    _add_dashboard_parser(sub)

    from .sandbox.cli import add_parser as _add_sandbox_parser

    _add_sandbox_parser(sub)

    from .rl.up import add_parser as _add_rl_up_parser

    _add_rl_up_parser(sub)

    from .launch.rollout.entry import add_parser as _add_rollout_parser

    _add_rollout_parser(sub)

    from .launch.pool.fleet_cli import add_parser as _add_fleet_parser

    _add_fleet_parser(sub)

    from .launch.preflight.cluster import add_parser as _add_preflight_parser

    _add_preflight_parser(sub)

    from .cluster_cli import add_parser as _add_cluster_parser

    _add_cluster_parser(sub)

    from .launch.image_adopt import add_parser as _add_image_parser

    _add_image_parser(sub)

    logs = sub.add_parser("logs", help="stream a run's launcher log (Ctrl-C detaches)")
    logs.add_argument("run", help="run name (its --cluster-prefix)")
    logs.add_argument(
        "--no-follow",
        action="store_true",
        help="print the log captured so far and exit instead of following",
    )

    down = sub.add_parser("down", help="stop a run's worker and tear down its clusters")
    down.add_argument("run", help="run name (its --cluster-prefix)")
    down.add_argument("--missing-ok", action="store_true",
                      help="exit 0 when no such run is registered: nothing to stop (run up's "
                      "teardown of a launcher that exited before it registered the run)")

    stop_run = sub.add_parser(
        "stop-run",
        help="stop a run: writes <run dir>/STOP; the run's worker then relaunches no island, "
        "stops the trainer with a cut, tears the run down and exits (exit 9)")
    stop_run.add_argument("run", help="run name (its --cluster-prefix)")

    # Internal: the detached background worker `launch` spawns.
    worker = sub.add_parser("_worker")
    worker.add_argument("run")

    # Internal: the controller job that runs ON the head VM (head mode).
    head = sub.add_parser("_head")
    head.add_argument("args_json", help="JSON-serialized launch args")
    return p


# ---------------------------------------------------------------------------
# launch


def _spawn_worker(name: str) -> subprocess.Popen:
    """Start the detached worker process, stdout+stderr appended to the log.

    `start_new_session` puts it in its own session/process group so it
    survives this CLI exiting and never touches the controlling TTY;
    `-u` keeps its output unbuffered so log tailing is live.
    """
    from .cost.ledger import LEDGER_ENV, ResourceLedger

    env = dict(os.environ)
    env["YETO_RUNS_DIR"] = str(runs.RUNS_DIR)
    # processes of this run (and the reaper) record / read the same resource ledger
    env[LEDGER_ENV] = str(ResourceLedger.for_run(name).path)
    with open(runs.log_path(name), "ab") as log_f:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "yeto.cli", "_worker", name],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
        _spawn_reaper(name, proc.pid, env, log_f)
        return proc


def _spawn_reaper(name: str, worker_pid: int, env: dict, log_f) -> None:
    """A detached watcher in its own session: when the worker dies (also by SIGKILL)
    it releases whatever the run's resource ledger still lists (yeto.cost.reaper)."""
    try:
        subprocess.Popen(
            [sys.executable, "-u", "-m", "yeto.cli", "_reaper", name, str(worker_pid)],
            stdout=log_f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True, env=env)
    except OSError as e:
        print(f"[yeto] WARNING: no resource reaper for {name} ({e}); after a crash run "
              f"`yeto cleanup --run {name}`", file=sys.stderr)


def _stream_log(name: str, follow: bool = True, alive=None) -> None:
    """Print the run's launcher.log; in follow mode, tail until the worker
    exits (then drain what's left). Raises KeyboardInterrupt through to the
    caller — Ctrl-C means "stop streaming", never "stop the run"."""
    if alive is None:
        def alive() -> bool:
            meta = runs.load_run(name) or {}
            return runs.is_alive(meta.get("pid"))

    with open(runs.log_path(name), "r", errors="replace") as f:
        while True:
            line = f.readline()
            if line:
                sys.stdout.write(line)
                sys.stdout.flush()
                continue
            if not follow or not alive():
                rest = f.read()  # drain output flushed around worker exit
                if rest:
                    sys.stdout.write(rest)
                    sys.stdout.flush()
                return
            time.sleep(0.5)


def _final_state(meta: dict) -> tuple[str, int]:
    """(display state, exit code) for a run whose worker is gone."""
    state = meta.get("state") or "UNKNOWN"
    if state in (runs.PENDING, runs.RUNNING):
        # Worker died without recording a result (killed, OOM, crash).
        state = f"{runs.FAILED} (worker exited without recording a result)"
    code = meta.get("exit_code")
    if code is None:
        code = 0 if state == runs.SUCCEEDED else 1
    return state, int(code)


def _print_detach_hints(name: str) -> None:
    print(
        f"\n[yeto] Detached from run '{name}'; it continues in the background.\n"
        f"[yeto] To re-attach to the logs:\tyeto logs {name}\n"
        f"[yeto] To stop the run:\t\tyeto down {name}",
        flush=True,
    )


def _fleet_args_error(args) -> str | None:
    """Validate the --gpu / --budget / --flops combination."""
    from .models import resolve_model_kind

    model_kind = resolve_model_kind(args.model, args.model_kind)
    from .adapter_lifecycle import selected_parent

    _parent_mode, parent_source = selected_parent(args)
    if parent_source is not None:
        if getattr(args, "training_mode", "sft") == "rl":
            return "--resume-from/--branch-from are not supported with --training-mode rl"
        if model_kind != "causal-lm":
            return "--resume-from/--branch-from apply only to causal-LM models"
        if getattr(args, "island_backend", "torch") != "torch":
            return "--resume-from/--branch-from require --island-backend torch"
        if args.tuning != "lora":
            return "--resume-from/--branch-from require --tuning lora"
        if getattr(args, "external_learners", 0):
            return "--resume-from/--branch-from do not yet support external MLX learners"
    base_quantization = getattr(args, "base_quantization", "none")
    if base_quantization != "none":
        if model_kind != "causal-lm":
            return "--base-quantization applies only to causal-LM models"
        if getattr(args, "island_backend", "torch") != "torch":
            return "--base-quantization nf4 requires --island-backend torch"
        if args.tuning != "lora":
            return "--base-quantization nf4 requires --tuning lora"
        if args.shard != "ddp":
            return "--base-quantization nf4 requires --shard ddp"
        if getattr(args, "kernel_backend", "native") != "native":
            return "--base-quantization nf4 requires --kernel-backend native"
        if getattr(args, "external_learners", 0):
            return "--base-quantization nf4 does not support external MLX learners"
    if args.gpu is not None and (args.budget is not None or args.flops is not None):
        return "--budget/--flops belong to auto-fleet planning; drop them or drop --gpu"
    if args.gpu is None and args.budget is None and args.flops is None:
        return "pass --gpu, or --budget and/or --flops for an auto-planned fleet"
    if args.gpu is None and getattr(args, "base_quantization", "none") != "none":
        return (
            "QLoRA auto-fleet sizing is not calibrated yet; pass --gpu explicitly "
            "with --shard ddp"
        )
    if args.gpu is None and model_kind == "diffusion":
        return "diffusion launch currently requires --gpu; auto-fleet sizing is causal-LM only"
    return None


def _resolve_auto_fleet(args) -> int:
    """Plan the fleet with yeto shape, show it, confirm, and fill args.gpu.

    Runs BEFORE the launch args are serialized, so head-mode replays see the
    resolved fleet and never re-plan. Returns 0 to proceed, nonzero to stop.
    """
    from .shape.plan import build_shape, render

    try:
        result = build_shape(
            model=args.model,
            budget=args.budget,
            target_tflops=args.flops,
            tuning=args.tuning,
            seq_len=args.seq_len,
        )
    except (ValueError, RuntimeError) as e:
        print(f"[yeto] fleet planning failed: {e}", file=sys.stderr)
        return 1
    print(render(result, args.model, args.budget, args.tuning, args.data, target_tflops=args.flops))
    if not result.plan.counts:
        return 1
    entries: list[str] = []
    for key, n in sorted(result.plan.counts.items()):
        entries.extend([key] * n)
    args.gpu = ",".join(entries)
    args.shard = result.shard
    args.disk_size = max(args.disk_size, int(result.weights_gb * 1.5) + 100)
    if not args.confirm:
        if not sys.stdin.isatty():
            print(
                "[yeto] auto-planned fleet needs confirmation; pass --confirm "
                "to launch non-interactively",
                file=sys.stderr,
            )
            return 1
        answer = input(f"[yeto] launch this fleet (--gpu {args.gpu})? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("[yeto] aborted; nothing launched")
            return 2
    return 0


def _cluster_preflight(args) -> int | None:
    """The cluster preflight of an ``ssh:`` trainer island (``yeto.launch.preflight.gate``):
    1 when it fails (nothing is launched), None to go on."""
    from .launch.preflight.gate import launch_gate

    try:
        launch_gate(args)
    except ValueError as exc:
        print(f"[yeto] cluster preflight refused the launch: {exc}", file=sys.stderr)
        return 1
    return None


def cmd_launch(args) -> int:
    from .names import placeholder_problem

    held = None if getattr(args, "dry_run", False) else placeholder_problem(
        args.cluster_prefix, "--cluster-prefix", "launch")
    if held:  # a template's dry run reads it; a launch would name its run and clusters after it
        print(f"[yeto] {held}", file=sys.stderr)
        return 2
    error = _fleet_args_error(args)
    if error:
        print(f"[yeto] {error}", file=sys.stderr)
        return 1
    if args.gpu is None:
        code = _resolve_auto_fleet(args)
        if code:
            return 0 if code == 2 else code  # user said no: clean exit
    if "modal:" in str(args.gpu or ""):
        from .launch_preflight import modal_sdk_problem

        problem = modal_sdk_problem()  # the worker drives Modal through this interpreter
        if problem is not None and getattr(args, "dry_run", False):
            # the dry run reads Modal too, but a real launch stops here: say so now
            print(f"[yeto] WARNING (dry run; a real launch stops here): --gpu {args.gpu}: {problem}",
                  file=sys.stderr)
        elif problem is not None:
            print(f"[yeto] --gpu {args.gpu}: {problem}", file=sys.stderr)
            return 1
    name = args.cluster_prefix
    existing = runs.load_run(name)
    live = sorted(set(runs.worker_pids(name)) | (
        {int(existing["pid"])} if existing is not None and runs.is_alive(existing.get("pid")) else set()))
    if live:
        print(
            f"[yeto] run '{name}' already has a live worker (pid {', '.join(map(str, live))}). "
            f"Run `yeto down {name}` to stop it and its clusters, `yeto logs {name}` to attach, "
            f"or pick a different --cluster-prefix.",
            file=sys.stderr,
        )
        return 1
    try:  # --data-mix becomes one prompt file before anything pins --data
        from .launch.data_mix import materialize_data_mix

        materialize_data_mix(args)
    except (ImportError, OSError, ValueError) as exc:
        print(f"[yeto] --data-mix: {exc}", file=sys.stderr)
        return 1
    try:
        from .launcher import prepare_launch_args

        prepare_launch_args(args)
    except (ImportError, OSError, PermissionError, ValueError) as exc:
        from .launch_preflight import PreflightError

        # a preflight refusal raised while the arguments are prepared (the Kimi-K3.1 GPU estimate)
        # is named as one, not as a provenance problem
        what = "launch preflight refused" if isinstance(exc, PreflightError) else "provenance validation failed"
        print(f"[yeto] {what}: {exc}", file=sys.stderr)
        return 1
    if getattr(args, "rl_single_island_no_sync", False) and (
        getattr(args, "controller", "local") == "head"
    ):
        print("[yeto] --rl-single-island-no-sync has no syncer; use --controller local",
              file=sys.stderr)
        return 1
    if getattr(args, "dry_run", False):
        from .launch.preflight.gate import launch_gate
        from .launcher import dry_run_plan

        launch_gate(args)  # a dry run only prints the cluster preflight it would run
        try:
            plan = dry_run_plan(args)
        except ValueError as exc:
            print(f"[yeto] dry run rejected: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(plan, indent=2, sort_keys=True))
        if getattr(args, "dry_run_plan_file", None):  # yeto run up: the cluster preflight's --plan
            try:
                with open(os.path.expanduser(args.dry_run_plan_file), "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(plan, indent=2, sort_keys=True) + "\n")
            except OSError as exc:
                print(f"[yeto] --dry-run-plan-file {args.dry_run_plan_file}: {exc.strerror or exc}", file=sys.stderr)
                return 1
        from .launch_preflight import breaker_rules

        return breaker_rules(args)  # the dependency rules between the launch's breaker thresholds
    if getattr(args, "controller", "local") == "head":
        return cmd_launch_head(args)
    try:  # launch-preflight-guards: before the worker can create any cloud resource
        from .launch_preflight import pre_cloud_checks

        pre_cloud_checks(args)
    except ValueError as exc:
        print(f"[yeto] launch preflight refused: {exc}", file=sys.stderr)
        return 1
    if (code := _cluster_preflight(args)) is not None:
        return code

    args_dict = {k: v for k, v in vars(args).items()
                 if k not in ("command", "_launch_preflight_manifest", "_breakers_resolved",
                              "_launch_argv")}
    runs.create_run(name, args_dict)
    if getattr(args, "_breakers_resolved", None) is not None:
        from .launch.breakers_file import save_resolved

        save_resolved(name, args._breakers_resolved)
    proc = _spawn_worker(name)
    runs.update_run(name, pid=proc.pid)
    print(f"[yeto] run '{name}' submitted; worker pid {proc.pid}.")
    print(f"[yeto] log: {runs.log_path(name)}")
    print("[yeto] streaming logs — Ctrl-C detaches, the run keeps going.\n", flush=True)
    try:
        _stream_log(name, follow=True, alive=lambda: proc.poll() is None)
    except KeyboardInterrupt:
        _print_detach_hints(name)
        return 0
    meta = runs.load_run(name) or {"name": name}
    state, code = _final_state(meta)
    # a breaker that stopped the run names itself; the exit code stays the component's own
    reason = f" stop_reason={meta['stop_reason']}" if meta.get("stop_reason") else ""
    print(f"[yeto] run '{name}' finished: {state} (exit code {code}){reason}")
    return code


def _add_engine_sampler_modal_args(p: argparse.ArgumentParser) -> None:
    p.description = ("Configuration from the environment (RUN, SHARD, SELECTION, PROMPTS, RELOAD, DROP_ZV, "
                     "N, MAX_TOKENS, GROUPS, BACKLOG, THINKING_EFFORT, DATA_SLOT, EP, ...; "
                     "yeto.cloud.modal_engine_sampler); the flags below override it.")
    p.add_argument("--run", default=None, type=name_arg("--run", template=True),
                   help="run name: the store is s3://BUCKET/runs/RUN")
    p.add_argument("--shard", default=None, help="this sampler's buffer shard (the trainer lists it "
                   "in --rl-buffer-shards)")
    p.add_argument("--data-slot", default=None, metavar="I/N",
                   help="read prompt rows i with i %% N == I (one slot per sampler)")
    p.add_argument("--bucket", default=None)
    p.add_argument("--selection", default=None, help="expert selection JSON (its sha256 gates releases)")
    p.add_argument("--prompts", default=None, help="local prompts JSONL")
    p.add_argument("--reload", choices=["hot", "restart"], default=None)
    p.add_argument("--secret", default=None, help="Modal Secret with the store credentials and endpoint")
    p.add_argument("--app-name", default=None)
    p.add_argument("--image", default=None, help="sampler image <registry>/<image>@sha256:<digest> "
                   "(required: no default; Kimi-K3.1 samplers run on A-card vLLM nodes, not here)")
    p.add_argument("--dry-run", action="store_true", help="print the spec and checks; no Modal call")
    p.add_argument("--no-wait", action="store_true", help="return after the spawn (print the call id)")


def cmd_engine_sampler_modal(args) -> int:
    from .cloud import modal_engine_sampler as mes

    try:
        config = mes.SamplerConfig.from_env(
            run=args.run, shard=args.shard, data_slot=args.data_slot, bucket=args.bucket,
            selection=args.selection, prompts=args.prompts, reload=args.reload, secret=args.secret,
            app_name=args.app_name, image=getattr(args, "image", None))
        report = mes.dry_run(config)
    except (ValueError, KeyError, OSError) as e:
        print(f"[sampler] {e}", file=sys.stderr)
        return 2
    if args.dry_run or report["problems"]:
        print(json.dumps(report, indent=2))
        return 1 if report["problems"] else 0
    from .names import placeholder_problem

    held = placeholder_problem(args.run, "--run", "engine-sampler-modal")
    if held:  # the dry run reads a template's placeholder; a launch would name the store after it
        print(f"[sampler] {held}", file=sys.stderr)
        return 2
    result = mes.launch(config, wait=not args.no_wait)
    print(json.dumps(result) if isinstance(result, dict) else result)
    return 0 if not isinstance(result, dict) or result.get("rc") == 0 else 1


def cmd_sample_diffusion(args) -> int:
    if bool(args.prompt) == bool(args.data):
        print("[yeto] pass exactly one of --prompt or --data", file=sys.stderr)
        return 1
    try:
        from .launcher import run_diffusion_sample

        return run_diffusion_sample(args)
    except ValueError as e:
        print(f"[yeto] {e}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# head controller mode: launch submission (runs locally) + _head (runs on
# the head VM). Modeled on SkyPilot's managed-jobs controller: one small
# on-demand VM hosts both the syncer process and the fleet controller, so
# the submitting machine can go away right after `yeto launch` returns.

# The readiness marker exists because SkyPilot detaches setup: sky.launch
# can return while these installs are still running, and an exec'd job would
# race them. Setup touches the marker only if every install succeeded; the
# head job waits for it (bounded) before importing anything.
HEAD_READY_MARKER = "~/.yeto_head_ready"
# Pinned: yeto's runtime sky patches (yeto.sky_patches) are verified per
# version, and the head must run the same sky the patches were checked on.
HEAD_SKYPILOT_VERSION = "0.14.3"
HEAD_SETUP_PIP = (
    # Every cloud a fleet can name (pyproject launcher extra) plus gcp for gs:// outputs;
    # without a cloud's extra, the head's sky reports that cloud as not enabled.
    f'pip install -q "skypilot[aws,gcp,runpod,nebius,verda]=={HEAD_SKYPILOT_VERSION}" && '
    "pip install -q torch --index-url https://download.pytorch.org/whl/cpu && "
    "pip install -q cloudpickle transformers==5.13.0"
)
# yeto needs Python >= 3.11 at runtime (typing.Self in the Codex harness the
# launcher imports); stock images ship older (Nebius: Python 3.10). Setup
# then gives the head its own 3.12 venv, and every head job puts it first on
# PATH, so pip, the sky patch hook, the controller and sky's API server all
# share one interpreter.
HEAD_VENV = "~/yeto-head-py"
HEAD_PYTHON_STEP = (
    "if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then "
    "command -v ~/.local/bin/uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh -s -- -q; "
    f"[ -x {HEAD_VENV}/bin/python3 ] || ~/.local/bin/uv venv -q --seed --python 3.12 {HEAD_VENV}; fi\n"
    f"if [ -x {HEAD_VENV}/bin/python3 ]; then export PATH={HEAD_VENV}/bin:$PATH; fi"
)
HEAD_USE_PYTHON = f"if [ -x {HEAD_VENV}/bin/python3 ]; then export PATH={HEAD_VENV}/bin:$PATH; fi"
HEAD_WAIT_READY = (
    f"for i in $(seq 1 180); do [ -f {HEAD_READY_MARKER} ] && break; sleep 5; done; "
    f"[ -f {HEAD_READY_MARKER} ] || {{ echo 'head setup never completed' >&2; exit 1; }}"
)


def _serializable_args(args) -> dict:
    """vars(args) restricted to JSON-serializable launch flags, with the
    controller mode pinned to 'head' (this dict is what `_head` replays)."""
    out = {}
    for k, v in vars(args).items():
        if k in ("command", "_launch_preflight_manifest"):
            continue
        try:
            json.dumps(v)
        except (TypeError, ValueError):
            continue
        out[k] = v
    out["controller"] = "head"
    return out


# A submitter-local --rl-algorithm-spec, as the head job sees it: relative to the
# head's workdir (~/sky_workdir), where every head job runs.
HEAD_ALGORITHM_SPEC_NAME = "yeto-head-algorithm-spec.json"


def _make_head_task(args, extra_mounts: dict | None = None):
    """The head VM's provisioning task: repo workdir, cloud
    credentials, staged local --data, and the pickled loss (when used) — no
    run command; the controller job is exec'd separately once the head's IP
    is known. The syncer is built on the head so a macOS submitter never
    uploads a non-Linux binary."""
    import sky

    from . import launcher
    from .launcher import (
        HF_TOKEN_PATH,
        REPO_ROOT,
        SYNCER_PORT,
        SYNCER_REMOTE_BUILD,
        WAN_TUNING,
        pickled_loss_path,
    )

    file_mounts = dict(extra_mounts or {})
    # Same pattern as sky's jobs controller: ship the local credentials of
    # every cloud this fleet touches (and only those) so the head can
    # launch, recover, and tear down its islands. Missing credentials are
    # an error here, before the head is submitted.
    from .launcher import fleet_clouds, head_cloud_credentials

    cred_mounts, head_envs = head_cloud_credentials(fleet_clouds(args))
    file_mounts.update(cred_mounts)
    hf_token = os.path.expanduser(HF_TOKEN_PATH)
    if os.path.isfile(hf_token):
        # The head re-mounts the token onto learners (authenticated Hub
        # quota, gated models) and needs it itself for --output hf.
        file_mounts[HF_TOKEN_PATH] = hf_token
    if args.loss_function.startswith("pickle:"):
        # The pickled loss is gitignored, so the workdir sync skips it;
        # mount it into the head's workdir explicitly (the head re-mounts
        # it onto learners from there).
        loss_path = pickled_loss_path(args.loss_function)
        file_mounts[f"~/sky_workdir/{loss_path.name}"] = str(loss_path)
    head_pip = HEAD_SETUP_PIP
    if "modal" in fleet_clouds(args):
        # The head's controller defines, deploys and spawns modal: islands
        # through the Modal SDK (yeto.modal_runner), so it needs the package.
        head_pip += ' && pip install -q "modal>=1.0"'
    if getattr(args, "wandb", False):
        # The head tails the syncer's event tape into W&B (yeto.wandb_tape).
        head_pip += " && pip install -q wandb"
    from .sky_patches import head_pth_command

    # Load yeto's sky patches into every Python process on the head —
    # including sky's API server, where provisioning actually runs.
    head_pip += "\n" + head_pth_command()
    if "verda" in fleet_clouds(args):
        from .shape.providers import VERDA_HEAD_CATALOG_STEP

        # Same full Verda catalog the submitter wrote (sky's hosted one
        # is a stock snapshot).
        head_pip += "\n" + VERDA_HEAD_CATALOG_STEP
    task = sky.Task(
        name="yeto-head",
        setup=(
            "set -e\n"
            f"{WAN_TUNING}\n"
            f"{HEAD_PYTHON_STEP}\n"
            f"{head_pip}\n"
            f"{SYNCER_REMOTE_BUILD}\n"
            f"touch {HEAD_READY_MARKER}"
        ),
        # Env-carried cloud credentials travel as sky secrets (redacted in
        # sky's logs, request records and dashboard), never as plain envs.
        secrets=head_envs or None,
        workdir=str(REPO_ROOT),
        file_mounts=file_mounts,
    )
    # Same placement grammar as the syncer VM: 'region' (AWS) or 'cloud/region'.
    infra = args.syncer_region if "/" in args.syncer_region else f"aws/{args.syncer_region}"
    task.set_resources(
        sky.Resources(
            infra=infra,
            cpus="8+",
            memory=f"{args.syncer_memory}+",
            ports=launcher.syncer_ports(args),
            use_spot=False,
            **launcher.syncer_disk_resources(args),
        )
    )
    if launcher.syncer_needs_ufw(args):
        # No security groups (Verda): firewall inside the VM, first thing.
        task.setup = launcher.ufw_setup(SYNCER_PORT) + "\n" + task.setup
    return task


PROBE_SUBMIT_JOIN_S = 30.0


def _probe_head_port(cluster: str, head_ip: str) -> bool:
    """Cloud without open_ports (Verda): before any island exists, prove
    from this machine that the head's syncer port is reachable — a
    one-shot listener job greets the probe (patched out in tests)."""
    import sky

    from . import launcher

    listener = sky.Task(name="yeto-port-probe", run=launcher.probe_listener_command(launcher.SYNCER_PORT))
    submit_error: list = []

    def submit():
        # Submitted in the background: whether stream_and_get returns at
        # job submission or only when the listener exits (to be confirmed
        # on a real head, 6.4), the probe below runs while it listens.
        try:
            sky.stream_and_get(sky.exec(listener, cluster_name=cluster))
        except Exception as e:  # noqa: BLE001
            submit_error.append(e)

    t = threading.Thread(target=submit, daemon=True)
    t.start()
    ok, detail = launcher.tcp_probe(head_ip, launcher.SYNCER_PORT, expect=launcher.PROBE_BANNER)
    t.join(PROBE_SUBMIT_JOIN_S)
    if submit_error and not ok:
        detail += f" (listener job failed: {submit_error[0]})"
    print(f"[yeto] {cluster}: syncer port probe: {detail}", file=sys.stderr if not ok else sys.stdout)
    return ok


def _sky_launch_head(task, cluster: str):
    """Provision the head cluster; returns the launch handle."""
    import sky

    from .launch.sky_identity import launch_identity

    # the head's own cloud credentials are explicit file mounts (head_cloud_credentials)
    with launch_identity(task, cluster):
        request = sky.launch(task, cluster_name=cluster)
    _job_id, handle = sky.stream_and_get(request)
    return handle


def _sky_exec_head(task, cluster: str) -> int:
    """Submit the controller job on the (already-provisioned) head."""
    import sky

    job_id, _handle = sky.stream_and_get(sky.exec(task, cluster_name=cluster))
    return job_id


def _sky_tail_logs(cluster: str, job_id: int, follow: bool):
    import sky

    return sky.tail_logs(cluster, job_id, follow=follow, preload_content=False)


def _stream_head_logs(cluster: str, job_id: int, follow: bool = True) -> None:
    """Print a head job's log lines; KeyboardInterrupt passes through to
    the caller — Ctrl-C means "stop streaming", never "stop the run"."""
    for line in _sky_tail_logs(cluster, job_id, follow):
        if line is None:  # sky rich-status/heartbeat control payload, not the end (see launcher._tail)
            continue
        sys.stdout.write(line if line.endswith("\n") else line + "\n")
        sys.stdout.flush()


def _record_head_result(name: str, cluster: str, job_id: int) -> None:
    """Best-effort: map the head job's terminal status into the registry."""
    try:
        import sky

        status = sky.get(sky.job_status(cluster, [job_id])).get(job_id)
        if status is None or not status.is_terminal():
            return
        state = runs.SUCCEEDED if "SUCCEEDED" in str(status) else runs.FAILED
    except Exception:
        return
    runs.update_run(name, state=state, finished_at=time.time())


def cmd_launch_head(args) -> int:
    """Submit a head-controlled run: provision one small on-demand VM that
    hosts both the syncer and the fleet controller, hand it the launch
    args, and stream its log (Ctrl-C detaches; the run keeps going without
    this machine)."""
    import sky

    from . import launcher
    from .gpu_spec import parse_gpu_spec

    name = args.cluster_prefix
    head_cluster = launcher.sky_cluster_name(f"{name}-head")
    specs = parse_gpu_spec(args.gpu)
    # Resolve the loss BEFORE serializing: a custom:<file.py> spec becomes
    # pickle:<file> here, and the pickle is file-mounted onto the head.
    launcher.prepare_launch_args(args)
    try:  # launch-preflight-guards: before the head VM is provisioned
        from .launch_preflight import pre_cloud_checks

        pre_cloud_checks(args)
    except ValueError as exc:
        print(f"[yeto] launch preflight refused: {exc}", file=sys.stderr)
        return 1
    if (code := _cluster_preflight(args)) is not None:
        return code
    # Every cloud the fleet (and the head) touches must have credentials on
    # this machine, or the head could never launch or tear islands down:
    # refuse before anything is recorded or provisioned.
    try:
        launcher.head_cloud_credentials(launcher.fleet_clouds(args))
    except ValueError as exc:
        print(f"[yeto] {exc}", file=sys.stderr)
        return 1
    # Likewise stage a local --data path: it is rsynced onto the head, and
    # the rewritten path makes the head's launcher mount it onto learners.
    from .adapter_lifecycle import head_stage_parent
    from .datasource import head_stage

    args.data, data_mounts = head_stage(args.data)
    data_mounts.update(head_stage_parent(args))
    if getattr(args, "rl_initial_adapter", None) is not None:
        data_mounts[launcher.RL_HEAD_INITIAL_ADAPTER_PATH] = os.path.expanduser(
            args.rl_initial_adapter
        )
        args.rl_initial_adapter = launcher.RL_HEAD_INITIAL_ADAPTER_PATH
    spec = getattr(args, "rl_algorithm_spec", None)
    if spec and os.path.isfile(os.path.expanduser(spec)):
        # A local --rl-algorithm-spec file: the head re-reads it when its launcher
        # prepares the args, so mount it into the head's workdir (where the head
        # job runs) under a fixed name, like the pickled loss.
        data_mounts[f"~/sky_workdir/{HEAD_ALGORITHM_SPEC_NAME}"] = os.path.abspath(os.path.expanduser(spec))
        args.rl_algorithm_spec = HEAD_ALGORITHM_SPEC_NAME
    args_dict = _serializable_args(args)
    runs.create_run(name, args_dict)
    learner_names = launcher.learner_cluster_names(name, specs)
    runs.update_run(
        name,
        controller="head",
        head_cluster=head_cluster,
        clusters=[head_cluster] + learner_names,
    )

    print(f"[yeto] provisioning head cluster {head_cluster} in {args.syncer_region}")
    handle = _sky_launch_head(_make_head_task(args, data_mounts), head_cluster)
    head_ip = handle.head_ip
    if launcher.syncer_needs_ufw(args) and not _probe_head_port(head_cluster, str(head_ip)):
        print(f"[yeto] tearing down {head_cluster}: its syncer port is not reachable", file=sys.stderr)
        if not _down_and_verify(head_cluster):
            print(f"[yeto] {head_cluster}: NOT confirmed down — check the cloud console", file=sys.stderr)
        runs.update_run(name, state=runs.FAILED, exit_code=1, finished_at=time.time())
        return 1
    print(f"[yeto] head is up at {head_ip}; submitting the controller job")

    envs = {"SYNCER_PUBLIC_IP": str(head_ip)}
    if os.environ.get("HF_TOKEN"):
        envs["HF_TOKEN"] = os.environ["HF_TOKEN"]
    if args.training_mode == "rl" and os.environ.get("CYBERGYM_API_KEY"):
        envs["CYBERGYM_API_KEY"] = os.environ["CYBERGYM_API_KEY"]
    if args.training_mode == "rl":
        # Not `name`: that is the run's name, used below to record it.
        for env_name in ("CYBERGYM_REWARD_SCHEME", "CYBERGYM_REWARD_VIEW"):
            if os.environ.get(env_name):
                envs[env_name] = os.environ[env_name]
    if getattr(args, "wandb", False) and os.environ.get("WANDB_API_KEY"):
        # The head authenticates its own event-tape run and re-exports the
        # key onto every learner cluster it launches.
        envs["WANDB_API_KEY"] = os.environ["WANDB_API_KEY"]
    # The controller job is a separate sky job: the provisioning task's
    # secrets are not in its environment. Env-carried cloud credentials
    # (e.g. MODAL_TOKEN_ID/SECRET when no ~/.modal.toml is present) and the
    # private-registry login the Modal image build reads (if any)
    # go to it as sky secrets, so they never land in a file on the head.
    _mounts, cred_envs = launcher.head_cloud_credentials(launcher.fleet_clouds(args))
    secrets = dict(cred_envs)
    # Private --rl-image only (SKYPILOT_DOCKER_* set, or --rl-image-private);
    # a public image sends no registry login at all.
    secrets.update(launcher.registry_login_for(args) or {})
    if args.training_mode == "rl":
        # 0.20: the head's LocalSyncer and the islands it launches read the
        # island HMAC key from this secret env (elastic only; {} in legacy).
        secrets.update(launcher.island_hmac_secret(args))
    # secret-handling-hardening: HF/W&B/CyberGym tokens ride as secrets too.
    envs, env_secrets = launcher.split_secret_envs(envs)
    secrets.update(env_secrets)
    job_task = sky.Task(
        name="yeto-head-job",
        run=(
            f"{HEAD_WAIT_READY}; {HEAD_USE_PYTHON}; "
            "cd ~/sky_workdir && PYTHONPATH=~/sky_workdir "
            f"python3 -m yeto.cli _head {shlex.quote(json.dumps(args_dict))}"
        ),
        envs=envs,
        secrets=secrets or None,
    )
    job_id = _sky_exec_head(job_task, head_cluster)
    runs.update_run(name, state=runs.SUBMITTED, head_job_id=job_id)
    print(f"[yeto] run '{name}' submitted: job {job_id} on {head_cluster}.")
    print("[yeto] this machine is no longer needed; the head supervises the fleet.")
    print("[yeto] streaming head logs — Ctrl-C detaches, the run keeps going.\n", flush=True)
    try:
        _stream_head_logs(head_cluster, job_id, follow=True)
    except KeyboardInterrupt:
        _print_detach_hints(name)
        return 0
    except Exception as e:
        # A dropped stream is not a dropped run: the head keeps going.
        print(f"\n[yeto] log stream lost ({e}); the run continues on the head.")
        _print_detach_hints(name)
        return 0
    _record_head_result(name, head_cluster, job_id)
    from .launch.dispense_evidence import pull_from_head

    pull_from_head(args, head_cluster, runs.run_dir(name))  # no-op without a head dispenser
    print(
        f"[yeto] head job ended; the head cluster {head_cluster} is still up — "
        f"tear everything down with: yeto down {name}"
    )
    return 0


def cmd_head(payload: str) -> int:
    """Controller job, running ON the head VM: start the syncer as a local
    subprocess, then supervise the learner fleet until the run ends."""
    from . import launcher
    from .gpu_spec import parse_gpu_spec

    args = argparse.Namespace(**json.loads(payload))
    if getattr(args, "rl_sao_contracts", None):
        # The loaded SAO contract bundle is not JSON: reload it on the head
        # from the workdir copy (its host paths are relative to the workdir).
        from .rl.sao_streaming_manifest import load_sao_streaming_manifest

        args.rl_sao_manifest = load_sao_streaming_manifest(args.rl_sao_contracts)
    # Same count launcher.run uses: the synced islands (a synced group's sampler
    # islands do not join the syncer) plus --external-learners
    # seats; without the seats the syncer rejects every manual joiner.
    from .rl.engine import sample_roles

    num_learners = (sample_roles.syncer_learner_count(args, len(parse_gpu_spec(args.gpu)))
                    + (getattr(args, "external_learners", 0) or 0))
    syncer = launcher.LocalSyncer(args, num_learners)
    syncer.start()
    syncer.start_log_forwarder()
    syncer.start_tape_forwarder(args)
    syncer.start_store_upload(args)
    try:
        code = launcher.run(args, local_syncer=syncer)
    except BaseException:
        import traceback

        traceback.print_exc()
        return 1
    finally:
        syncer.stop()
    code = int(code or 0)
    # A clean run whose output went to a remote destination leaves nothing
    # of value on this VM: self-terminate for a fully self-cleaning run.
    # Any failure (including delivery failure, code 2) keeps the head up so
    # the fetched model and syncer checkpoint stay recoverable.
    from . import delivery

    # Self-terminate only when the run is clean AND every learner cluster was
    # cloud-verified terminated (launcher.run sets _teardown_incomplete
    # otherwise). Once the head is gone nothing can reach an orphaned learner
    # via sky, so a leaked instance must keep the head alive as its lifeline.
    if (
        code == 0
        and delivery.is_remote(getattr(args, "output", None))
        and not getattr(args, "_teardown_incomplete", False)
    ):
        delivery.self_terminate(f"{args.cluster_prefix}-head".lower())
    return code


# ---------------------------------------------------------------------------
# _worker


def cmd_worker(name: str) -> int:
    """Detached executor: replay the recorded launch args through
    yeto.launcher.run and record the outcome in the registry."""
    meta = runs.load_run(name)
    if meta is None or "args" not in meta:
        print(f"[yeto] no recorded args for run '{name}'", file=sys.stderr)
        return 1
    args = argparse.Namespace(**meta["args"])
    runs.update_run(name, state=runs.RUNNING, pid=os.getpid())

    def record_clusters(names) -> None:
        runs.update_run(name, clusters=list(names))

    def record_instance_ids(cluster, ids) -> None:
        # Verda islands: the instance ids behind each cluster name, so a
        # later recovery or `yeto down` can ask Verda by id.
        meta = runs.load_run(name) or {}
        known = dict(meta.get("verda_instance_ids") or {})
        known[cluster] = list(ids)
        runs.update_run(name, verda_instance_ids=known)

    from .launcher import run as launcher_run

    def on_term(signum, _frame):
        # `yeto down` / a supervisor: unwind through the launcher's teardown (finally).
        # Only once: a repeated signal (a retried `yeto down`) raising again would cut
        # that teardown or the backstop cleanup short and leave clusters behind. A
        # no-op handler, not SIG_IGN: children the teardown execs must not inherit it.
        for again in (signal.SIGTERM, signal.SIGHUP):
            try:
                signal.signal(again, lambda *_: None)
            except (ValueError, OSError):
                pass
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, on_term)
        except (ValueError, OSError):
            pass
    try:
        import inspect

        extra = (
            {"on_instance_ids": record_instance_ids}
            if "on_instance_ids" in inspect.signature(launcher_run).parameters
            else {}
        )
        code = launcher_run(args, on_clusters=record_clusters, **extra)
    except BaseException:
        import traceback

        traceback.print_exc()
        hands_off = getattr(args, "_hands_off_exit", None)
        if hands_off is not None:
            # the run's islands are (or may be) another launcher's, or this one was about to adopt
            # them: the exit says hands off (run up then runs no `yeto down`), no backstop cleanup
            runs.update_run(name, state=runs.FAILED, exit_code=int(hands_off), finished_at=time.time(),
                            refused_launch=True, **_stop_reason_field())
            print(f"[yeto] {name}: launcher ended before it supervised the run, or after it lost the run's "
                  f"island records (exit {hands_off}); nothing of the run was torn down", file=sys.stderr)
            return int(hands_off)
        runs.update_run(name, state=runs.FAILED, exit_code=1, finished_at=time.time(),
                        **_stop_reason_field())
        _backstop_cleanup(name, args)
        return 1
    code = int(code or 0)
    from .launcher import HANDS_OFF_EXITS

    if code in HANDS_OFF_EXITS or getattr(args, "_hands_off_exit", None) is not None:
        # nothing was launched: the run's resources belong to the launcher that holds its
        # island records (or may); no backstop cleanup of them
        runs.update_run(name, state=runs.FAILED, exit_code=code, finished_at=time.time(), refused_launch=True)
        print(f"[yeto] launch of {name} refused (exit {code}); nothing of the run was torn down", file=sys.stderr)
        return code
    _backstop_cleanup(name, args)
    runs.update_run(
        name,
        state=runs.SUCCEEDED if code == 0 else runs.FAILED,
        exit_code=code,
        finished_at=time.time(),
        **_stop_reason_field(),
    )
    return code


def _stop_reason_field() -> dict:
    """``{"stop_reason": "breaker:<name>"}`` when a breaker of this worker stopped the run
    (the launch-layer trips record it; decision 10: the exit code is unchanged)."""
    from .breakers import current_stop_reason

    reason = current_stop_reason()
    return {} if reason is None else {"stop_reason": reason}


def _backstop_cleanup(name: str, args) -> None:
    """After the launcher (its own teardown ran): release whatever the run's resource
    ledger still lists (e.g. a Modal app the teardown could not stop, a sampler app a
    script of this run started, an NC lease). Skipped with --keep."""
    if getattr(args, "keep", False):
        return
    try:
        from .cost.cleanup import cleanup_run
        from .cost.ledger import ResourceLedger

        if ResourceLedger.for_run(name).open_resources():
            print(f"[yeto] resource ledger of {name} still lists open resources; releasing them",
                  flush=True)
            cleanup_run(name)
    except Exception as e:  # noqa: BLE001
        print(f"[yeto] WARNING: backstop cleanup failed ({e}); run `yeto cleanup --run {name}`",
              file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# status


def _humanize_ago(ts) -> str:
    if not ts:
        return "-"
    delta = max(0.0, time.time() - float(ts))
    if delta < 60:
        return f"{int(delta)}s ago"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{delta / 3600:.1f}h ago"
    return f"{delta / 86400:.1f}d ago"


def _last_log_line(name: str, limit: int = 60) -> str:
    try:
        with open(runs.log_path(name), "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 8192))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return "-"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "-"
    last = lines[-1]
    return last if len(last) <= limit else last[: limit - 3] + "..."


def _display_clusters(clusters) -> str:
    if not clusters:
        return "-"
    joined = ",".join(clusters)
    return joined if len(joined) <= 40 else f"{len(clusters)} clusters"


def cmd_status(args) -> int:
    # Registry-only, by design: never calls the sky API, so it's instant.
    metas = runs.list_runs()
    if not metas:
        if not args.tape:
            print("No runs. Start one with: yeto launch --gpu ... --model ... --data ...")
            return 0
    else:
        header = ("NAME", "STATE", "STARTED", "CLUSTERS", "LOG")
        rows = []
        for meta in metas:
            name = meta.get("name", "?")
            state = (
                runs.RUNNING
                if runs.is_alive(meta.get("pid"))
                else (meta.get("state") or "UNKNOWN")
            )
            rows.append(
                (
                    name,
                    state,
                    _humanize_ago(meta.get("started_at")),
                    _display_clusters(meta.get("clusters")),
                    _last_log_line(name),
                )
            )
        widths = [max(len(r[i]) for r in [header] + rows) for i in range(4)]
        for row in [header] + rows:
            lead = "  ".join(row[i].ljust(widths[i]) for i in range(4))
            print(f"{lead}  {row[4]}")
        for meta in metas:
            # Head-mode runs are supervised on their head VM; the registry only
            # has the state as of submission/teardown.
            if meta.get("controller") == "head" and meta.get("state") != runs.DOWN:
                print(
                    f"[yeto] '{meta.get('name')}' is controlled from "
                    f"{meta.get('head_cluster')}; live state: yeto logs {meta.get('name')}"
                )
    if args.tape:
        try:
            for line in render_tape_summary(args.tape):
                print(line)
        except OSError as e:
            print(f"[yeto] could not read event tape {args.tape}: {e}", file=sys.stderr)
            return 1
        except ValueError as e:
            print(f"[yeto] could not parse event tape {args.tape}: {e}", file=sys.stderr)
            return 1
    return 0


# ---------------------------------------------------------------------------
# logs


def cmd_logs(args) -> int:
    name = args.run
    meta = runs.load_run(name)
    if meta is None:
        known = ", ".join(m.get("name", "?") for m in runs.list_runs()) or "(none)"
        print(f"[yeto] unknown run '{name}'. Known runs: {known}", file=sys.stderr)
        return 1
    if meta.get("controller") == "head" and meta.get("head_job_id") is not None:
        # Head-mode run: the launcher log lives on the head VM; stream it.
        head_cluster, head_job = meta["head_cluster"], meta["head_job_id"]
        try:
            _stream_head_logs(head_cluster, head_job, follow=not args.no_follow)
        except KeyboardInterrupt:
            _print_detach_hints(name)
            return 0
        except Exception as e:
            print(
                f"[yeto] cannot stream job {head_job} from {head_cluster}: {e}",
                file=sys.stderr,
            )
            return 1
        return 0
    try:
        _stream_log(name, follow=not args.no_follow)
    except KeyboardInterrupt:
        _print_detach_hints(name)
        return 0
    except OSError as e:
        print(f"[yeto] cannot read log for '{name}': {e}", file=sys.stderr)
        return 1
    if not args.no_follow:
        state, code = _final_state(runs.load_run(name) or meta)
        print(f"[yeto] run '{name}' is not running: {state} (exit code {code})")
    return 0


# ---------------------------------------------------------------------------
# down


# The head's sky lives in the Python its setup pip-installed into: sky >= 0.14
# runs setup in its user venv ~/sky-user-env (sky no longer installs conda,
# skypilot #10132), sky 0.13 in ~/miniconda3. A non-interactive ssh shell
# activates neither, so plain `python3` is the system one without sky.
HEAD_DOWN_ATTEMPTS = 3
HEAD_DOWN_RETRY_S = 20.0
# The head's sky lives in the interpreter its setup installed into: HEAD_VENV
# when the stock Python was < 3.11 (Nebius: miniconda 3.10, which has NO sky —
# "No module named 'sky'" on every Nebius head down), else sky's user venv,
# miniconda (a head set up by sky 0.13) or the system Python.
HEAD_DOWN_SCRIPT = """cd ~/sky_workdir && PY=$(for p in ~/yeto-head-py/bin/python3 ~/sky-user-env/bin/python3 ~/miniconda3/bin/python3; do [ -x "$p" ] && "$p" -c 'import sky' 2>/dev/null && {{ echo "$p"; break; }}; done) && PY=${{PY:-python3}} && "$PY" - <<'PY'
import sky
from yeto.launcher import terminate_and_verify
for c in {clusters!r}:
    try:
        if terminate_and_verify(sky, c):
            print(f"[head] {{c}}: down", flush=True)
        else:
            print(f"[head] {{c}}: still live at the cloud after down", flush=True)
    except Exception as e:  # already gone, or never launched
        print(f"[head] {{c}}: {{e}}", flush=True)
PY"""


def _head_down_learners(head_cluster: str, head_job_id, clusters: list[str]) -> list[str]:
    """Tear down a head run's learner clusters FROM the head.

    The head's sky launched them, so only it knows them: a local `sky down`
    reports "does not exist" and the learner outlives its head. Cancel the
    controller job first so it cannot relaunch what is being torn down, then
    run the downs over ssh (synchronous, output captured — a queued sky job
    gave no output and no guarantee) and require a confirmation line per
    cluster. Returns the clusters NOT confirmed down (patched out in tests)."""
    import subprocess

    import sky

    if head_job_id is not None:
        try:
            sky.get(sky.cancel(head_cluster, job_ids=[int(head_job_id)]))
        except Exception as e:  # noqa: BLE001 - the job may already be over
            print(f"[yeto] {head_cluster}: controller job cancel: {e}", file=sys.stderr)
    script = HEAD_DOWN_SCRIPT.format(clusters=list(clusters))
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", head_cluster,
         f"bash -lc {shlex.quote(script)}"],
        capture_output=True, text=True, timeout=900,
    )
    print(proc.stdout, end="")
    if proc.returncode != 0 and not proc.stdout.strip():
        raise RuntimeError(f"ssh to {head_cluster} failed (exit {proc.returncode}): {proc.stderr.strip()[-300:]}")
    return _unconfirmed_head_downs(proc.stdout, clusters)


def _unconfirmed_head_downs(output: str, clusters: list[str]) -> list[str]:
    """Clusters without a "[head] <name>: down" or "does not exist" line."""
    done = set()
    for line in output.splitlines():
        for c in clusters:
            if line.startswith(f"[head] {c}: ") and (line.endswith(": down") or "does not exist" in line):
                done.add(c)
    return [c for c in clusters if c not in done]


def _sky_down_cluster(cluster: str) -> None:
    """Tear one cluster down via the sky SDK (patched out in tests)."""
    import sky

    sky.get(sky.down(cluster))


def _cloud_probe(cluster: str):
    """Cloud-level live-instance probe for a cluster this machine's sky
    launched, or None when it cannot be built (patched out in tests)."""
    from .launcher import _cloud_live_instances_probe

    return _cloud_live_instances_probe(cluster)


DOWN_VERIFY_SLEEP = time.sleep  # patched out in tests
# Right after ``modal app stop`` the app can still list a draining task ("still
# stopped with 1 task(s)") for some seconds; poll that long before NOT verified.
MODAL_DOWN_VERIFY_ATTEMPTS = 19
MODAL_DOWN_VERIFY_POLL_S = 5.0


def _down_and_verify(cluster: str, num_nodes: int = 1) -> bool:
    """Down a cluster this machine's sky knows and confirm it at the cloud.

    The probe is captured before the down (down deletes the record it needs).
    Without a probe we fall back to sky's own answer: a clean down or "does
    not exist" counts, any other error does not. A multi-node island
    (``num_nodes`` > 1) takes the launcher's per-node confirmation path:
    every node instance must be confirmed gone at
    the cloud, sky's own answer is never trusted for more than one node."""
    from .launcher import terminate_and_verify

    probe = _cloud_probe(cluster)
    if probe is None:
        print(f"[yeto] {cluster}: not cloud-verifiable here; trusting sky", file=sys.stderr)
    return terminate_and_verify(
        None,
        cluster,
        probe=probe,
        down=lambda: _sky_down_cluster(cluster),
        sleep_fn=DOWN_VERIFY_SLEEP,
        num_nodes=int(num_nodes or 1),
    )


def run_nodes_by_cluster(meta: dict) -> dict[str, int]:
    """``{learner cluster: node count}`` of a recorded run, computed from its
    launch args exactly as the launcher does (``parse_gpu_spec`` +
    ``learner_cluster_names``), so ``yeto down`` confirms a multi-node island
    per node without a new registry field (older runs included). Unparseable
    or missing args -> {} (every cluster is then treated as single-node)."""
    from .launcher import learner_cluster_names, parse_gpu_spec

    args = meta.get("args") or {}
    gpu, prefix = args.get("gpu"), args.get("cluster_prefix") or meta.get("name")
    if not gpu or not prefix:
        return {}
    try:
        specs = parse_gpu_spec(gpu)
        return {name: int(spec.num_nodes) for name, spec in
                zip(learner_cluster_names(prefix, specs), specs)}
    except Exception as e:  # noqa: BLE001 - best effort: fall back to single-node
        print(f"[yeto] could not derive node counts from the recorded --gpu {gpu!r}: {e}",
              file=sys.stderr)
        return {}


def _ssh_trainer_islands(meta: dict) -> dict[str, list]:
    """``{cluster: trainer nodes}`` of the recorded run's ``ssh:`` trainer islands (an RL
    run with ``--rl-node-inventory``, not a sampler run): the inventory's trainer nodes,
    every one of which ``yeto down`` asks (a launch that failed early recorded no node
    choice). {} for anything else or an unreadable record."""
    args = meta.get("args") or {}
    gpu, prefix, inventory = args.get("gpu"), args.get("cluster_prefix") or meta.get("name"), \
        args.get("rl_node_inventory")
    if not gpu or not prefix or not inventory or args.get("training_mode") != "rl" \
            or args.get("rl_sample_role") == "sampler":
        return {}
    try:
        from .gpu_spec import parse_gpu_spec
        from .launch.node_inventory import island_nodes, load_inventory
        from .launch.sky_ops import learner_cluster_names

        specs = parse_gpu_spec(gpu)
        if not any(spec.cloud == "ssh" for spec in specs):
            return {}
        nodes = island_nodes(list(load_inventory(inventory)), "trainer")
        return {name: nodes for name, spec in zip(learner_cluster_names(prefix, specs), specs)
                if spec.cloud == "ssh" and nodes}
    except Exception as e:  # noqa: BLE001 - best effort: the cluster takes the sky route
        print(f"[yeto] could not read the ssh: trainer nodes of the run ({e})", file=sys.stderr)
        return {}


def ssh_island_stop_script(run_id: str, island: str, grace_s: int = 30) -> str:
    """Stop and verify, on one node, every incarnation of an ``ssh:`` trainer island:
    its docker containers (``yeto-<run>-<island>-i*``) are removed and the process group
    of each incarnation state dir's pid file is TERMed, then KILLed; exit 0 only when no
    container and no process group of the island is left."""
    import re
    import shlex

    from .launch.node_lease import TRAINER_STATE_DIR
    from .launch.ssh_trainer_island import container_name

    prefix = container_name(run_id, island, 0, 0)[: -len("-i0-n0")] + "-i"
    filt = shlex.quote(f"name=^{re.escape(prefix)}")
    base = f'"$HOME"/{shlex.quote(TRAINER_STATE_DIR)}/{shlex.quote(run_id)}'
    g = int(grace_s)
    return (
        "left=0\n"
        "if command -v docker >/dev/null 2>&1; then\n"
        f"  for c in $(docker ps -aq --filter {filt}); do docker rm -f \"$c\" >/dev/null 2>&1 || true; done\n"
        f"  for _ in $(seq {g}); do [ -z \"$(docker ps -aq --filter {filt})\" ] && break; sleep 1; done\n"
        f"  if [ -n \"$(docker ps -aq --filter {filt})\" ]; then echo \"[yeto] container(s) of {island} left\" >&2; left=1; fi\n"
        "fi\n"
        f"for d in {base}/{shlex.quote(island)}-i*; do\n"
        "  [ -d \"$d\" ] || continue\n"
        "  pid=$(cat \"$d/pgid\" 2>/dev/null) || continue\n"
        "  [ -n \"$pid\" ] || continue\n"
        "  kill -TERM -- -$pid 2>/dev/null || continue\n"
        f"  for _ in $(seq {g}); do kill -0 -- -$pid 2>/dev/null || break; sleep 1; done\n"
        "  kill -KILL -- -$pid 2>/dev/null || true\n"
        "  sleep 1\n"
        "  if kill -0 -- -$pid 2>/dev/null; then echo \"[yeto] process group $pid in $d left\" >&2; left=1; fi\n"
        "done\n"
        "exit $left\n"
    )


def _ssh_ops():
    """The SSH calls of :func:`_ssh_island_down_and_verify` (patched in tests)."""
    from .launch.ssh_trainer_island import SshOps

    return SshOps()


def _ssh_island_down_and_verify(meta: dict, cluster: str, nodes: list) -> bool:
    """Stop an ``ssh:`` trainer island on each of ``nodes`` and confirm it per node
    (:func:`ssh_island_stop_script`). True only when every node answered exit 0; an
    unreachable node or anything left on one is named and leaves it unconfirmed."""
    run_id = (meta.get("args") or {}).get("cluster_prefix") or meta.get("name")
    ops, script, bad = _ssh_ops(), ssh_island_stop_script(str(run_id), cluster), []
    for node in nodes:
        try:
            done = ops.run(node, script, timeout=120.0)
            rc, why = done.returncode, (done.stderr or "").strip()[-200:]
        except Exception as e:  # noqa: BLE001 - reported; the island stays unconfirmed
            rc, why = None, f"{type(e).__name__}: {e}"
        if rc == 0:
            print(f"[yeto] {cluster}: node {node.name} confirmed: no container or process of the island")
        else:
            bad.append(node.name)
            print(f"[yeto] {cluster}: node {node.name} NOT confirmed (rc {rc}){': ' + why if why else ''}",
                  file=sys.stderr)
    if bad:
        print(f"[yeto] {cluster}: unconfirmed ssh node(s) {', '.join(bad)}; rerun `yeto down` once they "
              "answer over ssh", file=sys.stderr)
    return not bad


def _modal_app_stopped(run_name: str) -> tuple[bool, str]:
    """Confirm the run's Modal app is stopped with no running task (patched
    out in tests). Returns (confirmed, detail)."""
    from .modal_runner import ModalOps, modal_app_name

    app = modal_app_name(run_name)
    try:
        status = ModalOps(app).app_status()
    except Exception as e:  # noqa: BLE001 - listing failed, not the app
        return False, f"Modal app {app}: status unverified ({e})"
    if status is None:
        return True, f"Modal app {app}: not listed by Modal (never deployed or already gone)"
    state, tasks = status
    if state == "stopped" and tasks == 0:
        return True, f"Modal app {app}: stopped, 0 tasks"
    return False, f"Modal app {app}: still {state} with {tasks} task(s)"


def _await_modal_app_stopped(run_name: str) -> tuple[bool, str]:
    """:func:`_modal_app_stopped`, polled up to MODAL_DOWN_VERIFY_ATTEMPTS times
    MODAL_DOWN_VERIFY_POLL_S apart until the app converges (stopped, 0 tasks). The
    detail of a failure names what did not converge and its last reading."""

    ok, detail = _modal_app_stopped(run_name)
    for attempt in range(1, MODAL_DOWN_VERIFY_ATTEMPTS):
        if ok:
            return ok, detail
        if attempt == 1:
            print(f"[yeto] waiting for the Modal app to converge after stop ({detail}); "
                  f"up to {(MODAL_DOWN_VERIFY_ATTEMPTS - 1) * MODAL_DOWN_VERIFY_POLL_S:.0f}s")
        DOWN_VERIFY_SLEEP(MODAL_DOWN_VERIFY_POLL_S)
        ok, detail = _modal_app_stopped(run_name)
    if ok:
        return ok, detail
    return False, (f"did not converge: Modal app state (want stopped, 0 tasks) after "
                   f"{MODAL_DOWN_VERIFY_ATTEMPTS} checks over "
                   f"{(MODAL_DOWN_VERIFY_ATTEMPTS - 1) * MODAL_DOWN_VERIFY_POLL_S:.0f}s; last: {detail}")


def _modal_stop_app(run_name: str) -> None:
    """Stop the run's Modal app (patched out in tests)."""
    from .modal_runner import ModalOps, modal_app_name

    try:
        ModalOps(modal_app_name(run_name)).stop_app()
        print(f"[yeto] Modal app {modal_app_name(run_name)}: stop requested (modal app stop --yes "
              "exited 0); checking its state")
    except Exception as e:  # the status check below decides; this is advisory
        if "already stopped" in str(e):
            print(f"[yeto] Modal app {modal_app_name(run_name)}: already stopped")
        else:
            print(f"[yeto] Modal app stop failed: {e}", file=sys.stderr)


def _signal_worker(pid: int, sig: int) -> None:
    """Signal the worker's whole process group (it is a session leader),
    falling back to the single pid."""
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def cmd_down(args) -> int:
    code = _cmd_down_clusters(args)
    meta = runs.load_run(args.run)
    if meta is None:
        return code
    # then every resource of the run's ledger (by exact id), e.g. sampler apps / NC leases
    # that are no cluster of the run record
    from .cost.cleanup import cleanup_run
    from .cost.ledger import ResourceLedger

    if ResourceLedger.for_run(args.run).open_resources():
        if not cleanup_run(args.run):
            print(f"[yeto] resource ledger of {args.run}: not every resource confirmed released; "
                  f"rerun `yeto cleanup --run {args.run}`", file=sys.stderr)
            return code or 1
    return code


def _cmd_down_clusters(args) -> int:
    name = args.run
    meta = runs.load_run(name)
    if meta is None:
        if getattr(args, "missing_ok", False):
            print(f"[yeto] no run '{name}' registered: nothing to stop")
            return 0
        known = ", ".join(m.get("name", "?") for m in runs.list_runs()) or "(none)"
        print(f"[yeto] unknown run '{name}'. Known runs: {known}", file=sys.stderr)
        return 1

    pid = meta.get("pid")
    # the recorded worker plus any other `_worker <run>` process (a launcher killed
    # before it recorded the pid, or a second worker) -- each by PID
    pids = sorted(set(runs.worker_pids(name)) | ({int(pid)} if runs.is_alive(pid) else set()))
    if pids:
        print(f"[yeto] stopping worker pid {', '.join(map(str, pids))} (SIGTERM)")
        for p in pids:
            _signal_worker(p, signal.SIGTERM)
        deadline = time.monotonic() + 10  # local grace: immune to wall-clock steps
        while any(runs.is_alive(p) for p in pids) and time.monotonic() < deadline:
            time.sleep(0.2)
        stuck = [p for p in pids if runs.is_alive(p)]
        if stuck:
            print(f"[yeto] worker pid {', '.join(map(str, stuck))} did not exit; sending SIGKILL")
            for p in stuck:
                _signal_worker(p, signal.SIGKILL)
            deadline = time.monotonic() + 5
            while any(runs.is_alive(p) for p in stuck) and time.monotonic() < deadline:
                time.sleep(0.2)
        left = [p for p in pids if runs.is_alive(p)]
        if left:
            print(f"[yeto] worker pid {', '.join(map(str, left))} is still alive after SIGKILL",
                  file=sys.stderr)
    else:
        print("[yeto] worker is not running")

    clusters = meta.get("clusters") or []
    if not clusters:
        print("[yeto] no clusters recorded for this run")
        _close_fleet_islands(name)
        runs.update_run(name, state=runs.DOWN, finished_at=meta.get("finished_at") or time.time())
        print(f"[yeto] run '{name}' is down")
        return 0

    print(f"[yeto] tearing down {len(clusters)} cluster(s): {', '.join(clusters)}")
    from .modal_runner import is_modal_island

    # Three kinds of cluster, three routes: Modal islands are function calls
    # in the run's app (stop the app, then check it); learners of a head run
    # exist only in the head's sky (tear them down FROM the head, before the
    # head); everything else this machine's sky launched itself.
    head_cluster = meta.get("head_cluster") if meta.get("controller") == "head" else None
    modal_names = [c for c in clusters if is_modal_island(c)]
    on_head = [c for c in clusters if head_cluster and c != head_cluster and c not in modal_names]
    # resident ssh: trainer islands (a journal in the run dir): no sky cluster; cmd_down
    # stops them from the run's resource ledger (their recorded nodes) after this
    from .launch.ssh_resident import RESIDENT_DIR

    ssh_names = [c for c in clusters if (runs.run_dir(name) / RESIDENT_DIR / f"{c}-jobs.json").exists()]
    for c in ssh_names:
        print(f"[yeto] {c}: resident ssh: island, stopped on its nodes through the resource ledger")
    # an ssh: trainer island whose launch failed before it wrote a journal (e.g. the node
    # preflight lost ssh): no sky cluster either; confirmed per node over ssh instead
    ssh_unjournaled = {c: n for c, n in _ssh_trainer_islands(meta).items()
                       if c in clusters and c not in ssh_names and c not in modal_names and c not in on_head}
    local_names = [c for c in clusters if c not in modal_names and c not in on_head and c not in ssh_names
                   and c not in ssh_unjournaled]
    unconfirmed: list[str] = []
    for c, nodes in ssh_unjournaled.items():
        if _ssh_island_down_and_verify(meta, c, nodes):
            print(f"[yeto] {c}: down (confirmed on each of its {len(nodes)} ssh node(s))")
        else:
            print(f"[yeto] {c}: not confirmed down", file=sys.stderr)
            unconfirmed.append(c)

    if modal_names:
        _modal_stop_app(name)
        ok, detail = _await_modal_app_stopped(name)
        for c in modal_names:
            if ok:
                print(f"[yeto] {c}: stopped with the Modal app ({detail})")
            else:
                print(f"[yeto] {c}: not confirmed stopped ({detail})", file=sys.stderr)
        if not ok:
            unconfirmed.extend(modal_names)

    if on_head:
        # Only the head's sky knows these clusters, and the head may itself
        # be mid-teardown (sky then answers 500), so retry; and never delete
        # the head while a learner is unconfirmed — that orphans it.
        pending, job = list(on_head), meta.get("head_job_id")
        for attempt in range(HEAD_DOWN_ATTEMPTS):
            try:
                pending = _head_down_learners(head_cluster, job, pending)
            except Exception as e:  # noqa: BLE001 - e.g. head unreachable
                print(f"[yeto] {head_cluster}: head-side teardown failed: {e}", file=sys.stderr)
            job = None  # the controller is cancelled after the first attempt
            if not pending:
                break
            if attempt + 1 < HEAD_DOWN_ATTEMPTS:
                time.sleep(HEAD_DOWN_RETRY_S)
        if pending:
            print(
                f"[yeto] NOT tearing down {head_cluster}: learner cluster(s) not confirmed down "
                f"from it: {', '.join(pending)}. The head is the only machine whose sky knows "
                f"them; rerun `yeto down {name}`, or delete them in the cloud console.",
                file=sys.stderr,
            )
            return _teardown_incomplete(name, meta, pending + unconfirmed)
        print(f"[yeto] learner clusters torn down from {head_cluster}: {', '.join(on_head)}")

    results: dict[str, bool] = {}
    nodes_by_cluster = run_nodes_by_cluster(meta)

    def _down_one(cluster: str) -> None:
        results[cluster] = _down_and_verify(cluster, nodes_by_cluster.get(cluster, 1))
        if results[cluster]:
            print(f"[yeto] {cluster}: down")
        else:
            print(f"[yeto] {cluster}: not confirmed down", file=sys.stderr)

    threads = [
        threading.Thread(target=_down_one, args=(c,), daemon=True) for c in local_names
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    unconfirmed.extend(c for c in local_names if not results.get(c))

    if unconfirmed:
        return _teardown_incomplete(name, meta, unconfirmed)
    _nebius_sg_cleanup(name, meta)
    # every cluster is confirmed down: the islands a killed launcher left open in fleet.jsonl
    # (a breaker stop, `yeto down`, kill -9) get their island_stop, so the page stops billing them
    _close_fleet_islands(name)
    runs.update_run(
        name,
        state=runs.DOWN,
        finished_at=meta.get("finished_at") or time.time(),
    )
    print(f"[yeto] run '{name}' is down")
    return 0


def _close_fleet_islands(name: str) -> list[str]:
    try:
        from .dashboard.fleet import FLEET_FILE, close_open_islands, teardown_stop_reason
        from .dashboard.fleet_store import run_identity, upload_appended

        path = runs.run_dir(name) / FLEET_FILE
        before = path.stat().st_size if path.is_file() else 0
        closed = close_open_islands(path, teardown_stop_reason())
        if closed:  # a fleet.jsonl copied into the run store gets these lines too (WARN on failure)
            upload_appended(path, before, run=run_identity(name))
        return closed
    except Exception as e:  # noqa: BLE001 - telemetry never fails a down
        print(f"[yeto] fleet.jsonl: island_stop not written ({e})", file=sys.stderr)
        return []


def _nebius_sg_cleanup(name: str, meta: dict) -> list[str]:
    """After every cluster of a run touching Nebius is confirmed down: delete the
    run's unused ``sky-sg-<prefix>-*`` groups (sky leaks them; quota 128). Best
    effort, never fails the down (patched out in tests)."""
    args = meta.get("args") or {}
    where = f"{args.get('gpu') or ''} {args.get('syncer_region') or ''}".lower()
    if "nebius" not in where:
        return []
    from .cloud.nebius_sg_cleanup import delete_run_security_groups

    return delete_run_security_groups(args.get("cluster_prefix") or name)


def _teardown_incomplete(name: str, meta: dict, unconfirmed: list[str]) -> int:
    """Record and report a `yeto down` that could not confirm every cluster
    gone. The run is NOT marked down, so `yeto status` shows it and a rerun
    of `yeto down` picks up where this one stopped."""
    runs.update_run(
        name,
        state=runs.TEARDOWN_INCOMPLETE,
        teardown_unconfirmed=sorted(set(unconfirmed)),
        finished_at=meta.get("finished_at") or time.time(),
    )
    print(
        f"[yeto] run '{name}' is NOT fully down; unconfirmed: {', '.join(sorted(set(unconfirmed)))}. "
        f"Rerun `yeto down {name}`, or check the cloud console for instances named after them.",
        file=sys.stderr,
    )
    return 1


# ---------------------------------------------------------------------------


def rl_island_shape(args):
    """The fixed island the RL launcher will build from these flags, for
    the planner to price: actor GPUs plus dedicated rollout GPUs in the
    disjoint (full-parameter) mode, on one node; colocated (lora) mode
    may span nodes. Mirrors the placement branch in yeto/rl/adapters/miles/island_entry.py."""
    from .shape.plan import IslandShape

    if getattr(args, "training_mode", "sft") != "rl":
        return None
    actor = int(getattr(args, "actor_gpus", 8) or 0)
    nodes = int(getattr(args, "actor_nodes", 1) or 1)
    rollout = int(getattr(args, "rollout_num_gpus", 0) or 0)
    full = getattr(args, "parameter_mode", "lora") == "full"
    if actor < 1:
        raise ValueError("--actor-gpus must be positive")
    if full:
        if rollout < 1:
            raise ValueError("--parameter-mode full needs --rollout-num-gpus >= 1 (dedicated rollout GPUs)")
        if nodes != 1:
            raise ValueError("--parameter-mode full is single-node: --actor-nodes must be 1")
        note = f"actor {actor} + rollout {rollout}, disjoint"
    else:
        rollout = 0
        note = f"actor {actor}, rollout colocated"
    return IslandShape(
        gpus_per_node=actor + rollout,
        num_nodes=nodes,
        single_node_only=full,
        needs_container_image=True,
        spot_needs_storage=True,
        label="rl",
        note=note,
    )


def cmd_shape(args) -> int:
    from .shape.plan import build_shape, launch_argv, render, to_json_dict

    if args.apply and not args.data:
        print("[yeto] --apply needs --data <hf-dataset>", file=sys.stderr)
        return 1
    if args.budget is None and args.flops is None:
        print("[yeto] pass --budget and/or --flops", file=sys.stderr)
        return 1
    try:
        island_shape = rl_island_shape(args)
        result = build_shape(
            model=args.model,
            budget=args.budget,
            tuning=args.tuning,
            seq_len=args.seq_len,
            regions=args.regions.split(",") if args.regions else None,
            gpus=args.gpus.split(",") if args.gpus else None,
            min_score=args.min_score,
            max_islands=args.max_islands,
            weights_gb_override=args.weights_gb,
            cache_enabled=not args.no_cache,
            price_margin=args.price_margin,
            head_cost=args.head_cost,
            skip_capacity_check=args.skip_capacity_check,
            strict_capacity_check=args.strict_capacity_check,
            clouds=args.clouds.split(",") if args.clouds else None,
            target_tflops=args.flops,
            island_shape=island_shape,
        )
    except (ValueError, RuntimeError) as e:
        print(f"[yeto] shape failed: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(to_json_dict(result, args.model, args.budget, args.tuning, args.data), indent=2))
    else:
        print(render(result, args.model, args.budget, args.tuning, args.data, target_tflops=args.flops))
    if not result.plan.counts:
        return 1
    if args.apply:
        print("[yeto] applying plan — handing off to `yeto launch`", flush=True)
        return main(launch_argv(result, args.model, args.tuning, args.data))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not argv:
        parser.print_help()
        return 0
    if argv[0] == "breaker":  # `yeto breaker --trainer-log ...`: the check, before the command group
        from .breakers.cli import normalize_argv

        argv = normalize_argv(argv)
    args = parser.parse_args(argv)
    if args.command == "launch" and getattr(args, "breakers", None):
        from .launch import breakers_file

        try:
            launch_argv, resolved = breakers_file.apply(args.breakers, argv[1:])
        except (OSError, ValueError) as exc:
            print(f"[yeto] --breakers {args.breakers}: {exc}", file=sys.stderr)
            return 2
        args = parser.parse_args(["launch", *launch_argv])
        args._breakers_resolved = resolved
    if args.command == "launch":
        from .launch.breakers_file import print_deprecations

        # the launch argv after write-back (the breakers sources of the dry-run rule check)
        args._launch_argv = list(launch_argv if getattr(args, "breakers", None) else argv[1:])
        print_deprecations(args._launch_argv, getattr(args, "_breakers_resolved", None))
        return cmd_launch(args)
    if args.command == "shape":
        return cmd_shape(args)
    if args.command == "merge":
        from .merge import merge_adapter

        try:
            merge_adapter(args)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            print(f"[yeto] merge failed: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "rl":
        from .rl.run import run_rl

        run_rl(args)
        return 0
    if args.command == "sample-diffusion":
        return cmd_sample_diffusion(args)
    if args.command == "engine-sampler-modal":
        return cmd_engine_sampler_modal(args)
    if args.command == "status":
        return cmd_status(args)
    if args.command == "dashboard":
        from .dashboard.cli import main as dashboard_main

        return dashboard_main(args)
    if args.command == "run":
        from .rl.up import main as rl_up_main

        return rl_up_main(args)
    if args.command == "rollout":
        from .launch.rollout.entry import main as rollout_main

        return rollout_main(args)
    if args.command == "fleet":
        from .launch.pool.fleet_cli import main as fleet_main

        return fleet_main(args)
    if args.command == "preflight":
        from .launch.preflight.cluster import main as preflight_main

        return preflight_main(args)
    if args.command == "cluster":
        from .cluster_cli import main as cluster_main

        return cluster_main(args)
    if args.command == "image":
        from .launch.image_adopt import main as image_main

        return image_main(args)
    if args.command == "sandbox":
        from .sandbox.cli import main as sandbox_main

        return sandbox_main(args)
    if args.command == "logs":
        return cmd_logs(args)
    if args.command == "down":
        return cmd_down(args)
    if args.command == "stop-run":
        print(f"[yeto] STOP flag written: {runs.request_stop(args.run)}")
        return 0
    if args.command == "_worker":
        return cmd_worker(args.run)
    if args.command == "adapt":
        from .rl.model_registry.cli import cmd_adapt

        return cmd_adapt(args)
    if args.command == "model":
        from .rl.model_registry.cli import cmd_model

        return cmd_model(args)
    if args.command == "island":
        from .island_cli import main as island_main

        return island_main(args)
    if args.command == "breaker":
        from .breakers.cli import main as breaker_main

        return breaker_main(args)
    if args.command == "cost":
        from .cost.report import cmd_cost

        return cmd_cost(args)
    if args.command == "cleanup":
        from .cost.report import cmd_cleanup

        return cmd_cleanup(args)
    if args.command == "_reaper":
        from .cost.reaper import reap

        return reap(args.run, args.pid)
    if args.command == "_head":
        return cmd_head(args.args_json)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
