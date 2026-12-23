"""RL launch flag schema: every RL flag is defined exactly once.

A flag is an :class:`RlFlag` with the layers that accept it:

* ``cli``    -- ``yeto launch`` (the RL argument group of ``yeto/cli.py``);
* ``island`` -- the island entrypoint the launcher starts on every island.

A ``shared_flag`` is parsed by both layers with the same name, type, choices and
action. Where the island must differ (a value the launcher always sends is
``required`` there), the difference is an explicit ``island={...}`` override,
listed in ``tests/test_run_flags.py``. The launcher names the flags it checks or
forwards through :func:`rl_option_pairs` / :func:`rl_forward_pairs`, so a renamed
flag fails at import instead of being sent under a stale name.

This module holds the backend-neutral flags. The training backend contributes
its own flags (engine, image, inference-server and trainer knobs, the island
entrypoint's internal flags) through the ``run_flags`` role of
``yeto.rl.engine.backends``: a module whose ``RL_FLAGS`` maps theme -> flags.
Flags are grouped by theme; :data:`THEMES` fixes the help order, and within a
theme the neutral flags come before the backend's.

Generic launch flags (``--model``, ``--data``, ``--seed``, parallel sizes, LoRA
shape, ...) stay in their ``yeto/cli.py`` groups. Recommend-mode and W&B flags
keep their own registration hooks.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

from yeto.rl.engine.backends import DEFAULT_BACKEND, KNOWN_BACKENDS
from yeto.rl.engine.data_split import AUTO, DATA_SPLITS
from yeto.rl.engine.selection import (
    FULL_PARAMETER_ROUNDS,
    RL_MATRIX_MERGES,
    RL_SYNC_MODES,
    SYNC_PRESETS,
    ASYNC_GRACE_CAP_MS,
    ASYNC_NESTEROV_MIN_H,
    ASYNC_TERMINAL_GRACE_MS,
    canonical_sync_preset,
    sync_mode_default,
)

CLI = "cli"
# asynchronous full-parameter rounds: the default and the largest number
# of fragment rounds in flight (--rl-sync-fragment-pipeline / island
# --pipeline).  The syncer and the island pairing take any depth up to P; the
# bound limits the retained submissions and staged broadcasts (one fragment
# each) an island holds at once.  60 lets the probed P=60 layouts push a whole
# model round at once (``--total-steps 1``: one boundary submits every
# fragment).
FULL_PARAMETER_ASYNC_DEFAULT_PIPELINE = 2
FULL_PARAMETER_ASYNC_MAX_PIPELINE = 60
# The island's wait for a paired broadcast, the terminal barrier and the FINAL
# cut (--rl-sync-wait-timeout-s / island --sweep-wait-timeout-s).
FULL_PARAMETER_DEFAULT_WAIT_TIMEOUT_S = 900.0
# lead cap of the asynchronous rounds (--rl-sync-max-local-rounds-ahead
# / island --sweep-max-local-rounds-ahead): the largest accepted K.
FULL_PARAMETER_MAX_LOCAL_ROUNDS_AHEAD = 1000

ISLAND = "island"
LAYERS = (CLI, ISLAND)

# Help order of the flag themes; "island" holds the island-internal flags.
THEMES = (
    "mode", "model", "reward", "algorithm", "placement", "runtime", "elastic", "resume",
    "scheduling", "eval", "run_control", "rollout_engine", "agent", "sync", "island",
)

_EMPTY: Mapping[str, Any] = MappingProxyType({})


class ArgumentTarget(Protocol):
    """What flags are registered on: an ``ArgumentParser`` or an argument group."""

    def add_argument(self, *args: Any, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class EnvDefault:
    """A default read from the environment when the parser is built."""

    variable: str
    fallback: str
    convert: Callable[[str], Any] = str

    def resolve(self) -> Any:
        import os

        return self.convert(os.environ.get(self.variable, self.fallback))


@dataclass(frozen=True)
class RlFlag:
    """One RL flag: its option strings, argparse keywords and accepting layers."""

    options: tuple[str, ...]
    kwargs: Mapping[str, Any]
    layers: frozenset[str]
    island: Mapping[str, Any] = field(default_factory=lambda: _EMPTY)
    cli_aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.layers or not self.layers <= set(LAYERS):
            raise ValueError(f"{self.option}: unknown layers {sorted(self.layers)}")
        if self.island and ISLAND not in self.layers:
            raise ValueError(f"{self.option}: island overrides on a flag the island lacks")
        if self.cli_aliases and CLI not in self.layers:
            raise ValueError(f"{self.option}: CLI aliases on a flag the CLI lacks")

    @property
    def option(self) -> str:
        return self.options[0]

    @property
    def dest(self) -> str:
        return self.kwargs.get("dest") or self.option.lstrip("-").replace("-", "_")

    def argparse_call(self, layer: str) -> tuple[tuple[str, ...], dict[str, Any]]:
        """The ``add_argument`` positional and keyword arguments for ``layer``."""

        if layer not in self.layers:
            raise ValueError(f"{self.option} is not a {layer} flag")
        kwargs = dict(self.kwargs) if layer == CLI else {**self.kwargs, **self.island}
        if isinstance(kwargs.get("default"), EnvDefault):
            kwargs["default"] = kwargs["default"].resolve()
        options = self.options + self.cli_aliases if layer == CLI else self.options
        return options, kwargs


def _flag(layers: frozenset[str], options: tuple[str, ...], kwargs: dict[str, Any], *,
          island: Mapping[str, Any] | None = None,
          cli_aliases: tuple[str, ...] = ()) -> RlFlag:
    return RlFlag(options, MappingProxyType(kwargs), layers,
                  MappingProxyType(dict(island or {})), cli_aliases)


def _step_list(text: str) -> tuple[int, ...]:
    """``T1,T2,...``: comma-separated integer steps (range checks are the launcher's)."""
    try:
        return tuple(int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integer steps, got {text!r}") from None


def cli_flag(*options: str, **kwargs: Any) -> RlFlag:
    """A flag only ``yeto launch`` accepts (the launcher consumes it)."""

    return _flag(frozenset((CLI,)), options, kwargs)


def island_flag(*options: str, **kwargs: Any) -> RlFlag:
    """A flag only the island entrypoint accepts (the launcher generates it)."""

    return _flag(frozenset((ISLAND,)), options, kwargs)


def shared_flag(*options: str, island: Mapping[str, Any] | None = None,
                cli_aliases: tuple[str, ...] = (), **kwargs: Any) -> RlFlag:
    """A flag both layers accept; ``island`` lists the island's keyword overrides."""

    return _flag(frozenset(LAYERS), options, kwargs, island=island, cli_aliases=cli_aliases)


GLOBAL_ROUNDS_HELP = (
    "sync rounds R (the syncer's outer budget). With full-parameter asynchronous rounds "
    "the syncer merges one fragment per outer step, so the island pushes R x --fragments "
    "fragment rounds (--total-fragment-steps), not R; how many local training steps that "
    "takes depends on the local horizon H (--local-rl-rounds-per-sync) and the fragment "
    "pipeline D: at least max(H - 1 + ceil(R x F / D), R x H + (F - 1) x H // F), which "
    "the launcher and each island print")


def local_training_steps(global_rounds: int, fragments: int, local_horizon: int = 1,
                         pipeline: int = 1, *, stagger: bool | None = None) -> int:
    """A lower bound on the local training steps of an island of full-parameter
    asynchronous rounds (FullParameterSync / the role stream):

    * a boundary pushes at most ``D = min(pipeline, fragments)`` rounds (the pipeline
      capacity) and no round before the island trained ``H`` local steps, so the
      ``R x F`` rounds need at least ``H - 1 + ceil(R x F / D)`` steps;
    * each fragment syncs every ``H`` local steps from its anchor, and its first push
      waits ``first_push_phase`` = ``f x H // F`` more steps (staggered start, on unless
      YETO_FULL_PARAMETER_STAGGER_FIRST_PUSH=0), so the last fragment's R-th round comes
      at least ``R x H + (F - 1) x H // F`` steps in.

    Waits for a permit or a late broadcast only add to it."""
    rounds, frags = int(global_rounds), max(int(fragments), 1)
    horizon, depth = max(int(local_horizon), 1), max(min(int(pipeline), frags), 1)
    if stagger is None:
        stagger = os.environ.get("YETO_FULL_PARAMETER_STAGGER_FIRST_PUSH", "1") != "0"
    phase = (frags - 1) * horizon // frags if stagger and horizon > 1 and frags > 1 else 0
    return max(horizon - 1 + -(-rounds * frags // depth), rounds * horizon + phase)


def local_training_steps_line(global_rounds: int, fragments: int, *, local_horizon: int = 1,
                              pipeline: int = 1, who: str = "launcher") -> str:
    """The line a launcher / island prints for full-parameter asynchronous rounds,
    where ``--global-rounds`` counts sync rounds: exact for H = 1 and a serial pipeline
    (one round per local step), else the lower bound of :func:`local_training_steps`."""
    rounds, frags = int(global_rounds), int(fragments)
    horizon, depth = max(int(local_horizon), 1), max(min(int(pipeline), max(frags, 1)), 1)
    if horizon == 1 and depth == 1:
        return (f"[{who}] local training steps = global_rounds x fragments = {rounds} x {frags} = "
                f"{rounds * frags} (--global-rounds {rounds} counts sync rounds; each local step "
                "pushes one fragment)")
    return (f"[{who}] local training steps >= {local_training_steps(rounds, frags, horizon, depth)} "
            f"(R={rounds} global rounds x F={frags} fragments = {rounds * frags} fragment rounds; "
            f"H={horizon} local steps per fragment sync, D={depth} rounds per step at most: "
            "max(H - 1 + ceil(R x F / D), R x H + (F - 1) x H // F); waits for a permit or a "
            "late broadcast add steps)")


def check_verify_every(args) -> None:
    """``--rl-verify-every N`` skips the policy hash on a no-sync island only
    (nothing outside the island reads it); N >= 1; not with --rl-verify-every-round."""
    every = getattr(args, "rl_verify_every", None)
    if every is None:
        return
    if int(every) < 1:
        raise ValueError("--rl-verify-every needs N >= 1")
    if not getattr(args, "rl_single_island_no_sync", False):
        raise ValueError("--rl-verify-every needs --rl-single-island-no-sync (a synced island "
                         "always hashes its policy for the syncer)")
    if getattr(args, "rl_verify_every_round", False):
        raise ValueError("--rl-verify-every and --rl-verify-every-round exclude each other")


def sha256_hex_arg(value: str) -> str:
    """argparse type: a lowercase 64-hex-digit SHA256."""

    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise argparse.ArgumentTypeError("must be 64 lowercase hex chars")
    return value


def backend_flags(backend: str = DEFAULT_BACKEND) -> Mapping[str, tuple[RlFlag, ...]]:
    """The flags ``backend`` contributes, by theme (its ``run_flags`` role)."""

    from yeto.rl.engine import backends

    contributed = backends.module("run_flags", backend).RL_FLAGS
    unknown = set(contributed) - set(THEMES)
    if unknown:
        raise ValueError(f"backend {backend!r} flags use unknown themes {sorted(unknown)}")
    return contributed


def rl_flags(backend: str = DEFAULT_BACKEND) -> tuple[RlFlag, ...]:
    """Every RL flag in help order: per theme, the neutral flags then the backend's."""

    contributed = backend_flags(backend)
    return tuple(flag for theme in THEMES
                 for flag in _NEUTRAL_FLAGS.get(theme, ()) + tuple(contributed.get(theme, ())))


def flags_for(layer: str) -> Iterator[RlFlag]:
    return (flag for flag in rl_flags() if layer in flag.layers)


def add_rl_flags(parser: ArgumentTarget, layer: str) -> None:
    """Register every ``layer`` flag on ``parser`` (a parser or an argument group)."""

    for flag in flags_for(layer):
        args, kwargs = flag.argparse_call(layer)
        parser.add_argument(*args, **kwargs)


def rl_option(dest: str, layer: str = ISLAND) -> str:
    """The option string of the ``layer`` flag stored in ``dest`` (KeyError if none)."""

    for flag in flags_for(layer):
        if flag.dest == dest:
            return flag.option
    raise KeyError(f"no {layer} RL flag stores {dest!r}")


def rl_option_pairs(*dests: str, layer: str = ISLAND) -> tuple[tuple[str, str], ...]:
    """``(dest, option)`` pairs, in the order given, for check tables."""

    return tuple((dest, rl_option(dest, layer)) for dest in dests)


def rl_forward_pairs(*dests: str | tuple[str, str]) -> tuple[tuple[str, str], ...]:
    """``(cli_dest, island_option)`` pairs for flags the launcher forwards to the island.

    Each item is a dest both layers share, or ``(cli_dest, island_dest)`` when the
    island spells it differently. Both must exist, else KeyError at import.
    """

    pairs = []
    for item in dests:
        cli_dest, island_dest = (item, item) if isinstance(item, str) else item
        rl_option(cli_dest, CLI)
        pairs.append((cli_dest, rl_option(island_dest, ISLAND)))
    return tuple(pairs)


# --- the neutral schema, by theme --------------------------------------------
# Generated once from the hand-written parsers; the parameter lists before and
# after were diffed to zero. Edit entries here (or in the backend's run_flags
# module); never add an RL flag to a parser directly.

_MODE = (
    cli_flag(
        "--training-mode",
        choices=["sft", "rl"],
        default="sft",
        help="training workflow (default: sft)",
    ),
    cli_flag(
        "--rl-backend",
        choices=list(KNOWN_BACKENDS),
        default=DEFAULT_BACKEND,
        help=f"training backend adapter (yeto/rl/engine/backends.py; default {DEFAULT_BACKEND}). "
        "A backend without a registered adapter is refused before launch.",
    ),
    cli_flag(
        "--rl-model-auto",
        action="store_true",
        help=(
            "print the model registry's recommendation (backend, image pins, parallel "
            "layout, pitfalls; yeto/rl/model_registry) before launch. Advisory: no "
            "argument is changed. Default off; `yeto adapt` is the dry-run form"
        ),
    ),
    cli_flag(
        "--rl-image-private",
        action="store_true",
        help=(
            "pull --rl-image with a registry login: SKYPILOT_DOCKER_USERNAME/"
            "PASSWORD/SERVER from the environment, else the registry's "
            "~/.docker/config.json entry (error if neither). Default: anonymous "
            "pull; a login is injected only when those variables are set"
        ),
    ),
)

_MODEL = (
    shared_flag(
        "--expert-full-count",
        type=int,
        default=0,
        help="DeepSeek V4 only: number of attested clone experts per layer to tune fully",
    ),
    shared_flag("--expert-full-lr", type=float, default=1e-6),
    shared_flag("--expert-selection-sha256", default=None),
    shared_flag("--expert-selection-contract-sha256", default=None),
    shared_flag(
        "--rollout-model-revision",
        default=None,
        help="immutable Hugging Face commit represented by --rollout-model",
    ),
)

_REWARD = (
    shared_flag(
        "--reward-function",
        default=None,
        help="RL reward callable as package.module:function",
        island={"required": True},
    ),
    shared_flag(
        "--rl-prompt-column",
        default=None,
        help="dataset column holding the prompt (default: messages, prompt or input)",
    ),
    shared_flag(
        "--rl-label-column",
        default=None,
        help="dataset column passed to the reward function as the label (default: label)",
    ),
    cli_flag(
        "--cybergym-url",
        default=EnvDefault("CYBERGYM_URL", "http://127.0.0.1:8666"),
    ),
    cli_flag(
        "--cybergym-agent-id",
        default=EnvDefault("CYBERGYM_AGENT_ID", "yeto_agent"),
    ),
    cli_flag(
        "--cybergym-timeout",
        type=float,
        default=EnvDefault("CYBERGYM_TIMEOUT", "60", float),
    ),
)

_ALGORITHM = (
    cli_flag(
        "--advantage-estimator", choices=["grpo"], default="grpo"
    ),
    cli_flag("--n-samples-per-prompt", type=int, default=4),
    cli_flag("--rollout-batch-size", type=int, default=32),
    shared_flag("--over-sampling-batch-size", type=int, default=None,
                island={"required": True}),
    shared_flag(
        "--dynamic-sampling-max-replacements",
        type=int,
        default=None,
        help=(
            "bound zero-variance rollout replacements; with the stock "
            "nonzero-variance filter, automatically use Yeto's bounded "
            "fallback after this many rejected groups"
        ),
    ),
    cli_flag(  # refused (the Codex/SecRLEnv agents were removed)
        "--secrlenv-max-infrastructure-replacements",
        type=int,
        default=None,
        help=(
            "bound authenticated SecRLEnv infrastructure-group retries; "
            "the signed SecRLEnv contract requires exactly one same-task retry"
        ),
    ),
    cli_flag(
        "--rl-allow-local-data",
        action="store_true",
        help=(
            "ports engine: accept a local prompt file for --data (shipped to the "
            "island via file mounts; provenance records source=local, no revision). "
            "Default: RL requires a revision-pinned Hugging Face dataset"
        ),
    ),
    # algorithm spec, critic and capability flags (ports only; refused on legacy).
    shared_flag(
        "--rl-algorithm-spec",
        default=None,
        metavar="PATH",
        help=(
            "AlgorithmSpec JSON (v1 or v2) for --rl-engine ports; the launcher "
            "sends each island its canonical form and expected hash"
        ),
    ),
    # critic family: the critic warm-up stage on the island and the warm-up
    # product the main stage loads
    shared_flag(
        "--rl-critic-load",
        default=None,
        metavar="DIR",
        help=(
            "ports critic with a warm-up: an existing stage-W product directory on the "
            "island (with --rl-critic-init-sha256); without it the island runs stage W "
            "itself before the main stage"
        ),
    ),
    shared_flag(
        "--rl-critic-init-sha256",
        default=None,
        metavar="HEX",
        help="content SHA256 of --rl-critic-load (critic_warmup.checkpoint_sha256)",
    ),
    shared_flag(
        "--rl-critic-baseline-rounds",
        type=int,
        default=0,
        metavar="N",
        help=(
            "ports critic with a warm-up, --rl-single-island-no-sync: first run N rounds "
            "of the same algorithm without the warm-up (explained-variance baseline)"
        ),
    ),
)

_PLACEMENT = (
    # Ports only: LoRA fixed partition + reserved standby
    # GPUs, read by engine.run_config.resolve_rl_run_config.
    shared_flag(
        "--rl-placement",
        choices=["colocated", "fixed-partition"],
        default="colocated",
        help="ports: colocated (default) or a fixed partition; full "
        "parameters colocate only on one island without outer sync (--rl-single-island-no-sync)",
    ),
    cli_flag(
        "--rl-rollout-gpus",
        dest="rollout_num_gpus",
        type=int,
        default=None,
        help="ports fixed partition: dedicated rollout GPUs per island ("
        "on a multi-node island the island total, laid out after the trainer's nodes). "
        "`launch` takes no --rollout-num-gpus (options are taken by their full name)",
    ),
    shared_flag(
        "--rl-standby-gpus",
        type=int,
        default=0,
        help="ports fixed partition: reserved standby GPUs never started by any role",
    ),
    cli_flag(
        "--rl-min-nodes-per-learner",
        type=int,
        default=0,
        help="rl-multinode-island: refuse a learner island with fewer nodes (0 = the "
        "recipe-derived minimum: one TP*PP replica + one rollout engine + standby)",
    ),
    # ruling 2026-10-04 v2: explicit cross-node TP opt-ins (default: TP stays in a node)
    shared_flag("--rl-allow-cross-node-tp", action="store_true",
                help="rl-multinode-island (ruling 2026-10-04 v2): let the trainer TP*CP group "
                "span nodes (default: TP stays inside a node, refused otherwise); same as cfg "
                "parallel.allow_cross_node_tp; journaled as topology.layout.cross_node_tp"),
    shared_flag(
        "--rl-homogeneous-thin-path",
        action="store_true",
        default=False,
        help=(
            "single-cluster homogeneous thin path: allow direct trainer/rollout "
            "node-ratio placement (e.g. 2T3R, 1T4R) and native weight transfer "
            "(p2p, broadcast_packed, gpu-delta, disk-delta) without requiring a "
            "cross-cloud release store; requires upstream passthrough mode"
        ),
    ),
    # rl-mixed-island-placement: per-island placement values (yeto.rl.engine.island_placement)
    cli_flag("--rl-island-placement", action="append", default=None,
             metavar="ISLAND:KEY=VALUE",
             help="give island ISLAND its own placement value (repeatable); KEY is "
             "placement (colocated | fixed-partition), standby-gpus or use-gpus-per-node; "
             "other islands keep --rl-placement / --rl-standby-gpus / "
             "--rl-island-use-gpus-per-node. Different placements need island pool "
             "options (e.g. --rl-sync-island-lease-s)"),
    # hetero-1114 A22: per-island engine image / training backend (yeto.rl.engine.island_engine)
    cli_flag("--rl-island-engine", action="append", default=None,
             metavar="ISLAND:KEY=VALUE",
             help="give trainer island ISLAND its own engine (repeatable); KEY is image "
             "(same forms as --rl-image), backend (a registered --rl-backend name; a new backend without "
             "image gets that backend's default image and needs --rl-sync-layout shape-free) "
             "or platform (cuda | rocm | ascend | ppu; without image the island gets that "
             "family's trainer image for its backend). "
             "Other islands keep --rl-image / --rl-backend"),
    cli_flag("--rl-island-use-gpus-per-node", type=int, default=None, metavar="M",
             help="rl-multinode-island: provision the --gpu machines (N GPUs/node, billed) but "
             "give the island only local GPUs 0..M-1 on every node (M <= N): ray start "
             "--num-gpus=M, CUDA_VISIBLE_DEVICES=0..M-1, and every layout/placement/gpu_pool "
             "rule uses M (e.g. m5 TP8 over 2x4 on 2x8xH100 machines); unset = all N"),
    cli_flag("--rl-island-ray-object-store-gib", type=int, default=None, metavar="GIB",
             help="RL island: Ray object store size per node in GiB (ray start "
             "--object-store-memory); unset = Ray's default (30%% of memory, capped by "
             "/dev/shm). Full-parameter islands keep whole-model f32 cuts there; what does "
             "not fit spills to disk (see --rl-island-ray-spill-dir)"),
    cli_flag("--rl-island-ray-spill-dir", default=None, metavar="PATH",
             help="RL island: directory for Ray object spilling (default: the island's Ray "
             "temp dir on the container/VM disk). Point it at the largest local disk; on "
             "Modal size the disk with --modal-ephemeral-disk-gib"),
    cli_flag("--rl-island-ray-head-object-store-gib", type=int, default=None, metavar="GIB",
             help="RL island: object store size of the head node (node 0) only, in GiB; worker "
             "nodes keep --rl-island-ray-object-store-gib. Unset = the head uses the same "
             "size as the workers"),
    cli_flag("--rl-island-ray-head-preallocate", action="store_true", default=False,
             help="RL island: start the head's raylet with RAY_preallocate_plasma_memory=1, so "
             "the whole head object store is populated once, sequentially, at start (the "
             "island driver on gVisor got SIGSEGV when its shared-memory "
             "mappings were fragmented). Needs an explicit head store size. Ray notes the "
             "populate runs at a few GB/s on Linux (raise --rl-island-ray-head-start-wait-s); "
             "on a Modal CPU container a 300 GiB head started in 8.4 s"),
    cli_flag("--rl-island-ray-head-start-wait-s", type=int, default=None, metavar="SECONDS",
             help="RL island: how long the head's `ray start` and raylet wait for the raylet "
             "to come up (RAY_raylet_start_wait_time_s and RAY_raylet_client_num_connect_attempts, "
             "1 s per attempt). Default with --rl-island-ray-head-preallocate: 120 (Ray's "
             "default); unset without it = Ray's defaults, nothing added to the command"),
    cli_flag("--rl-node-inventory", default=None, metavar="PATH",
             help="rl-ssh-node-pool: YAML inventory of the nodes yeto reaches by SSH "
             "(per node: ssh target, optional jump host, device family, card, card count, "
             "HBM GiB, host memory GiB, fabric, mounts, image). The launcher validates the "
             "file before any cloud or SSH work and refuses an unknown card or a missing "
             "device family; the SSH harness consumes it"),
    cli_flag("--rl-node-lease-wait-s", type=float, default=3600.0, metavar="SECONDS",
             help="ssh: trainer island on an inventory with lease_store (yeto.launch.node_lease): how long "
             "the launch waits for free trainer nodes while other runs hold them (a line every 5 minutes; "
             "the run's STOP flag ends the wait); past it the launch is refused. Without lease_store unused"),
    cli_flag("--model-store", default=None, metavar="URI",
             help="RL island: cloud-local pinned HF snapshots (COLDSTART-PLAN #4). "
             "nebius-fs://<computefilesystem-id> attaches that Nebius shared filesystem "
             "at /mnt/yeto-models on every node (needs nebius@<region>) and points "
             "HF_HUB_CACHE at it when it holds a completed --model@--model-revision "
             "(scripts/populate_nebius_model_store.sh); otherwise WARNING + Hub download. "
             "local:///PATH: a node-local hub cache at PATH (as the trainer sees it; on a docker "
             "SSH node under an inventory mount), used the same way; --model-store-source fills it"),
    cli_flag("--model-store-source", default=None, metavar="URI",
             help="SSH trainer island with --model-store local:///PATH: before the first start every "
             "node copies --model@--model-revision from URI (s3://BUCKET/PREFIX of an S3-compatible "
             "store such as R2, or a directory such as an NFS mount) into PATH in parallel: chunked, "
             "resumable, sha256-checked against the source manifest (yeto-weights-manifest.json or "
             "the objects' sha256 metadata), refused below 1.2x the free disk space "
             "(yeto.launch.ssh_weights). Credentials: YETO_WEIGHTS_S3_* on the launcher, else the "
             "s3:// --rl-checkpoint-store's"),
    cli_flag("--model-store-shards", default="auto", choices=("auto", "all", "stage"),
             help="--model-store-source: 'stage' copies to each node only the safetensors files of the "
             "pipeline stages its GPUs run (plus embedding/head/vision files and all small files; "
             "the index stays whole), 'all' every file; 'auto' = stage for --rl-sample-role trainer "
             "with --pipeline-parallel > 1, else all"),
    # two-cluster island (yeto.launch.engine_cluster)
    cli_flag("--rl-engine-cluster", default=None, metavar="SPEC",
             help="two-cluster RL island (Nebius sky islands): the LAST n nodes of the "
             "--gpu island (n = SPEC's node count) run as a second sky cluster of SPEC's "
             "machine type (cloud:[n]xGPUSxCARD@region, e.g. nebius:8xh100@eu-north1), "
             "joined to the trainer cluster's Ray over the private network; the rollout "
             "engines run there and get the weights over NCCL sockets. --gpu stays the "
             "logical island (node count, GPUs per node; its card is the trainer "
             "cluster's). One entry for every island, or one per --gpu entry with 'none' "
             "for an island that stays one cluster. Unset = one cluster per island"),
    cli_flag("--rl-engine-cluster-recover-s", type=float, default=0.0, metavar="S",
             help="two-cluster island, design v2: when the engine cluster is reclaimed the "
             "trainer keeps running and waits up to S seconds; the launcher relaunches only "
             "the engine cluster, the engines restart and get the current policy (declared "
             "rollout cells). 0 = off: losing the engine cluster fails the island"),
    cli_flag("--rl-engine-cluster-spot", action="store_true",
             help="two-cluster island: the engine cluster is preemptible even when the "
             "trainer cluster is on demand (--on-demand); default: both follow --spot"),
    cli_flag("--rl-island-network-tier", choices=("auto", "none"), default="auto",
             help="multi-node RL island: auto = ask sky for network_tier=best where the cloud "
             "honors it (Nebius H100:8/H200:8 -> InfiniBand GPU cluster on a fixed fabric); "
             "none = plain VMs (NCCL stays on TCP sockets, NCCL_IB_DISABLE=1 by default anyway)"),
)

_RUNTIME = (
    # pipeline parallelism in a full-parameter session is gated because the
    # stage-1 trainer rank segfaults at start on a GPU island; this retries it anyway.
    shared_flag("--rl-allow-pipeline-parallel-sync", action="store_true", default=False,
                help="island with model parallelism in a full-parameter session: allow "
                "--pipeline-parallel > 1, which is refused by default because the trainer rank of "
                "the second pipeline stage segfaults while the island reads its parameter boundary "
                "(observed on a real run). The boundary code itself is verified on CPU; pass this to retry "
                "the shape on cards, for example after the upstream behaviour changes"),
    # islands with model parallelism check every gradient bucket for
    # non-finite values by default (the trainer's own bucket check); this turns it off.
    shared_flag("--rl-no-grad-nan-check", action="store_true", default=False,
                help="island with model parallelism (TP/PP/EP > 1): do NOT check each gradient "
                "bucket for non-finite values before the data-parallel collective. The check is "
                "on by default because without it a NaN gradient is scaled into every parameter "
                "and written into the weights with no error; turning it off buys back one L2 norm "
                "per bucket per step and restores that silent-corruption path"),
    # the Ascend SFT recipe's plugin stack, opt-in and off by default
    # (yeto.rl.ascend_plugin_stack). Only an island with model parallelism honours it.
    shared_flag("--rl-ascend-plugin-stack", default=None, metavar="ISLAND_DIR",
                help="Ascend island with model parallelism (TP/PP/EP > 1): install the SFT "
                "recipe's plugin stack from ISLAND_DIR (the recipe's plugins directory ON THE "
                "ISLAND) in every trainer worker, with the recipe's ASCEND_* switches. Off by "
                "default. The clamp rewrite is never enabled (STACK_REWRITES=cumsum,squeeze, as "
                "the recipe); the recipe's per-stage recompute policy and HCCL_BUFFSIZE stay "
                "unset (they belong to its three-stage pipeline layout). The island log lists "
                "every switch and every plugin it did or did not install"),
    # the 18.60 list adds five plugins that change the numerics path; opt-in only
    shared_flag("--rl-ascend-plugin-recipe", default=None, choices=("18.44", "18.60"),
                help="with --rl-ascend-plugin-stack: which recipe's plugin list to load. "
                "Default 18.44. 18.60 also loads conv_bf16_taps, mamba_headloop, mamba_dxmask, "
                "mamba_cbsrcmask and moe_partial_recompute, which change the numerics path"),
    shared_flag("--rl-elastic-state-dir", default=None, metavar="ISLAND_PATH",
                help="--rl-elastic: controller journal/ledger/cut dir ON THE ISLAND (e.g. a "
                "persistent volume mount); default ~/yeto-rl/elastic-state"),
    cli_flag("--rl-elastic-restart-attempts", type=int, default=None, metavar="N",
             help="--rl-elastic: re-run the learner in place (same args and state dir) "
             "after a non-zero exit, at most N times; off by default"),
    cli_flag("--rl-test-inject-lora-perturb", type=float, default=None, metavar="EPS",
             help="--rl-elastic, TEST ONLY: the first member update ships the "
             "LoRA adapter + EPS (trainer restored right after), so check_weights must "
             "refuse the new engines"),
    cli_flag("--rl-test-hold-before-check-s", type=float, default=None, metavar="S",
             help="--rl-elastic, TEST ONLY: the first member publication "
             "stays S seconds after end_update_weights and before check_weights/"
             "admit_cells (observation window); needs another --rl-test-* injection"),
    cli_flag("--rl-test-inject-tool-wait-s", type=float, default=None, metavar="S",
             help="--rl-elastic, TEST ONLY: every drain executes an artificial tool "
             "that waits S seconds (drain timeout -> CANCELLED -> undrain); a drain "
             "while it still waits is journaled, not re-armed; needs "
             "--rl-elastic-tool-wait-board"),
    cli_flag("--rl-test-tool-side-effect-log", action="store_true", default=False,
             help="--rl-elastic, TEST ONLY: journal every execution of "
             "the injected tool (--rl-test-inject-tool-wait-s) in <elastic state dir>/"
             "side_effects.jsonl, one tool_side_effect record per (trajectory, tool call) "
             "before the wait starts; the judge proves a drain-timeout cancel never "
             "replays a tool call"),
    cli_flag("--rl-test-inject-undrain-fail", type=int, default=None, metavar="N",
             help="--rl-elastic, TEST ONLY: the next N undrain calls fail "
             "inside the adapter, so a drain timeout cannot restore the old routing "
             "and the island must end in RECOVERY_REQUIRED (never CANCELLED)"),
    cli_flag("--rl-test-inject-stop-failures", type=int, default=None, metavar="N",
             help="--rl-elastic, TEST ONLY: the next N fork stop_cells fail "
             "inside the fork after deregistration (incomplete)"),
    cli_flag("--rl-test-kill-learner-at", default=None, metavar="PHASE",
             help="--rl-elastic, TEST ONLY: hard-kill the learner once when a "
             "transaction journals PHASE (needs --rl-elastic-restart-attempts)"),
    # ports LoRA training-time dropout (default 0 = unchanged argv)
    shared_flag("--rl-lora-dropout", type=float, default=None, metavar="P",
                help="ports LoRA: training-time LoRA dropout (default 0). Trainer DP-change "
                "edges refuse dropout > 0; same-shape rebuild restores its RNG"),
    # Flash-Next native recipe: routed-expert LoRA rank (default: profile's 8)
    shared_flag("--rl-lora-expert-rank", type=int, default=None, metavar="R",
                help="ports Qwen3.8-Flash-Next: routed-expert LoRA rank r_e (0 <= r_e <= "
                "--lora-r; default the profile's 8)"),
    cli_flag("--rl-island-pre-run", default=None, metavar="FILE",
             help="ports, single island no-sync: a local bash snippet embedded into the island "
             "run script and executed on the node (inside the island image, GPUs idle) "
             "BEFORE the island's Ray starts; a non-zero exit fails the job. For node-side "
             "preparation the launcher has no flag for, e.g. an HF -> torch_dist conversion "
             "on a cloud that cannot mount a prepared model volume, e.g. Verda)"),
    cli_flag("--rl-test-inject-rebuild-fail", action="store_true",
             help="--rl-elastic, TEST ONLY (REBUILD_OLD path): the first same-shape trainer "
             "rebuild fails in the fork at create_training_models"),
    cli_flag("--rl-test-inject-cut-save-kill-rank", type=int, default=None, metavar="RANK",
             help="--rl-elastic, TEST ONLY: that trainer rank exits while "
             "writing its save_cut shard"),
    cli_flag("--rl-test-inject-cut-restore-kill-rank", type=int, default=None, metavar="RANK",
             help="--rl-elastic, TEST ONLY: that trainer rank exits during "
             "restore_cut (after the adapter write)"),
    cli_flag("--rl-test-inject-cut-restore-sleep", default=None, metavar="RANK:SECONDS",
             help="--rl-elastic, TEST ONLY: that trainer rank sleeps before "
             "restore_cut"),
    cli_flag("--rl-test-inject-rebuild-cursor-shift", type=int, default=None, metavar="GROUPS",
             help="--rl-elastic, TEST ONLY: before a trainer rebuild, place a "
             "dataset state advanced by GROUPS where rollout_executor.load reads it"),
    # 1.7 observation: per-round timeline labels (entry observe=...), off by default.
    shared_flag("--rl-observe-timeline", action="store_true",
                help="ports: record per-round timeline labels; off by default"),
    # Per-round reward / response-length summary on the island tape. auto: on
    # for the islands of a full-parameter run with asynchronous rounds, whose
    # round events carry no reward otherwise; off for every other run.
    cli_flag("--rl-round-summary", choices=("auto", "on", "off"), default="auto",
             help="ports: per-round reward/response-length summary on the island tape; "
             "auto = on for full-parameter islands with asynchronous rounds"),
    shared_flag("--rl-verify-every-round", action="store_true",
                help="ports: hash the policy and read the engine weight checksums back at every "
                "publication (default: on the first publication and on every --rl-cut-every-th "
                "round, which includes every round that keeps a round cut)"),
    # a no-sync island hashes its policy only every N-th publication
    shared_flag("--rl-verify-every", type=int, default=None, metavar="N",
                help="--rl-single-island-no-sync: hash the policy and read the engine weight "
                "checksums back on the first publication, every N-th policy version, the last "
                "round and every round that keeps a round cut; the other rounds publish an "
                "unverified identity (trainer weights version, no content hash). Saves the "
                "full-parameter digest (about 8.4 s a round on Nano 8xH200). Default: off "
                "(every publication is verified, or the --rl-cut-every interval for LoRA)"),
    shared_flag("--rl-profile-trainer", action="store_true",
                help="ports, observation only: per training step, print where the trainer "
                "process spends its time (stack samples, GC pauses, CUDA allocator counters)"),
    shared_flag("--rl-resource-sample-interval", type=float, default=None, metavar="SECONDS",
                help="ports: NVML rl_resource_sample period forwarded to the learner "
                "(default: learner default, 60 s with --rl-observe-timeline; 0 = off)"),
)

_ELASTIC = (
    # wire the island's ToolWaitBoard actor into the elastic pool (needs a
    # rollout workload that records tool waits, e.g. yeto.rl.tool_wait_workload).
    shared_flag("--rl-elastic-tool-wait-board", action="store_true",
                help="--rl-elastic: feed the island's tool-wait board into the drain check "
                "(3.3; needs a workload that records tool waits)"),
    shared_flag(
        "--rl-elastic",
        action="store_true",
        help="ports: enable the elastic rollout controller; "
        "needs --rl-elastic-resources/-initial-config/-cells; off by default",
    ),
    shared_flag("--rl-elastic-resources", default=None, metavar="PATH",
                help="--rl-elastic: resources manifest JSON (configs/edges)"),
    shared_flag("--rl-elastic-attestation", default=None, metavar="PATH",
                help="--rl-elastic: capability attestation JSON"),
    shared_flag("--rl-elastic-initial-config", default=None, metavar="NAME",
                help="--rl-elastic: initial config id in the manifest"),
    shared_flag("--rl-elastic-cells", default=None, metavar="ID[,ID...]",
                help="--rl-elastic: the rollout cells to manage: yeto names declared to the fork "
                "with --rl-elastic-declare-cells, else the fork's own cell ids; "
                "default: every cell the fork declares (needs describe_cells)"),
)

_RESUME = (
    cli_flag("--rl-checkpoint-store", default=None, metavar="PATH|URI",
             help="--rl-elastic, or --rl-single-island-no-sync (resume across launches, "
             "rl-resume-from-checkpoint): off-island copy of the island state dir (journal, cuts, "
             "ledger) for a rebuild after node loss: a bucket "
             "URI (s3://, gs://, ...) mounted on the island, modal-volume://NAME[/PREFIX] on "
             "a Modal island (the only form Modal accepts), or a path already shared "
             "across machines (NFS, persistent volume). The learner syncs the state dir "
             "there after every commit point and restores from it when its state dir "
             "is empty (machine replaced). Without it the state stays on node0's local "
             "disk (warning on a multi-node island)"),
    # a single-island store that holds only the HF exports
    cli_flag("--rl-checkpoint-store-export-only", action="store_true", default=False,
             help="with --rl-single-island-no-sync, --rl-checkpoint-store and "
             "--rl-export-hf-rounds: the store holds only the HF exports. The launcher "
             "forwards no --rl-resume-store (no resume ledger, no round cuts), so the run "
             "does not resume across launches; --rl-rollout-ahead accepts this store. "
             "Refused with the cut and resume flags"),
    # Run code pack
    cli_flag("--rl-code-pack", choices=["auto", "off", "git-patch", "release"], default="auto",
             help="git-patch: pack the local git tree (commit + dirty patch with untracked "
             "files) once at the first start, store it in --rl-checkpoint-store and ship it "
             "as every island's workdir; resumed and replacement islands get the same pack. "
             "release: --rl-image is a yeto release image (scripts/build_yeto_release_image.sh); "
             "its digest is the pack, islands run its /opt/yeto/src and no local tree is shipped. "
             "auto (default): git-patch when --rl-checkpoint-store is a bucket or "
             "modal-volume:// URI, else off"),
    cli_flag("--rl-code-pack-upgrade", default=None, metavar="REASON",
             help="with --rl-code-pack git-patch or release on an existing run: switch the run "
             "to a pack of the current local tree (or to the release --rl-image); refused unless the algorithm semantic hash is "
             "unchanged; the manifest records the old -> new pack and REASON"),
    cli_flag("--rl-code-pack-keep", action="store_true", default=False,
             help="with --rl-code-pack git-patch on an existing run whose pinned pack differs "
             "from the local tree: resume on the pinned pack anyway (without it the launch is "
             "refused, so a relaunch after a code change never runs the old code by accident)"),
    # rl-resume-from-checkpoint
    shared_flag("--rl-cut-every", type=int, default=None,
                help="with --rl-checkpoint-store: keep a round cut every N rounds (plus the "
                "last round and our own stop). Default: a timed interval, at most 5%% of the "
                "wall time in cuts and sqrt(2 * C * 21600) s between them (C = the measured "
                "cost of a cut), where the engine wires timed cuts; else every round. The "
                "publication checks (policy "
                "hash, engine weight read-back) run at the same interval and on the first "
                "publication; see --rl-verify-every-round"),
    shared_flag("--rl-round-cuts", choices=("auto", "off"), default="auto",
                help="auto (default): round cuts as the store and the cut flags give them. "
                "off: no round cut is wired, written or read (a full-parameter Kimi-K3.1 cut "
                "holds bf16 weights, fp32 master and both Adam moments: about 5 TB); a "
                "relaunch continues from the store's newest release instead "
                "(every trainer node adds --rl-init-from-release latest when the store holds a "
                "release; a trainer over releases without it refuses to start). Refused "
                "with --rl-backend verl and "
                "--rl-cut-every / --rl-cut-auto-mtbf-s / --rl-cut-max-interval-s / "
                "--rl-cut-keep / --rl-stop-after-rounds / --rl-resume-allow-config-change"),
    # a timed cut interval
    shared_flag("--rl-cut-auto-mtbf-s", type=float, default=None, metavar="S",
                help="with --rl-checkpoint-store, instead of --rl-cut-every: keep a round cut "
                "once sqrt(2 * C * S) seconds have passed since the previous one (C = "
                "the measured seconds a cut costs the round, S = the expected seconds between "
                "interruptions, e.g. 21600 for spot, 604800 on demand); off by default"),
    shared_flag("--rl-cut-max-interval-s", type=float, default=None, metavar="S",
                help="with --rl-cut-auto-mtbf-s: at most S seconds between cuts (default 3600)"),
    shared_flag("--rl-cut-keep", type=int, default=None,
                help="with --rl-checkpoint-store and no --rl-elastic: keep the newest K cuts "
                "(default 2); older ones are deleted only after the new LATEST is committed"),
    shared_flag("--rl-ledger-set-aside-before", type=float, default=None, metavar="UNIX_S",
                help="a start from the base (rollout 0) sets aside a batch ledger on the "
                "island's state dir whose rounds were all recorded before this time (an "
                "earlier launch) instead of refusing it; yeto run up sets it on a trainer "
                "restart"),
    shared_flag("--rl-resume-allow-config-change", action="store_true",
                help="resume a cut even though the run configuration differs (the "
                "differences are written to the rl_resume event); refused by default"),
    shared_flag("--rl-stop-after-rounds", type=int, default=None,
                help="with --rl-checkpoint-store and no --rl-elastic: stop after N rounds "
                "with a final cut (our own stop; the next launch resumes)"),
    # closing-run evaluation (yeto.rl.engine.hf_export)
    shared_flag("--rl-export-hf-rounds", default=None, metavar="R[,R...][,final]",
                help="with --rl-checkpoint-store (full parameter, no --rl-elastic): at "
                "the sync boundary of round R (the island's R-th trained round; final: the "
                "round that stops the island, before its final ACK), write the island's own "
                "model as an HF directory to <store>/hf/island<k>/round-R (k = learner id; "
                "complete when it holds .complete; <store>/hf/island<k>/final.json names the "
                "final one); tape event rl_hf_export. Off by default"),
    # Sampler / trainer islands over the durable sample buffer
    shared_flag("--rl-sample-role", choices=("both", "sampler", "trainer", "convertible"),
                default="both",
                help="both (default): the island generates and trains as before. sampler: the "
                "island only generates and writes each group to the sample buffer in "
                "--rl-checkpoint-store (no trainer model, no trainer GPU) and loads every policy "
                "the trainer releases. trainer: the island trains on groups read from the buffer "
                "(needs --rl-max-policy-age >= 1) and releases every published policy. Both need "
                "--rl-single-island-no-sync and the same --rl-checkpoint-store; full-parameter "
                "mode only. convertible: set per island by the launcher for islands declared "
                "--rl-node-class islandM=convertible (colocated LoRA; generates until the "
                "head's scheduler converts it to trainer)"),
    shared_flag("--rl-convertible-node", default=None, metavar="NAME",
                help="--rl-sample-role convertible: this island's node name (set by the "
                "launcher per island; buffer shard and convertible/<NAME>/ channel)"),
    shared_flag("--rl-sampler-max-backlog-rounds", type=int, default=None, metavar="N",
                help="--rl-sample-role sampler: wait while the buffer holds N rounds the trainer "
                "has not read (as of its last release); default 4. Convertible pool: a node "
                "does not start a round while the trainable backlog the head counted is N "
                "rounds; default max(4, --rl-max-policy-age + 2), at least "
                "--rl-max-policy-age + 1"),
    shared_flag("--rl-sampler-min-round-seconds", type=float, default=None, metavar="S",
                help="--rl-sample-role sampler: start one round at most every S seconds (a "
                "throttle; a check run uses it to make the trainer idle); default no throttle"),
    shared_flag("--rl-sampler-fused-stage", action="store_true", default=False,
                help="--rl-sample-role sampler with --tuning lora: check each release's digest "
                "while copying the adapter to local disk (one read of the store instead of "
                "two); default off"),
    shared_flag("--rl-release-reload-latest", action="store_true", default=False,
                help="--rl-sample-role trainer: reload the store and read LATEST before every "
                "policy release and commit LATEST in a second commit (the earlier "
                "behavior); default: the trainer keeps the LATEST it wrote and commits once"),
    shared_flag("--rl-release-inline", action="store_true", default=False,
                help="--rl-sample-role trainer: write each full-weight policy release into the "
                "store before the next training step (the earlier behavior); default: "
                "stage it on local disk (every rank writes a share) and upload it while the "
                "next step trains"),
    shared_flag("--rl-release-delta-full-every", type=int, default=0, metavar="N",
                help="--rl-sample-role trainer with staged full-weight releases: upload "
                "each release as the bf16 words that changed since the previous release; every "
                "N-th release goes in full, and so does each file whose delta is above half its "
                "size. On several nodes each node encodes and uploads its own files against its "
                "copy of the previous release (a file the node holds no good copy of goes in "
                "full; see --rl-release-no-node-delta). The samplers rebuild the weights on "
                "local disk and check every file's sha256. 0 (default): every release in full"),
    shared_flag("--rl-release-no-node-delta", action="store_true", default=False,
                help="--rl-sample-role trainer with --rl-release-delta-full-every on several "
                "nodes: write each release from rank 0 and encode and upload it from node 0 "
                "alone, instead of each node encoding and uploading the delta of its own files "
                "(the default). Ignored without --rl-release-delta-full-every. "
                "The framework's own release export (YETO_RL_RELEASE_EXPORT) also goes back to "
                "one writer, for every release"),
    shared_flag("--rl-release-every", type=int, default=1, metavar="N",
                help="--rl-sample-role trainer: release every N-th policy version only (the "
                "trainer's own engines still take every one; the last version of the run is "
                "always released). Needs --rl-max-policy-age >= N. Default 1: every version"),
    shared_flag("--rl-release-skip-busy", action="store_true", default=False,
                help="--rl-sample-role trainer with staged releases: skip the release of a "
                "version while the previous upload is in flight instead of waiting for it "
                "(latest wins; rl_policy_release_skipped reason=upload_in_flight). Needs "
                "--rl-max-policy-age >= 3; size it as ceil(upload_s / step_s) + "
                "ceil(download_s / step_s) + backlog_groups / groups_per_step"),
    shared_flag("--rl-release-no-flip-baseline", action="store_true", default=False,
                help="--rl-sample-role trainer with staged full-weight releases: do not measure the "
                "MXFP4 flips of each release (fp4_value_changed_frac, fp4_code_changed_frac, "
                "e8m0_scale_up_frac, e8m0_scale_down_frac in rl_policy_released, or in rl_policy_flips "
                "when the measurement outlasts the upload; fp4_measure=off), "
                "and do not keep each writing node's copy of its files of the last published release "
                "for them (about one node's share of a release on its local disk; a single writer "
                "holds the whole release). With --rl-release-delta-full-every the copy stays, as the "
                "delta encoding's base, and only the measurement is off. Default: measure beside "
                "the upload when the release has MXFP4 weights, finishing before the copy is settled "
                "(after the release is published)"),
    cli_flag("--rl-release-upload-mbps", type=float, default=None, metavar="MB/S",
             help="Kimi-K3.1 full-parameter trainer: the release upload rate of one trainer node in "
             "MB/s for the launch's release lag estimate (default 270, measured; every node uploads "
             "its share when releases go out by node)"),
    cli_flag("--rl-release-download-mbps", type=float, default=None, metavar="MB/S",
             help="Kimi-K3.1 full-parameter trainer: a sampler's release download rate in MB/s for the "
             "release lag estimate (default 1430, measured on MI355X)"),
    cli_flag("--rl-release-delta-ratio", type=float, default=None, metavar="R",
             help="Kimi-K3.1 full-parameter trainer with --rl-release-delta-full-every: a delta "
             "release's bytes over the full release's, for the release lag estimate of a delta "
             "release (default 0.15 with delta format v1, 0.05 with YETO_RL_DELTA_FORMAT=v2; measured "
             "2026-12 on K3.1 releases, 1-2 steps apart)"),
    cli_flag("--rl-release-encode-mbps", type=float, default=None, metavar="MB/S",
             help="Kimi-K3.1 full-parameter trainer with --rl-release-delta-full-every: the rate in MB/s "
             "at which one writing node reads and delta-encodes its share of a release before it "
             "uploads it, for the release lag estimate of a delta release (default 1770 with delta "
             "format v1, 520 with YETO_RL_DELTA_FORMAT=v2; measured 2026-12 on CPU with 8 threads on "
             "one node's share of a K3.1 release)"),
    cli_flag("--rl-expected-step-s", type=float, default=None, metavar="S",
             help="Kimi-K3.1 full-parameter trainer: the expected seconds per training step for the "
             "release lag estimate (default 200); a lag above --rl-max-policy-age (or 16) is refused "
             "under --preflight-memory error"),
    shared_flag("--rl-release-direct-stream", action="store_true", default=False,
                help="--rl-sample-role trainer with staged full-weight releases: stream weight "
                "shards directly to sampler engine agents over mTLS multiplexed streams (with "
                "in-pool fanout and optional async object-store archiving) instead of two-hop "
                "object-store upload-then-download. Default off"),
    shared_flag("--rl-release-store-archive", choices=("async", "sync", "off"), default="async",
                help="with --rl-release-direct-stream: how the trainer archives streamed releases "
                "to the object store. async (default): background rate-limited archive after "
                "direct delivery; sync: wait for object-store commit before finishing release; "
                "off: skip object-store archiving (prints a startup risk warning; late-joining "
                "samplers cannot recover missed releases from the store)"),
    shared_flag("--rl-release-archive-max-pending", type=int, default=2, metavar="N",
                help="with --rl-release-direct-stream and --rl-release-store-archive async: "
                "maximum unarchived release snapshots queued per trainer node (default 2, >= 1)"),
    shared_flag("--rl-release-stream-chunk-mib", type=int, default=8, metavar="MIB",
                help="with --rl-release-direct-stream: transfer chunk size in MiB (1..64, "
                "default 8)"),
    shared_flag("--rl-release-stream-hash", choices=("sha256", "blake3"), default="sha256",
                help="with --rl-release-direct-stream: per-chunk digest algorithm negotiated "
                "with receivers (whole-file digests stay sha256; default sha256)"),
    shared_flag("--rl-release-stream-fanout", type=int, default=2, metavar="N",
                help="with --rl-release-direct-stream: in-pool tree fanout degree per relay "
                "node (1..8, 1 = pipeline chain, default 2)"),
    shared_flag("--rl-direct-stream-parallel-streams", type=int, default=4, metavar="N",
                help="with --rl-release-direct-stream: concurrent bulk fabric streams per "
                "trainer push (1..16, default 4)"),
    shared_flag("--rl-direct-stream-late-joiner-grace-s", type=float, default=15.0, metavar="S",
                help="with --rl-release-direct-stream: WAN grace window in seconds for "
                "late-joining samplers to attach to live fanout before object-store fallback "
                "(>= 0, default 15.0)"),
    cli_flag("--rl-release-stream-wan-mbps", type=float, default=None, metavar="MB/S",
             help="Kimi-K3.1 full-parameter trainer with --rl-release-direct-stream: aggregate "
             "cross-WAN direct stream rate in MB/s for the release lag estimate (default: "
             "uploading nodes x --rl-release-upload-mbps)"),
    cli_flag("--rl-release-stream-lan-mbps", type=float, default=None, metavar="MB/S",
             help="Kimi-K3.1 full-parameter trainer with --rl-release-direct-stream: in-pool "
             "LAN fanout rate in MB/s for the release lag estimate (default 2500)"),
    shared_flag("--rl-sample-wait-s", type=float, default=None, metavar="S",
                help="--rl-sample-role trainer: max seconds without a new group in the buffer "
                "while a round fills (default 3600)"),
    shared_flag("--rl-sampler-node", default=None, metavar="NAME",
                help="--rl-sample-role sampler: this island's node name (set by the launcher "
                "per island of --rl-island-sample-role; the sampler id that a replacement "
                "incarnation of the island resumes under)"),
    shared_flag("--rl-buffer-shards", default=None, metavar="A,B",
                type=lambda text: [s for s in text.split(",") if s],
                help="--rl-island-sample-role with several samplers: the sampler shards of the "
                "buffer (set by the launcher); each sampler writes its own, the trainer merges them"),
    shared_flag("--rl-sampler-data-slot", default=None, metavar="I/N",
                help="--rl-sample-role sampler with several samplers: draw only the prompt rows "
                "i with i %% N == I (set by the launcher; the samplers draw disjoint prompts)"),
    # spot rollout islands on any cloud (yeto.rl.spot_rollout)
    shared_flag("--rl-spot-subscribers", type=int, default=0, metavar="N",
                help="the actor syncer admits N receive-only subscribers (spot sampler islands "
                "on any cloud that follow the merged weights as bf16 broadcasts; never in "
                "quorum, roster or final cut) and island 0 publishes its fragment layout on the "
                "head's relay board. 0 (default): off, commands unchanged"),
    shared_flag("--rl-sample-relay", action="store_true", default=False,
                help="the actor syncer serves the sample relay; a --rl-sample-role trainer island "
                "reads the spot samplers' groups from it (a local buffer filled by the relay "
                "pump) and makes no policy releases. Off by default. With --rl-spot-subscribers "
                "the run is a spot rollout run: an island pool by default ("
                "--rl-sync-island-lease-s 150; see --rl-spot-fixed-roster)"),
    cli_flag("--rl-spot-fixed-roster", action="store_true", default=False,
             help="a spot rollout run (--rl-sample-relay with --rl-spot-subscribers) "
             "keeps a fixed island roster instead of the default island pool (a trainer island "
             "that restarts then cannot rejoin). Any explicit membership option "
             "(--rl-sync-island-lease-s, ...) also replaces the default"),
    shared_flag("--rl-spot-syncer", default=None, metavar="HOST:PORT",
                help="--rl-sample-role sampler: follow the weights as a receive-only subscriber of "
                "this actor syncer (no policy releases from the store) and write the groups to "
                "its sample relay (channel --rl-spot-channel); for a sampler on another cloud. "
                "Default off"),
    shared_flag("--rl-spot-channel", type=int, default=0, metavar="N",
                help="--rl-spot-syncer: the relay channel (the training island's learner id) "
                "this sampler feeds; default 0"),
    shared_flag("--rl-sample-relay-prefetch", type=int, default=None, metavar="GROUPS",
                help="--rl-sample-relay trainer: groups the relay pump keeps unread in the local "
                "buffer (default 2 rounds); the samplers' backlog is what is left in the relay"),
)

_SCHEDULING = (
    # Accept a changed GPU uuid pool (rebind) at startup
    shared_flag("--rl-elastic-accept-rebind", action="store_true",
                help="--rl-elastic, multi-node: accept a GPU uuid pool that differs from the "
                "cfg / journal binding (machine replaced) and rebind; off by default the "
                "learner refuses to start on changed GPUs"),
    # Declare --rl-elastic-cells as the fork's rollout cells (map rollout_cells).
    shared_flag("--rl-elastic-declare-cells", action="store_true",
                help="--rl-elastic: declare the --rl-elastic-cells names to the fork as its "
                "rollout engine cells (placement map rollout_cells: started on the rollout "
                "GPUs, then stopped on standby GPUs, then stopped unbound; needs the fork cell declaration)"),
    cli_flag("--rl-island-contract-sha256", default=None,
             type=sha256_hex_arg,
             help="secret-handling-hardening: island contract v3 (backend identity bound to "
             "the LR schedule, the AlgorithmSpec semantic hash and the run code pack "
             "digest) pinned by the head; the syncer refuses islands whose "
             "contract differs, even when they connect first. Default: first island decides"),
    shared_flag("--rl-max-policy-age", type=int, default=0,
                help="agentic-rollout-utilization: how many published policy versions a "
                "trained sample may lag (0, default: deterministic, every sample from the "
                "policy just published). Part of the island contract; a backend that does "
                "not support the requested limit is refused before launch"),
    # rollout ahead (yeto.rl.engine.rollout_ahead): whole batches, weight writes
    # between them; the age limit must cover the lag.
    shared_flag("--rl-rollout-ahead", type=int, choices=(0, 1), default=0, metavar="N",
                help="fixed-partition island: the engines generate the next round's batch "
                "with the published policy while the trainer trains this round and runs "
                "its sync boundary; the weight update runs between two batches, so every "
                "sample lags exactly N versions (round 0: none). Needs "
                "--rl-max-policy-age >= N and a TIS correction; replaces the backend's own "
                "in-batch overlap (fully_async). 0 (default): serial rounds"),
    # the overlap buffer bounds how far generation runs ahead, so it bounds the
    # realised policy age (the backend maps K to its own buffer setting).
    shared_flag("--rl-async-buffer-rounds", type=int, default=None, metavar="K",
                help="--rl-max-policy-age N > 0 with generation that overlaps training "
                "(partitioned island): the finished-group buffer holds K rounds of groups, "
                "so generation runs at most about K rounds ahead and the realised policy "
                "age stays near min(K, N). Default: K = N (a deeper buffer only adds groups "
                "that are too old when trained). Refused without overlap"),
    # LR schedule choice (yeto.rl.engine.run_config.resolve_lr_schedule)
    shared_flag("--rl-lr-schedule", choices=("auto", "linear", "constant"), default="auto",
                help="island optimizer LR schedule: auto (default) = constant for decoupled, "
                "island-pool and asynchronous full-parameter islands (they train until the "
                "syncer stops them), linear decay over global_rounds x optimizer_steps "
                "otherwise; constant = fixed LR in every mode (single island included); "
                "linear is refused where islands train until the syncer stops them"),
    cli_flag("--rl-sync-quorum-theta", type=float, default=None, metavar="F",
             help="membership: merge a round once the arrived islands hold F of the "
             "capacity the round expects (replaces --rl-sync-quorum). Any membership "
             "option (this, --rl-sync-q-min, --rl-sync-soft-deadline-s, "
             "--rl-sync-carry-gamma, --rl-sync-island-lease-s, --rl-sync-max-learners, "
             "--rl-sync-final-grace-s) puts the islands in a pool with dynamic membership; "
             "unset ones stay off. strict-avg, decoupled and full-parameter with "
             "--rl-sync-full-parameter-rounds async"),
    cli_flag("--rl-sync-q-min", type=int, default=None, metavar="N",
             help="membership: minimum arrived islands for a capacity-quorum or "
             "soft-deadline merge (default 1)"),
    cli_flag("--rl-sync-soft-deadline-s", type=int, default=None, metavar="S",
             help="membership: merge what arrived after S seconds even below quorum "
             "(default off)"),
    cli_flag("--rl-sync-carry-gamma", type=float, default=None, metavar="F",
             help="membership: weight discount F^lag of a delta whose base lags the round "
             "(default 1: no discount); the largest lag is --rl-sync-max-base-lag"),
    cli_flag("--rl-sync-stale-lag-ceiling", type=int, default=None, metavar="N",
             help="membership: soft lag window (off by default). A delta whose base lags "
             "the round by more than --rl-sync-max-base-lag but at most N rounds is merged "
             "with its weight further multiplied by 0.5^((lag - max_base_lag) / "
             "--rl-sync-stale-lag-half-life) instead of refused (carry_lag_exceeded), so a "
             "slow island keeps a decaying share. Needs --rl-sync-stale-lag-half-life and "
             "N > --rl-sync-max-base-lag > 0"),
    cli_flag("--rl-sync-stale-lag-half-life", type=float, default=None, metavar="R",
             help="membership: half-life in rounds of the soft lag window's weight "
             "discount (with --rl-sync-stale-lag-ceiling)"),
    shared_flag("--rl-sync-island-lease-s", type=float, default=None, metavar="S",
                help="membership: island lease on the syncer (--island-lease-s); an island "
                "silent this long is removed and re-JOINs; islands heartbeat every S/3. "
                "Default 150 in a pool"),
    cli_flag("--rl-fleet-trainer-shape", default=None, metavar="TP[xPP]",
             help="full-parameter: the trainer shape of the running fleet's islands, for a "
             "launch that adds or migrates one island; the launch (dry-run included) computes "
             "both layouts with the --fragments preflight and refuses an island whose layout "
             "differs (default: not checked)"),
    cli_flag("--rl-fleet-role", choices=("syncer", "island"), default=None,
             help="a fleet launched island by island (yeto run up of an island fleet with "
             "fleet.launch per_island): 'syncer' launches the fleet's syncer only (no island; "
             "--gpu names the fleet's trainers for the syncer's profile), 'island' launches one "
             "trainer island (--rl-fleet-learner-id) that dials the fleet's syncer "
             "(--rl-fleet-syncer). Default: off (one launch of every island and its syncer)"),
    cli_flag("--rl-fleet-learner-id", type=int, default=None, metavar="K",
             help="with --rl-fleet-role island: the island's learner id in the fleet (its "
             "store sub-directory trainer<K>)"),
    cli_flag("--rl-fleet-takeover", action="store_true", default=False,
             help="with --rl-fleet-role island: the launch takes a lost control host's island launch over "
             "(the trainer worker of an on-site control plane, fleet.syncer_service, starts it so): it adopts the "
             "island its run store records name, never starts it afresh and never clears its STOP or START; an "
             "island record that ended refuses it ([yeto-takeover-blocked]). Default: off"),
    cli_flag("--rl-fleet-learners", type=int, default=None, metavar="N",
             help="with --rl-fleet-role: the fleet's launched trainers (the syncer's --learners "
             "and every island's session roster)"),
    cli_flag("--rl-fleet-syncer", default=None, metavar="HOST:PORT[,...]",
             help="with --rl-fleet-role island: the fleet syncer's address(es) the island dials "
             "(the syncer launch prints them; run up records them in the store)"),
    cli_flag("--rl-fleet-syncer-grace-s", type=float, default=None, metavar="S",
             help="with --rl-fleet-role syncer on a cluster: how long the syncer cluster may stay "
             "unreadable or not UP in a row before the syncer launch fails (and the fleet ends). "
             "It includes the time the sky API itself does not answer (default 300)"),
    cli_flag("--rl-island-straggler-cycles", type=int, default=None, metavar="N",
             help="island pool: the fleet controller reports a running island none of whose pushes "
             "the syncer merged in N merge cycles (one outer step of every fragment) as "
             "island_straggler, and again once it is merged again; the syncer keeps merging the "
             "other islands at each quorum deadline. 0 turns the report off (default 3)"),
    cli_flag("--rl-fleet-syncer-service", default=None, metavar="HOST",
             help="with --rl-fleet-role syncer: the fleet's syncer runs as an on-site service on HOST "
             "(yeto fleet service --role syncer; run config fleet.syncer_service). The launch starts no "
             "syncer: it waits for the service's record in the run store, then watches it "
             "(default: the launch runs the syncer itself)"),
    cli_flag("--rl-sync-max-learners", type=int, default=None, metavar="N",
             help="membership: the syncer admits island ids 0..N-1, so islands may join "
             "after the launch (default: the launched islands; with the full-parameter "
             "preset the islands bind the roster 0..N-1 into their session contract)"),
    cli_flag("--rl-sync-inline-resend", action="store_true", default=False,
             help="DEPRECATED (prints a warning when set): the syncer sends a rejoin catch-up "
             "and a recovery replay from its scheduler, waiting on the island's link for each "
             "fragment (the old behavior; a whole-model resend then stalls every round and "
             "lease). Default: a forwarder task per island sends them while rounds, heartbeats "
             "and leases go on, on bf16-downlink sessions too"),
    cli_flag("--rl-sync-inline-broadcast", action="store_true", default=False,
             help="DEPRECATED (prints a warning when set): the syncer sends every broadcast "
             "(the initial cut, each merged fragment, the final cut) to each island from its "
             "scheduler, in turn, waiting on each island's link (the old behavior; one slow "
             "downlink then stalls every merge, PULL and the other islands' cuts). Default: a "
             "broadcast that does not fit in an island's send queues goes to that island's "
             "forwarder task, and each island's final cut goes out on its own task"),
    cli_flag("--rl-sync-final-grace-s", type=int, default=None, metavar="S",
             help="membership: after the last step the syncer waits this long for the "
             "islands still connected to take the final cut, then finishes without the "
             "missing ones (default: --rl-sync-soft-deadline-s; unset both: wait for all)"),
    cli_flag("--rl-elastic-debug-delay-s", default=None, metavar="ISLAND:S[,ISLAND:S]",
             help="membership TEST switch: the given island(s) wait S seconds before "
             "submitting each round's delta (bare S = every island); used to trigger "
             "the soft deadline and carried_over on real hardware"),
    cli_flag("--rl-elastic-debug-pause", default=None, metavar="ISLAND:AFTER_V:S[,...]",
             help="membership TEST switch: after the island applied outer version >= AFTER_V "
             "it stops heartbeating and holds its pushes for S seconds (training continues) "
             "to exercise lease expiry and automatic re-JOIN on real hardware"),
    shared_flag("--rl-syncer-epoch", type=int, default=None, metavar="N",
                help="island pool, or full-parameter async with --rl-peer-recovery: syncer "
                "term (incremented on each syncer restart); passed to the syncer as "
                "--syncer-epoch and to every island's HELLO (default: read from the running "
                "syncer, else 0)",
                island={"default": 0}),
    cli_flag("--rl-peer-recovery", action=argparse.BooleanOptionalAction, default=None,
             help="full-parameter async: an island relaunched after it lost its trainer "
             "state restores the inner optimizer state from a peer island's snapshot, "
             "then takes every fragment from the syncer. Default: on in --rl-sync-mode "
             "async where it applies (full-parameter async rounds, one syncer process, "
             "no broadcast deltas, a snapshot store from --rl-peer-recovery-store or "
             "--rl-checkpoint-store; a fixed roster or an island pool), else off. Same as "
             "--rl-island-state-source peer (on) or catch-up (off)"),
    cli_flag("--rl-island-state-source", choices=("peer", "catch-up", "cut"), default=None,
             help="full-parameter async: where an island that replaces a lost island (a "
             "relaunch, or a new member of an island pool) takes its trainer state. peer: "
             "parameters and inner optimizer state from a healthy peer, then the newer "
             "fragments from the syncer (--rl-peer-recovery); catch-up: every fragment "
             "from the syncer, fresh optimizer state; cut: the island's own latest round "
             "cut (not implemented for synced islands yet, refused). Default: peer where "
             "--rl-peer-recovery applies, else catch-up"),
    cli_flag("--rl-recovery-bound-steps", type=int, default=None, metavar="H",
             help="--rl-peer-recovery: bound on one recovery in syncer steps; the syncer "
             "records a recovery past it as missed (default: measured, not checked)"),
    cli_flag("--rl-recovery-max-donor-tries", type=int, default=None, metavar="N",
             help="--rl-peer-recovery: donors the syncer asks before the island restarts "
             "with fresh optimizer state (default 3)"),
    cli_flag("--rl-recovery-donor-timeout-s", type=int, default=None, metavar="S",
             help="--rl-peer-recovery: wait for one donor snapshot before asking the next "
             "(default 600)"),
    shared_flag("--rl-peer-recovery-store", default=None, metavar="PATH",
                help="--rl-peer-recovery: checkpoint store of the peer snapshots, reached "
                "by every island (a shared path, a Modal Volume or bucket mount, or an "
                "object store through the store environment); default: the "
                "--rl-checkpoint-store"),
    shared_flag("--rl-peer-recovery-ttl-s", type=float, default=None, metavar="S",
                help="--rl-peer-recovery: snapshots older than this are removed (a donor "
                "or recovering island died); longer than a snapshot transfer (default 3600)"),
    shared_flag("--rl-peer-recovery-manifest-wait-s", type=float, default=None, metavar="S",
                help="--rl-peer-recovery: a recovering island that does not find the donor's "
                "snapshot manifest reloads the store again with backoff for up to S seconds "
                "before it refuses the snapshot (default 120; 0: refuse at once, the earlier "
                "behavior)"),
    shared_flag("--rl-peer-recovery-donor-write", choices=("background", "inline"), default=None,
                help="--rl-peer-recovery: background (default): at its safe point the donor "
                "copies its state to host memory and trains on while every rank writes its "
                "shard; inline: the donor writes the shards before its next round (the "
                "earlier behavior)"),
    shared_flag("--rl-elastic-quorum-timeout-s", type=float, default=None, metavar="S",
                help="--rl-elastic: syncer --quorum-timeout-s (whole seconds), also the "
                "island's strict pause budget input (default: syncer default 900)"),
    shared_flag("--rl-elastic-idle-flow-timeout-s", type=float, default=None, metavar="S",
                help="--rl-elastic: measured network idle-flow timeout capping the pause"),
    cli_flag("--rl-test-inject-start-delay-s", type=float, default=None, metavar="S",
             help="--rl-elastic, TEST ONLY (GPU acceptance fault injection): sleep S "
             "seconds before the island's first fork start_cells; off by default"),
    cli_flag("--rl-test-inject-update-weights-block-s", type=float, default=None,
             metavar="S",
             help="--rl-elastic, TEST ONLY (watchdog fault injection): block up to S "
             "seconds before the island's first member update_weights, failing as soon "
             "as a target engine dies; off by default"),
    # controller timeouts (defaults: controller.Timeouts, T_drain 120 s, T_recovery 900 s)
    shared_flag("--rl-elastic-drain-timeout-s", type=float, default=None, metavar="S",
                help="--rl-elastic: controller T_drain (default 120)"),
    shared_flag("--rl-elastic-recovery-timeout-s", type=float, default=None, metavar="S",
                help="--rl-elastic: controller T_recovery, the REBUILD_OLD budget beyond the "
                "transaction deadline (default 900)"),
    # 3.7 restart recovery: consecutive unverified recoveries before RECOVERY_REQUIRED
    shared_flag("--rl-elastic-max-recovery-attempts", type=int, default=None, metavar="N",
                help="--rl-elastic: consecutive learner-restart recoveries of the committed "
                "membership that may stay unverified before the island is RECOVERY_REQUIRED "
                "(default 3)"),
    shared_flag("--rl-elastic-pause-margin", type=float, default=None, metavar="X",
                help="--rl-elastic: pause budget = X * quorum timeout (default 0.5; "
                "cross-quorum runs only)"),
    # rl-per-island-tasks: each training island trains on its own task subset.
    cli_flag("--rl-island-tasks", default=None, metavar="SPEC",
             help="per-island task lists from --data (a local JSONL whose rows carry "
             "metadata.task_id): 'l0=web1-10,pwn1-10;l1=web11-20,pwn11-20' or a JSON file "
             "{\"0\": [...], \"1\": [...]}; the launcher writes one prompt file per island; "
             "every training island needs a list; eval runs on the eval island only; a JSON "
             "spec file path must not contain '='"),
    # task assignment: which training island reads which rows of --data.
    cli_flag("--rl-data-split", choices=DATA_SPLITS, default=AUTO,
             help="which rows of --data each training island reads (islands that generate "
             "and train; samplers always read their own slots). auto (default): with N >= 2 "
             "such islands, the island with learner id k reads the rows i with i %% N == k, "
             "in data order; after its last row it starts the next pass over its own rows, "
             "reshuffled; a relaunched island keeps its rows. --rl-island-tasks replaces this. "
             "stride: the same as auto, and refused where auto would not split. dispense "
             "(opt-in): the actor syncer hands out the rows, a block per island round; "
             "no row goes to two islands, a fast island claims more, the rows of an island "
             "that leaves go to the others, a relaunched or added island just claims. shared: "
             "every island reads every row in the same order (the old behaviour; controlled "
             "experiments only, the launch warns)"),
    cli_flag("--rl-data-passes", type=int, default=None, metavar="N",
             help="--rl-data-split dispense: the data ends after N passes over the rows "
             "(the islands stop with a clear error); default: unlimited, every pass after the "
             "first reshuffled"),
    cli_flag("--rl-dispense-max-redo", type=int, default=2, metavar="N",
             help="--rl-data-split dispense: how often one row may be given out again after "
             "its group was too stale to train or its holder's lease expired (default 2, as "
             "the store ledger)"),
    cli_flag("--rl-dispense-lease-s", type=float, default=300.0, metavar="S",
             help="--rl-data-split dispense: an island process silent this long loses its "
             "unreported rows to the other islands (default 300; a relaunched process "
             "takes over at once)"),
    shared_flag("--rl-data-dispense", action="store_true", default=False,
                help="this training island claims its rows from the actor syncer's dispenser "
                "(set by the launcher from --rl-data-split dispense; not a launch option)"),
    shared_flag("--rl-dispense-prefetch-blocks", type=int, default=2, metavar="N",
                help="--rl-data-split dispense: blocks (rounds of rows) an island keeps ready "
                "ahead, so it trains on through a short head outage (default 2)"),
    # the dispenser's streams (--data-mix sources, task labels)
    cli_flag("--rl-island-task-labels", default=None, metavar="SPEC",
             help="--rl-data-split dispense: island M takes only the rows whose task_label "
             "(top level or metadata) is one of its labels: 'l0=web;l1=pwn,crypto' ('-' "
             "matches rows without a label; an island not listed takes every row). The "
             "launch fails when a row label is taken by no island or a listed label is on "
             "no row. The rows are dispensed per (source, label) stream"),
    shared_flag("--rl-dispense-mix", default=None, metavar="W,W,...",
                help="the weight of each --data-mix source, in order (set by the launcher from "
                "--data-mix; not a launch option)"),
    shared_flag("--rl-dispense-by-label", action="store_true", default=False,
                help="the dispenser's streams split the rows by task_label (set by the launcher "
                "from --rl-island-task-labels; not a launch option)"),
    shared_flag("--rl-dispense-labels", default=None, metavar="L,L,...",
                help="this island takes only the rows with these task labels (set by the "
                "launcher from --rl-island-task-labels; not a launch option)"),
    # a sampler island claims its rows from a dispenser
    shared_flag("--rl-dispense-addr", default=None, metavar="HOST:PORT",
                help="the dispenser this sampler island claims its rows from (set by the "
                "launcher for a synced group's samplers: the actor syncer; a sampler launch "
                "that joins a running group gives the group's actor syncer address)"),
    # a sampler island claims its rows from a store ledger (an island fleet's, shared with its pools)
    shared_flag("--rl-store-dispense", default=None, metavar="JSON",
                help="with --rl-island-dispense-store: the store ledger settings of the external pools "
                "the sampler islands share it with (their prompts.dispense, backend store: namespace, "
                "seed, passes, lease_s, max_redo, ...); --data must be the pools' prompt file"),
    shared_flag("--rl-data-slot", default=None, metavar="I/N",
                help="this training island reads only the rows i of --data with i %% N == I "
                "(set by the launcher from --rl-data-split; not a launch option)"),
    shared_flag("--rl-data-position-store", default=None, metavar="PATH",
                help="full-parameter island: keep the data position after every round under "
                "PATH, so a relaunched island continues at its next row (set by the launcher "
                "with --rl-checkpoint-store; not a launch option)"),
)

_EVAL = (
    # Ports LoRA training-time heldout eval (forwarded to the learner's
    # --eval-*; the file is shipped inline and checked by SHA256 there).
    cli_flag("--rl-eval-interval", type=int, default=None, metavar="N",
             help="ports: heldout eval every N rollouts (learner --eval-interval); "
             "needs --rl-eval-data/-dataset-name/-samples-per-prompt; off by default"),
    cli_flag("--rl-eval-data", default=None, metavar="PATH",
             help="--rl-eval-interval: local heldout prompt JSONL (distinct from --data)"),
    cli_flag("--rl-eval-dataset-name", default=None, metavar="NAME",
             help="--rl-eval-interval: eval dataset name"),
    cli_flag("--rl-eval-samples-per-prompt", type=int, default=None, metavar="N",
             help="--rl-eval-interval: samples per eval prompt"),
    # Optional eval sampling/length knobs, forwarded verbatim (learner --eval-*).
    cli_flag("--rl-eval-temperature", type=float, default=None, metavar="T",
             help="--rl-eval-interval: eval sampling temperature (0 = greedy)"),
    cli_flag("--rl-eval-top-p", type=float, default=None, metavar="P",
             help="--rl-eval-interval: eval top-p"),
    cli_flag("--rl-eval-max-prompt-len", type=int, default=None, metavar="N"),
    cli_flag("--rl-eval-max-response-len", type=int, default=None, metavar="N"),
    cli_flag("--rl-eval-max-context-len", type=int, default=None, metavar="N"),
)

_RUN_CONTROL = (
    cli_flag(
        "--dry-run",
        action="store_true",
        help=(
            "validate the launch (arguments, provenance, ports algorithm and "
            "capability checks) and print the resource request, algorithm hash "
            "and learner command as JSON; creates no cloud resource"
        ),
    ),
    cli_flag(
        "--dry-run-plan-file",
        default=None,
        metavar="PATH",
        help=(
            "with --dry-run: also write the plan JSON to PATH (yeto run up writes it and "
            "passes it to the trainer's cluster preflight: yeto preflight --plan PATH)"
        ),
    ),
    cli_flag(
        "--rl-stall-timeout",
        type=float,
        default=None,
        help=(
            "ports RL: stop the run (exit 6) when no island event arrives for this many "
            "seconds and not every island finalized (default 900; 0 disables)"
        ),
    ),
    cli_flag(
        "--rl-optimizer-steps",
        type=int,
        default=1,
        help=(
            "ports: optimizer steps per RL round (default 1); must divide "
            "rollout-batch-size * n-samples-per-prompt"
        ),
    ),
    shared_flag(
        "--rl-single-island-no-sync",
        action="store_true",
        help=(
            "ports only: launch exactly one island with no syncer and no outer "
            "sync (the smoke-test entry for --rl-allow-unverified-mechanism)"
        ),
    ),
    cli_flag(
        "--rl-island-post-cmd",
        default=None,
        metavar="CMD",
        help=(
            "ports single-island smoke only: shell command run on the island's "
            "rank 0 after the learner exits (whatever its exit code), with "
            "stdout+stderr in ~/yeto-output/post-cmd.txt (mirrored into the Modal "
            "tape Volume); the learner's exit code is preserved (e.g. run the "
            "fork's Ray tests in the same container)"
        ),
    ),
    shared_flag(
        "--rl-allow-unverified-mechanism",
        action="append",
        default=None,
        metavar="NAME",
        help=(
            "ports single-island smoke only: admit an expressible but "
            "undeclared mechanism (recorded in events and provenance)"
        ),
    ),
    shared_flag(
        "--rl-offload-train",
        action="store_true",
        help=(
            "offload the trainer between colocated rollout steps; recommended "
            "for large multi-GPU LoRA runs"
        ),
    ),
)

_ROLLOUT_ENGINE = (
    shared_flag("--use-rollout-routing-replay", action="store_true"),
    shared_flag(
        "--observe-training-entropy",
        action="store_true",
        help="log the training-side policy entropy; metrics only, the loss is "
        "unchanged while the entropy coefficient is 0",
    ),
    shared_flag(
        "--mamba-training-ssm-states-dtype",
        choices=("fp32", "bf16"),
        default=None,
        help="Mamba/hybrid models: dtype of the inter-chunk SSM states in training "
        "(default: the params dtype, bf16; rollouts keep fp32 states). "
        "Changes the training numerics, so it is part of the training contract",
    ),
    shared_flag("--rollout-max-response-len", type=int, default=32768,
                island={"default": None, "required": True}),
    # quantized rollout tiers (yeto.rl.quant.tiers)
    shared_flag("--rl-rollout-quant-tier", type=int, choices=(0, 1, 2, 3), default=0,
                help="sampler precision: 0 BF16 (default); 1 the engine quantizes FFN linears "
                "(dense) or routed experts (MoE) to FP8 (engine or trainer, see --rl-rollout-quant-fp8-source); 2 the trainer side "
                "converts each release to FP8 W8A8 on the same linears and the sampler island "
                "loads it (needs --rl-island-sample-role and --tuning full); 3 4-bit, interface "
                "only (refused). Router, lm_head, embeddings, norms and attention stay BF16; the "
                "KV cache stays BF16. Needs FP8 cards (H100, H200, L4)"),
    shared_flag("--rl-rollout-quant-fp8-source", choices=("engine", "trainer"), default=None,
                help="tier 1 only: who quantizes (default: trainer where the backend supports it, else engine). "
                "trainer: the engines start on a 128x128 block-FP8 conversion of the base "
                "and the trainer block-quantizes every weight update. engine: the rollout engine "
                "quantizes at load (online FP8). Same ignore list"),
)

_AGENT = (
    shared_flag("--apply-chat-template-kwargs", type=json.loads, default=None),
    # the backend-neutral Harbor switch. It says only
    # that the rollout runs Harbor trials, so the island needs the Harbor image
    # layer, the sandbox-provider environment and a tunnelled callback port. How a
    # backend picks the agent stays with that backend: one selects it per data row
    # (``agent_name: yeto_harbor``), another names a callable through
    # --custom-agent-function-path. Before this flag existed, a backend of the
    # first kind had no way to ask for the island pieces at all.
    shared_flag("--rl-agentic-harbor", action="store_true",
                help="the rollout runs Harbor trials in sandboxes: the island gets the Harbor image "
                     "layer, the sandbox-provider environment and a tunnelled callback port. Which "
                     "agent runs is chosen by the backend (per data row, or by "
                     "--custom-agent-function-path where that flag applies)"),
    shared_flag("--custom-generate-function-path", default=None),
    cli_flag(  # refused (the Codex/SecRLEnv agents were removed)
        "--codex-reasoning-effort",
        choices=["xhigh"],
        default=None,
        help=(
            "stock Codex harness only: pin Codex reasoning effort to xhigh; "
            "the attested binary is supplied by the direct SSH harness"
        ),
    ),
    shared_flag("--use-session-server", action="store_true"),
    shared_flag("--session-server-ip", default=None),
    shared_flag("--session-server-port", type=int, nargs="+", default=None),
    shared_flag("--tito-model", default=None),
    cli_flag(  # refused (the Codex/SecRLEnv agents were removed)
        "--codex-exclude-reasoning-from-loss",
        action="store_true",
        help=(
            "stock Codex harness only: generated reasoning (<think> blocks) "
            "gets loss_mask 0; default off = reasoning counts toward the loss"
        ),
    ),
    shared_flag(
        "--agent-max-seq-len",
        type=int,
        default=None,
        help="hard total-token cap for one multi-turn agent trajectory",
    ),
)

LIGHT_HASH_ENV = "YETO_RL_LIGHT_HASH"

_SYNC = (
    # Light identity hashing (hetero-1114, opt-in; off = unchanged behavior): the
    # island contract binds only what decides a merge (backend identity, LR
    # schedule, the algorithm's merge-relevant fields); the code pack digest, the
    # sampling filter and the reward post-processing are recorded and warned
    # about, and a relaunch on a drifted local tree (or a rebuilt release image)
    # upgrades the run pack when the semantic hash is unchanged.
    shared_flag(
        "--rl-light-hash",
        action="store_true",
        default=EnvDefault(LIGHT_HASH_ENV, "0", lambda v: v.strip().lower() in ("1", "true", "yes")),
        help="opt-in light hashing: leave the code pack digest and the sampling / reward "
             "post-processing fields out of the island contract (recorded and warned), and "
             "auto-upgrade the run pack on drift when the semantic hash is unchanged. All "
             f"islands of a session must agree (env {LIGHT_HASH_ENV}=1 sets it)",
    ),
    cli_flag("--local-rl-rounds-per-sync", type=int, default=1),
    cli_flag(
        "--rl-sync-mode",
        choices=RL_SYNC_MODES,
        default="async",
        help="how a run with two or more islands fills the sync options left unset "
        "(strict-avg, decoupled and full-parameter; one island, SAO, a critic and "
        "--experimental-rl-sync keep the strict values). async (default): "
        "full-parameter asynchronous sharded rounds (--rl-sync-full-parameter-rounds "
        "async, at most 2 fragment rounds in flight), --rl-sync-quorum 1 with the "
        "adaptive grace window (--rl-sync-grace-ms %d cap; --grace-gamma/--grace-tau keep "
        "their defaults, no gamma value is prescribed), --rl-sync-max-base-lag 1, "
        "tokens2-over-steps island weights, rda matrix merge (decoupled, full-parameter), "
        "outer step by local rounds per sync H: plain averaging (lr 1.0, momentum 0) "
        "below H=%d, Nesterov lr 0.7 momentum 0.9 from H=%d on, broadcast overwrite "
        "(merge alpha 0), "
        "int4 push (full-parameter, block 128). strict: the control, every island "
        "per round, equal weights, plain average, f32; its commands equal the "
        "commands from before the modes. An option given explicitly always wins. A "
        "session started in one mode resumes only with the same settings"
        % (ASYNC_GRACE_CAP_MS, ASYNC_NESTEROV_MIN_H, ASYNC_NESTEROV_MIN_H),
    ),
    cli_flag(
        "--rl-sync-preset",
        choices=SYNC_PRESETS,
        type=canonical_sync_preset,
        default="strict-avg",
        help="full-parameter (alias dense-full): full-parameter GRPO as strict "
        "whole-model fragment sweeps "
        "(ports engine, --rl-placement fixed-partition, --rl-parameter-layout-sha256); "
        "with --expert-full-count the swept state is the DeepSeek V4 LoRA hybrid; "
        "sao-streaming-full: full-parameter SAO, actor and critic streams "
        "(ports engine, --rl-placement fixed-partition, --rl-sao-contracts)",
    ),
    cli_flag(
        "--rl-sync-fragment-pipeline",
        type=int,
        default=sync_mode_default(1),
        help="full-parameter only: fragment rounds the syncer gathers at once "
        "(1..--fragments; asynchronous rounds: 1..min(60, --fragments)). Above 1, fragment k+1 uploads "
        "while fragment k merges and downloads (default: min(2, --fragments) with "
        "asynchronous rounds, else 1 = serial)",
    ),
    cli_flag(
        "--rl-sync-push-dtype",
        choices=("f32", "bf16", "int8", "int4", "int4-log"),
        default=sync_mode_default("f32"),
        help="full-parameter only: wire dtype of the islands' pushed outer deltas "
        "(pseudo-gradients). bf16 halves upload bytes, int8 (block absmax scale, see "
        "--rl-sync-push-int8-block) quarters them, int4 (linear, 15 levels per block "
        "absmax scale, see --rl-sync-push-int4-block) and int4-log (the SFT q4 codec: "
        "256-value blocks, log2 levels) cut them to ~1/7.5-1/7.8; the syncer keeps "
        "f32 masters, momentum and f32 FINAL (default: int4 in --rl-sync-mode async, "
        "f32 = exact in --rl-sync-mode strict)",
    ),
    cli_flag(
        "--rl-sync-overlap",
        action="store_true",
        help="full-parameter only: train the next round while the "
        "sweep syncs, then rebase the trainer onto the new global weights "
        "(theta <- G_k + local progress). The local weights lag the global policy "
        "by one outer step; rollouts stay on-policy, so --rl-max-policy-age stays 0. "
        "Needs --rl-sync-fragment-pipeline equal to --fragments",
    ),
    cli_flag(
        "--rl-sync-fragment-max-bytes",
        type=int,
        default=2 << 30,
        help="full-parameter only: f32 byte bound of one sync fragment (multiple of 4, "
        "4..2147483648). A parameter above the bound spans several fragments as "
        "dimension-0 row slices, each merged as its own tensor (RDA per slice). "
        "A smaller bound changes the layout hash, so the probe must use the same value",
    ),
    cli_flag(
        "--rl-sync-max-local-rounds-ahead",
        type=int,
        default=None,
        help="full-parameter async rounds only: lead cap K >= 1 (default off). At a "
        "boundary an island waits, still pushing and applying, instead of training a "
        "K-th local round on top of an unmerged push of its own. K=1 cuts the global "
        "steps into windows of --rl-sync-fragment-pipeline steps: each local round "
        "pushes one window from its cut and the next round starts once that window "
        "merged, so with a fixed roster a fast island stays at most one local round "
        "ahead of the slowest island (with a quorum below the island count, a soft "
        "deadline or islands leaving, a window can close without an island and the "
        "lead is not bounded). Cost of K=1: one window of steps is in flight per local "
        "round, also with several --syncer-shards. The wait gives up (and trains on) "
        "after half of --rl-sync-wait-timeout-s, counted from the last push of the "
        "oldest pair in flight or, with none in flight, from the first pair the island "
        "retained in the last round it retained one; after a give-up the lead is no "
        "longer bounded. "
        "Island-local: the layout, syncer profile and training contract hashes do not change",
    ),
    cli_flag(
        "--rl-sync-wait-timeout-s",
        type=float,
        default=FULL_PARAMETER_DEFAULT_WAIT_TIMEOUT_S,
        help="full-parameter only: seconds an island waits for a paired broadcast "
        "after its last push of that round, for the terminal barrier and for the "
        "FINAL cut; a value other than 900 also sets the syncer's final-ACK "
        "timeout (which changes the syncer profile hash, not the layout hash)",
    ),
    cli_flag(
        "--rl-sync-push-int8-block",
        type=int,
        default=128,
        help="full-parameter only, with --rl-sync-push-dtype int8: values per f32 "
        "scale (32..1048576; error <= block absmax / 254 per value)",
    ),
    cli_flag(
        "--rl-sync-push-int4-block",
        type=int,
        default=128,
        help="full-parameter only, with --rl-sync-push-dtype int4: values per f32 "
        "scale (even, 64..256; nearest rounding errs <= block absmax / 14 per value)",
    ),
    cli_flag(
        "--rl-sync-push-no-tensor-blocks",
        action="store_true",
        help="full-parameter only, with --rl-sync-push-dtype int8, int4 or int4-log: let "
        "quantization blocks run across a whole fragment (the layout before tensor blocks). "
        "By default blocks restart at every tensor so a tensor replicated on several ranks "
        "quantizes the same on each. A resumed run must repeat the choice it started with",
    ),
    cli_flag(
        "--rl-sync-push-int4-stochastic",
        action="store_true",
        help="full-parameter only, with --rl-sync-push-dtype int4: unbiased stochastic "
        "rounding instead of round-to-nearest (default off)",
    ),
    cli_flag(
        "--rl-sync-push-int4-error-feedback",
        choices=("off", "bf16", "f32"),
        default="off",
        help="full-parameter only, with --rl-sync-push-dtype int4 (nearest rounding): "
        "each island adds the previous int4 rounding error of a fragment to its next "
        "delta, kept in this dtype (bf16 = 2 bytes per pushed parameter on the island "
        "host). Dropped after skipped rounds, re-JOIN and resume (default off)",
    ),
    cli_flag(
        "--rl-sync-bcast-delta-full-every",
        type=int,
        default=0,
        help="full-parameter only: above 0, the syncer sends each new fragment "
        "version as a bf16 delta against the islands' shared f32 anchor, with an "
        "exact f32 refresh every N-th version (N >= 2; digest-checked, a mismatch "
        "reconnects for f32). 0 = always f32",
    ),
    cli_flag(
        "--rl-sync-checkpoint-every",
        type=int,
        default=1,
        help="full-parameter only: syncer checkpoint interval in fragment steps "
        "(1, or a multiple of --fragments). Above 1, only checkpointed steps are "
        "persisted before their broadcast; a crash resumes at the newest checkpoint",
    ),
    cli_flag(
        "--rl-sync-checkpoint-at-steps",
        type=_step_list,
        default=None,
        metavar="T1,T2,...",
        help="full-parameter with --rl-sync-full-parameter-rounds async: the syncer also "
        "writes the global state at these global steps to <checkpoint>.step-<t> on a "
        "background thread while rounds keep merging (logs 'eval checkpoint written "
        "step=<t> path=<p> ...' once the file is durable). A global step is one fragment "
        "merge, the step= of the syncer log; a run has --total-steps x --fragments of them. "
        "Comma-separated, strictly increasing, below that total (the final checkpoint holds "
        "the last step); needs --rl-sync-checkpoint-every above 1",
    ),
    cli_flag(
        "--rl-sync-async-checkpoint",
        action="store_true",
        help="full-parameter only: the syncer writes each per-round checkpoint off "
        "its scheduler and broadcasts that round only once the checkpoint is durable",
    ),
    # the outer-merge settings each RL preset used to fix. Unset keeps
    # the preset's value, so the syncer command and profile stay unchanged.
    cli_flag(
        "--rl-sync-init-mode",
        choices=("auto", "local", "upload"),
        default="auto",
        help="full-parameter only: how islands get the version-0 weights. "
        "local = every island keeps the base checkpoint it loaded and reports "
        "per-fragment digests; the syncer checks they agree and sends no initial "
        "broadcast (learner 0 still uploads INIT for the syncer's f32 masters). "
        "upload = learner 0 uploads INIT and the syncer broadcasts it to every "
        "island. auto (default) = local with --rl-sync-full-parameter-rounds async",
    ),
    cli_flag(
        "--rl-sync-local-init-fallback",
        action="store_true",
        help="full-parameter only, with local init: an island whose version-0 "
        "digests differ from learner 0's INIT (another framework, card or dtype "
        "path to the same base) gets the syncer's broadcast of that INIT and the "
        "syncer records an init_digest_fallback_upload warning, instead of the "
        "default: the syncer stops (init_digest_mismatch). The island writes that "
        "version 0 into its trainer before its first step, re-verifies its "
        "digests and trains from it",
    ),
    cli_flag(
        "--rl-sync-full-parameter-rounds",
        choices=FULL_PARAMETER_ROUNDS,
        default=sync_mode_default("sweep"),
        help="full-parameter only: sweep = strict policy sweeps (every "
        "island per fragment round, plain average; the control, default in "
        "--rl-sync-mode strict); async = (default in --rl-sync-mode async) "
        "asynchronous fragment rounds: H = --local-rl-rounds-per-sync, at most "
        "--rl-sync-fragment-pipeline (1 or 2) fragment rounds in flight, the "
        "decoupled preset's outer Nesterov (0.7, 0.9), and the --rl-sync-quorum "
        "/ grace / learner-weight / max-base-lag / outer / matrix-merge options",
    ),
    cli_flag(
        "--rl-sync-quorum",
        type=int,
        default=None,
        metavar="K",
        help="strict-avg / decoupled / full-parameter async: islands whose pushes close a round "
        "(1..islands; default 1 in --rl-sync-mode async, every island in strict)",
    ),
    cli_flag(
        "--rl-sync-grace-ms",
        type=int,
        default=None,
        metavar="MS",
        help="strict-avg / decoupled / full-parameter async: cap of the adaptive post-quorum grace window "
        "(--grace-gamma, --grace-tau; the window adapts to the islands' step time, "
        "the cap only bounds it); default %d in --rl-sync-mode async, 0 = no grace in strict"
        % ASYNC_GRACE_CAP_MS,
    ),
    cli_flag(
        "--rl-sync-grace-min-ms",
        type=int,
        default=None,
        metavar="MS",
        help="strict-avg / decoupled / full-parameter async: lower bound on the post-quorum grace "
        "window (still capped by --rl-sync-grace-ms); default off",
    ),
    cli_flag(
        "--rl-sync-grace-arrival-quantile",
        type=float,
        default=None,
        metavar="Q",
        help="strict-avg / decoupled / full-parameter async: the grace window is at least this "
        "quantile (0..1] of the measured gaps between the islands' pushes of one round, late "
        "pushes included (still capped by --rl-sync-grace-ms); default off",
    ),
    cli_flag(
        "--rl-sync-terminal-grace-ms",
        type=int,
        default=None,
        metavar="MS",
        help="full-parameter async (and other presets with carried late pushes): the last round "
        "of each fragment waits up to this long for every island, so a late delta still reaches "
        "the final parameters (not capped by --rl-sync-grace-ms); default %d in --rl-sync-mode "
        "async with the full-parameter preset, 0 = off" % ASYNC_TERMINAL_GRACE_MS,
    ),
    cli_flag(
        "--rl-sync-learner-weight",
        choices=("equal", "tokens2-over-steps"),
        default=sync_mode_default("equal"),
        help="strict-avg / decoupled / full-parameter async: island weight in the outer merge; "
        "tokens2-over-steps weighs by c_tokens^2 / c_steps (default tokens2-over-steps in "
        "--rl-sync-mode async, equal in strict)",
    ),
    cli_flag(
        "--rl-sync-final-cut",
        choices=("auto", "ack", "download"),
        default="auto",
        help="full-parameter preset: what islands take from the final cut. ack = the final "
        "version manifest only (an island ACKs once its pushes drained; the final parameters "
        "stay in the syncer checkpoint, no island downloads the f32 model); download = every "
        "f32 fragment, applied to the trainer before the ACK (island-side eval or a bitwise "
        "check). auto (default) = ack for --rl-sync-full-parameter-rounds async in "
        "--rl-sync-mode async without --rl-eval-interval, else download",
    ),
    cli_flag(
        "--rl-sync-verify-ahead",
        choices=("auto", "off"),
        default="auto",
        help="full-parameter preset: auto (default) = each island checks a received broadcast's "
        "chunks (finite values, chunk hashes, fragment digest) on a background thread and the "
        "trainer's apply skips that check, when the trainer backend supports it; "
        "off = the trainer checks every chunk in its apply (the applied values are the same)",
    ),
    cli_flag(
        "--rl-sync-expert-token-weights",
        action="store_true",
        help="full-parameter async, MoE models only: weight each expert's tensors in the "
        "outer merge by the tokens the island routed to that expert during the outer "
        "interval, relative to an even split over the layer's experts (an expert an island "
        "never routed to gets weight 0 from that island); multiplies the island weight of "
        "--rl-sync-learner-weight. Islands count routed tokens with a router hook (default off)",
    ),
    cli_flag(
        "--rl-sync-max-base-lag",
        type=int,
        default=sync_mode_default(0),
        metavar="N",
        help="strict-avg / decoupled / full-parameter async: how many rounds a push's base "
        "may lag the fragment being merged (default 1 in --rl-sync-mode async, so a delta "
        "that misses the quorum merges into the next round; 0 = late pushes are refused, "
        "the strict default). One round "
        "merges every fragment once; the launcher passes N x fragments to the syncer, whose "
        "--max-base-lag counts versions",
    ),
    cli_flag(
        "--rl-sync-outer-lr",
        type=float,
        default=None,
        help="strict-avg / decoupled / full-parameter async: outer Nesterov learning rate "
        "(default in --rl-sync-mode async: 1.0 below %d local rounds per sync, 0.7 "
        "from there; strict: the preset's, 1.0 strict-avg, 0.7 decoupled and "
        "full-parameter async)" % ASYNC_NESTEROV_MIN_H,
    ),
    cli_flag(
        "--rl-sync-outer-momentum",
        type=float,
        default=None,
        help="strict-avg / decoupled / full-parameter async: outer Nesterov momentum in [0, 1) "
        "(default in --rl-sync-mode async: 0 below %d local rounds per sync, 0.9 "
        "from there; strict: the preset's, 0.0 strict-avg, 0.9 decoupled and "
        "full-parameter async)" % ASYNC_NESTEROV_MIN_H,
    ),
    shared_flag(
        "--rl-sync-matrix-merge",
        choices=RL_MATRIX_MERGES,
        default=sync_mode_default("avg"),
        island={"default": "avg"},
        help="decoupled and full-parameter async only: avg merges every fragment by weighted averaging "
        "(default in --rl-sync-mode strict); rda (default in --rl-sync-mode async) merges "
        "fragments without embedding tensors by radial-directional averaging, embedding "
        "fragments stay averaged",
    ),
    shared_flag(
        "--rl-sync-layout",
        choices=("shape-bound", "shape-free"),
        default="shape-bound",
        help="full-parameter sync only: shape-bound (default) names every tensor by the trainer "
        "rank that owns it, so every island needs the same TP/EP/DP/PP shape; shape-free "
        "(yeto.rl.engine.shape_free_layout) addresses global slices, so islands of different "
        "shapes (--rl-island-placement ISLAND:tensor-parallel=N ...) share one session; the backend "
        "must support shape-free layouts",
    ),
    shared_flag(
        "--rl-sync-shape-free-tp-units",
        type=int,
        default=1,
        metavar="G",
        help="--rl-sync-layout shape-free: cut every tensor-parallel split parameter into G units; "
        "every island's TP must divide G (default 1: TP1 islands only)",
    ),
    shared_flag(
        "--rl-sync-shape-free-expert-classes",
        type=int,
        default=8,
        metavar="X",
        help="--rl-sync-layout shape-free: experts of a layer form X placement classes; every "
        "island's EP must divide X (default 8)",
    ),
    shared_flag(
        "--rl-sync-shape-free-dense-groups",
        type=int,
        default=8,
        metavar="D",
        help="--rl-sync-layout shape-free: dense parameters form D owner groups, which an island "
        "spreads over its data-parallel ranks (default 8)",
    ),
    shared_flag(
        "--rl-sync-shape-free-split-layers",
        action="store_true",
        help="--rl-sync-layout shape-free: no placement class spans two layers (needed by "
        "islands with pipeline parallelism)",
    ),
    cli_flag(
        "--rl-initial-adapter",
        default=None,
        help="local final PEFT adapter for a fresh Decoupled RL phase",
    ),
    cli_flag(
        "--rl-initial-adapter-sha256",
        default=None,
        help="optional expected SHA256 for --rl-initial-adapter",
    ),
    cli_flag(
        "--rl-policy-version", choices=["strict"], default="strict"
    ),
    cli_flag(
        "--rl-completed-groups-path",
        default="~/yeto-rl/island-checkpoint.pt",
    ),
    cli_flag("--experimental-rl-sync", action="store_true"),
)


_NEUTRAL_FLAGS: Mapping[str, tuple[RlFlag, ...]] = MappingProxyType({
    "mode": _MODE, "model": _MODEL, "reward": _REWARD, "algorithm": _ALGORITHM,
    "placement": _PLACEMENT, "runtime": _RUNTIME, "elastic": _ELASTIC, "resume": _RESUME,
    "scheduling": _SCHEDULING, "eval": _EVAL, "run_control": _RUN_CONTROL,
    "rollout_engine": _ROLLOUT_ENGINE, "agent": _AGENT, "sync": _SYNC,
})
