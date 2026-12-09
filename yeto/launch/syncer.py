"""The syncer (outer optimizer): its command line, role syncers, island
scheduling settings, port probing and the syncer cluster task.
"""

from __future__ import annotations

import sys

import base64
import json
import math
import os
import re
import shlex
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import urllib.error
import urllib.request

from ..protocol import (
    SYNCER_TLS_CA_PEM_B64_ENV,
    SYNCER_TLS_CERT_PEM_B64_ENV,
    SYNCER_TLS_KEY_PEM_B64_ENV,
    SYNCER_TLS_SERVER_NAME_ENV,
    SyncerTlsConfig,
    connect_syncer_socket,
    syncer_tls_config_from_env,
)
from ..rl.engine.run_flags import CLI, rl_option_pairs
from ..rl.engine.selection import FULL_PARAMETER_SYNC_PRESET, SAO_STREAMING_SYNC_PRESET
from . import REPO_ROOT, cargo_toolchain
from .credentials import split_secret_envs
from .remote_setup import WAN_TUNING


SYNCER_PORT = 29400
# A critic algorithm runs a
# second syncer beside the actor's, on its own port, checkpoint and tape; its
# layout is the critic layout (critic_layout_hash), never the actor LoRA one.
CRITIC_SYNCER_PORT = 29401


def build_syncer_binary() -> Path:
    binary = REPO_ROOT / "syncer/target/release/yeto-syncer"
    print("[launcher] building syncer (cargo build --release)...")
    # An isolated HOME has no toolchain of its own: the caller's (cargo_toolchain.resolve).
    # With a toolchain in the environment the call is as before.
    toolchain = cargo_toolchain.resolve()
    if not toolchain.ok:
        raise RuntimeError(f"cannot build the syncer: {toolchain.reason}")
    extra = {"env": {**os.environ, **toolchain.env}} if toolchain.env else {}
    subprocess.run(["cargo", "build", "--release"], cwd=REPO_ROOT / "syncer", check=True, **extra)
    return binary


# The syncer's JSONL merge log. Head-controller mode tails it into W&B
# (yeto.wandb_tape), so the path has to be the same on both sides — and RL
# runs put it under the output dir they collect, so it varies by mode.
SYNCER_EVENT_TAPE = "~/yeto-tape.jsonl"
RL_SYNCER_EVENT_TAPE = "~/yeto-output/yeto-tape.jsonl"
RL_CRITIC_SYNCER_EVENT_TAPE = "~/yeto-output/yeto-critic-tape.jsonl"
RL_CRITIC_SYNCER_CHECKPOINT = "~/yeto-output/yeto-critic-state.ckpt"
RL_SYNCER_CHECKPOINT = "~/yeto-output/yeto-state.ckpt"


@dataclass(frozen=True)
class RoleSyncer:
    """Where one trainable role's RL syncer listens and keeps its state."""

    role: str
    port: int
    address: str  # the island-side env reference
    checkpoint: str
    event_tape: str


ROLE_SYNCERS = {
    "actor": RoleSyncer("actor", SYNCER_PORT, "$SYNCER_ADDR", RL_SYNCER_CHECKPOINT,
                        RL_SYNCER_EVENT_TAPE),
    "critic": RoleSyncer("critic", CRITIC_SYNCER_PORT, "$CRITIC_SYNCER_ADDR",
                         RL_CRITIC_SYNCER_CHECKPOINT, RL_CRITIC_SYNCER_EVENT_TAPE),
}


def rl_needs_critic(args) -> bool:
    """True iff the prepared RL algorithm spec trains a critic (execution.needs_critic)."""
    if getattr(args, "training_mode", "sft") != "rl":
        return False
    raw = getattr(args, "rl_algorithm_spec_json", None)
    if not raw:
        return False
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return False
    return bool(((payload or {}).get("execution") or {}).get("needs_critic"))


def critic_syncer_address(syncer_addr: str) -> str:
    """The critic syncer runs on the actor syncer's host, on CRITIC_SYNCER_PORT."""
    if syncer_addr == "$SYNCER_ADDR":
        return "$CRITIC_SYNCER_ADDR"
    host, _, _port = syncer_addr.rpartition(":")
    if not host:
        raise ValueError(f"syncer address {syncer_addr!r} has no host:port")
    return f"{host}:{CRITIC_SYNCER_PORT}"


def rl_trainable_roles(args) -> tuple[str, ...]:
    """The roles the prepared algorithm trains, actor first; one syncer each."""
    return ("actor", "critic") if rl_needs_critic(args) else ("actor",)


def rl_role_syncers(args) -> tuple[RoleSyncer, ...]:
    return tuple(ROLE_SYNCERS[role] for role in rl_trainable_roles(args))


def role_syncer_shards(args, syncer: RoleSyncer) -> tuple[RoleSyncer, ...]:
    """The processes of one role's syncer: itself, or one per head shard.

    Shard 0 keeps the role's port, checkpoint and tape; shard i>0 listens on
    ``port + i`` and writes ``<stem>.shard<i><suffix>``. Only the actor is
    sharded (``syncer_shard_count`` refuses a critic), so the ports never
    collide with the critic syncer."""
    count = syncer_shard_count(args)
    if count == 1:
        return (syncer,)
    return tuple(
        RoleSyncer(syncer.role, syncer.port + index, syncer.address,
                   _shard_path(syncer.checkpoint, index), _shard_path(syncer.event_tape, index))
        for index in range(count)
    )


def role_syncer_commands(args, num_learners: int,
                         binary: str = "~/yeto-syncer") -> dict[str, str]:
    """One strict RL syncer invocation per trainable role (rounds, quorum and
    outer optimizer shared), each on its own port, checkpoint and tape.

    With ``--syncer-shards N`` a role's command runs its N shard processes
    under one supervisor that fails as soon as any shard fails."""
    commands = {}
    for syncer in rl_role_syncers(args):
        shards = role_syncer_shards(args, syncer)
        if len(shards) == 1:
            commands[syncer.role] = _rl_role_syncer_command(args, num_learners, binary, syncer)
        else:
            commands[syncer.role] = _sharded_supervisor([
                _rl_role_syncer_command(args, num_learners, binary, shard,
                                        shard_plan=(index, len(shards)))
                for index, shard in enumerate(shards)
            ])
    return commands


def syncer_event_tape(args) -> str:
    """Where the syncer writes its merge record for this run's mode.

    syncer_command, LocalSyncer's strict-failure reader, and the W&B tape
    forwarder all resolve the path through here, so none of them can drift
    onto a file the syncer is not writing.
    """
    if getattr(args, "training_mode", "sft") == "rl":
        return RL_SYNCER_EVENT_TAPE
    return SYNCER_EVENT_TAPE


def _resume_if_exists(checkpoint: str) -> str:
    """Shell fragment adding --resume only when the checkpoint file exists.

    The syncer refuses --resume without a checkpoint, so an unconditional
    flag kills every fresh run; evaluated by the shell at each (re)start,
    a restart after the first checkpoint still resumes from it."""
    return f"$(test -f {checkpoint} && echo --resume)"


# syncer/src/main.rs default of --quorum-timeout-s (also the final-ACK timeout
# when --final-ack-timeout-s is omitted, as the launcher does).
SYNCER_DEFAULT_QUORUM_TIMEOUT_S = 900


def _rl_quorum_timeout_s(args) -> int | None:
    """``--rl-elastic-quorum-timeout-s`` (3.8) as whole seconds; None = syncer default."""
    value = getattr(args, "rl_elastic_quorum_timeout_s", None)
    if value is None or not getattr(args, "rl_elastic", False):
        return None
    value = float(value)
    if not (value > 0 and math.isfinite(value)) or value != int(value):
        raise ValueError("--rl-elastic-quorum-timeout-s must be positive whole seconds (syncer u64)")
    return int(value)


def _syncer_quorum_timeout(args) -> str:
    """The syncer's --quorum-timeout-s, the same value the island's pause
    budget uses; "" by default (syncer 900 s).  A full-parameter
    ``--rl-sync-wait-timeout-s`` other than 900 also sets --final-ack-timeout-s."""
    value = _rl_quorum_timeout_s(args)
    final_ack = _rl_final_ack_timeout_s(args)
    return (("" if value is None else f" --quorum-timeout-s {value}")
            + ("" if final_ack is None else f" --final-ack-timeout-s {final_ack}"))


def _rl_final_ack_timeout_s(args) -> int | None:
    """The full-parameter syncer's final-ACK wait: ``--rl-sync-wait-timeout-s``
    when set (the islands wait as long for FINAL and apply it before they ACK);
    None keeps the syncer default (its quorum timeout)."""
    if not rl_dense_sweep(args):
        return None
    value = float(getattr(args, "rl_sync_wait_timeout_s", SYNCER_DEFAULT_QUORUM_TIMEOUT_S))
    if value == SYNCER_DEFAULT_QUORUM_TIMEOUT_S:
        return None
    if value != int(value):
        raise ValueError("--rl-sync-wait-timeout-s must be whole seconds (syncer u64)")
    return int(value)


def _syncer_checkpoint_every(args) -> int:
    """Per-round checkpoints (1) unless the full-parameter sweep sets an interval
    (asynchronous rounds keep 1, checked by rl_args)."""
    return int(getattr(args, "rl_sync_checkpoint_every", 1)) if rl_dense_sweep(args) else 1


def _syncer_checkpoint_at_steps(args) -> tuple[int, ...]:
    """``--rl-sync-checkpoint-at-steps`` (asynchronous full-parameter rounds,
    checked by rl_args): global steps whose cut the syncer also writes to
    ``<checkpoint>.step-<t>`` off its scheduler; () for every other syncer."""
    if not rl_full_parameter_async(args):
        return ()
    return tuple(getattr(args, "rl_sync_checkpoint_at_steps", None) or ())


def _syncer_eval_checkpoints(args) -> str:
    steps = _syncer_checkpoint_at_steps(args)
    return f" --checkpoint-at-steps {','.join(map(str, steps))}" if steps else ""


def outer_delayed_nesterov_period(args) -> int | None:
    """The syncer's Delayed Nesterov period; None (unset or 1) is plain Nesterov."""
    period = getattr(args, "outer_delayed_nesterov_period", None)
    if period is None:
        return None
    if period < 1:
        raise ValueError("--outer-delayed-nesterov-period must be >= 1")
    return period if period > 1 else None


def _syncer_outer_optimizer(args) -> str:
    period = outer_delayed_nesterov_period(args)
    return (f" --outer-lr {args.outer_lr}"
            f" --outer-momentum {args.outer_momentum}"
            + (f" --outer-delayed-nesterov-period {period}" if period else ""))


def _syncer_bcast_delta(args) -> str:
    """bf16 downlink deltas (checked by rl_args._check_bcast_delta)."""
    full_every = int(getattr(args, "rl_sync_bcast_delta_full_every", 0) or 0)
    return f" --bcast-delta-full-every {full_every}" if full_every else ""


def rl_dense_sweep(args) -> bool:
    return (getattr(args, "training_mode", "sft") == "rl"
            and getattr(args, "rl_sync_preset", None) == FULL_PARAMETER_SYNC_PRESET)


def syncer_disk_resources(args) -> dict:
    """``sky.Resources`` keywords of the syncer/head VM set by ``--syncer-disk-gib``,
    ``--syncer-disk-tier`` and ``--syncer-instance-type`` (unset keeps the default)."""
    resources = {}
    if getattr(args, "syncer_disk_gib", None) is not None:
        if int(args.syncer_disk_gib) < 1:
            raise ValueError("--syncer-disk-gib must be >= 1")
        resources["disk_size"] = int(args.syncer_disk_gib)
    if getattr(args, "syncer_disk_tier", None) is not None:
        resources["disk_tier"] = args.syncer_disk_tier
    if getattr(args, "syncer_instance_type", None):
        resources["instance_type"] = args.syncer_instance_type
    return resources


def rl_full_parameter_async(args) -> bool:
    """The full-parameter preset runs asynchronous sharded rounds, not
    the strict policy sweep (``--rl-sync-full-parameter-rounds async``)."""
    return rl_dense_sweep(args) and getattr(args, "rl_sync_full_parameter_rounds", "sweep") == "async"


def rl_sao_streaming(args) -> bool:
    return (getattr(args, "training_mode", "sft") == "rl"
            and getattr(args, "rl_sync_preset", None) == SAO_STREAMING_SYNC_PRESET)


def rl_full_parameter_final_cut(args) -> str:
    """What the islands of a full-parameter run take from the final cut
    (``--rl-sync-final-cut``; RoleStreamConfig.final_cut).

    "ack": the version manifest only. An island ACKs once its pushes have
    drained; the final parameters stay in the syncer's checkpoint, so no
    island downloads the f32 model (about 4 bytes per parameter per island).
    "download": every f32 fragment, applied to the trainer before the ACK.
    "auto" (default) is "ack" for asynchronous rounds in ``--rl-sync-mode
    async`` unless islands evaluate the policy (``--rl-eval-interval``: the
    final eval and the eval exports need the final parameters on the
    island); "download" for the strict sweep and in ``--rl-sync-mode
    strict`` (the control keeps its commands). Other presets keep their
    final cut ("download")."""
    if not rl_dense_sweep(args):
        return "download"
    choice = getattr(args, "rl_sync_final_cut", "auto") or "auto"
    if choice != "auto":
        return choice
    if (not rl_full_parameter_async(args)
            or getattr(args, "rl_sync_mode_effective", "strict") != "async"
            or getattr(args, "rl_eval_interval", None) is not None):
        return "download"
    return "ack"


def _syncer_profile_binding(args) -> str:
    """Full-parameter presets bind every HELLO to the syncer's semantic profile.

    full-parameter adds strict P-fragment policy sweeps (asynchronous rounds,
    add none); sao-streaming-full adds the frozen contract's timeouts and
    the publishable final checkpoint."""
    if rl_full_parameter_async(args):
        return " --require-profile-binding"
    if rl_dense_sweep(args):
        async_checkpoint = " --async-checkpoint" if getattr(args, "rl_sync_async_checkpoint", False) else ""
        return f" --policy-sweep-fragments {args.fragments} --require-profile-binding{async_checkpoint}"
    if rl_sao_streaming(args):
        profile = args.rl_sao_manifest.profile
        return (f" --quorum-timeout-s {profile.quorum_timeout_s}"
                f" --final-ack-timeout-s {profile.final_ack_timeout_s}"
                " --mark-final-checkpoint --require-profile-binding")
    return ""


def rl_syncer_profile(args, num_learners: int):
    """The semantic profile of :func:`_rl_role_syncer_command` for a
    full-parameter preset, as the Rust syncer hashes it (yeto.syncer_profile).
    Islands send its sha256 in HELLO (``--syncer-profile-sha256``,
    the SAO runtime contracts carry the same hash)."""
    from ..syncer_profile import SYNCER_SEMANTIC_PROFILE_SCHEMA, SyncerSemanticProfile

    if rl_dense_sweep(args):
        quorum_timeout = _rl_quorum_timeout_s(args) or SYNCER_DEFAULT_QUORUM_TIMEOUT_S
        final_ack_timeout = _rl_final_ack_timeout_s(args) or quorum_timeout
        sweep_fragments = None if rl_full_parameter_async(args) else args.fragments
        mark_final = False
    elif rl_sao_streaming(args):
        frozen = args.rl_sao_manifest.profile
        quorum_timeout, final_ack_timeout = frozen.quorum_timeout_s, frozen.final_ack_timeout_s
        sweep_fragments, mark_final = None, True
    else:
        raise ValueError("only full-parameter syncers are bound to a semantic profile")
    period = outer_delayed_nesterov_period(args)
    return SyncerSemanticProfile.from_mapping({
        **({"outer_delayed_nesterov_period": period} if period else {}),
        **({"expert_token_weights": True} if _rl_expert_token_weights(args) else {}),
        **({"final_cut_manifest_only": True} if rl_full_parameter_final_cut(args) == "ack" else {}),
        **({"grace_min_ms": _grace_floor(args)[0]} if _grace_floor(args)[0] else {}),
        **({"grace_arrival_quantile": _grace_floor(args)[1]} if _grace_floor(args)[1] else {}),
        **({"terminal_grace_ms": _terminal_grace_ms(args)} if _terminal_grace_ms(args) else {}),
        **({"checkpoint_at_steps": list(_syncer_checkpoint_at_steps(args))}
           if _syncer_checkpoint_at_steps(args) else {}),
        "schema": SYNCER_SEMANTIC_PROFILE_SCHEMA,
        "learners": num_learners,
        "quorum": args.quorum,
        "grace_ms": args.grace_ms,
        "grace_gamma": args.grace_gamma,
        "grace_tau": args.grace_tau,
        "pipeline": args.pipeline,
        "min_round_interval_ms": 0,
        "sync_interval_steps": args.sync_interval_steps,
        "delta_correction": args.delta_correction,
        "quorum_timeout_s": quorum_timeout,
        "final_ack_timeout_s": final_ack_timeout,
        "total_steps": args.rl_total_fragment_steps,
        "policy_sweep_fragments": sweep_fragments,
        "outer_lr": args.outer_lr,
        "outer_momentum": args.outer_momentum,
        "checkpoint_enabled": True,
        "checkpoint_every": _syncer_checkpoint_every(args),
        "resume": False,  # not hashed (v2): fresh start and restart agree
        "mark_final_checkpoint": mark_final,
        "learner_budget_steps": None,
        "max_base_lag": _rl_max_base_lag(args),
        "learner_weight": _rl_learner_weight(args),
        "require_profile_binding": True,
    })


# Membership options (--rl-sync-*): they put the RL islands in a pool with
# dynamic fragment-round syncer membership (leases and re-JOIN, capacity
# quorum, soft deadline, carry discount, admitted island ids, final grace
# window). None set = fixed roster.
_ISLAND_POOL_PARAMS = rl_option_pairs(
    "rl_sync_quorum_theta", "rl_sync_carry_gamma", "rl_sync_soft_deadline_s", "rl_sync_q_min",
    "rl_sync_island_lease_s", "rl_sync_max_learners", "rl_sync_final_grace_s",
    "rl_sync_stale_lag_ceiling", "rl_sync_stale_lag_half_life",
    layer=CLI,
)

ELASTIC_DEBUG_DELAY_ENV = "YETO_RL_ELASTIC_DEBUG_DELAY"


def elastic_debug_delay_env(args) -> dict[str, str]:
    """0.25 test switch: islands delay each delta push (soft deadline / carried_over
    on real hardware). Island pool only; {} by default."""
    spec = getattr(args, "rl_elastic_debug_delay_s", None)
    if not spec:
        return {}
    if not island_pool(args):
        raise ValueError("--rl-elastic-debug-delay-s needs island pool options (e.g. --rl-sync-island-lease-s)")
    from ..rl.pool_client import parse_elastic_debug_delay

    parse_elastic_debug_delay(spec)
    return {ELASTIC_DEBUG_DELAY_ENV: str(spec)}


ELASTIC_DEBUG_PAUSE_ENV = "YETO_RL_ELASTIC_DEBUG_PAUSE"


def elastic_debug_pause_env(args) -> dict[str, str]:
    """Test switch: the given island's link to the syncer goes silent (no heartbeat,
    sends/receives held) for S seconds after base AFTER_V; the process keeps running.
    Used to exercise lease expiry -> "rejoin required" -> automatic re-JOIN on real
    hardware. Island pool only; {} by default."""
    spec = getattr(args, "rl_elastic_debug_pause", None)
    if not spec:
        return {}
    if not island_pool(args):
        raise ValueError("--rl-elastic-debug-pause needs island pool options (e.g. --rl-sync-island-lease-s)")
    from ..rl.pool_client import parse_elastic_debug_pause

    parse_elastic_debug_pause(spec)
    return {ELASTIC_DEBUG_PAUSE_ENV: str(spec)}


DEFAULT_ISLAND_LEASE_S = 150.0  # passed to the syncer and to every island (heartbeat every lease/3)


def island_lease_s(args) -> float:
    value = getattr(args, "rl_sync_island_lease_s", None)
    value = DEFAULT_ISLAND_LEASE_S if value is None else float(value)
    if not value > 0:
        raise ValueError("--rl-sync-island-lease-s must be > 0")
    return value


def island_syncer_epoch(args) -> int:
    value = getattr(args, "rl_syncer_epoch", None)
    value = 0 if value is None else int(value)
    if value < 0:
        raise ValueError("--rl-syncer-epoch must be >= 0")
    return value


def syncer_status_reader(*, local_tape: str | None = None, ssh_host: str | None = None):
    """0.17: a zero-argument reader of the syncer's island-pool status.json (next to
    its --event-tape): a local file on a head node, else ``ssh <syncer cluster> cat``.
    Returns the parsed snapshot, or None when absent / not the status schema."""
    from ..rl.engine.island_status import read_syncer_status, STATUS_SCHEMA

    if local_tape is not None:
        return lambda: read_syncer_status(os.path.expanduser(local_tape))
    if not ssh_host:
        raise ValueError("syncer_status_reader: no syncer to read status.json from (neither a local event "
                         "tape on a head node nor the syncer cluster to ssh to)")

    remote = RL_SYNCER_EVENT_TAPE.rsplit("/", 1)[0] + "/status.json"

    def read() -> dict | None:
        try:
            out = subprocess.run(["ssh", "-o", "BatchMode=yes", ssh_host, f"cat {remote}"],
                                 capture_output=True, text=True, timeout=30)
            raw = json.loads(out.stdout) if out.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return None
        return raw if isinstance(raw, dict) and raw.get("schema") == STATUS_SCHEMA else None
    return read


def resolve_island_syncer_epoch(args, read_status, *, timeout_s: float = 120.0,
                                poll_s: float = 2.0, sleep=time.sleep, clock=time.monotonic) -> int:
    """0.17: an island pool without an explicit --rl-syncer-epoch takes the term the
    running syncer reports in status.json (and records it on ``args`` so every
    island command carries it). Unreadable within ``timeout_s``: keep 0 with a
    warning. A fixed roster, or an explicit value: unchanged, nothing is read."""
    if not island_pool(args) or getattr(args, "rl_syncer_epoch", None) is not None:
        return island_syncer_epoch(args)
    deadline = clock() + timeout_s
    while True:
        status = read_status()
        epoch = status.get("syncer_epoch") if status else None
        if isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0:
            args.rl_syncer_epoch = epoch
            print(f"[launcher] syncer_epoch {epoch} read from the syncer's status.json")
            return epoch
        if clock() >= deadline:
            print("[launcher] WARN: could not read syncer_epoch from the syncer's status.json "
                  f"within {timeout_s:.0f}s; islands JOIN with syncer_epoch 0")
            return 0
        sleep(poll_s)


def island_pool(args) -> bool:
    """True when any island pool option is set: the RL islands then join the
    syncer's dynamic membership (leases and re-JOIN, capacity quorum, soft
    deadline, carry discount, final grace); otherwise the roster is fixed."""
    return any(getattr(args, name, None) is not None for name, _ in _ISLAND_POOL_PARAMS)


ISLAND_HMAC_KEY_ENV = "YETO_ISLAND_HMAC_KEY"


# Per-run mTLS transport settings (--syncer-tls plain|mtls, default plain).
SYNCER_TLS_ENV = "YETO_SYNCER_TLS"
SYNCER_TLS_MODES = ("plain", "mtls")
SYNCER_TLS_DIR = "~/yeto-tls"

# Zero-inbound outbound reverse-registration transport settings
# (--syncer-transport direct|outbound-fabric, default direct).
SYNCER_TRANSPORT_ENV = "YETO_SYNCER_TRANSPORT"
SYNCER_TRANSPORTS = ("direct", "outbound-fabric")
SYNCER_OUTBOUND_GATEWAY_ENV = "YETO_SYNCER_OUTBOUND_GATEWAY"
SYNCER_OUTBOUND_GATEWAY_ADMIN_ENV = "YETO_SYNCER_OUTBOUND_GATEWAY_ADMIN"
SYNCER_OUTBOUND_SERVICE_ENV = "YETO_SYNCER_OUTBOUND_SERVICE"
SYNCER_OUTBOUND_SERVER_NAME_ENV = "YETO_SYNCER_OUTBOUND_SERVER_NAME"
SYNCER_OUTBOUND_NODE_ID_ENV = "YETO_SYNCER_OUTBOUND_NODE_ID"
DEFAULT_SYNCER_OUTBOUND_SERVICE = "syncer"
DEFAULT_SYNCER_OUTBOUND_SERVER_NAME = "localhost"

_TLS_RUN_ID_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_OUTBOUND_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_RUN_TLS_BUNDLES_LOCK = threading.Lock()
_RUN_TLS_BUNDLES: dict[str, "SyncerTlsBundle"] = {}


def syncer_transport(args) -> str:
    """Resolve ``--syncer-transport direct|outbound-fabric`` (or ``YETO_SYNCER_TRANSPORT``).

    Defaults to ``'direct'`` so legacy inbound syncer behavior stays byte-for-byte unchanged.
    """
    raw = getattr(args, "syncer_transport", None)
    if raw is None:
        raw = os.environ.get(SYNCER_TRANSPORT_ENV, "direct")
    mode = str(raw).strip().lower() or "direct"
    if mode not in SYNCER_TRANSPORTS:
        raise ValueError(f"--syncer-transport must be one of {SYNCER_TRANSPORTS}, got {raw!r}")
    return mode


def syncer_outbound_fabric_enabled(args) -> bool:
    """True when the syncer runs with zero inbound ports via outbound ``yeto-fabric``."""
    return syncer_transport(args) == "outbound-fabric"


def _explicit_outbound_attr(args, attr: str, env_name: str) -> str | None:
    raw = getattr(args, attr, None)
    if raw is None:
        raw = os.environ.get(env_name)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _validate_outbound_segment(flag: str, value: str) -> str:
    if not _OUTBOUND_SEGMENT_RE.fullmatch(value):
        raise ValueError(
            f"{flag} must match {_OUTBOUND_SEGMENT_RE.pattern}, got {value!r}"
        )
    return value


def syncer_outbound_gateway(args) -> str | None:
    """Resolve ``--syncer-outbound-gateway <host:port>`` for ``outbound-fabric`` mode."""
    gw = _explicit_outbound_attr(args, "syncer_outbound_gateway", SYNCER_OUTBOUND_GATEWAY_ENV)
    if not syncer_outbound_fabric_enabled(args):
        if gw is not None:
            raise ValueError(
                "--syncer-outbound-gateway requires --syncer-transport outbound-fabric"
            )
        return None
    if gw is None:
        raise ValueError(
            "--syncer-transport outbound-fabric requires --syncer-outbound-gateway <host:port> "
            f"(or {SYNCER_OUTBOUND_GATEWAY_ENV})"
        )
    host, sep, port_str = gw.rpartition(":")
    if not sep or not host.strip() or not port_str.isdigit() or not (1 <= int(port_str) <= 65535):
        raise ValueError(
            f"--syncer-outbound-gateway must be host:port with port in 1..65535, got {gw!r}"
        )
    return gw


def syncer_outbound_gateway_admin_url(args) -> str | None:
    """Resolve the read-only ``yeto-fabric gateway`` admin HTTP base URL (for ``/healthz`` / ``/nodes``)."""
    raw = _explicit_outbound_attr(
        args, "syncer_outbound_gateway_admin", SYNCER_OUTBOUND_GATEWAY_ADMIN_ENV
    )
    if raw is None:
        return None
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def syncer_outbound_service(args, *, role: str | None = None, shard_index: int = 0) -> str:
    """Service name registered on the ``yeto-fabric gateway`` for one syncer process."""
    custom = _explicit_outbound_attr(args, "syncer_outbound_service", SYNCER_OUTBOUND_SERVICE_ENV)
    if custom is not None:
        _validate_outbound_segment("--syncer-outbound-service", custom)
        base = f"{custom}-{role}" if role and role != "actor" else custom
    elif role:
        base = f"syncer-{role}"
    else:
        base = DEFAULT_SYNCER_OUTBOUND_SERVICE
    name = f"{base}-shard{shard_index}" if shard_index > 0 else base
    return _validate_outbound_segment("--syncer-outbound-service", name)


def syncer_outbound_expected_services(args) -> list[str]:
    """Every ``yeto-fabric`` service name this run's syncer process(es) will register."""
    if getattr(args, "training_mode", "sft") == "rl":
        services: list[str] = []
        for syncer in rl_role_syncers(args):
            shards = role_syncer_shards(args, syncer)
            for index in range(len(shards)):
                services.append(syncer_outbound_service(args, role=syncer.role, shard_index=index))
        return services
    return [
        syncer_outbound_service(args, role=None, shard_index=index)
        for index in range(syncer_shard_count(args))
    ]


def syncer_outbound_node_id(args, *, role: str = "actor") -> str:
    """Node identifier registered on the ``yeto-fabric gateway`` (matches syncer URI SAN id)."""
    custom = _explicit_outbound_attr(args, "syncer_outbound_node_id", SYNCER_OUTBOUND_NODE_ID_ENV)
    if custom is not None:
        return _validate_outbound_segment("--syncer-outbound-node-id", custom)
    return _validate_outbound_segment("--syncer-outbound-node-id", role)


def syncer_outbound_server_name(args) -> str:
    """TLS SNI server name verified against the ``yeto-fabric gateway`` certificate."""
    custom = _explicit_outbound_attr(
        args, "syncer_outbound_server_name", SYNCER_OUTBOUND_SERVER_NAME_ENV
    )
    return custom if custom is not None else DEFAULT_SYNCER_OUTBOUND_SERVER_NAME


def syncer_tls_mode(args) -> str:
    """Resolve ``--syncer-tls plain|mtls`` (or ``YETO_SYNCER_TLS``); defaults to ``'plain'``.

    When ``--syncer-transport outbound-fabric`` is active, mTLS is mandatory:
    an unset ``--syncer-tls`` resolves to ``'mtls'`` and an explicit ``'plain'``
    is refused.
    """
    outbound = syncer_outbound_fabric_enabled(args)
    raw = getattr(args, "syncer_tls", None)
    if raw is None:
        env_raw = os.environ.get(SYNCER_TLS_ENV)
        if env_raw is not None and env_raw.strip():
            raw = env_raw
    if raw is None:
        return "mtls" if outbound else "plain"
    mode = str(raw).strip().lower() or ("mtls" if outbound else "plain")
    if mode not in SYNCER_TLS_MODES:
        raise ValueError(f"--syncer-tls must be one of {SYNCER_TLS_MODES}, got {raw!r}")
    if outbound and mode != "mtls":
        raise ValueError(
            "--syncer-transport outbound-fabric requires mTLS (--syncer-tls mtls); "
            f"got --syncer-tls {mode!r}"
        )
    return mode


def syncer_tls_enabled(args) -> bool:
    """True when the syncer and clients use TLS 1.3 mutual authentication."""
    return syncer_tls_mode(args) == "mtls"


def syncer_tls_run_id(args) -> str:
    """Canonical per-run identifier bound into mTLS URI SANs."""
    raw = getattr(args, "syncer_tls_run_id", None) or getattr(args, "cluster_prefix", None) or "yeto"
    clean = _TLS_RUN_ID_SANITIZE_RE.sub("-", str(raw).strip()).strip("-")
    return (clean or "yeto")[:128]


def syncer_tls_dir(args) -> str:
    """Private directory (mode 0700) where syncer mTLS PEM files are materialized."""
    custom = getattr(args, "syncer_tls_dir", None)
    return str(custom) if custom else SYNCER_TLS_DIR


def encode_tls_material_secret_envs(material) -> dict[str, str]:
    """Encode a ``TlsMaterial`` leaf bundle as single-line base64 secret env vars.

    Never includes the CA private key; callers must route this mapping through
    secret channels (SkyPilot ``secrets=`` or Modal ``modal.Secret``).
    """
    return {
        SYNCER_TLS_CA_PEM_B64_ENV: base64.b64encode(material.ca_cert_pem).decode("ascii"),
        SYNCER_TLS_CERT_PEM_B64_ENV: base64.b64encode(material.cert_pem).decode("ascii"),
        SYNCER_TLS_KEY_PEM_B64_ENV: base64.b64encode(material.key_pem).decode("ascii"),
    }


class SyncerTlsBundle:
    """Controller-held ephemeral per-run PKI bundle for ``--syncer-tls mtls``.

    The root CA private key stays strictly in controller memory; only short-lived
    leaf certificates (plus the public CA certificate) are issued to syncers,
    learners, subscribers, and controller probes.
    """

    def __init__(self, run_id: str) -> None:
        from ..tls_pki import RunCa, default_syncer_server_name

        self.run_id = run_id
        self.server_name = default_syncer_server_name(run_id)
        self._ca = RunCa.create(run_id)
        self._lock = threading.Lock()
        self._leaves: dict[tuple[str, str], object] = {}

    def __repr__(self) -> str:
        return (
            f"SyncerTlsBundle(run_id={self.run_id!r}, server_name={self.server_name!r}, "
            f"ca_sha256={self._ca.ca_sha256[:16]!r}, key_redacted=True)"
        )

    def to_redacted_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "server_name": self.server_name,
            "ca_sha256": self._ca.ca_sha256,
            "key_redacted": True,
        }

    def leaf(
        self,
        role: str,
        member_id: str | int,
        *,
        dns_names: tuple[str, ...] = (),
        ip_addresses: tuple[str, ...] = (),
    ):
        key = (str(role), str(member_id))
        with self._lock:
            existing = self._leaves.get(key)
            if existing is not None and not dns_names and not ip_addresses:
                return existing
            material = self._ca.issue_leaf(
                role,
                member_id,
                dns_names=dns_names,
                ip_addresses=ip_addresses,
            )
            self._leaves[key] = material
            return material

    def syncer_material(
        self,
        role: str = "actor",
        *,
        dns_names: tuple[str, ...] = (),
        ip_addresses: tuple[str, ...] = (),
    ):
        return self.leaf("syncer", role, dns_names=dns_names, ip_addresses=ip_addresses)

    def controller_material(self, member_id: str = "launcher"):
        return self.leaf("controller", member_id)

    def gateway_material(
        self,
        gw_id: str = "gw-0",
        *,
        dns_names: tuple[str, ...] = (),
        ip_addresses: tuple[str, ...] = (),
    ):
        return self.leaf("fabric-gateway", gw_id, dns_names=dns_names, ip_addresses=ip_addresses)

    def learner_material(self, learner_id: int):
        return self.leaf("learner", int(learner_id))

    def subscriber_material(self, subscriber_id: int):
        return self.leaf("subscriber", int(subscriber_id))

    def controller_tls_config(self, member_id: str = "launcher") -> SyncerTlsConfig:
        return SyncerTlsConfig.from_material(
            self.controller_material(member_id),
            server_name=self.server_name,
        )


def get_or_create_syncer_tls_bundle(args) -> SyncerTlsBundle:
    """Return the controller's in-memory per-run mTLS bundle for ``args``."""
    run_id = syncer_tls_run_id(args)
    with _RUN_TLS_BUNDLES_LOCK:
        bundle = _RUN_TLS_BUNDLES.get(run_id)
        if bundle is None:
            bundle = SyncerTlsBundle(run_id)
            _RUN_TLS_BUNDLES[run_id] = bundle
        return bundle


def clear_syncer_tls_bundles(run_id: str | None = None) -> None:
    """Drop cached per-run mTLS bundles (all, or one ``run_id``); used by tests."""
    with _RUN_TLS_BUNDLES_LOCK:
        if run_id is None:
            _RUN_TLS_BUNDLES.clear()
        else:
            _RUN_TLS_BUNDLES.pop(run_id, None)


def syncer_tls_secrets(args, *, role: str = "actor") -> dict[str, str]:
    """Secret env dict carrying the syncer's leaf cert/key and CA cert (``{}`` in plain mode)."""
    if not syncer_tls_enabled(args):
        return {}
    bundle = get_or_create_syncer_tls_bundle(args)
    member_id = syncer_outbound_node_id(args, role=role) if syncer_outbound_fabric_enabled(args) else role
    return encode_tls_material_secret_envs(bundle.syncer_material(role=member_id))


def syncer_tls_client_secrets(
    args,
    *,
    role: str = "learner",
    member_id: str | int = 0,
) -> dict[str, str]:
    """Secret env dict carrying a client leaf cert/key and CA cert (``{}`` in plain mode).

    In ``outbound-fabric`` mode, outer TLS 1.3 mTLS terminates on the ``yeto-fabric``
    reverse tunnel and inner mux streams carry the syncer protocol directly, so
    islands do not receive inner-TLS client certs.
    """
    if not syncer_tls_enabled(args) or syncer_outbound_fabric_enabled(args):
        return {}
    bundle = get_or_create_syncer_tls_bundle(args)
    return encode_tls_material_secret_envs(bundle.leaf(role, member_id))


def syncer_tls_client_envs(args) -> dict[str, str]:
    """Non-secret mTLS routing env vars for syncer clients (``{}`` in plain/outbound-fabric mode)."""
    if not syncer_tls_enabled(args) or syncer_outbound_fabric_enabled(args):
        return {}
    from ..tls_pki import default_syncer_server_name

    return {
        SYNCER_TLS_ENV: "mtls",
        SYNCER_TLS_SERVER_NAME_ENV: default_syncer_server_name(syncer_tls_run_id(args)),
    }


def syncer_tls_probe_config(args) -> SyncerTlsConfig | None:
    """Build the controller's mTLS ``SyncerTlsConfig`` for readiness probing, or None in plain mode."""
    if not syncer_tls_enabled(args):
        return None
    env_cfg = syncer_tls_config_from_env()
    if env_cfg is not None:
        return env_cfg
    bundle = get_or_create_syncer_tls_bundle(args)
    return bundle.controller_tls_config()


def materialize_syncer_tls_files(
    args,
    directory: str | os.PathLike[str],
    *,
    env: dict[str, str] | None = None,
    role: str = "actor",
):
    """Write ``ca.crt``, ``syncer.crt``, and ``syncer.key`` atomically with mode 0600.

    Returns ``None`` in plain mode. When ``env`` (or ``os.environ``) carries
    ``YETO_SYNCER_TLS_*_PEM_B64`` secret envs, those PEMs are written directly;
    otherwise the leaf material is issued from the controller's per-run bundle.
    """
    if not syncer_tls_enabled(args):
        return None
    from ..tls_pki import PeerIdentity, WrittenTlsFiles, write_secret_file

    target_dir = Path(os.path.expanduser(str(directory)))
    source_env = os.environ if env is None else env
    ca_b64 = (source_env.get(SYNCER_TLS_CA_PEM_B64_ENV) or "").strip()
    cert_b64 = (source_env.get(SYNCER_TLS_CERT_PEM_B64_ENV) or "").strip()
    key_b64 = (source_env.get(SYNCER_TLS_KEY_PEM_B64_ENV) or "").strip()
    member_id = syncer_outbound_node_id(args, role=role) if syncer_outbound_fabric_enabled(args) else role
    if ca_b64 and cert_b64 and key_b64:
        ca_pem = base64.b64decode(ca_b64.encode("ascii"), validate=True)
        cert_pem = base64.b64decode(cert_b64.encode("ascii"), validate=True)
        key_pem = base64.b64decode(key_b64.encode("ascii"), validate=True)
        ca_path = write_secret_file(target_dir / "ca.crt", ca_pem, mode=0o600)
        cert_path = write_secret_file(target_dir / "syncer.crt", cert_pem, mode=0o600)
        key_path = write_secret_file(target_dir / "syncer.key", key_pem, mode=0o600)
        return WrittenTlsFiles(
            ca_path=ca_path,
            cert_path=cert_path,
            key_path=key_path,
            identity=PeerIdentity(run_id=syncer_tls_run_id(args), role="syncer", member_id=member_id),
        )
    bundle = get_or_create_syncer_tls_bundle(args)
    material = bundle.syncer_material(role=member_id)
    return material.write_files(
        target_dir,
        ca_filename="ca.crt",
        cert_filename="syncer.crt",
        key_filename="syncer.key",
    )


def _syncer_tls_flags(args) -> str:
    """Syncer CLI mTLS flags (paths + run_id only, never secret material); '' in plain mode."""
    if not syncer_tls_enabled(args):
        return ""
    tls_dir = syncer_tls_dir(args).rstrip("/")
    run_id = syncer_tls_run_id(args)
    return (
        " --tls-mode mtls"
        f" --tls-ca {tls_dir}/ca.crt"
        f" --tls-cert {tls_dir}/syncer.crt"
        f" --tls-key {tls_dir}/syncer.key"
        f" --tls-run-id {shlex.quote(run_id)}"
    )


def _syncer_outbound_flags(args, *, role: str | None = None, shard_index: int = 0) -> str:
    """Syncer CLI outbound-fabric reverse-registration flags; '' in direct mode."""
    gateway = syncer_outbound_gateway(args)
    if gateway is None:
        return ""
    # Enforce mTLS before emitting outbound flags (rejects explicit --syncer-tls plain).
    syncer_tls_mode(args)
    service = syncer_outbound_service(args, role=role, shard_index=shard_index)
    flags = (
        f" --outbound-gateway {shlex.quote(gateway)}"
        f" --outbound-service {shlex.quote(service)}"
        " --no-inbound-listener"
    )
    explicit_node = _explicit_outbound_attr(args, "syncer_outbound_node_id", SYNCER_OUTBOUND_NODE_ID_ENV)
    if explicit_node is not None:
        _validate_outbound_segment("--syncer-outbound-node-id", explicit_node)
        flags += f" --outbound-node-id {shlex.quote(explicit_node)}"
    explicit_sni = _explicit_outbound_attr(
        args, "syncer_outbound_server_name", SYNCER_OUTBOUND_SERVER_NAME_ENV
    )
    if explicit_sni is not None:
        flags += f" --outbound-server-name {shlex.quote(explicit_sni)}"
    return flags


def _syncer_tls_materialize_prefix(args) -> str:
    """Shell prefix that writes secret-env mTLS PEMs to 0600 files and unsets the secret envs.

    If files are already materialized on disk (e.g. by ``LocalSyncer``) and the
    secret env vars are absent, verifies the files exist without failing.
    Returns '' when ``--syncer-tls plain``.
    """
    if not syncer_tls_enabled(args):
        return ""
    tls_dir = syncer_tls_dir(args).rstrip("/")
    script = (
        "import base64, os, pathlib\n"
        f"d = pathlib.Path(os.path.expanduser({tls_dir!r}))\n"
        f"envs = ({SYNCER_TLS_CA_PEM_B64_ENV!r}, {SYNCER_TLS_CERT_PEM_B64_ENV!r}, {SYNCER_TLS_KEY_PEM_B64_ENV!r})\n"
        "files = ('ca.crt', 'syncer.crt', 'syncer.key')\n"
        "present = [bool(os.environ.get(e)) for e in envs]\n"
        "if any(present):\n"
        "    assert all(present), 'incomplete syncer mTLS secret env vars'\n"
        "    d.mkdir(parents=True, mode=0o700, exist_ok=True)\n"
        "    os.chmod(d, 0o700)\n"
        "    for f, e in zip(files, envs):\n"
        "        tmp = d / ('.' + f + '.tmp')\n"
        "        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
        "        try:\n"
        "            os.write(fd, base64.b64decode(os.environ[e].encode('ascii')))\n"
        "        finally:\n"
        "            os.close(fd)\n"
        "        os.chmod(tmp, 0o600)\n"
        "        os.replace(tmp, d / f)\n"
        "else:\n"
        "    missing = [str(d / f) for f in files if not (d / f).is_file()]\n"
        "    assert not missing, 'missing syncer mTLS files: ' + ', '.join(missing)\n"
    )
    return (
        f"python3 -c {shlex.quote(script)} && "
        f"unset {SYNCER_TLS_CA_PEM_B64_ENV} {SYNCER_TLS_CERT_PEM_B64_ENV} {SYNCER_TLS_KEY_PEM_B64_ENV} && "
    )


def island_hmac_secret(args) -> dict[str, str]:
    """RL runs: ``{YETO_ISLAND_HMAC_KEY: key}``, to be shipped as a secret (sky
    ``secrets=``, Modal ``cfg.envs`` which becomes a ``modal.Secret``) -- never
    spliced into a command line, log or process list.

    secret-handling-hardening: the syncer requires the key (HELLO HMAC).
    Without one in the environment the launcher generates a random per-run key
    once and keeps it in ``os.environ`` so the syncer task, the head job and
    every island receive the same value. SFT: ``{}`` (its
    syncer runs with --allow-unauthenticated-islands, see design.md)."""
    if getattr(args, "training_mode", "sft") != "rl":
        return {}
    key = os.environ.get(ISLAND_HMAC_KEY_ENV, "")
    if not key:
        import secrets as _secrets

        key = os.environ[ISLAND_HMAC_KEY_ENV] = _secrets.token_hex(32)
    return {ISLAND_HMAC_KEY_ENV: key}


def _syncer_island_hmac_export(args) -> str:
    """RL: fail fast in the syncer's shell when the secret did not reach it.
    The value itself arrives as a secret env (island_hmac_secret) and the
    syncer reads the env var. "" for SFT."""
    if not island_hmac_secret(args):
        return ""
    return f': "${{{ISLAND_HMAC_KEY_ENV}:?island HMAC key secret missing}}" && '


def _syncer_expected_contract(args) -> str:
    """secret-handling-hardening: the head pins the island contract
    (--rl-island-contract-sha256) instead of letting the first island decide."""
    pinned = getattr(args, "rl_island_contract_sha256", None)
    out = f" --expected-island-contract {pinned}" if pinned else ""
    # hetero-1114: compat_group is provenance at HELLO only under --rl-identity relaxed
    return out + (" --relaxed-identity" if getattr(args, "rl_identity", "strict") == "relaxed" else "")


def _syncer_island_pool(args) -> str:
    """Syncer membership flags of an island pool; "" for a fixed roster, so
    that command line is byte-for-byte the previous one. Each option maps to
    the syncer flag of the same name; unset options keep the syncer default."""
    if not island_pool(args):
        if getattr(args, "rl_syncer_epoch", None) is not None and not getattr(args, "rl_peer_recovery", False):
            raise ValueError("--rl-syncer-epoch needs island pool options (e.g. --rl-sync-island-lease-s)")
        return ""
    theta = getattr(args, "rl_sync_quorum_theta", None)
    gamma = getattr(args, "rl_sync_carry_gamma", None)
    soft = getattr(args, "rl_sync_soft_deadline_s", None)
    q_min = getattr(args, "rl_sync_q_min", None)
    max_learners = getattr(args, "rl_sync_max_learners", None)
    if theta is not None and not 0.0 < float(theta) <= 1.0:
        raise ValueError("--rl-sync-quorum-theta must be in (0, 1]")
    if gamma is not None and not 0.0 < float(gamma) <= 1.0:
        raise ValueError("--rl-sync-carry-gamma must be in (0, 1]")
    if q_min is not None and int(q_min) < 1:
        raise ValueError("--rl-sync-q-min must be >= 1")
    if soft is not None and (float(soft) != int(soft) or int(soft) <= 0):
        raise ValueError("--rl-sync-soft-deadline-s must be positive whole seconds")
    if max_learners is not None and int(max_learners) < 1:
        raise ValueError("--rl-sync-max-learners must be >= 1")
    flags = ""
    if theta is not None:
        flags += f" --quorum-theta {float(theta)!r}"
    if q_min is not None:
        flags += f" --q-min {int(q_min)}"
    if gamma is not None:
        flags += f" --carry-gamma {float(gamma)!r}"
    if soft is not None:
        flags += f" --soft-deadline-s {int(soft)}"
    flags += f" --island-lease-s {island_lease_s(args)!r}"
    if max_learners is not None:
        flags += f" --max-learners {int(max_learners)}"
    flags += f" --syncer-epoch {island_syncer_epoch(args)}"
    grace = _final_grace_s(args)
    if grace is not None:
        flags += f" --final-grace-s {grace}"
    return flags + _syncer_stale_lag(args)


def check_stale_lag(args) -> None:
    """Validate the soft lag window options (A29); called while the RL args are
    prepared, so a bad pair fails before any launch work. No-op when unset."""
    ceiling = getattr(args, "rl_sync_stale_lag_ceiling", None)
    half_life = getattr(args, "rl_sync_stale_lag_half_life", None)
    if ceiling is None and half_life is None:
        return
    if ceiling is None or half_life is None:
        raise ValueError("--rl-sync-stale-lag-ceiling and --rl-sync-stale-lag-half-life go together")
    lag = int(getattr(args, "rl_sync_max_base_lag", 0) or 0)
    if lag <= 0 or int(ceiling) <= lag:
        raise ValueError("--rl-sync-stale-lag-ceiling must exceed a positive --rl-sync-max-base-lag")
    if not float(half_life) > 0.0 or float(half_life) == float("inf"):
        raise ValueError("--rl-sync-stale-lag-half-life must be a positive number of rounds")
    # Mirrors the syncer's MAX_STALE_LAG_HALVINGS: past it the weight underflows to 0.
    if (int(ceiling) - lag) / float(half_life) > 1000.0:
        raise ValueError("--rl-sync-stale-lag-half-life is too short for the ceiling: "
                         "more than 1000 halvings would underflow the merge weight")


def _syncer_stale_lag(args) -> str:
    """A29: the soft lag window (the two rl_sync_stale_lag options, in rounds) as syncer flags
    (versions, like --max-base-lag); "" when off, so the command is unchanged."""
    ceiling = getattr(args, "rl_sync_stale_lag_ceiling", None)
    half_life = getattr(args, "rl_sync_stale_lag_half_life", None)
    if ceiling is None and half_life is None:
        return ""
    check_stale_lag(args)
    fragments = max(int(getattr(args, "fragments", 1)), 1)
    return (f" --stale-lag-ceiling {int(ceiling) * fragments}"
            f" --stale-lag-half-life {float(half_life) * fragments!r}")


def peer_recovery_syncer_flags(args) -> str:
    """``--rl-peer-recovery``: the role syncer's epoch and recovery
    options (checked by ``launch.peer_recovery``); "" when recovery is off."""
    if not getattr(args, "rl_peer_recovery", False):
        return ""
    # An island pool already passes the epoch with its membership flags.
    flags = "" if island_pool(args) else f" --syncer-epoch {island_syncer_epoch(args)}"
    for dest, flag in (("rl_recovery_bound_steps", "--recovery-bound-steps"),
                       ("rl_recovery_max_donor_tries", "--recovery-max-donor-tries"),
                       ("rl_recovery_donor_timeout_s", "--recovery-donor-timeout-s")):
        value = getattr(args, dest, None)
        if value is not None:
            flags += f" {flag} {int(value)}"
    return flags



def _final_grace_s(args) -> int | None:
    """0.26: the syncer's final grace window (whole seconds); default the soft deadline."""
    value = getattr(args, "rl_sync_final_grace_s", None)
    if value is None:
        value = getattr(args, "rl_sync_soft_deadline_s", None)
    if value is None:
        return None
    if int(value) < 0:
        raise ValueError("--rl-sync-final-grace-s must be >= 0")
    return int(value)


def _rl_max_base_lag(args) -> int:
    """The syncer's --max-base-lag for --rl-sync-max-base-lag (checked by rl_args).

    The RL option counts fragment rounds; the syncer counts versions (global
    steps), and one round of P fragments is P versions. 0 refuses late pushes.
    """
    rounds = int(getattr(args, "rl_sync_max_base_lag", 0))
    return rounds * max(int(getattr(args, "fragments", 1)), 1)


def _rl_learner_weight(args) -> str:
    """--rl-sync-learner-weight (checked by rl_args); RL defaults to equal."""
    return getattr(args, "rl_sync_learner_weight", "equal")


def _rl_expert_token_weights(args) -> bool:
    """--rl-sync-expert-token-weights (full-parameter async, checked by rl_args)."""
    return bool(getattr(args, "rl_sync_expert_token_weights", False))


def _syncer_profile_record(args) -> str:
    """--rl-sync-mode async: the syncer resumes a checkpoint only when the
    checkpoint's recorded semantic profile matches its own, so a session
    started with other sync settings (e.g. before the async defaults) is
    refused with the flags to pass instead of resuming under new ones. The
    strict mode omits the flag, which keeps its command unchanged."""
    async_mode = getattr(args, "rl_sync_mode_effective", "strict") == "async"
    return " --require-profile-record" if async_mode else ""


def _syncer_local_init_fallback(args) -> str:
    """--rl-sync-local-init-fallback (off by default, keeping the command
    unchanged): a local-init digest mismatch falls back to the broadcast."""
    return " --local-init-fallback" if getattr(args, "rl_sync_local_init_fallback", False) else ""


def _grace_floor(args) -> tuple[int, float]:
    """(--rl-sync-grace-min-ms, --rl-sync-grace-arrival-quantile); (0, 0.0) is off."""
    return (int(getattr(args, "grace_min_ms", 0) or 0),
            float(getattr(args, "grace_arrival_quantile", 0.0) or 0.0))


def _terminal_grace_ms(args) -> int:
    """--rl-sync-terminal-grace-ms (0 = off)."""
    return int(getattr(args, "terminal_grace_ms", 0) or 0)


def _syncer_grace_floor(args) -> str:
    """Syncer grace-floor and terminal-grace flags; none when off, so the
    command is unchanged."""
    min_ms, quantile = _grace_floor(args)
    terminal = _terminal_grace_ms(args)
    return ((f" --grace-min-ms {min_ms}" if min_ms else "")
            + (f" --grace-arrival-quantile {quantile!r}" if quantile else "")
            + (f" --terminal-grace-ms {terminal}" if terminal else ""))


# Launcher flag -> syncer flag for the deprecated scheduler-inline send paths.
_DEPRECATED_INLINE_FLAGS = (
    ("rl_sync_inline_resend", "--rl-sync-inline-resend", "--inline-resend"),
    ("rl_sync_inline_broadcast", "--rl-sync-inline-broadcast", "--inline-broadcast"),
)
_warned_deprecated: set[str] = set()


def _syncer_inline_flags(args) -> str:
    """Pass the deprecated inline flags through; warn once per process for each."""
    out = ""
    for attr, launch_flag, syncer_flag in _DEPRECATED_INLINE_FLAGS:
        if not getattr(args, attr, False):
            continue
        out += f" {syncer_flag}"
        if launch_flag not in _warned_deprecated:
            _warned_deprecated.add(launch_flag)
            print(f"[launcher] WARN: {launch_flag} is deprecated: the syncer's forwarder tasks "
                  "replaced the scheduler-inline send path; the flag will be removed in a "
                  "future release", file=sys.stderr)
    return out


def _rl_role_syncer_command(args, num_learners: int, binary: str,
                            syncer: RoleSyncer,
                            shard_plan: tuple[int, int] | None = None) -> str:
    """One role's strict RL syncer; --resume only once its checkpoint exists.
    ``shard_plan=(index, count)`` makes it one shard of a sharded head."""
    shard_flags = (f" --shard-index {shard_plan[0]} --shard-count {shard_plan[1]}"
                   if shard_plan else "")
    total_steps = getattr(args, "rl_total_fragment_steps", args.total_steps)
    return (
        f"{binary}"
        f" --port {syncer.port}"
        f" --learners {num_learners}"
        f" --quorum {args.quorum}"
        f" --grace-ms {args.grace_ms}"
        f" --grace-gamma {args.grace_gamma}"
        f" --grace-tau {args.grace_tau}"
        f"{_syncer_grace_floor(args)}"
        f" --pipeline {args.pipeline}"
        f" --sync-interval-steps {args.sync_interval_steps}"
        f" --delta-correction {args.delta_correction}"
        f" --total-steps {total_steps}"
        f"{_syncer_quorum_timeout(args)}"
        f"{_syncer_island_pool(args)}"
        f"{_syncer_expected_contract(args)}"
        f"{_syncer_profile_binding(args)}"
        f"{_syncer_bcast_delta(args)}"
        f"{_syncer_outer_optimizer(args)}"
        f"{peer_recovery_syncer_flags(args)}"
        f"{_syncer_inline_flags(args)}"
        f" --max-base-lag {_rl_max_base_lag(args)}"
        f" --learner-weight {_rl_learner_weight(args)}"
        f"{' --expert-token-weights' if _rl_expert_token_weights(args) else ''}"
        f"{' --final-cut-payload manifest' if rl_full_parameter_final_cut(args) == 'ack' else ''}"
        f" --checkpoint-path {syncer.checkpoint}"
        f" --checkpoint-every {_syncer_checkpoint_every(args)}"
        f"{_syncer_eval_checkpoints(args)}"
        f"{_syncer_profile_record(args)}"
        f"{_syncer_local_init_fallback(args)}"
        f" {_resume_if_exists(syncer.checkpoint)}"
        f" --event-tape {syncer.event_tape}"
        f"{_syncer_weighted_fold(args)}"
        f"{_syncer_dispense(args, syncer, shard_plan)}"
        f"{shard_flags}"
        f"{_syncer_spot_rollout(args, syncer)}"
        f"{_syncer_tls_flags(args)}"
        f"{_syncer_outbound_flags(args, role=syncer.role, shard_index=shard_plan[0] if shard_plan else 0)}"
    )


def _syncer_dispense(args, syncer: RoleSyncer, shard_plan: tuple[int, int] | None) -> str:
    """The task dispenser runs in the actor syncer (shard 0) only."""
    if syncer.role != "actor" or (shard_plan is not None and shard_plan[0] != 0):
        return ""
    from .data_split_plan import dispense_syncer_flags

    return dispense_syncer_flags(args)


def _syncer_spot_rollout(args, syncer: RoleSyncer) -> str:
    """Receive-only subscribers and the sample relay on the actor
    syncer; "" when off, so the command is unchanged."""
    subscribers = int(getattr(args, "rl_spot_subscribers", 0) or 0)
    relay = bool(getattr(args, "rl_sample_relay", False))
    if not subscribers and not relay:
        return ""
    if subscribers < 0:
        raise ValueError("--rl-spot-subscribers must be >= 0")
    if syncer_shard_count(args) > 1:
        raise ValueError("--rl-spot-subscribers / --rl-sample-relay need an unsharded syncer "
                         "(--syncer-shards 1)")
    if syncer.role != "actor":
        return ""
    if not island_pool(args):
        # Spot rollout: with a fixed roster a trainer island that
        # restarted cannot rejoin the running group (initial broadcast check).
        print("[launcher] WARNING: spot rollout without an island pool: a trainer island that "
              "restarts cannot rejoin the running group; set --rl-sync-island-lease-s (and a quorum "
              "below the island count) to make the trainers rejoinable (a spot rollout run gets one "
              "by default unless --rl-spot-fixed-roster)", file=sys.stderr)
    return ((f" --max-subscribers {subscribers}" if subscribers else "")
            + (" --sample-relay" if relay else ""))


def syncer_shard_count(args) -> int:
    """``--syncer-shards``: syncer processes the head is split
    into by fragment range. 1 (default) is the single unsharded syncer.

    Sharding needs fragment-round scheduling and a learner that routes per
    fragment: the torch causal-LM learner (yeto.learner) in SFT, and in RL
    the full-parameter preset with asynchronous rounds (the actor role
    stream). Strict policy sweeps, island pools, critics and the other RL
    presets are refused."""
    count = getattr(args, "syncer_shards", None)
    count = 1 if count is None else int(count)
    if count < 1:
        raise ValueError("--syncer-shards must be >= 1")
    if count == 1:
        return 1
    fragments = int(getattr(args, "fragments", count))
    if fragments < count:
        raise ValueError(f"--syncer-shards {count} needs --fragments >= {count}")
    if getattr(args, "training_mode", "sft") == "rl":
        if not rl_full_parameter_async(args):
            raise ValueError("--syncer-shards > 1 with --training-mode rl needs --rl-sync-preset "
                             f"{FULL_PARAMETER_SYNC_PRESET} --rl-sync-full-parameter-rounds async")
        if island_pool(args):
            raise ValueError("--syncer-shards > 1 does not take island pool options yet")
        if rl_needs_critic(args):
            raise ValueError("--syncer-shards > 1 supports actor-only algorithms")
        return count
    if getattr(args, "island_backend", "torch") != "torch":
        raise ValueError("--syncer-shards > 1 needs --island-backend torch")
    from ..models import resolve_model_kind

    if resolve_model_kind(args.model, getattr(args, "model_kind", "auto")) != "causal-lm":
        raise ValueError("--syncer-shards > 1 supports causal-lm learners only")
    return count


def syncer_shard_ports(args) -> list[int]:
    """One port per syncer shard, from SYNCER_PORT upward (shard order)."""
    return [SYNCER_PORT + index for index in range(syncer_shard_count(args))]


def syncer_shard_addrs(host: str, args) -> str:
    """The island ``--syncer`` value: ``host:port`` unsharded, else the
    comma-separated shard addresses in shard order."""
    return ",".join(f"{host}:{port}" for port in syncer_shard_ports(args))


def _shard_path(path: str, index: int) -> str:
    """Shard 0 keeps the unsharded path (W&B tape forwarder, strict-failure
    reader); shard i>0 writes ``<stem>.shard<i><suffix>``."""
    if index == 0:
        return path
    stem, dot, suffix = path.rpartition(".")
    return f"{stem}.shard{index}.{suffix}" if dot else f"{path}.shard{index}"


def _syncer_weighted_fold(args) -> str:
    """An empty value keeps the buffered merge of partial-quorum / token-weighted
    rounds (default, historical bits); streaming folds pushes on arrival."""
    mode = getattr(args, "syncer_weighted_fold", None) or "buffered"
    if mode not in ("buffered", "streaming"):
        raise ValueError("--syncer-weighted-fold must be buffered or streaming")
    return "" if mode == "buffered" else f" --weighted-fold {mode}"


def _sharded_supervisor(commands: list[str]) -> str:
    """Run every shard in the background and exit with the first failure.

    The job stays alive until all shards exit 0; the first shard that fails
    stops the others, so the job's exit status still reports head health."""
    starts = "".join(f'{{ {command} & }} && pids="$pids $!" && ' for command in commands)
    # Poll instead of `wait -n`: shards that exited before the loop are
    # still reported (wait -n may return 127 for them on older bash).
    return (
        'pids="" && ' + starts
        + 'while [ -n "$pids" ]; do left=""; for p in $pids; do '
        + 'if kill -0 $p 2>/dev/null; then left="$left $p"; '
        + 'else wait $p || { rc=$?; kill $pids 2>/dev/null; exit $rc; }; fi; done; '
        + 'pids=$left; [ -z "$pids" ] || sleep 1; done'
    )


def syncer_command(args, num_learners: int, binary: str = "~/yeto-syncer") -> str:
    """The syncer invocation shared by the syncer-cluster task (local
    controller mode) and the head-node subprocess (head controller mode).
    --resume makes any restart pick up from the on-disk checkpoint.

    RL runs one syncer per trainable role: every role after the
    actor is backgrounded first; the actor syncer stays the foreground
    process (the job's health)."""
    if getattr(args, "training_mode", "sft") == "rl":
        commands = role_syncer_commands(args, num_learners, binary=binary)
        actor = commands.pop("actor")
        return (
            "mkdir -p ~/yeto-output && "
            + _syncer_island_hmac_export(args)
            + _syncer_tls_materialize_prefix(args)
            + "".join(f"{{ {command} & }} && " for command in commands.values())
            + actor
        )
    if island_pool(args):
        raise ValueError("island pool options only apply to --training-mode rl")
    ports = syncer_shard_ports(args)
    tls_prefix = _syncer_tls_materialize_prefix(args)
    if len(ports) == 1:
        return tls_prefix + _sft_syncer_command(args, num_learners, binary)
    return tls_prefix + _sharded_supervisor([
        _sft_syncer_command(args, num_learners, binary, shard=(index, len(ports)))
        for index in range(len(ports))
    ])


def _sft_syncer_command(args, num_learners: int, binary: str,
                        shard: tuple[int, int] | None = None) -> str:
    """The generic (SFT) syncer; ``shard=(index, count)`` makes it one shard
    of a fragment-sharded head with its own port, checkpoint and tape."""
    index, count = shard or (0, 1)
    checkpoint = _shard_path("~/yeto-state.ckpt", index)
    shard_flags = f" --shard-index {index} --shard-count {count}" if shard else ""
    return (
        f"{binary}"
        f" --port {SYNCER_PORT + index}"
        f" --learners {num_learners}"
        f" --quorum {args.quorum}"
        f" --grace-ms {args.grace_ms}"
        f" --grace-gamma {args.grace_gamma}"
        f" --grace-tau {args.grace_tau}"
        f" --pipeline {getattr(args, 'pipeline', 2)}"
        f" --sync-interval-steps {getattr(args, 'sync_interval_steps', 24.0)}"
        f" --delta-correction {args.delta_correction}"
        f" --total-steps {args.total_steps}"
        f"{_syncer_outer_optimizer(args)}"
        f" --checkpoint-path {checkpoint}"
        # The SFT preset writes its periodic checkpoints (every 8 rounds by
        # default) off the scheduler, and one before the first round.
        f" --background-checkpoint --checkpoint-on-start"
        f" {_resume_if_exists(checkpoint)}"
        f" --mark-final-checkpoint"
        f" --event-tape {_shard_path(SYNCER_EVENT_TAPE, index)}"
        f"{_syncer_weighted_fold(args)}"
        f"{shard_flags}"
        # secret-handling-hardening: SFT islands do not get the HMAC key yet
        # (known gap in design.md); the opt-out is explicit, never implicit.
        " --allow-unauthenticated-islands"
        f"{_syncer_tls_flags(args)}"
        f"{_syncer_outbound_flags(args, role=None, shard_index=index)}"
    )


# The syncer VM is x86_64 Linux; a binary built on any other submitting
# machine (macOS arm64 in particular) is an Exec-format-error away from a
# silent dead fleet, so cross builds happen ON the VM from the synced repo.
# rustup + a release build of the syncer adds ~2-4 min to syncer provision.
SYNCER_REMOTE_BUILD = (
    'if ! command -v cc >/dev/null; then sudo apt-get update -qq && '
    "sudo apt-get install -y -qq build-essential; fi\n"
    "command -v ~/.cargo/bin/cargo >/dev/null || "
    "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q\n"
    "~/.cargo/bin/cargo build --release --quiet "
    "--manifest-path ~/sky_workdir/syncer/Cargo.toml\n"
    "cp ~/sky_workdir/syncer/target/release/yeto-syncer ~/yeto-syncer"
)


def syncer_tape_sidecar(args, num_learners: int, binary: str = "~/yeto-syncer") -> tuple[str, str, dict]:
    """Setup step, run prefix, and envs that put a W&B tape forwarder on the
    syncer VM. Returns empty strings when telemetry is off.

    Local controller mode runs the syncer on its own cluster, so the event
    tape is not reachable from the controller on the submitting machine.
    Rather than shipping the tape back, the reader goes to the tape:
    `yeto.wandb_tape --follow` runs beside the syncer.

    It is backgrounded deliberately. The syncer must stay the job's
    foreground process, because FleetController reads that job's exit code
    as the syncer's health; and as a separate process the forwarder cannot
    take the syncer down with it. The forwarder resumes from its stored
    byte offset, so a restarted job continues the tape instead of logging
    every past merge a second time.

    Only yeto.wandb_tape and yeto.wandb_logger are imported over there, and
    both are stdlib-only — the syncer VM never needs the training stack.
    """
    if not getattr(args, "wandb", False):
        return "", "", {}
    setup = (
        "\npip install -q wandb || echo '[yeto-setup] wandb install failed; "
        "the syncer will run without telemetry' >&2"
    )
    forwarder = (
        f"python3 -m yeto.wandb_tape {syncer_event_tape(args)} --follow"
        f" --wandb-group {shlex.quote(args.cluster_prefix)}"
        f" --wandb-project {shlex.quote(args.wandb_project)}"
        f" --wandb-mode {args.wandb_mode}"
    )
    if getattr(args, "wandb_entity", None):
        forwarder += f" --wandb-entity {shlex.quote(args.wandb_entity)}"
    # Head mode's forwarder is handed the launch namespace directly; the
    # sidecar is a separate process, so the same config rides across as JSON
    # (the head job itself is launched the same way, see cli.cmd_launch_head).
    # build_config drops anything credential-shaped before it is serialized.
    from ..wandb_logger import build_config

    config = build_config(
        args, {"syncer_command": syncer_command(args, num_learners, binary=binary)}
    )
    forwarder += f" --config-json {shlex.quote(json.dumps(config, sort_keys=True))}"
    run_prefix = (
        "(cd ~/sky_workdir && PYTHONPATH=~/sky_workdir nohup "
        f"{forwarder} >/tmp/yeto-tape-wandb.log 2>&1 &) || true\n"
    )
    envs = {"YETO_RUN_GROUP": args.cluster_prefix}
    if os.environ.get("WANDB_API_KEY"):
        envs["WANDB_API_KEY"] = os.environ["WANDB_API_KEY"]
    return setup, run_prefix, envs


def syncer_store_upload_sidecar(args) -> tuple[str, str, dict]:
    """Setup step, run prefix and envs that put the tape uploader beside a fleet's syncer
    on its own VM (``--rl-fleet-role syncer``): ``python -m yeto.rl.engine.tape_upload
    follow`` copies the syncer's tape (and each shard's) into the run store under
    ``tapes/syncer[-shard<i>]/<incarnation>/``, the layout :class:`.LocalSyncer` uploads
    and the dashboard reads with ``--store`` alone. Only with an ``s3://``
    ``--rl-checkpoint-store`` and a non-zero ``YETO_RL_TAPE_UPLOAD_S``; empty otherwise,
    and for every launch that is not a fleet's syncer (its task is unchanged).

    Backgrounded like the W&B forwarder: the syncer stays the job's foreground process
    and an uploader failure never touches it. ``--from-end``: a restarted job on the same
    VM keeps the earlier job's tape, which that job uploaded. The store credential goes in
    the envs (the caller moves its secret part to the task's ``secrets=``); a launcher with
    none skips the upload with a warning (the dashboard then shows no syncer merges)."""
    from ..rl.engine.sample_roles import FLEET_ROLE_SYNCER, fleet_role
    from ..rl.engine.tape_upload import upload_interval_s

    store = str(getattr(args, "rl_checkpoint_store", None) or "")
    interval = upload_interval_s()
    if fleet_role(args) != FLEET_ROLE_SYNCER or not store.startswith("s3://") or interval is None:
        return "", "", {}
    from ..cloud.s3_store import island_envs
    from .store_env import store_client_environ

    try:
        envs = island_envs(store, store_client_environ(args))
    except ValueError as error:
        print(f"[launcher] WARN: the syncer tape is not uploaded to the run store ({error}); the dashboard "
              "shows no syncer merges", flush=True)
        return "", "", {}
    follow = (f"python3 -m yeto.rl.engine.tape_upload follow --tape {syncer_event_tape(args)}"
              f" --store {shlex.quote(store)} --shards {syncer_shard_count(args)}"
              f" --interval {interval:g} --from-end")
    setup = ("\npip install -q boto3 || echo '[yeto-setup] boto3 install failed; "
             "the syncer tape will not reach the run store' >&2")
    run_prefix = ("(cd ~/sky_workdir && PYTHONPATH=~/sky_workdir nohup "
                  f"{follow} >/tmp/yeto-tape-upload.log 2>&1 &) || true\n")
    print(f"[launcher] syncer tape -> {store.rstrip('/')}/tapes/syncer every {interval:g} s "
          "(an uploader beside the syncer on its VM)", flush=True)
    return setup, run_prefix, envs


# Clouds where sky cannot open ports (sky/clouds/verda.py: no OPEN_PORTS).
# There the syncer's port is reachable because the platform has no
# firewall; yeto closes everything but SSH and the syncer with ufw inside
# the VM and proves reachability with an external TCP probe.
NO_OPEN_PORTS_CLOUDS = frozenset({"verda"})
PROBE_BANNER = b"yeto-probe"


def syncer_cloud(args) -> str:
    """Cloud of --syncer-region ('region' means AWS, else 'cloud/region')."""
    region = getattr(args, "syncer_region", "") or ""
    return region.split("/", 1)[0] if "/" in region else "aws"


def syncer_ports(args) -> list[int] | None:
    """`ports=` for the syncer/head resources; None where sky can't open them
    or when ``--syncer-transport outbound-fabric`` binds zero inbound ports."""
    if syncer_outbound_fabric_enabled(args):
        return None
    if syncer_cloud(args) in NO_OPEN_PORTS_CLOUDS:
        return None
    return _head_ports(args)


def syncer_needs_ufw(args) -> bool:
    """True when the syncer exposes public ports on a cloud without security groups
    (requires in-VM ``ufw_setup`` and an external port probe). Always False in
    ``outbound-fabric`` mode because zero inbound ports are opened."""
    if syncer_outbound_fabric_enabled(args):
        return False
    return syncer_ports(args) is None


def _head_ports(args) -> list[int]:
    """Every port the head listens on: one per RL role, or one per shard."""
    if syncer_shard_count(args) > 1:
        return syncer_shard_ports(args)
    return [syncer.port for syncer in rl_role_syncers(args)]


def ufw_setup(port: int = SYNCER_PORT, *more_ports: int) -> str:
    """In-VM firewall for a public syncer on a cloud without security
    groups: deny inbound except SSH and the syncer port(s)."""
    return (
        'SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo\n'
        "command -v ufw >/dev/null || { $SUDO apt-get update -qq && $SUDO apt-get install -y -qq ufw; }\n"
        "$SUDO ufw default deny incoming\n"
        "$SUDO ufw default allow outgoing\n"
        "$SUDO ufw allow 22/tcp\n"
        + "".join(f"$SUDO ufw allow {int(p)}/tcp\n" for p in (port, *more_ports))
        + "$SUDO ufw --force enable\n"
        "$SUDO ufw status verbose"
    )


def probe_listener_command(port: int = SYNCER_PORT, timeout_s: int = 300) -> str:
    """A one-shot listener on the syncer port that greets the first
    connection with PROBE_BANNER (used before the real syncer starts)."""
    code = (
        "import socket;s=socket.socket();"
        "s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);"
        f"s.bind(('0.0.0.0',{int(port)}));s.listen(1);s.settimeout({int(timeout_s)});"
        f"c,_=s.accept();c.sendall({PROBE_BANNER!r});c.close();s.close()"
    )
    return f'python3 -c "{code}"'


def tcp_probe(host: str, port: int = SYNCER_PORT, *, expect: bytes | None = None, attempts: int = 20,
              delay: float = 3.0, timeout: float = 5.0, connect=None, sleep=time.sleep,
              tls_config: SyncerTlsConfig | None = None) -> tuple[bool, str]:
    """Connect from THIS machine (outside the cloud) to host:port.
    With `expect`, the peer must send those bytes first. With `tls_config`,
    verifies a full TLS 1.3 mutual-TLS handshake. (ok, detail)."""
    import socket
    import ssl

    if connect is None:
        if tls_config is not None:
            def connect(addr, timeout=timeout):
                return connect_syncer_socket(
                    addr,
                    timeout=timeout,
                    tls_config=tls_config,
                    resolve_env=False,
                    keepalive=False,
                )
        else:
            connect = socket.create_connection
    mode_tag = " (mTLS)" if tls_config is not None else ""
    last = "not tried"
    for i in range(max(1, attempts)):
        try:
            with connect((host, int(port)), timeout=timeout) as conn:
                if expect is not None:
                    conn.settimeout(timeout)
                    got = conn.recv(len(expect))
                    if got != expect:
                        raise OSError(f"unexpected greeting {got!r}")
            return True, f"{host}:{port} reachable{mode_tag} (attempt {i + 1})"
        except ssl.SSLCertVerificationError as e:
            return False, f"{host}:{port} mTLS verification failed: {type(e).__name__}: {e}"
        except OSError as e:
            last = f"{type(e).__name__}: {e}"
        if i + 1 < attempts:
            sleep(delay)
    return False, f"{host}:{port} unreachable{mode_tag} after {attempts} attempt(s): {last}"


def island_syncer_addrs(envs) -> str:
    """The syncer address(es) an island dials, for launch.log (no credentials)."""
    envs = envs or {}
    return " ".join(f"{k}={envs[k]}" for k in ("SYNCER_ADDR", "CRITIC_SYNCER_ADDR") if k in envs) or "no syncer"


def _http_get_json(url: str, *, timeout: float = 5.0) -> tuple[int, dict]:
    """Read-only HTTP GET returning ``(status_code, decoded_json_dict)``."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        raw = exc.read().decode("utf-8", errors="replace")
    data = json.loads(raw) if raw.strip() else {}
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object from {url}, got {type(data).__name__}")
    return status, data


def check_fabric_gateway_syncer_ready(
    admin_url: str,
    *,
    services: Sequence[str],
    node_id: str | None = None,
    timeout: float = 5.0,
    fetch=None,
) -> tuple[bool, str]:
    """Query the ``yeto-fabric gateway`` read-only ``/healthz`` (and ``/nodes``) endpoints
    to verify every expected outbound syncer service is registered on a healthy pool.

    Returns ``(ok, detail)`` without raising on transient network or HTTP errors.
    """
    base = str(admin_url).rstrip("/")
    expected = [str(s) for s in services if str(s)]
    if not expected:
        expected = [DEFAULT_SYNCER_OUTBOUND_SERVICE]
    getter = fetch or _http_get_json

    try:
        status, health = getter(f"{base}/healthz", timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return False, f"gateway {base}/healthz unreachable: {type(exc).__name__}: {exc}"

    if status != 200 or health.get("draining") or str(health.get("status", "")).lower() != "ok":
        return (
            False,
            f"gateway {base}/healthz not ready (http={status}, status={health.get('status')!r}, "
            f"draining={bool(health.get('draining', False))})",
        )

    raw_nodes = health.get("nodes")
    if raw_nodes is None:
        if int(health.get("nodes_online", 0) or 0) < 1:
            return False, f"gateway {base}/healthz reports 0 online nodes"
        try:
            nodes_status, nodes_payload = getter(f"{base}/nodes", timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            return False, f"gateway {base}/nodes unreachable: {type(exc).__name__}: {exc}"
        if nodes_status != 200:
            return False, f"gateway {base}/nodes returned http={nodes_status}"
        raw_nodes = nodes_payload.get("nodes", [])

    if not isinstance(raw_nodes, list):
        return False, f"gateway {base}/nodes returned invalid nodes list"

    registered: set[str] = set()
    healthy_conns = 0
    matched_nodes: list[str] = []
    for item in raw_nodes:
        if not isinstance(item, dict):
            continue
        item_node = str(item.get("node_id") or "")
        if node_id is not None and item_node != node_id:
            continue
        ctrl_healthy = int(item.get("control_healthy_conns", 0) or 0)
        bulk_healthy = int(item.get("bulk_healthy_conns", 0) or 0)
        if ctrl_healthy + bulk_healthy <= 0:
            continue
        matched_nodes.append(item_node or "<unknown>")
        healthy_conns += ctrl_healthy + bulk_healthy
        for svc in item.get("services") or ():
            registered.add(str(svc))

    missing = [svc for svc in expected if svc not in registered]
    if missing:
        scope = f" for node_id={node_id!r}" if node_id is not None else ""
        return (
            False,
            f"gateway {base} missing registered syncer service(s) {missing}{scope} "
            f"(registered={sorted(registered)})",
        )
    return (
        True,
        f"fabric gateway {base} ready (services={','.join(expected)}, "
        f"nodes={','.join(matched_nodes)}, healthy_conns={healthy_conns})",
    )


def fabric_gateway_probe(
    admin_url: str,
    *,
    services: Sequence[str],
    node_id: str | None = None,
    attempts: int = 20,
    delay: float = 3.0,
    timeout: float = 5.0,
    fetch=None,
    sleep=time.sleep,
) -> tuple[bool, str]:
    """Poll the ``yeto-fabric gateway`` ``/healthz`` + ``/nodes`` endpoints until all
    expected outbound syncer services are registered and healthy."""
    last = "not tried"
    for i in range(max(1, attempts)):
        ok, detail = check_fabric_gateway_syncer_ready(
            admin_url,
            services=services,
            node_id=node_id,
            timeout=timeout,
            fetch=fetch,
        )
        if ok:
            return True, f"{detail} (attempt {i + 1})"
        last = detail
        if i + 1 < attempts:
            sleep(delay)
    return False, f"fabric gateway {admin_url} not ready after {attempts} attempt(s): {last}"


def probe_syncer_ports(
    args,
    host: str,
    *,
    probe=None,
    tls_config: SyncerTlsConfig | None = None,
    gateway_probe=None,
) -> list[str]:
    """Fail fast, before any island is started, unless every syncer port
    (actor 29400 and, for a critic algorithm, critic 29401) accepts a TCP
    connection (or TLS 1.3 mTLS handshake when ``--syncer-tls mtls``) from this
    machine. In ``--syncer-transport outbound-fabric`` mode (zero inbound ports),
    skips external TCP probing of ``host`` and polls the ``yeto-fabric gateway``
    read-only ``/healthz`` + ``/nodes`` endpoints instead."""
    if syncer_outbound_fabric_enabled(args):
        # Validate outbound + mTLS configuration even when probing is skipped.
        syncer_tls_mode(args)
        syncer_outbound_gateway(args)
        admin_url = syncer_outbound_gateway_admin_url(args)
        services = syncer_outbound_expected_services(args)
        node_id = _explicit_outbound_attr(args, "syncer_outbound_node_id", SYNCER_OUTBOUND_NODE_ID_ENV)
        if admin_url is None and gateway_probe is None:
            detail = (
                "outbound-fabric: skipped inbound port probe "
                "(no --syncer-outbound-gateway-admin configured)"
            )
            print(f"[launcher] syncer probe: {detail}", flush=True)
            return [detail]
        gw_probe = gateway_probe or fabric_gateway_probe
        ok, detail = gw_probe(admin_url or "", services=services, node_id=node_id)
        if not ok:
            raise RuntimeError(
                f"outbound-fabric syncer service(s) {services} not registered on gateway "
                f"{admin_url or '<custom>'} ({detail}); no island was started"
            )
        print(f"[launcher] syncer fabric gateway probe: {detail}", flush=True)
        return [detail]

    probe = probe or tcp_probe
    effective_tls = tls_config if tls_config is not None else syncer_tls_probe_config(args)
    ports = _head_ports(args)
    details = []
    for port in ports:
        if effective_tls is not None:
            ok, detail = probe(host, port, tls_config=effective_tls)
        else:
            ok, detail = probe(host, port)
        if not ok:
            raise RuntimeError(
                f"syncer port {port} not reachable from outside {syncer_cloud(args)} ({detail}); "
                "no island was started"
            )
        print(f"[launcher] syncer probe: {detail}", flush=True)
        details.append(detail)
    return details


def _syncer_envs_and_secrets(args, envs: dict) -> tuple[dict, dict | None]:
    """(plain envs, sky secrets) of the syncer task: the tape forwarder's W&B key,
    the island HMAC key, and per-run mTLS PEM bundles go to ``secrets=``
    (redacted in sky's records), never to plain ``envs=``."""
    plain, secrets = split_secret_envs(envs)
    secrets.update(island_hmac_secret(args))
    secrets.update(syncer_tls_secrets(args))
    return plain, secrets or None


def make_syncer_task(args, num_learners: int):
    import platform

    import sky

    cross = (platform.system(), platform.machine()) != ("Linux", "x86_64")
    up_setup, up_run, up_envs = syncer_store_upload_sidecar(args)
    if cross:
        tape_setup, tape_run, tape_envs = syncer_tape_sidecar(args, num_learners)
        tape_setup, tape_run = tape_setup + up_setup, tape_run + up_run
        tape_envs, secrets = _syncer_envs_and_secrets(args, {**tape_envs, **up_envs})
        print("[launcher] non-x86-Linux submitter: building the syncer on the syncer VM")
        task = sky.Task(
            name="yeto-syncer",
            setup=WAN_TUNING + "\n" + SYNCER_REMOTE_BUILD + tape_setup,
            run=tape_run + syncer_command(args, num_learners),
            workdir=str(REPO_ROOT),
            envs=tape_envs,
            secrets=secrets,
        )
        infra = args.syncer_region if "/" in args.syncer_region else f"aws/{args.syncer_region}"
        task.set_resources(
            sky.Resources(
                infra=infra,
                cpus="8+",
                memory=f"{args.syncer_memory}+",
                ports=syncer_ports(args),
                use_spot=False,
                **syncer_disk_resources(args),
            )
        )
        if syncer_needs_ufw(args):
            task.setup = ufw_setup(*syncer_shard_ports(args)) + "\n" + (task.setup or "")
        return task

    binary = build_syncer_binary()
    tape_setup, tape_run, tape_envs = syncer_tape_sidecar(args, num_learners)
    tape_setup, tape_run = tape_setup + up_setup, tape_run + up_run
    tape_envs, secrets = _syncer_envs_and_secrets(args, {**tape_envs, **up_envs})
    cmd = tape_run + "chmod +x ~/yeto-syncer && " + syncer_command(args, num_learners)
    task = sky.Task(
        name="yeto-syncer",
        setup=WAN_TUNING + tape_setup,
        run=cmd,
        file_mounts={"~/yeto-syncer": str(binary)},
        # The fast path normally ships only the binary; the forwarder (and a
        # fleet syncer's store uploader) needs the yeto package, so they pull
        # in the same workdir the cross-build path already uses.
        workdir=str(REPO_ROOT) if getattr(args, "wandb", False) or up_run else None,
        envs=tape_envs,
        secrets=secrets,
    )
    # --syncer-region accepts "region" (AWS assumed) or "cloud/region".
    infra = args.syncer_region if "/" in args.syncer_region else f"aws/{args.syncer_region}"
    task.set_resources(
        sky.Resources(
            infra=infra,
            cpus="8+",
            memory=f"{args.syncer_memory}+",
            ports=syncer_ports(args),
            use_spot=False,
            **syncer_disk_resources(args),
        )
    )
    if syncer_needs_ufw(args):
        task.setup = ufw_setup(*syncer_shard_ports(args)) + "\n" + (task.setup or "")
    return task
