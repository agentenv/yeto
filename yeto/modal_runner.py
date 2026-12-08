"""Run a Yeto learner island on Modal.

Modal is not a SkyPilot cloud: there are no VMs and no SSH, only
functions that run in GPU containers. This module makes one island — the
same thing a `sky.Task` is for the other clouds — into a Modal function
call, and gives the launcher the four operations it supervises islands
with (spawn, status, relaunch, cancel) plus log tailing.

The island runs the SAME `run` script the SkyPilot task would have run:
the container exports the `SKYPILOT_*` variables that script reads
(node ips / rank / count) from Modal's cluster info, so torchrun and the
Ray bootstrap for RL islands are byte-for-byte the launcher's. Only
`setup` differs: dependencies are baked into the image (built once,
cached by Modal) instead of installed at boot on every node.

Two ways in:

* `yeto launch --gpu ...,modal:8xh100,...` — the launcher routes the entry
  here (see launcher.run) and supervises it next to the sky islands.
* `python -m yeto.modal_runner --learner-id N --syncer-addr H:P ...` — the
  manual-join form for a fleet started with `--external-learners`.

All `modal` imports are local to the functions that need them so this
module imports (and is unit-tested) without the SDK or credentials.
"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from yeto.names import name_arg
from yeto.exact_argparse import ExactArgumentParser
from yeto.config_errors import CONFIG_ERROR_EXIT, CONFIG_ERROR_MARKER, ISLAND_STOP_EXIT, ISLAND_STOP_MARKER

REPO_ROOT = Path(__file__).resolve().parent.parent
MODAL_TOKEN_PATH = "~/.modal.toml"
# Where the repo lands in the container; the sky task scripts `cd
# ~/sky_workdir`, and HOME is /root in Modal containers.
CONTAINER_WORKDIR = "/root/sky_workdir"
DEFAULT_TIMEOUT_S = 60 * 60 * 24
DEFAULT_RETRIES = 10
# Kept out of the island image. Patterns are dockerignore-style (a bare
# name only matches at the root), so caches use **/. `.claude` holds agent
# worktrees whose files change mid-upload and abort the Modal build.
MODAL_WORKDIR_IGNORE = [
    ".git", ".venv", ".claude", "syncer/target", "RLinf-main",
    "**/__pycache__", "**/*.pyc",
]

# sky accelerator name -> Modal GPU string, and the whole-node GPU count
# Modal requires for every container of a multi-container (clustered)
# function since 2026-05-31.
MODAL_GPUS: dict[str, str] = {
    "H100": "H100",
    "H200": "H200",
    "B200": "B200",
    "B300": "B300",
    "A100-80GB": "A100-80GB",
    "L40S": "L40S",
    "L4": "L4",
    "A10G": "A10G",
    "T4": "T4",
}
# Modal silently upgrades a plain "H100" request to H200 when it can; the
# "!" suffix pins the exact type (needed for bitwise comparisons, where the
# model swap changes bf16 numerics).  Only H100 is upgraded, so only it
# takes the suffix.
MODAL_EXACT_PINNABLE = frozenset({"H100"})
# nvidia-smi --query-gpu=name must match these for an exact-GPU island.
MODAL_GPU_NAME_PATTERNS: dict[str, str] = {
    "H100": r"\bH100\b",
    "H200": r"\bH200\b",
    "B200": r"\bB200\b",
    "B300": r"\bB300\b",
    "A100-80GB": r"\bA100\b.*\b80GB\b",
    "L40S": r"\bL40S\b",
    "L4": r"\bL4\b",
    # Modal A10G containers report "NVIDIA A10" (seen 2026-09-30, infra-v2-b3-devgather-2)
    "A10G": r"\bA10G?\b",
    "T4": r"\bT4\b",
}
MODAL_FULL_NODE: dict[str, int] = {"H100": 8, "H200": 8, "B200": 8, "B300": 8, "A100-80GB": 8}
# Container environment every Modal island gets unless the launch sets the
# variable itself (``--modal-env KEY=VALUE`` wins).  NCCL_RAS_ENABLE=0: with
# NCCL 2.30.x the RAS thread crashes the process the first time an engine
# frees its memory (upstream Kimi K3.1 recipe).  NCCL_NVLS_ENABLE is left to
# the launch (``--modal-env NCCL_NVLS_ENABLE=0`` for VM-passthrough hosts).
MODAL_ISLAND_DEFAULT_ENVS: dict[str, str] = {"NCCL_RAS_ENABLE": "0"}
# CPU / memory the runner reserves per GPU (Modal bills max(request,
# usage)); the shape planner prices the same reservation.
# Event tape on a Modal Volume: a Modal container's filesystem disappears
# when it exits (there is no node to `scp` from afterwards), so the island
# copies its ~/yeto-output tape files into a mounted Volume while it runs
# and commits them; the launcher pulls them back into the local run dir.
TAPE_MOUNT = "/yeto-tape"
TAPE_SOURCE_DIR = "/root/yeto-output"
# The Miles ports image's interpreter (the one Ray and Miles run), as the
# Miles Harbor layer uses it.
HARBOR_LAYER_PYTHON = "$(command -v python)"
# engine images Modal builds itself can carry the Harbor layer too; the
# backend's ``image`` module names its own interpreter (``HARBOR_LAYER_PYTHON``).
HARBOR_LAYER_BACKENDS = ("verl",)
HARBOR_RELAY_SECRET_PATH = "/root/.yeto-harbor-relay-secret"
TAPE_SYNC_INTERVAL_S = 30.0
# Files outside the tape directory that the tape also mirrors (flattened to
# "<parent dir>.<file>"): a full-parameter island's trajectory evidence lives
# in a private mkdtemp directory under ~/yeto-rl that ends with the container.
TAPE_MIRROR_GLOBS = (
    "/root/yeto-rl/trajectory-evidence-*/rollout-*.json",
    # Harbor agent trials (HARBOR_TRIALS_DIR under the tape directory):
    # the trial result (verifier reward, timings, exception) and Codex's output.
    f"{TAPE_SOURCE_DIR}/harbor-trials/*/result.json",
    f"{TAPE_SOURCE_DIR}/harbor-trials/*/agent/codex.txt",
)
TAPE_SUFFIXES = (".jsonl", ".json", ".csv", ".log", ".txt", ".pt")  # .pt: verl raw log-prob dumps
TAPE_MAX_FILE_BYTES = 256 * 1024 * 1024
MODAL_CPU_CORES_PER_GPU = 4
MODAL_MEMORY_GIB_PER_GPU = 32


def modal_available() -> bool:
    """True when a Modal token is configured (`modal token new`, or env)."""
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    return os.path.isfile(os.path.expanduser(MODAL_TOKEN_PATH))


def modal_credential_hint() -> str:
    return f"{MODAL_TOKEN_PATH} (run `modal token new`) or MODAL_TOKEN_ID / MODAL_TOKEN_SECRET"


def modal_app_name(cluster_prefix: str) -> str:
    """Deterministic per-run app name: `yeto down <prefix>` stops it."""
    return f"yeto-{cluster_prefix}"


def modal_island_name(cluster_prefix: str, learner_id: int) -> str:
    """The launcher-side 'cluster name' of a Modal island (registry, logs,
    FleetController records); recognisable by its suffix."""
    return f"{cluster_prefix}-l{learner_id}-modal"


def is_modal_island(name: str) -> bool:
    return name.endswith("-modal")


def validate_modal_shape(gpu: str, gpus_per_node: int, num_nodes: int) -> None:
    """The rules Modal enforces at scheduling time, checked before any
    resource is touched: known GPU, 1..8 per container, and whole nodes
    only when there is more than one container."""
    if gpu not in MODAL_GPUS:
        raise ValueError(f"Modal has no {gpu}; known: {', '.join(sorted(MODAL_GPUS))}")
    if not 1 <= gpus_per_node <= 8:
        raise ValueError(f"Modal containers take 1-8 GPUs, not {gpus_per_node}")
    if num_nodes > 1:
        full = MODAL_FULL_NODE.get(gpu)
        if full is None:
            raise ValueError(f"Modal multi-container islands need a whole-node GPU (one of {', '.join(sorted(MODAL_FULL_NODE))}), not {gpu}")
        if gpus_per_node != full:
            raise ValueError(
                f"Modal multi-container islands must use whole nodes: {gpu}:{full} per container, "
                f"not {gpu}:{gpus_per_node} (Modal rule since 2026-05-31)"
            )


def is_public_address(host: str) -> bool:
    """Whether a Modal container (on Modal's network) can reach `host`.
    Private, loopback, link-local and unresolvable hosts are not public."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            ip = ipaddress.ip_address(socket.gethostbyname(host))
        except (OSError, ValueError):
            return False
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_unspecified)


def resolve_syncer_for_modal(syncer_addr: str, public_override: str | None) -> str:
    """The syncer address a Modal island dials; raises when it is not
    reachable from Modal and no `--syncer-public-addr` was given."""
    if public_override:
        return public_override
    # a sharded head (--syncer-shards N) is a comma-separated list, one address per shard
    hosts = [addr.rsplit(":", 1)[0].strip("[]") for addr in syncer_addr.split(",")]
    if all(is_public_address(host) for host in hosts):
        return syncer_addr
    raise ValueError(
        f"syncer at {syncer_addr} is not reachable from Modal (private or unresolvable "
        "address). Use the default head controller mode (the syncer then sits on a "
        "public head VM), or pass --syncer-public-addr HOST:PORT for a tunnel to it."
    )


@dataclass(frozen=True)
class ModalIslandConfig:
    """Everything one Modal island needs; JSON-serialisable so the launcher,
    the manual CLI and the container all see the same thing."""

    app_name: str
    learner_id: int
    training_mode: str  # "sft" | "rl"
    gpu: str  # sky accelerator name
    gpus_per_node: int
    num_nodes: int
    run_script: str  # the sky task's `run` (SKYPILOT_* vars provided here)
    envs: dict[str, str] = field(default_factory=dict)
    region: str | None = None  # Modal region hint; None = unpinned, no surcharge
    rdma: bool = True
    image_ref: str | None = None  # RL: registry image, MUST be repo@sha256:<64 hex>
    # RL: the sky task's `setup`, run in the container before `run_script`
    # (as sky runs it on the node). It cannot be baked at build time: it
    # reads the repo (Miles bundle), which is mounted only at start-up.
    setup_script: str | None = None
    pip_requirements: tuple[str, ...] = ()  # SFT image: requirements to install
    volume_name: str | None = None  # RL spot checkpoints
    volume_mount: str | None = None
    # Request exactly `gpu` ("H100!" -- no H200 upgrade) and fail the
    # container at start-up unless nvidia-smi reports that type.
    gpu_exact: bool = False
    # fail the container at start-up unless every GPU nvidia-smi reports is this
    # model ("NVIDIA A10" refuses "NVIDIA A10G": Modal "A10G" containers are either,
    # and the A10G trains about 12 % slower); None: any card of type `gpu`.
    gpu_name: str | None = None
    # Pull image_ref with a private-registry login: ``registry_creds`` (the
    # SKYPILOT_DOCKER_* triple launcher.registry_login_for resolved) when
    # given, else -- with ``registry_login`` -- the launching process's
    # environment.  Default: anonymous pull (public image).
    registry_login: bool = False
    registry_creds: dict[str, str] | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    retries: int = DEFAULT_RETRIES
    # None: ship no local tree (release mode: the image holds the code and
    # links CONTAINER_WORKDIR to it).
    workdir: str | None = str(REPO_ROOT)
    python_version: str = "3.12"
    # Other sky file_mounts (container path -> local file or dir), mounted
    # read-only at start-up like the workdir.
    extra_mounts: dict[str, str] = field(default_factory=dict)
    # Event tape Volume (None = off, the pre-existing behaviour): the
    # container mirrors TAPE_SOURCE_DIR into <volume>/<tape_subdir>/rank<r>/.
    # rl-resume-from-checkpoint: the --rl-checkpoint-store modal-volume://NAME Volume
    # (v1), mounted read-write; the learner commits it after every cut (LATEST last).
    checkpoint_store_volume_name: str | None = None
    checkpoint_store_mount: str | None = None
    tape_volume_name: str | None = None
    tape_subdir: str | None = None
    # Model Volume (None = off): mounted read-only at model_volume_mount
    # (the Nebius model-store path, /mnt/yeto-models); holds HF snapshots
    # under hf/<name>/<rev[:8]>/ and torch_dist checkpoints (Flash-Next).
    model_volume_name: str | None = None
    model_volume_mount: str | None = None
    # Named Modal Secrets attached to the island function besides cfg.envs
    # (--modal-sandbox-secret); values never pass through the launcher.
    named_secrets: tuple[str, ...] = ()
    # Host resource overrides (None = per-GPU defaults below).
    cpu_override: int | None = None
    memory_gib_override: int | None = None
    # Container disk in GiB (None = Modal's default). Ray spills its object
    # store here (see yeto.launch.modal_islands.modal_ephemeral_disk_gib).
    ephemeral_disk_gib: int | None = None
    # Harbor agent islands (yeto.launch.harness_env): the image gets the
    # Harbor layer (harbor + boat-sdk, image_layer.modal_harbor_layer), and
    # rank 0 forwards the gate relay port through a Modal tunnel so sandboxes
    # outside Modal (boat) reach the Miles session server.
    harbor_layer: bool = False
    harbor_relay_port: int | None = None
    # which environment names the tunnel writes back. Miles' gate relay
    # (the default when unset) or verl's records proxy; ``harness_env``'s
    # ``harbor_callback_*_env`` chooses them from the run's flags.
    harbor_port_env: str | None = None
    harbor_base_env: str | None = None
    harbor_secret_env: str | None = None

    @property
    def function_name(self) -> str:
        return f"island-{self.learner_id}"

    @property
    def gpu_request(self) -> str:
        pin = "!" if self.gpu_exact and self.gpu in MODAL_EXACT_PINNABLE else ""
        return f"{MODAL_GPUS[self.gpu]}{pin}:{self.gpus_per_node}"

    @property
    def cpu_request(self) -> int:
        if self.cpu_override is not None:
            return int(self.cpu_override)
        return MODAL_CPU_CORES_PER_GPU * self.gpus_per_node

    @property
    def memory_request_mib(self) -> int:
        if self.memory_gib_override is not None:
            return int(self.memory_gib_override) * 1024
        return MODAL_MEMORY_GIB_PER_GPU * self.gpus_per_node * 1024

    def validate(self) -> None:
        validate_modal_shape(self.gpu, self.gpus_per_node, self.num_nodes)
        if self.ephemeral_disk_gib is not None and self.ephemeral_disk_gib < 1:
            raise ValueError("ephemeral_disk_gib must be >= 1")
        if self.training_mode == "rl":
            if not self.image_ref or not (re.fullmatch(r"[^\s@]+@sha256:[0-9a-fA-F]{64}", self.image_ref)
                                          or ENGINE_BUILT_IMAGE_RE.fullmatch(self.image_ref)):
                raise ValueError(
                    "RL islands on Modal must pin the Miles image by digest "
                    "(<repository>@sha256:<64 hex>), the same digest --rl-image gives sky"
                )
        # the layer goes on a Miles registry image or on an engine image
        # Modal builds itself whose backend has a Harbor layer recipe
        # (``harbor.image_layer.BACKENDS``; ``docker/harbor-layer/versions.json``
        # carries the per-backend constraint decisions). Earlier this refused
        # every engine-built image, which is exactly the verl one.
        if self.harbor_layer:
            if self.training_mode != "rl":
                raise ValueError("the Harbor layer goes on an island image (RL islands only)")
            built = ENGINE_BUILT_IMAGE_RE.fullmatch(self.image_ref or "")
            if built and built["backend"] not in HARBOR_LAYER_BACKENDS:
                raise ValueError(
                    f"no Harbor layer recipe for the {built['backend']!r} engine image "
                    f"(known: {sorted(HARBOR_LAYER_BACKENDS)})")
        if self.harbor_relay_port is not None and not self.harbor_layer:
            raise ValueError("harbor_relay_port is for Harbor agent islands (harbor_layer)")
        if self.harbor_relay_port is not None and not 0 < int(self.harbor_relay_port) <= 65535:
            raise ValueError(f"harbor_relay_port {self.harbor_relay_port} is not a TCP port")
        if (self.volume_name is None) != (self.volume_mount is None):
            raise ValueError("volume_name and volume_mount go together")
        if (self.tape_volume_name is None) != (self.tape_subdir is None):
            raise ValueError("tape_volume_name and tape_subdir go together")
        if self.tape_subdir is not None and (
            self.tape_subdir.startswith("/") or ".." in self.tape_subdir.split("/")
        ):
            raise ValueError(f"tape_subdir {self.tape_subdir!r} must be relative, without '..'")
        if self.tape_volume_name and self.volume_name == self.tape_volume_name:
            raise ValueError("the tape volume must differ from the checkpoint volume")
        if (self.checkpoint_store_volume_name is None) != (self.checkpoint_store_mount is None):
            raise ValueError("checkpoint_store_volume_name and checkpoint_store_mount go together")
        if self.checkpoint_store_volume_name and self.checkpoint_store_volume_name in (
                self.volume_name, self.tape_volume_name, self.model_volume_name):
            raise ValueError("the checkpoint store volume must differ from the other volumes")
        if (self.model_volume_name is None) != (self.model_volume_mount is None):
            raise ValueError("model_volume_name and model_volume_mount go together")
        if self.model_volume_name and self.model_volume_name in (self.volume_name, self.tape_volume_name):
            raise ValueError("the model volume must differ from the checkpoint/tape volumes")
        for target, source in self.extra_mounts.items():
            if not target.startswith("/"):
                raise ValueError(f"extra_mounts target {target} must be absolute")
            if not os.path.exists(os.path.expanduser(source)):
                raise ValueError(f"extra_mounts source {source} does not exist")

    def to_json(self) -> str:
        # The JSON travels into the container (fn.spawn): the registry login
        # stays with the launching process, it only feeds the image build.
        data = asdict(self)
        data.pop("registry_creds", None)
        return json.dumps(data, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "ModalIslandConfig":
        data = json.loads(text)
        data["pip_requirements"] = tuple(data.get("pip_requirements") or ())
        data["extra_mounts"] = dict(data.get("extra_mounts") or {})
        data["named_secrets"] = tuple(data.get("named_secrets") or ())
        return cls(**data)


# ``<backend>-build:<40-hex commit>``: an engine image Modal builds from the
# backend's own recipe (``yeto.rl.engine.backends`` role ``image``), pinned by the
# engine commit and the engine's lock file; there is no registry digest.
# ``<backend>-build:<commit>`` or ``<backend>-<variant>-build:<commit>`` (e.g.
# ``verl-megatron-build``, the verl image with the Megatron engine layers)
ENGINE_BUILT_IMAGE_RE = re.compile(
    r"(?P<backend>[a-z][a-z0-9]*)(?:-(?P<variant>[a-z][a-z0-9]*))?-build:(?P<commit>[0-9a-f]{40})")


def image_ref_from_rl_image(rl_image: str) -> str:
    """`--rl-image docker:<repo>@sha256:<hex>` -> the registry reference."""
    if ENGINE_BUILT_IMAGE_RE.fullmatch(rl_image or ""):
        return rl_image  # rl-verl-backend: built on Modal from a pinned engine commit
    ref = rl_image[len("docker:"):] if rl_image.startswith("docker:") else rl_image
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-fA-F]{64}", ref):
        raise ValueError(f"--rl-image must pin a digest (docker:<repo>@sha256:<64 hex>), got {rl_image!r}")
    return ref


# SkyPilot's private-registry login variables.  The launcher reads them from
# its environment (ports engine only) and hands them to SkyPilot as the
# resources' docker_login_config (used for `docker login` at provisioning)
# and to Modal as the ``from_registry`` pull secret -- not into task envs or
# the container environment.  Use a token scoped to read:packages only.
DOCKER_LOGIN_ENV_VARS = (
    "SKYPILOT_DOCKER_USERNAME",
    "SKYPILOT_DOCKER_PASSWORD",
    "SKYPILOT_DOCKER_SERVER",
)


def registry_host(image_ref: str) -> str:
    """Registry host of ``[docker:]<repo>[@digest]`` (Docker Hub default)."""
    ref = image_ref[len("docker:"):] if image_ref.startswith("docker:") else image_ref
    first = ref.split("/", 1)[0]
    if "/" in ref and ("." in first or ":" in first or first == "localhost"):
        return first
    return "docker.io"


def registry_credentials(image_ref: str | None, environ) -> dict[str, str] | None:
    """The SKYPILOT_DOCKER_* login from ``environ`` if it is for the
    registry ``image_ref`` lives on, else None (public image, or a login
    for some other registry).  A partial login is an error only when its
    server is this image's registry (as in SkyPilot)."""
    present = {k: environ[k] for k in DOCKER_LOGIN_ENV_VARS if environ.get(k)}
    if not present or not image_ref:
        return None
    server = re.sub(r"^https?://", "", present.get("SKYPILOT_DOCKER_SERVER", "")).rstrip("/")
    if server.split("/", 1)[0] != registry_host(image_ref):
        return None
    if len(present) != len(DOCKER_LOGIN_ENV_VARS):
        missing = sorted(set(DOCKER_LOGIN_ENV_VARS) - set(present))
        raise ValueError(f"registry login needs all of {DOCKER_LOGIN_ENV_VARS}; missing {missing}")
    return present


def skypilot_env(rank: int, container_ips: list[str], gpus_per_node: int) -> dict[str, str]:
    """The variables the sky task scripts read, emulated for a container."""
    return {
        "SKYPILOT_NODE_IPS": "\n".join(container_ips),
        "SKYPILOT_NUM_NODES": str(len(container_ips)),
        "SKYPILOT_NODE_RANK": str(rank),
        "SKYPILOT_NUM_GPUS_PER_NODE": str(gpus_per_node),
    }


def check_gpu_names(gpu: str, names: list[str], count: int) -> None:
    """Raise unless exactly ``count`` GPUs of type ``gpu`` are visible."""
    pattern = MODAL_GPU_NAME_PATTERNS[gpu]
    wrong = [n for n in names if not re.search(pattern, n)]
    if wrong or len(names) != count:
        raise RuntimeError(
            f"requested {count}x {gpu} (exact) but the container sees {names!r}"
        )


def gpu_model_matches(want: str, name: str) -> bool:
    """``name`` is the GPU model ``want`` names, not a longer model name that starts
    with it ("NVIDIA A10" matches "NVIDIA A10", not "NVIDIA A10G")."""
    return re.search(re.escape(want) + r"(?![\w-])", name) is not None


def check_gpu_model(want: str, names: list[str], count: int) -> None:
    """Raise unless exactly ``count`` GPUs of the model ``want`` are visible."""
    wrong = [n for n in names if not gpu_model_matches(want, n)]
    if wrong or len(names) != count:
        raise RuntimeError(f"requested {count}x {want!r} (--modal-gpu-name) but the container sees {names!r}")


def visible_gpu_names() -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=60,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def clustered_decorator(modal):
    """``modal.clustered`` (the GA multi-node API) when the installed client has
    it, else ``modal.experimental.clustered`` (clients before the GA).  Both take
    ``size`` and ``rdma``.  Raises when neither exists (a client too old for
    multi-node islands)."""
    dec = getattr(modal, "clustered", None)
    if dec is not None:
        return dec
    import importlib

    experimental = importlib.import_module("modal.experimental")
    dec = getattr(experimental, "clustered", None)
    if dec is None:
        raise RuntimeError("the installed modal client has neither modal.clustered nor "
                           "modal.experimental.clustered; upgrade it for multi-node islands")
    return dec


def cluster_info(modal):
    """The container's cluster info (rank, container ips): ``modal.get_cluster_info``
    when the client exports it, else ``modal.experimental.get_cluster_info``."""
    getter = getattr(modal, "get_cluster_info", None)
    if getter is None:
        import importlib

        getter = importlib.import_module("modal.experimental").get_cluster_info
    return getter()


def cluster_rank_and_ips(info) -> tuple[int, list[str]]:
    """Rank and node addresses from Modal's cluster info.  IPv4 first:
    `container_ips` are IPv6 on Modal, and the sky scripts build
    `"$MASTER_ADDR:6379"` (Ray) / torchrun endpoints that need a bare IPv4."""
    ipv4 = list(getattr(info, "container_ipv4_ips", None) or [])
    return int(info.rank), ipv4 or list(info.container_ips)


def mirror_base(pattern: str) -> Path:
    """The directory above a mirror glob's first wildcard: a mirrored file is named
    by its path below it, ``/`` -> ``.`` (``<dir>-*/x.json`` -> ``<dir>-abc.x.json``)."""
    wild = min((i for i, ch in enumerate(pattern) if ch in "*?["), default=len(pattern))
    prefix = pattern[:wild]
    return Path(prefix) if prefix.endswith("/") else Path(prefix).parent


class TapeSync:
    """Mirror tape files of ``src`` into ``dst`` and commit the Volume,
    every ``interval_s`` in a daemon thread and once more on ``stop()``.
    Copies whole files that changed (size or mtime); never deletes."""

    def __init__(self, src: str, dst: str, commit, interval_s: float = TAPE_SYNC_INTERVAL_S,
                 extra: dict[str, str] | None = None,
                 mirror_globs: tuple[str, ...] = ()) -> None:
        self.src, self.dst, self.commit, self.interval_s = Path(src), Path(dst), commit, interval_s
        self.mirror_globs = tuple(mirror_globs)  # absolute globs, flattened into dst
        self.extra = dict(extra or {})  # file name -> text written once
        self._seen: dict[str, tuple[int, int]] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.syncs = 0
        self.errors: list[str] = []
        # rl-resume-from-checkpoint 4.2: a re-run of the island in a new container
        # (preemption + resume) must not replace the previous container's tape files.
        # The k-th container to mirror into dst writes INCARNATION-<k>.txt and, for k > 0,
        # names its copies "<stem>.inc<k><suffix>" (k = 0 keeps the old names).
        self.incarnation: int | None = None

    def claim_incarnation(self) -> int:
        if self.incarnation is None:
            self.dst.mkdir(parents=True, exist_ok=True)
            taken = sorted(self.dst.glob("INCARNATION-*.txt"))
            k = len(taken)
            if k == 0 and any(p.is_file() and p.name.endswith(TAPE_SUFFIXES) for p in self.dst.iterdir()):
                k = 1  # files from a container that predates the markers
            marker = self.dst / f"INCARNATION-{k}.txt"
            marker.write_text(f"{os.environ.get('MODAL_TASK_ID', 'unknown')}\n", encoding="utf-8")
            self.incarnation = k
        return self.incarnation

    def _target_name(self, name: str) -> str:
        k = self.claim_incarnation()
        if k == 0:
            return name
        for suffix in TAPE_SUFFIXES:
            if name.endswith(suffix):
                return f"{name[:-len(suffix)]}.inc{k}{suffix}"
        return f"{name}.inc{k}"

    def sync_once(self) -> int:
        self.dst.mkdir(parents=True, exist_ok=True)
        self.claim_incarnation()
        for name, text in list(self.extra.items()):
            (self.dst / self._target_name(name)).write_text(text, encoding="utf-8")
            del self.extra[name]
        copied = 0
        if self.src.is_dir():
            for f in sorted(self.src.iterdir()):
                if f.is_file() and f.name.endswith(TAPE_SUFFIXES):
                    copied += self._copy_if_changed(f, f.name)
        for pattern in self.mirror_globs:
            root = Path(pattern).anchor or "."
            base = mirror_base(pattern)
            for f in sorted(Path(root).glob(str(Path(pattern).relative_to(root)))):
                if f.is_file() and f.name.endswith(TAPE_SUFFIXES):
                    copied += self._copy_if_changed(f, ".".join(f.relative_to(base).parts))
        self.commit()
        self.syncs += 1
        return copied

    def _copy_if_changed(self, f: Path, name: str) -> int:
        st = f.stat()
        if st.st_size > TAPE_MAX_FILE_BYTES:
            return 0
        key = (st.st_size, st.st_mtime_ns)
        if self._seen.get(name) == key:
            return 0
        target = self._target_name(name)
        tmp = self.dst / f".{target}.tmp"
        tmp.write_bytes(f.read_bytes())
        os.replace(tmp, self.dst / target)
        self._seen[name] = key
        return 1

    def _safe_sync(self) -> None:
        try:
            self.sync_once()
        except Exception as exc:  # noqa: BLE001 - the tape must never kill the island
            self.errors.append(repr(exc))
            print(f"[modal-tape] sync failed: {exc!r}", flush=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._safe_sync()

    def start(self) -> "TapeSync":
        self._safe_sync()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="modal-tape")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 60)
        self._safe_sync()


def _volume_commit(volume_name: str):
    def commit() -> None:
        import modal

        modal.Volume.from_name(volume_name).commit()

    return commit


def container_command(run_script: str) -> list[str]:
    """How the island's run script is executed inside the container."""
    return ["bash", "-lc", f"cd {shlex.quote(CONTAINER_WORKDIR)} && {run_script}"]


CGROUP_ROOT = "/sys/fs/cgroup"


def _read_int(path: str):
    try:
        with open(path) as f:
            raw = f.read().strip()
    except Exception:  # noqa: BLE001
        return None
    if raw == "max":
        return "max"
    try:
        return int(raw)
    except ValueError:
        return None


def _read_kv(path: str) -> dict:
    out: dict = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                    out[parts[0]] = int(parts[1])
    except Exception:  # noqa: BLE001
        pass
    return out


def _own_cgroup_dirs(root: str, proc_cgroup: str) -> tuple[list[str], list[str]]:
    """(v2 dirs, v1 memory dirs) to try, own cgroup first, then the root."""
    v2, v1 = [], []
    try:
        with open(proc_cgroup) as f:
            for line in f:
                _, ctrl, rel = line.rstrip("\n").split(":", 2)
                rel = rel.lstrip("/")
                if ctrl == "":
                    v2.append(os.path.join(root, rel))
                elif "memory" in ctrl.split(","):
                    v1.append(os.path.join(root, "memory", rel))
    except Exception:  # noqa: BLE001
        pass
    v2.append(root)
    v1.append(os.path.join(root, "memory"))
    return v2, v1


def _cgroup_mem(root: str = CGROUP_ROOT, proc_cgroup: str = "/proc/self/cgroup") -> dict:
    """Container memory from cgroup v2 (memory.current/peak/max/events) or,
    failing that, cgroup v1 (memory.usage_in_bytes/max_usage_in_bytes/
    limit_in_bytes, oom_control). Keys stay None when nothing is readable."""
    out = {"cgroup_version": None, "cgroup_current": None, "cgroup_peak": None,
           "cgroup_max": None, "cgroup_oom_kill": None, "cgroup_oom": None}
    v2, v1 = _own_cgroup_dirs(root, proc_cgroup)
    for d in v2:
        cur = _read_int(os.path.join(d, "memory.current"))
        if isinstance(cur, int):
            ev = _read_kv(os.path.join(d, "memory.events"))
            out.update(cgroup_version=2, cgroup_current=cur,
                       cgroup_peak=_read_int(os.path.join(d, "memory.peak")),
                       cgroup_max=_read_int(os.path.join(d, "memory.max")),
                       cgroup_oom_kill=ev.get("oom_kill"), cgroup_oom=ev.get("oom"))
            return out
    for d in v1:
        cur = _read_int(os.path.join(d, "memory.usage_in_bytes"))
        if isinstance(cur, int):
            ctl = _read_kv(os.path.join(d, "memory.oom_control"))
            out.update(cgroup_version=1, cgroup_current=cur,
                       cgroup_peak=_read_int(os.path.join(d, "memory.max_usage_in_bytes")),
                       cgroup_max=_read_int(os.path.join(d, "memory.limit_in_bytes")),
                       cgroup_oom_kill=ctl.get("oom_kill"), cgroup_oom=_read_int(os.path.join(d, "memory.failcnt")))
            return out
    return out


def _proc_rss_sum(proc: str = "/proc") -> int | None:
    """Sum of VmRSS over every visible process (container view; cgroup-free fallback)."""
    total, seen = 0, 0
    try:
        names = os.listdir(proc)
    except Exception:  # noqa: BLE001
        return None
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc, name, "status")) as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) * 1024
                        seen += 1
                        break
        except Exception:  # noqa: BLE001
            continue
    return total if seen else None


def _host_mem_used_bytes() -> dict:
    """Container-visible host memory: /proc/meminfo (MemTotal - MemAvailable),
    the container's cgroup memory (v2, else v1; incl. limit and OOM-kill
    count) and the summed RSS of all visible processes. Unreadable -> None."""
    out: dict = {}
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                info[k] = int(v.split()[0]) * 1024
        out["meminfo_total"] = info.get("MemTotal")
        out["meminfo_used"] = info.get("MemTotal", 0) - info.get("MemAvailable", 0)
    except Exception:  # noqa: BLE001 - advisory
        pass
    out.update(_cgroup_mem())
    out["proc_rss_sum"] = _proc_rss_sum()
    return out


HOSTMEM_DEFAULT_MULTINODE_S = 30.0


def hostmem_interval_s(cfg) -> float | None:
    """Sampling interval: env YETO_MODAL_HOSTMEM_SAMPLE_S wins ("0" disables);
    otherwise every node of a multi-node island is sampled by default."""
    raw = (cfg.envs or {}).get("YETO_MODAL_HOSTMEM_SAMPLE_S")
    if raw is not None and str(raw).strip() != "":
        v = float(raw)
        return v if v > 0 else None
    return HOSTMEM_DEFAULT_MULTINODE_S if cfg.num_nodes > 1 else None


class HostMemSampler:
    """Append host memory and nvidia-smi memory.used / utilization.gpu every
    interval to a .jsonl in the tape dir (so the tape Volume carries it home)
    and print the peaks at exit. Opt-in via env YETO_MODAL_HOSTMEM_SAMPLE_S;
    on by default for multi-node islands (``hostmem_interval_s``), because the
    driver's ``rl_resource_sample`` only covers the node the driver runs on
    and a disaggregated island's rollout node would otherwise go unsampled.
    Starts at container start, so the startup phase (weight load, Ray, engine
    init) is covered too."""

    def __init__(self, interval_s: float, path: str, node_rank: int | None = None):
        self.interval_s, self.path = max(1.0, interval_s), path
        self.node_rank = node_rank
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_host = 0
        self.peak_gpu: list[int] = []

    def sample(self) -> dict:
        rec = {"event": "modal_host_sample", "time_unix": time.time(), **_host_mem_used_bytes()}
        if self.node_rank is not None:
            rec["node_rank"] = self.node_rank
        try:
            res = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20)
            rows = [[x.strip() for x in line.split(",")] for line in res.stdout.splitlines() if line.strip()]
            rec["gpu_mem_used_mib"] = [int(r[0]) for r in rows]
            rec["gpu_util_pct"] = [int(r[1]) if len(r) > 1 and r[1].isdigit() else None for r in rows]
        except Exception:  # noqa: BLE001
            rec["gpu_mem_used_mib"] = None
            rec["gpu_util_pct"] = None
        used = max(v if isinstance(v, int) else 0
                   for v in (rec.get("meminfo_used"), rec.get("cgroup_current")))
        self.peak_host = max(self.peak_host, used)
        for i, v in enumerate(rec["gpu_mem_used_mib"] or []):
            if i >= len(self.peak_gpu):
                self.peak_gpu.append(0)
            self.peak_gpu[i] = max(self.peak_gpu[i], v)
        return rec

    def _loop(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        while True:
            try:
                rec = self.sample()
                with open(self.path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            except Exception:  # noqa: BLE001
                pass
            if self._stop.wait(self.interval_s):
                return

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True, name="modal-hostmem")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
        print(f"[modal-hostmem] peak host used {self.peak_host / 2**30:.1f} GiB; "
              f"peak gpu used MiB {self.peak_gpu}", flush=True)


NCCL_TRACE_PREFIX_DEFAULT = "/tmp/nccl_trace_rank_"
PY_SPY_CANDIDATES = ("py-spy", "/opt/sglang/bin/py-spy")


def python_pids(proc: str = "/proc", limit: int | None = 200) -> list[tuple[int, str]]:
    """(pid, command line cut to ``limit`` chars) of every Python or Ray worker process except this one."""
    out = []
    for name in os.listdir(proc):
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            with open(os.path.join(proc, name, "cmdline"), "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        if cmd.startswith("ray::") or "python" in cmd.split(" ", 1)[0]:
            out.append((int(name), cmd if limit is None else cmd[:limit]))
    return sorted(out)


class HangStackDumper:
    """Capture every Python process's stack when a collective times out.

    Opt-in via env ``YETO_HANG_STACK_DUMP=1``.  PyTorch's NCCL watchdog
    writes a flight-recorder file (``TORCH_NCCL_DEBUG_INFO_TEMP_FILE`` +
    rank) on a collective timeout when ``TORCH_NCCL_DUMP_ON_TIMEOUT=1``.
    The rank that timed out then aborts, but a peer stuck on the host side
    (TP rank 1 never enqueued the reduce-scatter) prints nothing.
    This thread polls for the flight-recorder file and, on its first
    appearance, runs ``py-spy dump`` on every Python process in the
    container, twice (``repeat_s`` apart, to tell a hang from slow
    progress).  Output goes to the tape dir so the tape Volume carries it
    home."""

    def __init__(self, out_dir: str, rank: int, *, trace_prefix: str = NCCL_TRACE_PREFIX_DEFAULT,
                 poll_s: float = 5.0, repeat_s: float = 20.0, py_spy: str | None = None,
                 proc: str = "/proc"):
        self.out_dir, self.rank, self.trace_prefix = out_dir, rank, trace_prefix
        self.poll_s, self.repeat_s, self.proc = poll_s, repeat_s, proc
        self.py_spy = py_spy or next((p for p in (_which(c) for c in PY_SPY_CANDIDATES) if p), None)
        self.dumps = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_env(cls, env: dict, out_dir: str, rank: int) -> "HangStackDumper | None":
        if str(env.get("YETO_HANG_STACK_DUMP", "")).strip() not in {"1", "true", "yes"}:
            return None
        prefix = env.get("TORCH_NCCL_DEBUG_INFO_TEMP_FILE") or NCCL_TRACE_PREFIX_DEFAULT
        return cls(out_dir, rank, trace_prefix=prefix)

    def triggered(self) -> list[str]:
        folder, stem = os.path.split(self.trace_prefix)
        try:
            return sorted(os.path.join(folder, n) for n in os.listdir(folder or ".") if n.startswith(stem))
        except OSError:
            return []

    def python_pids(self) -> list[tuple[int, str]]:
        return python_pids(self.proc)

    def dump(self, reason: str) -> str:
        self.dumps += 1
        path = os.path.join(self.out_dir, f"hang-stacks-rank{self.rank}-{self.dumps}.txt")
        os.makedirs(self.out_dir, exist_ok=True)
        with open(path, "w") as f:
            f.write(f"# {reason} at {time.time():.3f} (py-spy={self.py_spy})\n")
            for pid, cmd in self.python_pids():
                f.write(f"\n===== pid {pid}: {cmd}\n")
                f.flush()
                if self.py_spy is None:
                    f.write("py-spy not found\n")
                    continue
                try:
                    res = subprocess.run([self.py_spy, "dump", "--pid", str(pid)],
                                         capture_output=True, text=True, timeout=60)
                    f.write(res.stdout + res.stderr)
                except (OSError, subprocess.SubprocessError) as exc:
                    f.write(f"py-spy failed: {exc}\n")
        print(f"[modal-hang-stacks] rank {self.rank}: {reason}; wrote {path}", flush=True)
        return path

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_s):
            files = self.triggered()
            if files:
                self.dump(f"NCCL flight-recorder file(s) {files}")
                if not self._stop.wait(self.repeat_s):
                    self.dump("repeat")
                return

    def start(self) -> None:
        print(f"[modal-hang-stacks] rank {self.rank}: watching {self.trace_prefix}* "
              f"(py-spy={self.py_spy})", flush=True)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="modal-hang-stacks")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


STACK_SAMPLE_MATCH_DEFAULT = "island_entry"  # yeto.rl.adapters.<backend>.island_entry
STACK_SAMPLE_KEEP_DEFAULT = 20
PR_SET_PTRACER = 0x59616D61
PR_SET_PTRACER_ANY = (1 << 64) - 1  # (unsigned long)-1


def stack_sample_interval_s(env) -> float | None:
    """Env YETO_STACK_SAMPLE_S: seconds between periodic stack samples; unset, "" or <= 0 = off."""
    raw = str((env or {}).get("YETO_STACK_SAMPLE_S", "")).strip()
    if not raw:
        return None
    value = float(raw)
    return value if value > 0 else None


def allow_any_ptracer(env=None) -> bool | None:
    """Let any process in the container ptrace this one, when periodic stack sampling is on.

    A Modal (gVisor) container runs with Yama ptrace_scope=1 and without
    CAP_SYS_PTRACE.  py-spy started by the runner is a sibling of the island
    driver, not its ancestor, so it gets EACCES ("Failed to copy Py_Version
    symbol"; seen on CPU, T4 and 1xH200 containers).  After the target calls
    prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY), py-spy dumps it (a
    400-thread process in 0.1-0.3 s).  The island entry calls this at start.
    Returns None when sampling is off, else whether the prctl succeeded."""
    if stack_sample_interval_s(os.environ if env is None else env) is None:
        return None
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        ok = libc.prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0) == 0
    except (OSError, AttributeError):
        ok = False
    print(f"[yeto-stack-sample] pid {os.getpid()}: PR_SET_PTRACER_ANY {'set' if ok else 'failed'}", flush=True)
    return ok


class PeriodicStackSampler:
    """Every ``interval_s``, ``py-spy dump`` each Python process whose command
    line contains ``match`` (default: the island driver) into a ring of
    ``keep`` files in the tape dir, and append one index line per round.

    Motivation: a 120B island driver died of SIGSEGV in many threads at
    once; neither Ray's Abseil handler nor faulthandler finished printing, so
    the only stacks left are those sampled before the crash.  Opt-in via env
    ``YETO_STACK_SAMPLE_S`` (seconds; unset or 0 = off).  Other env:
    ``YETO_STACK_SAMPLE_MATCH`` (substring, default ``island_entry``),
    ``YETO_STACK_SAMPLE_KEEP`` (ring size, default 20),
    ``YETO_STACK_SAMPLE_NATIVE=1`` (add ``--native``),
    ``YETO_STACK_SAMPLE_NONBLOCKING=1`` (add ``--nonblocking``: the target is
    not paused; default py-spy pauses it, measured 0.1-0.3 s for 400 threads).
    The target must allow the ptrace first (``allow_any_ptracer``).  Files:
    ``stack-samples-rank<R>-<slot>.txt`` and ``stack-samples-rank<R>.jsonl``
    (round, slot, time, pids, return codes, seconds: the newest round is the
    last line)."""

    def __init__(self, out_dir: str, rank: int, *, interval_s: float,
                 match: str = STACK_SAMPLE_MATCH_DEFAULT, keep: int = STACK_SAMPLE_KEEP_DEFAULT,
                 native: bool = False, nonblocking: bool = False, timeout_s: float = 60.0,
                 py_spy: str | None = None, proc: str = "/proc"):
        if interval_s <= 0 or keep < 1:
            raise ValueError("stack sampler needs interval_s > 0 and keep >= 1")
        self.out_dir, self.rank, self.interval_s, self.match = out_dir, rank, interval_s, match
        self.keep, self.native, self.nonblocking, self.timeout_s = keep, native, nonblocking, timeout_s
        self.py_spy = py_spy or next((p for p in (_which(c) for c in PY_SPY_CANDIDATES) if p), None)
        self.proc = proc
        self.rounds = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_env(cls, env: dict, out_dir: str, rank: int) -> "PeriodicStackSampler | None":
        interval = stack_sample_interval_s(env)
        if interval is None:
            return None
        flag = lambda name: str(env.get(name, "")).strip() in {"1", "true", "yes"}  # noqa: E731
        return cls(out_dir, rank, interval_s=interval,
                   match=str(env.get("YETO_STACK_SAMPLE_MATCH") or STACK_SAMPLE_MATCH_DEFAULT),
                   keep=int(env.get("YETO_STACK_SAMPLE_KEEP") or STACK_SAMPLE_KEEP_DEFAULT),
                   native=flag("YETO_STACK_SAMPLE_NATIVE"), nonblocking=flag("YETO_STACK_SAMPLE_NONBLOCKING"))

    def command(self, pid: int) -> list[str]:
        return [self.py_spy or "py-spy", "dump", "--pid", str(pid),
                *(["--native"] if self.native else []), *(["--nonblocking"] if self.nonblocking else [])]

    def targets(self) -> list[tuple[int, str]]:
        return [(pid, cmd[:200]) for pid, cmd in python_pids(self.proc, limit=None) if self.match in cmd]

    def sample(self) -> dict:
        """One round: dump every target into the next ring slot."""
        slot = self.rounds % self.keep
        self.rounds += 1
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f"stack-samples-rank{self.rank}-{slot:02d}.txt")
        rec: dict = {"round": self.rounds, "slot": slot, "t": round(time.time(), 3), "pids": [], "rc": [],
                     "secs": []}
        with open(path, "w") as f:
            f.write(f"# round {self.rounds} at {rec['t']} (py-spy={self.py_spy}, match={self.match!r})\n")
            for pid, cmd in self.targets():
                f.write(f"\n===== pid {pid}: {cmd}\n")
                f.flush()
                t0 = time.monotonic()
                if self.py_spy is None:
                    rc: int | str = "no py-spy"
                    f.write("py-spy not found\n")
                else:
                    try:
                        res = subprocess.run(self.command(pid), capture_output=True, text=True,
                                             timeout=self.timeout_s)
                        rc = res.returncode
                        f.write(res.stdout + res.stderr)
                    except (OSError, subprocess.SubprocessError) as exc:
                        rc = type(exc).__name__
                        f.write(f"py-spy failed: {exc}\n")
                rec["pids"].append(pid)
                rec["rc"].append(rc)
                rec["secs"].append(round(time.monotonic() - t0, 3))
        with open(os.path.join(self.out_dir, f"stack-samples-rank{self.rank}.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.sample()
            except Exception as exc:  # noqa: BLE001 - sampling must never take the island down
                print(f"[yeto-stack-sample] rank {self.rank}: round failed: {exc!r}", flush=True)

    def start(self) -> None:
        print(f"[yeto-stack-sample] rank {self.rank}: every {self.interval_s:g} s, match {self.match!r}, "
              f"keep {self.keep} (py-spy={self.py_spy})", flush=True)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="yeto-stack-sample")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


# a gVisor process that touches more than about 2**22 non-adjacent
# pages gets SIGSEGV (host mapping limit; measured 4,063,232-4,194,304 pages on
# Modal CPU, T4 and 1xH200 containers, all "4.19.0-gvisor").  Multi-container
# islands report "5.15.0-gvisor" and could not be probed without a 16-GPU run.
# This child touches every other page of a PROT_NONE reservation (each touched
# page is its own mapping) and prints progress, so its last line brackets the
# limit; it uses one page of memory (4 KiB on x86) per page and only kills itself.
HOST_MAP_PROBE_SCRIPT = r"""
import ctypes, faulthandler, mmap, sys, time
faulthandler.enable()
n, report = int(sys.argv[1]), int(sys.argv[2])
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
page = mmap.PAGESIZE  # 16 KiB on Apple Silicon: mprotect needs page-aligned addresses
base = libc.mmap(None, 2 * n * page, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
if base in (None, ctypes.c_void_p(-1).value):
    print("MAPPROBE mmap_failed errno=%d" % ctypes.get_errno(), flush=True)
    sys.exit(2)
print("MAPPROBE start pages=%d" % n, flush=True)
t0 = time.time()
for i in range(n):
    addr = base + 2 * i * page
    if libc.mprotect(addr, page, mmap.PROT_READ | mmap.PROT_WRITE) != 0:
        print("MAPPROBE mprotect_failed touched=%d errno=%d" % (i, ctypes.get_errno()), flush=True)
        sys.exit(3)
    ctypes.memset(addr, 1, 1)
    if (i + 1) % report == 0:
        print("MAPPROBE touched=%d secs=%.1f" % (i + 1, time.time() - t0), flush=True)
print("MAPPROBE ok touched=%d secs=%.1f" % (n, time.time() - t0), flush=True)
"""


def start_host_map_probe(env: dict, rank: int, out_dir: str, *, python: str | None = None):
    """Opt-in via env YETO_HOST_MAP_PROBE_PAGES=<pages> (unset or 0 = off): on
    rank 0 only, run HOST_MAP_PROBE_SCRIPT in the background and log to
    ``host-map-probe-rank0.log`` in the tape dir (last line: the exit code).
    Returns the watcher thread, or None when off."""
    raw = str((env or {}).get("YETO_HOST_MAP_PROBE_PAGES", "")).strip()
    pages = int(raw) if raw else 0
    if pages <= 0 or rank != 0:
        return None
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"host-map-probe-rank{rank}.log")
    report = max(1, min(131072, pages // 8))
    log = open(path, "w")
    proc = subprocess.Popen([python or sys.executable, "-c", HOST_MAP_PROBE_SCRIPT, str(pages), str(report)],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def wait() -> None:
        rc = proc.wait()
        log.write(f"MAPPROBE exit rc={rc}\n")
        log.close()
        print(f"[yeto-host-map-probe] rank {rank}: exit rc={rc} ({path})", flush=True)

    print(f"[yeto-host-map-probe] rank {rank}: {pages} pages, pid {proc.pid} -> {path}", flush=True)
    thread = threading.Thread(target=wait, daemon=True, name="yeto-host-map-probe")
    thread.start()
    return thread


def _which(cmd: str) -> str | None:
    import shutil

    return cmd if os.path.isabs(cmd) and os.access(cmd, os.X_OK) else shutil.which(cmd)


def island_main(cfg_json: str) -> int:
    """Body of the Modal function: runs in the container. Returns the run
    script's exit code (nonzero raises so Modal records the failure, except
    :data:`~yeto.config_errors.CONFIG_ERROR_EXIT` and
    :data:`~yeto.config_errors.ISLAND_STOP_EXIT`: returned, so Modal's retries do
    not run a configuration the island refused, or an island a trainer breaker or a
    strict check stopped, again; :meth:`ModalOps.status` reads that return value as
    FAILED)."""
    cfg = ModalIslandConfig.from_json(cfg_json)
    if cfg.num_nodes > 1:
        import modal

        info = cluster_info(modal)
        rank, ips = cluster_rank_and_ips(info)
        all_ips = {"container_ips": list(getattr(info, "container_ips", []) or []),
                   "container_ipv4_ips": list(getattr(info, "container_ipv4_ips", []) or [])}
    else:
        rank, ips, all_ips = 0, ["127.0.0.1"], {}
    env = {**os.environ, **cfg.envs, **skypilot_env(rank, ips, cfg.gpus_per_node), "HOME": "/root"}
    # rl-resume-from-checkpoint: the learner's own Python cannot import the Modal client
    # ("No module named 'grpclib'"); it commits the store Volume through this
    # runner's interpreter and import path instead.
    env["YETO_MODAL_PYTHON"] = sys.executable
    env["YETO_MODAL_SYSPATH"] = os.pathsep.join(p for p in sys.path if p)
    print(f"[modal-island {cfg.learner_id}] rank {rank}/{len(ips)} starting (node ips {ips})", flush=True)
    # The launcher watches this line: a second, different id on the same call means Modal
    # moved the island to a new container (preemption / reschedule) and re-ran the script;
    # a second attempt token with the same id means Modal re-ran it in this container.
    print(f"[modal-island {cfg.learner_id}] rank {rank} container {os.environ.get('MODAL_TASK_ID', 'unknown')} "
          f"attempt {secrets.token_hex(4)}", flush=True)
    tape = None
    if cfg.tape_volume_name and cfg.tape_subdir:
        os.makedirs(TAPE_SOURCE_DIR, exist_ok=True)
        tape = TapeSync(
            TAPE_SOURCE_DIR, f"{TAPE_MOUNT}/{cfg.tape_subdir}/rank{rank}",
            _volume_commit(cfg.tape_volume_name), mirror_globs=TAPE_MIRROR_GLOBS,
        )
        # 0 for the island's first container, k for its k-th re-run (test-only
        # fault injection exits only in the first one).
        env["YETO_MODAL_INCARNATION"] = str(tape.claim_incarnation())
    hostmem = None
    interval = hostmem_interval_s(cfg)
    if interval is not None:
        hostmem = HostMemSampler(interval, f"{TAPE_SOURCE_DIR}/modal-hostmem-rank{rank}.jsonl",
                                 node_rank=rank)
        hostmem.start()
    stacks = HangStackDumper.from_env(env, TAPE_SOURCE_DIR, rank)
    if stacks is not None:
        stacks.start()
    sampler = PeriodicStackSampler.from_env(env, TAPE_SOURCE_DIR, rank)
    if sampler is not None:
        sampler.start()
    start_host_map_probe(env, rank, TAPE_SOURCE_DIR)
    peers = None
    if cfg.num_nodes > 1 and rank == 0:
        try:
            peers = PeerFailureRelay(port=peer_failure_port(env)).start()
        except OSError as exc:  # the island still runs; a peer failure is then seen late
            print(f"[modal-island] peer failure relay not started ({exc})", flush=True)
    try:
        with harbor_relay_tunnel(cfg, rank, env):
            return _island_body(cfg, rank, ips, all_ips, env, tape, peers=peers)
    except Exception as exc:
        # the launcher watches this line: Modal may re-run the input (function retries)
        # in this same container, and the call's log stream may not carry that run
        print(f"[modal-island {cfg.learner_id}] rank {rank} attempt failed: {type(exc).__name__}: {exc}",
              flush=True)
        if cfg.num_nodes > 1 and rank > 0 and ips:
            # rank 0 holds the island's Modal call: without this it keeps starting
            # (Ray head, placement group, model load) until an outside timeout
            send_peer_failure(ips[0], peer_failure_port(env), rank, str(exc))
        if peers is not None and peers.failure is not None \
                and str(exc) != peers.failure_message(cfg.learner_id):
            raise RuntimeError(peers.failure_message(cfg.learner_id)) from exc
        raise
    finally:
        if peers is not None:
            peers.stop()
        if sampler is not None:
            sampler.stop()
        if stacks is not None:
            stacks.stop()
        if hostmem is not None:
            hostmem.stop()
        if tape is not None:
            tape.stop()
            print(f"[modal-tape] rank {rank}: {tape.syncs} commit(s) to "
                  f"{cfg.tape_volume_name}:{cfg.tape_subdir}/rank{rank}, errors {len(tape.errors)}",
                  flush=True)


@contextlib.contextmanager
def harbor_relay_tunnel(cfg: ModalIslandConfig, rank: int, env: dict, forward=None):
    """Rank 0 of a Harbor agent island: forward the gate relay port through a
    Modal tunnel for the island's lifetime and give the relay its public base
    and a fresh path secret (``harbor_agent.relay_settings``). The secret is
    made here, in the container, and only its file path is in ``env``. Other
    ranks and other islands: no tunnel, ``env`` unchanged."""
    if cfg.harbor_relay_port is None or rank != 0:
        yield
        return
    from yeto.rl.harness.gateway.relay_env import (
        RELAY_PORT_ENV, RELAY_PUBLIC_BASE_ENV, RELAY_SECRET_FILE_ENV)

    # the verl islands tunnel the records proxy instead of the gate
    # relay; the config names which environment the tunnel writes back.
    port_env = cfg.harbor_port_env or RELAY_PORT_ENV
    base_env = cfg.harbor_base_env or RELAY_PUBLIC_BASE_ENV
    secret_env = cfg.harbor_secret_env or RELAY_SECRET_FILE_ENV
    if forward is None:
        import modal

        forward = modal.forward
    with forward(int(cfg.harbor_relay_port)) as tunnel:
        fd = os.open(HARBOR_RELAY_SECRET_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(secrets.token_urlsafe(24))
        env[port_env] = str(int(cfg.harbor_relay_port))
        env[base_env] = tunnel.url
        env[secret_env] = HARBOR_RELAY_SECRET_PATH
        print(f"[modal-island {cfg.learner_id}] harbor relay port {cfg.harbor_relay_port} "
              f"tunnelled at {tunnel.url}", flush=True)
        yield


EPHEMERAL_PORT_RANGE = "/proc/sys/net/ipv4/ip_local_port_range"
# Linux's default ephemeral range. A Modal (gVisor) container starts with 16000-65535,
# which covers the ports Miles hands to engines, routers and the trainer master
# (20000+) after probing them free: a connection opened in between (NCCL, torch
# c10d, a health check) can take one, and the engine's later bind fails with
# "[Errno 98] address already in use" (seen on 3 of 3 sampler island
# starts; CPU probe: about 1.5% of outgoing connections got a port in 20000-20999).
LINUX_EPHEMERAL_PORTS = (32768, 60999)


def narrow_ephemeral_ports(path: str = EPHEMERAL_PORT_RANGE,
                           target: tuple[int, int] = LINUX_EPHEMERAL_PORTS) -> str:
    """Move the container's ephemeral port range to ``target`` when it starts below
    it (the container is the island's own; Ray's worker ports 10002-19999 and
    Miles' ports stay outside). Returns a line for the island log; a range that
    cannot be read or written is reported, not fatal."""
    try:
        before = tuple(int(v) for v in open(path).read().split()[:2])
    except (OSError, ValueError) as exc:
        return f"ephemeral ports: unreadable ({exc})"
    if before[0] >= target[0]:
        return f"ephemeral ports {before[0]}-{before[1]}: kept"
    try:
        with open(path, "w") as handle:
            handle.write(f"{target[0]} {target[1]}")
        after = tuple(int(v) for v in open(path).read().split()[:2])
    except (OSError, ValueError) as exc:
        return f"ephemeral ports {before[0]}-{before[1]}: not narrowed ({exc})"
    return f"ephemeral ports {before[0]}-{before[1]} -> {after[0]}-{after[1]}"


def _island_body(cfg: ModalIslandConfig, rank: int, ips: list[str], all_ips: dict,
                 env: dict, tape: "TapeSync | None", *, peers: "PeerFailureRelay | None" = None) -> int:
    try:
        names = visible_gpu_names()
    except (OSError, subprocess.SubprocessError) as exc:
        if cfg.gpu_exact or cfg.gpu_name:
            raise RuntimeError(f"island {cfg.learner_id}: cannot read GPU names: {exc}") from exc
        names = []
    print(f"[modal-island {cfg.learner_id}] requested {cfg.gpu_request}, got {names}", flush=True)
    if tape is not None:
        tape.extra["modal-node.json"] = json.dumps({
            "rank": rank, "node_ips": ips, **all_ips, "hostname": socket.gethostname(),
            "gpu_request": cfg.gpu_request, "gpu_names": names,
            "start_unix": time.time(),
        }, sort_keys=True) + "\n"
        tape.start()
    if cfg.gpu_exact:
        check_gpu_names(cfg.gpu, names, cfg.gpus_per_node)
    if cfg.gpu_name:
        check_gpu_model(cfg.gpu_name, names, cfg.gpus_per_node)
    print(f"[modal-island {cfg.learner_id}] {narrow_ephemeral_ports()}", flush=True)

    def peer_check() -> None:
        if peers is not None and peers.failure is not None:
            raise RuntimeError(peers.failure_message(cfg.learner_id))

    if cfg.setup_script:
        peer_check()
        code = subprocess.call(container_command(cfg.setup_script), env=env)
        peer_check()
        if code != 0:
            raise RuntimeError(f"island {cfg.learner_id} rank {rank} setup exited with {code}")
    peer_check()
    code = run_island_script(container_command(cfg.run_script), env)
    peer_check()
    if code == CONFIG_ERROR_EXIT:
        # the island refused its launch options: every retry would fail the same way.
        # A returned value ends the Modal call without a retry (a raise would be retried).
        print(f"[modal-island {cfg.learner_id}] rank {rank} exited with {code}: configuration "
              "error, not retried", flush=True)
        return code
    if code == ISLAND_STOP_EXIT:
        # a trainer breaker, a strict check or the syncer's refusal stopped the island: a retry
        # stops the same way and bills the container meanwhile. Returned, not raised: no retry.
        print(f"[modal-island {cfg.learner_id}] rank {rank} exited with {code}: deterministic stop "
              f"({ISLAND_STOP_MARKER} in its log), not retried", flush=True)
        return code
    if code != 0:
        raise RuntimeError(f"island {cfg.learner_id} rank {rank} exited with {code}")
    return code


def _is_droppable(env: dict) -> bool:
    from yeto.cloud import droppable

    doc = droppable.env_role(env)
    return bool(doc) and doc.get("role") == droppable.DROPPABLE


def run_island_script(cmd: list[str], env: dict, *, popen=subprocess.Popen, signal_mod=None,
                      killpg=None) -> int:
    """Run the island script. rl-spot-cost-saving 5.2: on a droppable island Modal's
    reclaim signal (SIGINT/SIGTERM, also from ``modal container stop``) reaches only
    this function's process; the learner runs as a grandchild (``bash -lc``). Here
    the script gets its own process group and both signals are forwarded to that
    group, so the learner's reclaim listener LEAVEs. Then this process keeps waiting
    for the script (the cloud kills the container later). Other islands: plain call."""
    import signal as _signal

    sig = signal_mod or _signal
    if not _is_droppable(env):
        # in-flight save (4.1) and sampler islands (the launcher sets the marker
        # path) both turn the reclaim signal into the marker file
        if env.get("YETO_SPOT_INFLIGHT_SAVE_DIR") or env.get("YETO_SPOT_RECLAIM_MARKER"):
            return _run_forwarding_to_learner(cmd, env, popen=popen, sig=sig)
        return subprocess.call(cmd, env=env) if popen is subprocess.Popen else popen(cmd, env=env).wait()
    killpg = killpg or os.killpg
    proc = popen(cmd, env=env, start_new_session=True)

    def forward(num, _frame):
        print(f"[modal-island] signal {num}: forwarded to the island script group {proc.pid}", flush=True)
        try:
            killpg(proc.pid, num)
        except (ProcessLookupError, PermissionError) as exc:
            print(f"[modal-island] forward failed: {exc}", flush=True)

    for name in ("SIGINT", "SIGTERM"):
        sig.signal(getattr(sig, name), forward)
    return proc.wait()


def _run_forwarding_to_learner(cmd: list[str], env: dict, *, popen, sig, clock=time.time) -> int:
    """rl-spot-cost-saving 4.1: with ``YETO_SPOT_INFLIGHT_SAVE_DIR`` set, the reclaim
    signal (SIGINT/SIGTERM, also from ``modal container stop``) is turned into a
    marker file the learner's watcher thread picks up. Nothing is signalled: the
    learner and the Ray processes keep running until the platform kills the
    container, so the rollout executor can answer the in-flight export."""
    path = env.get("YETO_SPOT_RECLAIM_MARKER") or "/tmp/yeto-reclaim-requested"
    rank, node_ips = _node_rank_and_ips(env)
    relay = None
    if rank == 0 and len(node_ips) > 1:
        # the driver runs on rank 0; a reclaim of a rank>0 container reaches
        # it only through this relay (the peer runner sends its signal over the cluster net)
        relay = ReclaimRelay(lambda num, peer: _write_reclaim_marker(path, num, clock, from_rank=peer),
                             port=reclaim_relay_port(env)).start()
    try:  # the relay stops on every exit, also when the learner fails to start
        proc = popen(cmd, env=env)

        def forward(num, _frame):
            _write_reclaim_marker(path, num, clock, from_rank=rank)
            if rank > 0 and node_ips:
                send_reclaim_to_rank0(node_ips[0], reclaim_relay_port(env), num, rank)

        for name in ("SIGINT", "SIGTERM"):
            sig.signal(getattr(sig, name), forward)
        return proc.wait()
    finally:
        if relay is not None:
            relay.stop()


RECLAIM_RELAY_PORT_ENV = "YETO_RECLAIM_RELAY_PORT"
RECLAIM_RELAY_PORT_DEFAULT = 29417


def reclaim_relay_port(env: dict) -> int:
    return int(env.get(RECLAIM_RELAY_PORT_ENV) or RECLAIM_RELAY_PORT_DEFAULT)


def _node_rank_and_ips(env: dict) -> tuple[int, list[str]]:
    """This container's rank and the cluster's node ips (from :func:`skypilot_env`)."""
    ips = [ip for ip in (env.get("SKYPILOT_NODE_IPS") or "").splitlines() if ip.strip()]
    return int(env.get("SKYPILOT_NODE_RANK") or 0), ips


def _write_reclaim_marker(path: str, num: int, clock, *, from_rank: int) -> None:
    """Write the reclaim marker the learner's watcher polls; report, never raise
    (it runs in a signal handler or the relay thread)."""
    try:
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            record = {"signal": int(num), "time": clock()}
            if from_rank:  # relayed from a rank>0 container (the driver names it)
                record["rank"] = int(from_rank)
            fh.write(json.dumps(record) + "\n")
        os.replace(tmp, path)
        print(f"[modal-island] signal {num} (rank {from_rank}): reclaim marker {path} written for the learner",
              flush=True)
    except OSError as exc:
        print(f"[modal-island] signal {num} (rank {from_rank}): reclaim marker not written ({exc})", flush=True)


def send_reclaim_to_rank0(host: str, port: int, num: int, rank: int, *, timeout_s: float = 2.0,
                          attempts: int = 3) -> bool:
    """A rank>0 runner tells rank 0's relay that this container is being reclaimed.
    Short timeouts: it runs inside Modal's grace window. Returns True once acked."""
    msg = (json.dumps({"signal": int(num), "rank": int(rank)}) + "\n").encode()
    for attempt in range(attempts):
        try:
            with socket.create_connection((host, port), timeout=timeout_s) as conn:
                conn.sendall(msg)
                conn.settimeout(timeout_s)
                if conn.recv(16).startswith(b"ok"):
                    print(f"[modal-island] signal {num}: relayed to rank 0 at {host}:{port}", flush=True)
                    return True
        except OSError as exc:
            print(f"[modal-island] signal {num}: relay to rank 0 failed (attempt {attempt + 1}: {exc})",
                  flush=True)
            time.sleep(0.2)
    return False


PEER_FAILURE_PORT_ENV = "YETO_PEER_FAILURE_PORT"
PEER_FAILURE_PORT_DEFAULT = 29418
PEER_FAILURE_GRACE_S = 15.0


def peer_failure_port(env: dict) -> int:
    return int(env.get(PEER_FAILURE_PORT_ENV) or PEER_FAILURE_PORT_DEFAULT)


def child_pids(root: int, proc_root: str = "/proc") -> list[int]:
    """Every live descendant of ``root`` (from ``/proc/<pid>/stat``; [] without /proc)."""
    children: dict[int, list[int]] = {}
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return []
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"{proc_root}/{entry}/stat", encoding="utf-8", errors="replace") as fh:
                ppid = int(fh.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(entry))
    out, stack = [], [root]
    while stack:
        for child in children.get(stack.pop(), ()):
            out.append(child)
            stack.append(child)
    return out


def stop_children(*, grace_s: float = PEER_FAILURE_GRACE_S, pids=None, kill=None,
                  sleep=time.sleep) -> list[int]:
    """SIGTERM every descendant of this runner (the island's setup or run script and
    the learner under it), SIGKILL what is left after ``grace_s``. Returns the pids
    signalled first."""
    import signal as _signal

    pids = pids or (lambda: child_pids(os.getpid()))
    kill = kill or os.kill
    first = pids()
    for sig in (_signal.SIGTERM, _signal.SIGKILL):
        for pid in (first if sig == _signal.SIGTERM else pids()):
            try:
                kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        if sig == _signal.SIGTERM and first:
            deadline = time.monotonic() + grace_s
            while time.monotonic() < deadline and pids():
                sleep(0.5)
    return first


class PeerFailureRelay:
    """On rank 0 of a multi-node island: a rank>0 runner whose setup or run script
    failed reports it here (:func:`send_peer_failure`). The island's Modal call is
    rank 0's, so without this rank 0 kept starting (Ray head, a placement group
    waiting for the dead node's GPUs, the model load) until an outside timeout
    (mfu16 a0, 2026-11-18: rank 1 exited at 13:20:45, the call ended only when the
    app was stopped at 13:22:53; unguarded, the 2400 s Modal timeout). The first
    report stops this runner's children (``stop``), so rank 0 fails at once and
    raises with the peer's reason."""

    def __init__(self, *, port: int, host: str = "0.0.0.0", stop=None) -> None:
        self.host, self.port = host, port
        self.stop_island = stop or stop_children
        self.failure: dict | None = None
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> "PeerFailureRelay":
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
            sock.listen(8)
            sock.settimeout(0.5)
        except BaseException:
            sock.close()
            raise
        self._sock, self.port = sock, sock.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, name="peer-failure-relay", daemon=True)
        self._thread.start()
        print(f"[modal-island] peer failure relay listening on port {self.port}", flush=True)
        return self

    def failure_message(self, learner_id) -> str:
        doc = self.failure or {}
        return (f"island {learner_id} rank 0 stopped: peer rank {doc.get('rank')} failed: "
                f"{doc.get('reason', '')}")

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            with conn:
                try:
                    conn.settimeout(2.0)
                    doc = json.loads(conn.makefile("r", encoding="utf-8").readline())
                    record = {"rank": int(doc["rank"]), "reason": str(doc.get("reason", ""))[:2000]}
                    conn.sendall(b"ok\n")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(f"[modal-island] peer failure relay: bad message ({exc})", flush=True)
                    continue
            with self._lock:
                first = self.failure is None
                if first:
                    self.failure = record
            print(f"[modal-island] peer rank {record['rank']} failed ({record['reason']}); "
                  "stopping this node's island script", flush=True)
            if first:
                try:
                    self.stop_island()
                except Exception as exc:  # noqa: BLE001 - report, the relay thread must not die
                    print(f"[modal-island] peer failure relay: stop failed ({exc})", flush=True)

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            self._sock.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def send_peer_failure(host: str, port: int, rank: int, reason: str, *, timeout_s: float = 2.0,
                      attempts: int = 30, pause_s: float = 2.0, sleep=time.sleep) -> bool:
    """A rank>0 runner reports its failure to rank 0's :class:`PeerFailureRelay`.
    Retries for about a minute (rank 0's container may start later). True once acked."""
    msg = (json.dumps({"rank": int(rank), "reason": str(reason)[:2000]}) + "\n").encode()
    for attempt in range(attempts):
        try:
            with socket.create_connection((host, port), timeout=timeout_s) as conn:
                conn.sendall(msg)
                conn.settimeout(timeout_s)
                if conn.recv(16).startswith(b"ok"):
                    print(f"[modal-island] rank {rank} failure reported to rank 0 at {host}:{port}", flush=True)
                    return True
        except OSError as exc:
            if attempt == attempts - 1:
                print(f"[modal-island] rank {rank} failure not reported to rank 0 ({exc})", flush=True)
                break
        sleep(pause_s)
    return False


class ReclaimRelay:
    """On rank 0 of a multi-node island: accept reclaim messages from peer runners
    and hand each to ``on_reclaim(signal, rank)`` (which writes the local marker)."""

    def __init__(self, on_reclaim, *, port: int, host: str = "0.0.0.0") -> None:
        self.on_reclaim, self.host, self.port = on_reclaim, host, port
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> "ReclaimRelay":
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
            sock.listen(8)
            sock.settimeout(0.5)
        except BaseException:
            sock.close()  # a failed bind must not leak the descriptor
            raise
        self._sock, self.port = sock, sock.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, name="reclaim-relay", daemon=True)
        self._thread.start()
        print(f"[modal-island] reclaim relay listening on port {self.port}", flush=True)
        return self

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            with conn:
                try:
                    conn.settimeout(2.0)
                    doc = json.loads(conn.makefile("r", encoding="utf-8").readline())
                    self.on_reclaim(int(doc["signal"]), int(doc["rank"]))
                    conn.sendall(b"ok\n")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(f"[modal-island] reclaim relay: bad message ({exc})", flush=True)

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            self._sock.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


STATUS_TRANSPORT_LIMIT_ENV = "YETO_MODAL_STATUS_TRANSPORT_POLLS"
# Status polls in a row that may fail in the client's transport before the call
# reads FAILED (the controller polls every --controller-poll s, default 30).
STATUS_TRANSPORT_LIMIT = 10
# Exception classes (by name, anywhere in the MRO) of the launcher's own link to
# Modal: grpclib's StreamTerminatedError, modal.exception.ConnectionError /
# ServiceError / ClientClosed, the builtin ConnectionError family, DNS failures.
TRANSPORT_ERROR_NAMES = frozenset({"StreamTerminatedError", "ConnectionError", "ServiceError",
                                   "ClientClosed", "gaierror"})
TRANSPORT_GRPC_STATUSES = frozenset({"UNAVAILABLE", "DEADLINE_EXCEEDED"})


def status_transport_limit(environ=None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(STATUS_TRANSPORT_LIMIT_ENV)
    return max(1, int(raw)) if raw else STATUS_TRANSPORT_LIMIT


def is_transport_error(exc: BaseException) -> bool:
    """True for an error of the client's connection to Modal, not of the call."""
    names = {cls.__name__ for cls in type(exc).__mro__}
    if names & TRANSPORT_ERROR_NAMES:
        return True
    status = getattr(exc, "status", None)
    return "GRPCError" in names and getattr(status, "name", str(status)) in TRANSPORT_GRPC_STATUSES


def _exc_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]


class ModalOps:
    """The SDK surface the launcher uses, as one small class (tests
    substitute a fake). One instance per run/app."""

    def __init__(self, app_name: str) -> None:
        self.app_name = app_name
        self._app = None
        self._functions: dict[str, object] = {}
        # the run's resource ledger (yeto.cost.ledger); None: $YETO_RESOURCE_LEDGER, if set
        self.ledger = None
        # call id -> status polls in a row that failed in the client's own transport
        self._transport_errors: dict[str, int] = {}
        self._failure_logged: set[str] = set()

    # -- building --------------------------------------------------------------

    def _modal(self):
        import modal

        return modal

    def build_image(self, cfg: ModalIslandConfig):
        modal = self._modal()
        built = ENGINE_BUILT_IMAGE_RE.fullmatch(cfg.image_ref or "") if cfg.training_mode == "rl" else None
        if built:
            from yeto.rl.engine import backends

            variant = {"variant": built["variant"]} if built["variant"] else {}
            image_module = backends.module("image", built["backend"])
            image = image_module.modal_image(modal, built["commit"], **variant)
            if cfg.harbor_layer:  # the same layer as on the Miles image
                from yeto.rl.harness.harbor.image_layer import modal_harbor_layer

                image = modal_harbor_layer(image, built["backend"], image_module.HARBOR_LAYER_PYTHON)
        elif cfg.training_mode == "rl":
            creds = cfg.registry_creds or (
                registry_credentials(cfg.image_ref, os.environ) if cfg.registry_login else None
            )
            if creds:  # private registry (e.g. MILES_NEXT_IMAGE on ghcr.io)
                image = modal.Image.from_registry(
                    cfg.image_ref,
                    secret=modal.Secret.from_dict(
                        {
                            "REGISTRY_USERNAME": creds["SKYPILOT_DOCKER_USERNAME"],
                            "REGISTRY_PASSWORD": creds["SKYPILOT_DOCKER_PASSWORD"],
                        }
                    ),
                )
            else:
                image = modal.Image.from_registry(cfg.image_ref)
            if cfg.harbor_layer:
                from yeto.rl.harness.harbor.image_layer import modal_harbor_layer

                image = modal_harbor_layer(image, "miles", HARBOR_LAYER_PYTHON)
        else:
            image = modal.Image.debian_slim(python_version=cfg.python_version)
            if cfg.pip_requirements:
                image = image.pip_install(*cfg.pip_requirements)
        image = image.env({"HOME": "/root", "PYTHONUNBUFFERED": "1"})
        # add_local_* with copy=False must be the last steps: Modal rejects
        # any build step after one (the files are mounted at start-up).
        if cfg.workdir is not None:
            image = image.add_local_dir(
                cfg.workdir,
                CONTAINER_WORKDIR,
                copy=False,
                ignore=MODAL_WORKDIR_IGNORE,
            )
        for target, source in sorted(cfg.extra_mounts.items()):
            source = os.path.expanduser(source)
            if os.path.isdir(source):
                image = image.add_local_dir(source, target, copy=False)
            else:
                image = image.add_local_file(source, target, copy=False)
        return image

    def define(self, cfg: ModalIslandConfig):
        """Register the island's function on this run's app (idempotent
        per function name); `deploy` publishes them."""
        modal = self._modal()
        cfg.validate()
        if self._app is None:
            self._app = modal.App(self.app_name)
        gpus = getattr(self, "_ledger_gpus", {})
        # (gpu, gpus, cores, memory GiB, disk GiB) of every node: Modal bills the requested
        # CPU and memory next to the GPUs (yeto.cost.billing.default_modal_rate)
        disk = None if cfg.ephemeral_disk_gib is None else cfg.ephemeral_disk_gib * cfg.num_nodes
        gpus[cfg.function_name] = (cfg.gpu, cfg.gpus_per_node * cfg.num_nodes, cfg.cpu_request * cfg.num_nodes,
                                   cfg.memory_request_mib / 1024 * cfg.num_nodes, disk)
        self._ledger_gpus = gpus
        if cfg.function_name in self._functions:
            return self._functions[cfg.function_name]
        fn = island_main
        if cfg.num_nodes > 1:
            fn = clustered_decorator(modal)(size=cfg.num_nodes, rdma=cfg.rdma)(fn)
        kwargs: dict = dict(
            image=self.build_image(cfg),
            gpu=cfg.gpu_request,
            cpu=cfg.cpu_request,
            memory=cfg.memory_request_mib,
            timeout=cfg.timeout_s,
            retries=modal.Retries(max_retries=cfg.retries, initial_delay=0.0),
            secrets=[modal.Secret.from_dict(dict(cfg.envs)),
                     *(modal.Secret.from_name(n) for n in cfg.named_secrets)],
            name=cfg.function_name,
        )
        if cfg.region:
            kwargs["region"] = cfg.region
        if cfg.ephemeral_disk_gib is not None:
            kwargs["ephemeral_disk"] = cfg.ephemeral_disk_gib * 1024  # MiB
        volumes = {}
        if cfg.volume_name and cfg.volume_mount:
            volumes[cfg.volume_mount] = modal.Volume.from_name(cfg.volume_name, create_if_missing=True)
        if cfg.checkpoint_store_volume_name and cfg.checkpoint_store_mount:
            # create_if_missing makes a v1 Volume (the default version); a failure to
            # look it up/create it fails the launch (never a silent container-local store)
            volumes[cfg.checkpoint_store_mount] = modal.Volume.from_name(
                cfg.checkpoint_store_volume_name, create_if_missing=True)
        if cfg.tape_volume_name:
            volumes[TAPE_MOUNT] = modal.Volume.from_name(cfg.tape_volume_name, create_if_missing=True)
        if cfg.model_volume_name and cfg.model_volume_mount:
            mvol = modal.Volume.from_name(cfg.model_volume_name)
            volumes[cfg.model_volume_mount] = mvol.read_only() if hasattr(mvol, "read_only") else mvol
        if volumes:
            kwargs["volumes"] = volumes
        self._functions[cfg.function_name] = self._app.function(**kwargs)(fn)
        return self._functions[cfg.function_name]

    def deploy(self) -> None:
        """Publish the app (builds images); blocking."""
        modal = self._modal()
        if self._app is None:
            raise RuntimeError("define() at least one island before deploy()")
        from .cost.billing import modal_shapes_rate
        from .cost.ledger import record_safely

        shapes = list(getattr(self, "_ledger_gpus", {}).values())
        gpu = shapes[0][0] if shapes else None
        gpus = sum(s[1] for s in shapes) or None
        extra = {"gpu": gpu, "gpus": gpus} if gpu else {}
        if gpu:
            extra["cpu"] = sum(s[2] for s in shapes)
            extra["memory_gib"] = sum(s[3] for s in shapes)
            disks = [s[4] for s in shapes if s[4] is not None]
            if disks:
                extra["disk_gib"] = sum(disks)
        # every function's GPUs (mixed types summed) plus the CPU and memory they request
        rate = modal_shapes_rate(shapes)
        egress = getattr(self, "ledger_egress", None) or {}
        if gpu and egress.get("egress_events"):  # tape records that leave Modal (yeto.cost.egress)
            extra["egress_events"] = list(egress["egress_events"])
            if egress.get("egress_islands") is not None:
                extra["egress_islands"] = sorted(int(i) for i in egress["egress_islands"])
            if egress.get("egress_fallback_bytes"):
                extra["egress_fallback_bytes"] = egress["egress_fallback_bytes"]
        if rate is not None:
            extra["usd_per_hour"] = rate
        # the intent carries the GPU shape so the budget counts the deploy span too
        record_safely("intent", "modal_app", self.app_name, ledger=self.ledger, **extra)
        with modal.enable_output():
            self._app.deploy(name=self.app_name)
        app_id = getattr(self._app, "app_id", None)
        if app_id:
            record_safely("created", "modal_app", app_id, self.app_name,
                          functions=sorted(str(k) for k in self._functions), ledger=self.ledger,
                          **extra)

    # -- running -----------------------------------------------------------------

    def spawn(self, cfg: ModalIslandConfig) -> str:
        """Start the island; returns the function-call id (the island's
        'job id'). Works from any process once the app is deployed."""
        modal = self._modal()
        fn = modal.Function.from_name(self.app_name, cfg.function_name)
        call = fn.spawn(cfg.to_json())
        from .cost.ledger import record_safely

        record_safely("created", "modal_call", str(call.object_id), cfg.function_name,
                      app_name=self.app_name, app_id=getattr(self._app, "app_id", None),
                      learner_id=getattr(cfg, "learner_id", None), ledger=getattr(self, "ledger", None))
        return str(call.object_id)

    def status(self, call_id: str) -> str:
        """RUNNING | SUCCEEDED | FAILED for a call id.

        An error of this client's own connection to Modal (``StreamTerminatedError:
        Connection lost``, ``modal.exception.ConnectionError``, gRPC UNAVAILABLE ...)
        says nothing about the call: it reads RUNNING and the next poll asks again,
        up to :data:`STATUS_TRANSPORT_LIMIT` polls in a row (then FAILED). Reading it
        as FAILED let the launcher tear down an island whose learner had finalized
        but was still uploading its last tape chunk (k31-mfu16-n1: the head was cut
        off by the teardown SIGINT inside the final R2 put)."""
        modal = self._modal()
        errors = getattr(self, "_transport_errors", None)
        if errors is None:
            errors = self._transport_errors = {}
        try:
            call = modal.FunctionCall.from_id(call_id)
            result = call.get(timeout=0)
        except TimeoutError:
            errors.pop(call_id, None)
            return "RUNNING"
        except Exception as exc:  # noqa: BLE001 - any raised result is a failed island
            if type(exc).__name__ in ("TimeoutError", "OutputExpiredError") and "timeout" in str(exc).lower():
                errors.pop(call_id, None)
                return "RUNNING"
            if is_transport_error(exc):
                errors[call_id] = errors.get(call_id, 0) + 1
                limit = status_transport_limit()
                if errors[call_id] < limit:
                    print(f"[modal] status of {call_id} unknown ({_exc_text(exc)}); "
                          f"poll {errors[call_id]}/{limit}, asking again next poll", file=sys.stderr)
                    return "RUNNING"
            errors.pop(call_id, None)
            logged = getattr(self, "_failure_logged", None)
            if logged is None:
                logged = self._failure_logged = set()
            if call_id not in logged:
                logged.add(call_id)
                print(f"[modal] call {call_id} ended as FAILED: {_exc_text(exc)}", file=sys.stderr)
            return "FAILED"
        errors.pop(call_id, None)
        if result == ISLAND_STOP_EXIT and not isinstance(result, bool):
            # island_main returns (does not raise) a deterministic stop: no Modal retry
            logged = getattr(self, "_failure_logged", None)
            if logged is None:
                logged = self._failure_logged = set()
            if call_id not in logged:
                logged.add(call_id)
                print(f"[modal] call {call_id} ended as FAILED: a deterministic stop (exit {ISLAND_STOP_EXIT}, "
                      f"{ISLAND_STOP_MARKER} in its log: a trainer breaker, a strict check or a refusal)",
                      file=sys.stderr)
            return "FAILED"
        if result == CONFIG_ERROR_EXIT and not isinstance(result, bool):
            # island_main returns (does not raise) a configuration error: no Modal retry
            logged = getattr(self, "_failure_logged", None)
            if logged is None:
                logged = self._failure_logged = set()
            if call_id not in logged:
                logged.add(call_id)
                print(f"[modal] call {call_id} ended as FAILED: the island refused its configuration "
                      f"(exit {CONFIG_ERROR_EXIT}, {CONFIG_ERROR_MARKER} in its log)", file=sys.stderr)
            return "FAILED"
        return "SUCCEEDED"

    def cancel(self, call_id: str) -> None:
        modal = self._modal()
        modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
        from .cost.ledger import record_safely

        record_safely("released", "modal_call", call_id, ledger=getattr(self, "ledger", None))

    def app_status(self) -> tuple[str, int] | None:
        """(state, running tasks) of this run's app from `modal app list`,
        or None when Modal lists no app by that name. Raises when the
        listing itself fails, so callers can say "unverified" rather than
        "stopped"."""
        proc = subprocess.run(
            [sys.executable, "-m", "modal", "app", "list", "--json"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"modal app list failed: {(proc.stdout + proc.stderr).strip() or proc.returncode}"
            )
        import json as _json

        # `modal app list --json` rows: app_id, description, state, tasks,
        # created_at, stopped_at (tasks is a string).
        for app in _json.loads(proc.stdout or "[]"):
            if app.get("description") == self.app_name:
                state = str(app.get("state", "")).lower()
                try:
                    tasks = int(app.get("tasks") or 0)
                except (TypeError, ValueError):
                    tasks = 0
                return state, tasks
        return None

    def list_container_ids(self) -> set[str] | None:
        """Started container ids of this run's app (``modal container list --json``);
        None when the list cannot be read.

        A row whose start time is "Pending" (a task queued for a GPU, no code runs and
        nothing is billed yet) is left out; a row without a start-time field counts."""
        proc = subprocess.run([sys.executable, "-m", "modal", "container", "list", "--json"],
                              capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            return None
        rows = json.loads(proc.stdout or "[]")
        return {str(r.get("Container ID") or r.get("container_id")) for r in rows
                if (r.get("App Name") or r.get("app_name")) == self.app_name
                and not _pending_start(r)}

    def stop_app(self) -> None:
        """Stop every function of this run's app (used by `yeto down`).

        `--yes` because Modal asks for confirmation and, with no terminal,
        aborts; a failure raises so `yeto down` reports it instead of
        claiming the app stopped."""
        proc = subprocess.run(
            [sys.executable, "-m", "modal", "app", "stop", "--yes", self.app_name],
            capture_output=True,
            text=True,
        )
        output = (proc.stdout + proc.stderr).strip()
        if proc.returncode != 0 and "No such option: --yes" in output:
            # modal 1.2.x: `app stop` takes no --yes and asks nothing
            proc = subprocess.run(
                [sys.executable, "-m", "modal", "app", "stop", self.app_name],
                capture_output=True,
                text=True,
            )
            output = (proc.stdout + proc.stderr).strip()
        if proc.returncode != 0 or "aborted" in output.lower():
            raise RuntimeError(f"modal app stop {self.app_name} failed: {output or proc.returncode}")
        app_id = getattr(self._app, "app_id", None) if self._app is not None else None
        if app_id:
            from .cost.ledger import record_safely

            record_safely("released", "modal_app", app_id, self.app_name, ledger=self.ledger)

    def pull_tape(self, volume_name: str, remote: str, local_dir: str) -> None:
        """Download ``<volume>/<remote>`` into ``local_dir`` (`modal volume
        get`); raises on failure so the caller can report the tape missing."""
        os.makedirs(local_dir, exist_ok=True)
        proc = subprocess.run(
            [sys.executable, "-m", "modal", "volume", "get", "--force", volume_name, remote, local_dir],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"modal volume get {volume_name} {remote} failed: "
                f"{(proc.stdout + proc.stderr).strip() or proc.returncode}"
            )

    def tail_logs(self, call_id: str, entries: int = 100):
        modal = self._modal()
        for entry in modal.FunctionCall.from_id(call_id).logs.tail(entries=entries):
            yield getattr(entry, "message", str(entry))

    def stream_logs(self, call_id: str):
        modal = self._modal()
        for entry in modal.FunctionCall.from_id(call_id).logs.stream():
            yield getattr(entry, "message", str(entry))

    def stream_container_logs(self, container_id: str):
        """The log lines of one container (``modal container logs``; follows while it
        runs). The function-call stream of :meth:`stream_logs` does not deliver the
        lines of a container that Modal started after a reschedule.

        ``-f``: newer clients (1.6) fetch the last 100 entries and exit without it,
        so the launcher stopped seeing the new container's island events a minute
        after the reschedule and ``launch.stall`` failed a healthy run. Older
        clients stream by default and reject ``-f``; they are run without it."""
        for cmd_args in ((str(container_id), "-f"), (str(container_id),)):
            proc = subprocess.Popen([sys.executable, "-m", "modal", "container", "logs", *cmd_args],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                assert proc.stdout is not None
                first = proc.stdout.readline()
                if "-f" in cmd_args and _rejects_follow_flag(first):
                    continue
                if first:
                    yield first
                yield from proc.stdout
                return
            finally:
                if proc.poll() is None:
                    proc.terminate()


def _rejects_follow_flag(line: str) -> bool:
    """True when ``modal container logs ... -f`` failed on the flag itself (old client)."""
    low = str(line or "").lower()
    return "no such option" in low or ("usage:" in low and "container logs" in low)


def _pending_start(row: dict) -> bool:
    """True when a ``modal container list --json`` row has a start-time field that is
    empty or "Pending" (the task was not started)."""
    for key in ("Start Time", "start_time"):
        if key in row:
            value = row[key]
            return value is None or str(value).strip().lower() in ("", "pending")
    return False


CONTAINER_LINE_RE = re.compile(r"\[modal-island (\d+)\] rank (\d+) container (\S+)")
ATTEMPT_FAILED_RE = re.compile(r"\[modal-island (\d+)\] rank (\d+) attempt failed")
ATTEMPT_TOKEN_RE = re.compile(r"\[modal-island \d+\] rank \d+ container \S+ attempt (\S+)")


class ContainerIdGuard:
    """Watches one Modal call's log stream for container-id changes.

    `--modal-retries 0` does not stop Modal from re-running the function in a new
    container after a preemption/reschedule (double billing, mixed state). The island
    prints its MODAL_TASK_ID; the first id per (island, rank) is remembered and a later
    different one trips the guard. The function's retries may re-run a failed input in
    the same container: the island prints a token per attempt next to the id, and a
    later different token with the same id trips it too (a stream replay repeats the
    same id and token). ``on_change(message)`` is called once per change."""

    def __init__(self, on_change=None) -> None:
        self.first: dict[tuple[str, str], str] = {}
        self.first_attempt: dict[tuple[str, str], str] = {}
        self.changes: list[str] = []
        self.on_change = on_change

    @property
    def tripped(self) -> bool:
        return bool(self.changes)

    def feed(self, text: str) -> None:
        for part in str(text).split("\n"):
            m = CONTAINER_LINE_RE.search(part)
            if not m:
                continue
            key, cid = (m.group(1), m.group(2)), m.group(3)
            seen = self.first.setdefault(key, cid)
            token = ATTEMPT_TOKEN_RE.search(part)
            first = self.first_attempt.setdefault(key, token.group(1)) if token else None
            if seen != cid:
                msg = (f"Modal container changed for island {key[0]} rank {key[1]}: "
                       f"{seen} -> {cid} (the run script was re-run in a new container)")
            elif token and first != token.group(1):
                msg = (f"Modal re-ran island {key[0]} rank {key[1]} in the same container {cid}: "
                       f"attempt {first} -> {token.group(1)} (the function's retries re-ran the script)")
            else:
                continue
            if msg in self.changes:  # the same line again (a replay, or a second log source)
                continue
            self.changes.append(msg)
            if self.on_change is not None:
                self.on_change(msg)


# How long extra containers may stay listed while every claimed container is still
# listed. Modal can start idle extra containers of a running island's function that
# get no input (no function call id in their log, only the image banner) while the
# claimed containers keep training.
EXTRA_CONTAINER_GRACE_S = 600.0


class ContainerSetPoller:
    """Second container guard, independent of the log stream (after ``modal container stop``
    Modal rescheduled the input on a new container -- by design, see ``modal container stop --help`` --
    and the function-call log stream never delivered the new container's lines, so
    :class:`ContainerIdGuard` did not trip and the island re-ran from scratch).

    ``modal container list`` does not say which function (island) a container runs.
    The island itself says so: its first log line ``[modal-island N] rank R container
    ta-...`` (``attributed()`` returns those first ids, container id -> (island, rank)).

    Every ``interval_s`` it lists the app's started containers. ``expected`` is the
    number of (island, rank) slots. A slot is taken once a container printed its line
    for it. A listed container that no island claimed yet may be the late first
    container of a free slot (an island can wait ~40 min for an H200);
    that is not a change. When the listed unclaimed containers outnumber the free
    slots, at least one of them is an extra container:

    * a claimed container is no longer listed: a replacement of a taken slot (the
      reschedule case above). The guard trips (``on_change(message)`` once) at once;
    * every claimed container is still listed (e.g. two extra containers
      that never ran island code beside two training ones): a warning names the
      extra containers, and the guard trips only when extra containers stay
      listed for more than ``grace_s``. A replacement that does run island code
      prints a second container id for its slot, which trips
      :class:`ContainerIdGuard` at once.

    ``finished()`` returns the claimed container ids whose island already logged
    ``rl_learner_finalized``. Such a container leaves the list at the island's normal
    end; it is not "no longer listed" (otherwise an idle extra container of a
    finished island's function would make the guard fail a completed run).

    An unclaimed container that left the list never ran island code (as far as the
    logs show) and is not counted. A failed list is skipped (never trips)."""

    def __init__(self, list_ids, expected: int, on_change=None, *, interval_s: float = 30.0,
                 attributed=None, finished=None, grace_s: float = EXTRA_CONTAINER_GRACE_S,
                 clock=time.monotonic) -> None:
        self.list_ids, self.expected_count, self.on_change = list_ids, max(1, int(expected)), on_change
        self.interval_s = interval_s
        self.attributed = attributed if attributed is not None else dict
        self.finished = finished if finished is not None else set
        self.grace_s = float(grace_s)
        self.clock = clock
        self.seen: set[str] = set()
        self.changes: list[str] = []
        self.extra_since: float | None = None  # clock() when the present extra containers appeared
        self.warned: set[str] = set()  # extra container ids already named in a warning
        self.expected = False  # launcher.container_changed(): a change here is never expected
        self._stop = threading.Event()

    @property
    def tripped(self) -> bool:
        return bool(self.changes)

    def _trip(self, msg: str) -> None:
        self.changes.append(msg)
        if self.on_change is not None:
            self.on_change(msg)

    def poll_once(self) -> None:
        try:
            ids = self.list_ids()
        except Exception as exc:  # noqa: BLE001 - a failed list never trips
            print(f"[launcher] container list failed: {exc}", flush=True)
            return
        if ids is None:
            return
        ids = set(ids)
        self.seen |= ids
        try:
            claimed = dict(self.attributed() or {})
        except Exception as exc:  # noqa: BLE001 - no attribution: every slot stays free
            print(f"[launcher] container attribution failed: {exc}", flush=True)
            claimed = {}
        taken = set(claimed.values())
        free = max(0, self.expected_count - len(taken))
        unclaimed = sorted(ids - set(claimed))
        if len(unclaimed) <= free or self.changes:
            self.extra_since = None
            return
        owners = ", ".join(f"island {k[0]} rank {k[1]} = {cid}"
                           for cid, k in sorted(claimed.items(), key=lambda kv: kv[1])) or "none"
        msg = (f"Modal app has a new container {', '.join(unclaimed)} that no island "
               f"claimed, with {free} of {self.expected_count} island slot(s) still free "
               f"(claimed: {owners})")
        try:
            ended = set(self.finished() or ())
        except Exception as exc:  # noqa: BLE001 - no end record: every claimed container counts
            print(f"[launcher] finished-island check failed: {exc}", flush=True)
            ended = set()
        lost = sorted(cid for cid in claimed if cid not in ids and cid not in ended)
        if lost:
            self._trip(f"{msg}; claimed container(s) {', '.join(lost)} no longer listed "
                       "(an island was rescheduled)")
            return
        now = self.clock()
        if self.extra_since is None:
            self.extra_since = now
        if set(unclaimed) - self.warned:
            self.warned |= set(unclaimed)
            print(f"[launcher] WARNING: {msg}; every claimed container is still listed or its "
                  f"island finished, so the run continues while the extra container(s) stay "
                  f"at most {self.grace_s:.0f} s",
                  flush=True)
        if now - self.extra_since > self.grace_s:
            self._trip(f"{msg}; extra container(s) listed for {now - self.extra_since:.0f} s "
                       f"(limit {self.grace_s:.0f} s; an island was rescheduled)")

    def run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.poll_once()
            if self.changes:
                return

    def start(self) -> "ContainerSetPoller":
        threading.Thread(target=self.run, daemon=True, name="modal-container-set").start()
        return self

    def stop(self) -> None:
        self._stop.set()


class ContainerLogFollower:
    """Follows the logs of the Modal containers the call log streams miss.

    After ``modal container stop`` (or a real reclaim) Modal runs the island's
    input again in a new container, and the function-call log stream never
    delivers that container's lines, so the launcher showed only
    the first container. Every ``interval_s`` this lists the app's running
    containers; the first ``expected`` ids are the baseline (the call streams
    show them); for every later id it prints one launcher warning and streams
    that container's own log (``stream_container(id)``) on a daemon thread.

    Each line is printed with a ``[<label>]`` prefix. The label is
    ``container <id>`` until the container prints its island line
    (``[modal-island N] rank R container ID``); then ``route(N)`` may name the
    island and give its event collector (``(label, collector)`` or None), and
    later lines go to that collector as well."""

    def __init__(self, list_ids, stream_container, expected: int, *, route=None,
                 interval_s: float = 30.0, out=None) -> None:
        self.list_ids, self.stream_container = list_ids, stream_container
        self.expected_count = max(1, int(expected))
        self.route = route or (lambda _learner: None)
        self.interval_s = float(interval_s)
        self.out = out
        self.baseline: set[str] | None = None
        self.seen: set[str] = set()
        self.followed: list[str] = []
        self.threads: list[threading.Thread] = []
        self._stop = threading.Event()

    def _print(self, text: str) -> None:
        print(text, file=self.out if self.out is not None else sys.stdout, flush=True)

    def poll_once(self) -> list[str]:
        """List once; returns the container ids it started to follow."""
        try:
            ids = self.list_ids()
        except Exception as exc:  # noqa: BLE001 - a failed list is skipped
            self._print(f"[launcher] container list failed: {exc}")
            return []
        if ids is None:
            return []
        ids = set(ids)
        if self.baseline is None:
            self.seen |= ids
            if len(self.seen) >= self.expected_count:
                self.baseline = set(self.seen)
            return []
        new = sorted(ids - self.baseline - set(self.followed))
        for cid in new:
            self.followed.append(cid)
            self._print(f"[launcher] WARNING: new Modal container {cid} (an island was rescheduled); "
                        "following its log")
            thread = threading.Thread(target=self.follow, args=(cid,), daemon=True,
                                      name=f"modal-container-log-{cid}")
            thread.start()
            self.threads.append(thread)
        return new

    def follow(self, cid: str) -> None:
        label, collector = f"container {cid}", None
        try:
            for line in self.stream_container(cid):
                text = str(line).rstrip("\n")
                m = CONTAINER_LINE_RE.search(text)
                if m and m.group(3) == cid and collector is None:
                    routed = self.route(int(m.group(1)))
                    if routed is not None:
                        label, collector = routed
                for part in text.split("\n"):
                    self._print(f"[{label}] {part.rstrip()}")
                if collector is not None:
                    collector.feed(text)
        except Exception as exc:  # noqa: BLE001 - the run goes on without this log
            self._print(f"[launcher] log of container {cid} ended: {exc}")
            return
        self._print(f"[launcher] log of container {cid} ended (no more lines from it)")

    def run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.poll_once()

    def start(self) -> "ContainerLogFollower":
        threading.Thread(target=self.run, daemon=True, name="modal-container-logs").start()
        return self

    def stop(self) -> None:
        self._stop.set()


class RerunLogFollow:
    """One island's call log stream, plus its re-run in the same container.

    With the function's ``retries`` Modal re-runs a failed input, often in the same
    container. The call's stream does not carry that run: the client stops it once
    FunctionCallGetInfo counts every input terminal, which a failed attempt does (the stream
    ends seconds after the failure while the call still runs), and no new container appears
    for :class:`ContainerLogFollower`. The island's ``attempt failed``
    line, or the stream's end while ``status(call)`` reads RUNNING, makes ``emit`` /
    ``stream_ended`` follow the containers the island printed (``stream_container_logs``)
    into the same label, collector and guard; ``stream_ended`` returns when their logs end."""

    def __init__(self, ops, call_id: str, prefix: str, collector=None, guard=None) -> None:
        self.ops, self.call_id, self.prefix = ops, call_id, prefix
        self.collector, self.guard = collector, guard
        self.containers: dict[str, str] = {}  # rank -> the container id it printed last
        self.followed: set[str] = set()
        self.threads: list[threading.Thread] = []
        self._lock = threading.RLock()

    def emit(self, line) -> None:
        text = str(line)
        with self._lock:
            for part in text.rstrip("\n").split("\n"):
                print(f"[{self.prefix}] {part.rstrip()}", flush=True)
            for sink in (self.collector, self.guard):
                if sink is not None:
                    sink.feed(line)
            for part in text.split("\n"):
                if m := CONTAINER_LINE_RE.search(part):
                    self.containers[m.group(2)] = m.group(3)
                if m := ATTEMPT_FAILED_RE.search(part):
                    self.follow([self.containers.get(m.group(2))], f"rank {m.group(2)} attempt failed")

    def follow(self, cids, why: str) -> None:
        stream = getattr(self.ops, "stream_container_logs", None)
        with self._lock:
            for cid in cids:
                if not callable(stream) or not cid or cid in self.followed:
                    continue
                self.followed.add(cid)
                print(f"[launcher] WARNING: {self.prefix}: {why}; Modal may re-run call {self.call_id} "
                      f"in container {cid} (function retries): following its log, which starts with "
                      "the container's earlier lines", flush=True)
                thread = threading.Thread(target=self._follow_one, args=(stream, cid), daemon=True,
                                          name=f"modal-rerun-log-{cid}")
                thread.start()
                self.threads.append(thread)

    def _follow_one(self, stream, cid: str) -> None:
        end = "no more lines from it"
        try:
            for line in stream(cid):
                self.emit(line)
        except Exception as exc:  # noqa: BLE001 - the run goes on without this log
            end = str(exc)
        print(f"[launcher] {self.prefix}: log of container {cid} ended ({end})", flush=True)

    def stream_ended(self) -> None:
        status = getattr(self.ops, "status", None)
        try:
            running = callable(status) and status(self.call_id) == "RUNNING"
        except Exception:  # noqa: BLE001 - unknown: the stream's end stands
            running = False
        if running:
            self.follow(sorted(set(self.containers.values())), "the call's log stream ended while the call runs")
        for thread in list(self.threads):
            thread.join()


class _JobStatus:
    """Duck-types sky's job status for FleetController."""

    def __init__(self, text: str) -> None:
        self.text = text

    def is_terminal(self) -> bool:
        return self.text in ("SUCCEEDED", "FAILED")

    def __str__(self) -> str:
        return self.text


# Same markers as launcher.SYNCER_REFUSAL_MARKERS (kept here: modal_runner does
# not import the launcher at module level).
SYNCER_REFUSAL_MARKERS = ("backend identity mismatch, JOIN refused",
                          "session mismatch (HELLO refused")


class ModalIslandOps:
    """FleetController's `sky_ops` for Modal islands: names map to
    `ModalIslandConfig`s ('tasks'), job ids are call ids."""

    def __init__(self, ops: ModalOps) -> None:
        self.ops = ops
        self.calls: dict[str, str] = {}  # island name -> latest call id
        # (name, call id) -> None, told each spawn: persists the call id (the island's record
        # in the run store, yeto.launch.island_lifecycle) so a restarted launcher adopts it
        self.on_call = None

    def job_status(self, name: str, job_id: str):
        return _JobStatus(self.ops.status(job_id))

    def cluster_up(self, name: str) -> bool:
        call_id = self.calls.get(name)
        return call_id is not None and self.ops.status(call_id) == "RUNNING"

    def relaunch(self, task: ModalIslandConfig, name: str):
        """Re-spawn with the SAME learner id (the config carries it);
        returns the new call id, or None when Modal refused (the controller
        retries). Raises ``RelaunchBlocked`` when the run's app no longer runs (a
        teardown stopped it): no later attempt can succeed."""
        try:
            call_id = self.ops.spawn(task)
        except Exception as exc:  # noqa: BLE001 - controller retries next poll
            print(f"[modal] relaunch of {name} failed: {exc}", file=sys.stderr)
            # Modal: "App '<name>' not found" once the app is stopped; ask the app list
            stopped = self._app_stopped() if "not found" in str(exc).lower() else None
            if stopped is not None:
                from .launch.fleet import RelaunchBlocked

                raise RelaunchBlocked(f"{stopped}; a relaunch cannot succeed") from exc
            return None
        self.calls[name] = call_id
        # The call id is the handle for `modal.FunctionCall.from_id(..).cancel()`
        # (kill/resume tests) and for reading one island's logs.
        print(f"[modal] {name}: function call {call_id}", flush=True)
        if self.on_call is not None:
            try:
                self.on_call(name, call_id)
            except Exception as exc:  # noqa: BLE001 - bookkeeping never fails a spawn
                print(f"[modal] {name}: recording call {call_id} failed: {exc}", file=sys.stderr)
        return call_id

    def _app_stopped(self) -> str | None:
        """Why the run's app cannot take a relaunch (stopped, or no longer listed);
        None when it runs or its state cannot be read (then a retry may succeed)."""
        try:
            status = self.ops.app_status()
        except Exception:  # noqa: BLE001 - unverified: not a reason to give up
            return None
        if status is None:
            return f"Modal app {self.ops.app_name} is not listed"
        state, _tasks = status
        return f"Modal app {self.ops.app_name} is {state}" if state == "stopped" else None

    def down(self, name: str) -> None:
        call_id = self.calls.get(name)
        if call_id:
            self.ops.cancel(call_id)

    def rl_strict_failure(self, name: str, job_id: str) -> str | None:
        try:
            for line in self.ops.tail_logs(job_id, entries=400):
                text = str(line).strip()
                if "[yeto-rl-strict-failure]" in text or "StrictRlInvariantError:" in text \
                        or CONFIG_ERROR_MARKER in text or ISLAND_STOP_MARKER in text \
                        or any(m in text for m in SYNCER_REFUSAL_MARKERS):
                    return text
        except Exception:  # noqa: BLE001
            return None
        return None


class RoutingOps:
    """One `sky_ops` for a mixed fleet: Modal islands (by name) go to
    `modal_ops`, resident ssh: islands (``ssh_ops.owns(name)``,
    ``yeto.launch.ssh_resident``) to `ssh_ops`, everything else to `sky_ops`.
    `now`/`sleep` come from the sky side so the controller's clock is unchanged."""

    def __init__(self, sky_ops, modal_ops: ModalIslandOps | None, ssh_ops=None) -> None:
        self.sky_ops = sky_ops
        self.modal_ops = modal_ops
        self.ssh_ops = ssh_ops

    def _for(self, name: str):
        if self.ssh_ops is not None and self.ssh_ops.owns(name):
            return self.ssh_ops
        if self.modal_ops is not None and is_modal_island(name):
            return self.modal_ops
        return self.sky_ops

    def job_status(self, name, job_id):
        return self._for(name).job_status(name, job_id)

    def cluster_up(self, name):
        return self._for(name).cluster_up(name)

    def relaunch(self, task, name):
        return self._for(name).relaunch(task, name)

    def down(self, name):
        return self._for(name).down(name)

    def add_relaunch_envs(self, name, envs) -> bool:
        """The relaunch environment of an island whose ops keep its launch spec (a resident
        ``ssh:`` island); False when its ops take none (the controller edits the task)."""
        hook = getattr(self._for(name), "add_relaunch_envs", None)
        return bool(hook(name, envs)) if callable(hook) else False

    def rl_strict_failure(self, name, job_id):
        probe = getattr(self._for(name), "rl_strict_failure", None)
        return probe(name, job_id) if probe else None

    def replaces_machine(self, name):
        """Whether a relaunch of ``name`` runs on another machine: a resident ``ssh:`` island
        runs on its inventory's nodes again; a Modal container and a sky cluster are new."""
        probe = getattr(self._for(name), "replaces_machine", None)
        return True if probe is None else bool(probe(name))

    def island_decision(self, name, job_id):
        """The source's own reading of why the island ended (``island_lifecycle.Decision``),
        when it has one (resident ``ssh:`` islands); None otherwise."""
        probe = getattr(self._for(name), "island_decision", None)
        return probe(name, job_id) if probe else None

    def island_health(self, name):
        """The source's newest node health checks of ``name`` (resident ``ssh:`` islands of a
        family with a checker, ``yeto.hw.node_health``); None otherwise."""
        probe = getattr(self._for(name), "island_health", None)
        return probe(name) if probe else None

    def take_health_events(self, name):
        take = getattr(self._for(name), "take_health_events", None)
        return take(name) if take else []

    def island_events(self, name):
        """The source's own events of the island (resident ``ssh:`` islands with spare nodes)."""
        probe = getattr(self._for(name), "island_events", None)
        return probe(name) if probe else []

    def spares_view(self, name):
        """The island's spare nodes (resident ``ssh:`` islands with spare nodes); None otherwise."""
        probe = getattr(self._for(name), "spares_view", None)
        return probe(name) if probe else None

    def waiting_spare(self, name):
        """The island waits for a spare node (resident ``ssh:`` islands with spare nodes)."""
        probe = getattr(self._for(name), "waiting_spare", None)
        return bool(probe(name)) if probe else False

    def now(self):
        return self.sky_ops.now()

    def sleep(self, seconds):
        return self.sky_ops.sleep(seconds)


# --- manual join CLI ---------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = ExactArgumentParser(
        prog="python -m yeto.modal_runner",
        description="Join a running Yeto fleet from a Modal GPU container "
        "(the fleet must have been launched with --external-learners).",
    )
    p.add_argument("--learner-id", type=int, required=True, help="slot printed by the launch log")
    p.add_argument("--num-learners", type=int, required=True)
    p.add_argument("--syncer-addr", default=None, help="HOST:PORT reachable from Modal")
    p.add_argument("--rl-single-island-no-sync", action="store_true",
                   help="RL island with no syncer (rl-algorithm-capabilities); no --syncer-addr")
    p.add_argument("--cluster-prefix", default="yeto", type=name_arg("--cluster-prefix"),
                   help="run name (names the Modal app)")
    p.add_argument("--gpu", default="H100", help="sky accelerator name")
    p.add_argument("--gpus-per-node", type=int, default=1)
    p.add_argument("--num-nodes", type=int, default=1)
    p.add_argument("--region", default=None, help="Modal region hint (surcharge); default unpinned")
    p.add_argument("--gpu-exact", action="store_true",
                   help="pin the GPU type (H100! -- no H200 upgrade) and assert it in the container")
    p.add_argument("--training-mode", choices=["sft", "rl"], default="sft")
    p.add_argument("--rl-image", default=None, help="docker:<repo>@sha256:<hex> for RL islands")
    p.add_argument("--run-script", required=True, help="path to a file with the island run script")
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE for the container (repeatable)")
    p.add_argument("--requirements", default=str(REPO_ROOT / "requirements.txt"))
    p.add_argument("--follow", action="store_true", help="stream container logs until the island exits")
    return p.parse_args(argv)


def config_from_cli(ns: argparse.Namespace) -> ModalIslandConfig:
    envs = {"LEARNER_ID": str(ns.learner_id), "NUM_LEARNERS": str(ns.num_learners)}
    if not getattr(ns, "rl_single_island_no_sync", False):
        envs["SYNCER_ADDR"] = ns.syncer_addr
    for item in ns.env:
        key, _, value = item.partition("=")
        envs[key] = value
    for passthrough in ("HF_TOKEN", "WANDB_API_KEY", "CYBERGYM_API_KEY"):
        if os.environ.get(passthrough):
            envs.setdefault(passthrough, os.environ[passthrough])
    reqs: tuple[str, ...] = ()
    if ns.training_mode == "sft":
        reqs = tuple(
            line.strip()
            for line in Path(ns.requirements).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        )
    return ModalIslandConfig(
        app_name=modal_app_name(ns.cluster_prefix),
        learner_id=ns.learner_id,
        training_mode=ns.training_mode,
        gpu=ns.gpu.upper() if ns.gpu.lower() != "a100-80gb" else "A100-80GB",
        gpus_per_node=ns.gpus_per_node,
        num_nodes=ns.num_nodes,
        run_script=Path(ns.run_script).read_text(encoding="utf-8"),
        envs=envs,
        region=ns.region,
        gpu_exact=ns.gpu_exact,
        registry_login=bool(ns.rl_image),
        image_ref=image_ref_from_rl_image(ns.rl_image) if ns.rl_image else None,
        pip_requirements=reqs,
    )


def main(argv: list[str] | None = None) -> int:
    ns = _parse_args(argv)
    if ns.rl_single_island_no_sync:
        if ns.training_mode != "rl" or ns.syncer_addr is not None or ns.num_learners != 1:
            print("[modal] --rl-single-island-no-sync needs --training-mode rl, one learner "
                  "and no --syncer-addr", file=sys.stderr)
            return 2
    elif ns.syncer_addr is None:
        print("[modal] --syncer-addr is required", file=sys.stderr)
        return 2
    cfg = config_from_cli(ns)
    cfg.validate()
    if not modal_available():
        print(f"[modal] no Modal credentials: {modal_credential_hint()}", file=sys.stderr)
        return 1
    if not ns.rl_single_island_no_sync:
        resolve_syncer_for_modal(ns.syncer_addr, None)
    ops = ModalOps(cfg.app_name)
    ops.define(cfg)
    ops.deploy()
    call_id = ops.spawn(cfg)
    print(f"[modal] island {cfg.learner_id} spawned as {call_id} in app {cfg.app_name}")
    if ns.follow:
        for line in ops.stream_logs(call_id):
            print(line, flush=True)
        print(f"[modal] island {cfg.learner_id} ended: {ops.status(call_id)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
