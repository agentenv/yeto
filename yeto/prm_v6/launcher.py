"""Multi-node SSH + ``torchrun`` launcher for the Miles PRM-V6 wave trainer.

Renders one ``torchrun`` command per host for
``miles.backends.megatron_utils.prm_cpt_trainer`` and, unless ``dry_run``, starts
them over SSH in parallel, waits for every node, and tears the whole job down on
the first failing node.

Rendezvous is static (``--rdzv_backend=static`` + ``--node_rank``), so hosts
``4k..4k+3`` of the hostfile always form EP=32 island ``k``; dynamic c10d rendezvous
would hand out node ranks in arrival order.

Topology is derived from ``(num_nodes, gpus_per_node)``:

* 24 x 8 B200 (192 GPUs): ``EP=32, EDP=6, DP=24, TP=8, PP=1``
* 8 x 8 B200 (64 GPUs): ``EP=32, EDP=2, DP=8, TP=8, PP=1``
* 1 x 8 B200 (8 GPUs): ``EP=4, EDP=2, DP=8, TP=1, PP=1``

``DP`` is the dense data-parallel degree (``world / (TP * PP)``) and ``EDP`` the
expert / PRM-bank replica count (``world / EP``). Global batch sizes must divide by
both.

Process control is exact-PID only. Each local ``ssh`` client is recorded in a
per-host :class:`PIDSessionManager` state file, and the remote ``torchrun`` runs as
the leader of its own session (``setsid -w``) and writes its PID, which is also its
process-group id, to a pid file (``echo $$; exec torchrun``). Teardown checks that the
recorded PID still is ``torchrun``, records torchrun's direct children (the trainer
ranks, which torchrun starts with ``start_new_session=True``, so they lead their own
process groups outside torchrun's), sends ``SIGTERM`` to torchrun's group, and waits
longer than torchrun's own 30 s SIGTERM->SIGKILL rank grace. It then sends ``SIGKILL``
to torchrun's group and to every recorded rank group that is still the same live process.
Name-pattern process matching is never used.

``MASTER_ADDR`` resolution: an explicit ``launcher.master_addr``, else the ``node_ip``
the preflight report recorded for node 0 (its own ``hostname -I``), else ``hosts[0]``.
In the last case a real launch first asks ``ssh -G`` whether ``hosts[0]`` is an alias of
another host name (e.g. an SSHPiper gateway entry) and refuses to start when it is:
the other nodes would rendezvous on an address only this machine can resolve.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import logging
import math
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from yeto.prm_v6.pid_session_manager import (
    ActiveSessionRecord,
    PIDSessionManager,
    get_current_boot_id,
    is_pid_alive,
)

logger = logging.getLogger(__name__)

TRAINER_MODULE = "miles.backends.megatron_utils.prm_cpt_trainer"
LAUNCH_PHASES = ("cpt", "opd")
OPD_ROLLOUT_RUNNER_MODULE = "yeto.sglang_prm_v6.opd_rollout_runner"
MERGE_WAVES_MODULE = "miles_plugins.models.kimi_k3.prm_v6.merge_waves"
KNOWN_OPD_KL_MODES = ("reverse_kl", "forward_kl", "jsd")
# Production pre_attn learning rate. The trainer's own default falls back to --lr-reader (1e-4), which
# disturbs q_lora -> DSA Indexer, so the launcher always passes --lr-pre-attn explicitly.
DEFAULT_LR_PRE_ATTN = 1.5e-5
DEFAULT_OPD_KL_MODE = "forward_kl"
# Stage 5 subset tempering: the trainer warm-starts the failing banks from the merged archive.
TEMPER_INIT_ARCHIVE_FLAG = "--prm-init-archive-dir"

# Fixed B200 acceleration environment. NCCL_IB_HCA is per node (preflight allowlist).
# MILES_PRM_BLOCK_FP8_BACKBONE / MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL follow the config
# booleans (block_fp8_backbone / require_native_blackwell_accel); the values here are the
# production defaults.
B200_ACCEL_ENV: Dict[str, str] = {
    "MILES_ENABLE_PRM_V6": "1",
    "MILES_K3_MOE_A2A_OVERLAP": "1",
    "MILES_PRM_BLOCK_FP8_BACKBONE": "1",
    "MILES_K31_MXFP4_REDEQUANT_BACKWARD": "1",
    "MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL": "1",
    "NCCL_IB_GID_INDEX": "0",
    "NCCL_NET_GDR_LEVEL": "PIX",
    "NCCL_CROSS_NIC": "0",
    "NCCL_NVLS_ENABLE": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
}
REQUIRED_NODE_ENV_KEYS = tuple(B200_ACCEL_ENV) + ("NCCL_IB_HCA",)
# Env switches derived from PRMLaunchConfig booleans: {env key: config field}.
CONFIG_DERIVED_ENV: Dict[str, str] = {
    "MILES_PRM_BLOCK_FP8_BACKBONE": "block_fp8_backbone",
    "MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL": "require_native_blackwell_accel",
}
# Switches that must never reach a PRM-V6 node. MILES_K31_KDA_BLOCK_FP8 takes the old
# linear_attn.py path (dequantize back to BF16, and it also quantizes f_a_proj); the
# frozen backbone goes Block-FP8 via MILES_PRM_BLOCK_FP8_BACKBONE in PRMCPTTrainer.
FORBIDDEN_NODE_ENV: Dict[str, str] = {
    "MILES_K31_KDA_BLOCK_FP8": "old linear_attn.py BF16-dequant path; use MILES_PRM_BLOCK_FP8_BACKBONE=1",
}
UNRESOLVED_HCA_MARKER = "<unresolved: run cluster_preflight and pass --preflight-report>"

# torchrun's own SIGTERM->SIGKILL grace for its ranks (torch.distributed.elastic PContext.close).
TORCHRUN_RANK_KILL_GRACE_S = 30
# Teardown never escalates before torchrun has had its full grace (strictly longer).
TEARDOWN_MIN_WAIT_S = 45
TEARDOWN_MAX_PARALLEL = 32

DEFAULT_SSH_OPTIONS: List[str] = [
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-o",
    "ServerAliveInterval=30",
    "-o",
    "ServerAliveCountMax=6",
]

SPARSE_ADAMW_PRECOMPILE_PY = (
    "from miles_plugins.optim.host_sparse_adamw import get_sparse_adamw_lib; "
    "print('sparse_adamw_avx512 ready:', get_sparse_adamw_lib()._name)"
)


class LaunchConfigError(ValueError):
    """Raised when the launch configuration or derived topology is invalid."""


class LaunchError(RuntimeError):
    """Raised when a multi-node launch fails on any node."""


# ----------------------------------------------------------------------------------
# Topology
# ----------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ParallelTopology:
    """Trainer parallel layout: ``ep * edp == dp * tp * pp == world_size``; TP stays in a node."""

    num_nodes: int
    gpus_per_node: int
    ep: int
    edp: int
    dp: int
    tp: int
    pp: int = 1

    @property
    def world_size(self) -> int:
        return self.num_nodes * self.gpus_per_node

    def as_dict(self) -> Dict[str, int]:
        return {
            "num_nodes": self.num_nodes,
            "gpus_per_node": self.gpus_per_node,
            "world_size": self.world_size,
            "ep": self.ep,
            "edp": self.edp,
            "dp": self.dp,
            "tp": self.tp,
            "pp": self.pp,
        }


def validate_parallel_topology(topo: ParallelTopology) -> None:
    """Check that a topology fits the cluster exactly."""
    if topo.num_nodes < 1 or topo.gpus_per_node < 1:
        raise LaunchConfigError(f"Invalid cluster shape {topo.num_nodes}x{topo.gpus_per_node}")
    if topo.pp != 1:
        raise LaunchConfigError(f"PRM-V6 trainer requires PP=1, got PP={topo.pp}")
    if topo.ep * topo.edp != topo.world_size:
        raise LaunchConfigError(
            f"EP={topo.ep} x EDP={topo.edp} = {topo.ep * topo.edp} != world size {topo.world_size} "
            f"({topo.num_nodes}x{topo.gpus_per_node})"
        )
    if topo.dp * topo.tp * topo.pp != topo.world_size:
        raise LaunchConfigError(
            f"DP={topo.dp} x TP={topo.tp} x PP={topo.pp} != world size {topo.world_size} "
            f"({topo.num_nodes}x{topo.gpus_per_node})"
        )
    if topo.tp < 1 or topo.gpus_per_node % topo.tp != 0:
        raise LaunchConfigError(f"TP={topo.tp} must divide gpus_per_node={topo.gpus_per_node}")
    if topo.ep % topo.tp != 0:
        raise LaunchConfigError(f"EP={topo.ep} must be a multiple of TP={topo.tp}")


def derive_parallel_topology(num_nodes: int, gpus_per_node: int) -> ParallelTopology:
    """Derive ``EP/EDP/DP/TP/PP`` for a cluster shape (``DP = world/TP``, ``EDP = world/EP``).

    * single node: ``EP = gpus/2, TP = 1`` (1x8 -> EP=4, EDP=2, DP=8)
    * world size a multiple of 32: one EP=32 group per 4 nodes, ``TP = gpus_per_node``
      (24x8 -> EP=32, EDP=6, DP=24, TP=8; 8x8 -> EP=32, EDP=2, DP=8, TP=8)
    * smaller multi-node clusters: ``EP = world, TP = gpus_per_node``
    """
    if num_nodes < 1 or gpus_per_node < 1:
        raise LaunchConfigError(f"Invalid cluster shape {num_nodes}x{gpus_per_node}")
    world = num_nodes * gpus_per_node
    if num_nodes == 1:
        if gpus_per_node % 2 != 0:
            raise LaunchConfigError(f"Single-node launch needs an even GPU count, got {gpus_per_node}")
        ep, tp = gpus_per_node // 2, 1
    elif world % 32 == 0:
        ep, tp = 32, gpus_per_node
    else:
        ep, tp = world, gpus_per_node
    topo = ParallelTopology(num_nodes, gpus_per_node, ep=ep, edp=world // ep, dp=world // tp, tp=tp)
    validate_parallel_topology(topo)
    return topo


# ----------------------------------------------------------------------------------
# Preflight HCA allowlists and step budgets
# ----------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PreflightInfo:
    """What the launcher takes from a cluster_preflight report."""

    hca_allowlist: Dict[str, str]
    node_ips: Dict[str, str]


def load_preflight_report(path: str | Path) -> PreflightInfo:
    """Read a cluster_preflight JSON report: per-node ``NCCL_IB_HCA`` allowlist and ``node_ip``.

    Accepts the current ``{"passed", "cluster_failures", "nodes": {node: report}}`` document,
    the legacy flat ``{node: report}`` mapping, or a list of node reports carrying
    ``node_name``/``name``. A report whose top-level ``passed`` is not true, that lists any
    ``cluster_failures``, or in which any node failed is refused.
    """
    p = Path(path)
    if not p.is_file():
        raise LaunchConfigError(f"Preflight report not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and ("passed" in data or "cluster_failures" in data or "schema" in data):
        failures = data.get("cluster_failures")
        if failures is None or not isinstance(failures, list):
            raise LaunchConfigError(f"Preflight report {p} has no cluster_failures list")
        if failures:
            raise LaunchConfigError(
                f"Preflight report {p} lists {len(failures)} cluster failure(s), e.g. {failures[0]!r}"
            )
        if data.get("passed") is not True:
            raise LaunchConfigError(
                f"Preflight report {p}: cluster preflight did not pass (passed={data.get('passed')!r})"
            )
    elif isinstance(data, dict) and "nodes" not in data:
        logger.warning("Preflight report %s is a legacy per-node mapping without a cluster verdict", p)
    nodes: Any = data.get("nodes", data) if isinstance(data, dict) else data
    if isinstance(nodes, list):
        nodes = {str(n.get("node_name") or n.get("name")): n for n in nodes if isinstance(n, dict)}
    if not isinstance(nodes, dict):
        raise LaunchConfigError(f"Preflight report {p} has no node mapping")

    allowlist: Dict[str, str] = {}
    node_ips: Dict[str, str] = {}
    for name, report in nodes.items():
        if not isinstance(report, dict):
            continue
        if report.get("passed") is False:
            raise LaunchConfigError(f"Preflight report {p}: node {name} did not pass preflight")
        env = report.get("nccl_env") or {}
        hca = env.get("NCCL_IB_HCA") or report.get("nccl_ib_hca")
        if hca:
            allowlist[str(name)] = str(hca)
        if report.get("node_ip"):
            node_ips[str(name)] = str(report["node_ip"])
    return PreflightInfo(hca_allowlist=allowlist, node_ips=node_ips)


def load_preflight_hca_allowlist(path: str | Path) -> Dict[str, str]:
    """The per-node ``NCCL_IB_HCA`` allowlist of a cluster_preflight report (see :func:`load_preflight_report`)."""
    return load_preflight_report(path).hca_allowlist


def ssh_config_hostname(
    host: str,
    run_fn: Callable[..., Any],
    ssh_user: str = "",
    ssh_options: Sequence[str] = (),
    ssh_port: Optional[int] = None,
) -> Optional[str]:
    """The ``hostname`` ``ssh -G`` resolves ``host`` to, or ``None`` when it cannot tell (non-fatal).

    ``ssh_options``/``ssh_port`` are the launcher's own, so a ``-F`` (e.g. an SSHPiper config)
    is honoured exactly as the real launch ``ssh`` would.
    """
    if shutil.which("ssh") is None:
        return None
    port = ["-p", str(ssh_port)] if ssh_port else []
    argv = ["ssh", "-G", *ssh_options, *port, f"{ssh_user}@{host}" if ssh_user else host]
    try:
        proc = run_fn(argv, capture_output=True, text=True, check=False, timeout=15)
    except Exception as err:  # noqa: BLE001 - an unprobeable alias is reported, not fatal
        logger.warning("ssh -G %s failed: %s", host, err)
        return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    for line in str(getattr(proc, "stdout", "") or "").splitlines():
        key, _, value = line.strip().partition(" ")
        if key.lower() == "hostname" and value.strip():
            return value.strip()
    return None


@dataclasses.dataclass(frozen=True)
class PhaseSteps:
    fill: int
    polish: int
    opd: int


def derive_phase_steps(
    *,
    wave_id: int,
    cpt_tokens_budget: float,
    opd_tokens_budget: float,
    fill_fraction: float,
    seq_len: int,
    global_batch_size: int,
    opd_global_batch_size: Optional[int] = None,
) -> PhaseSteps:
    """Turn token budgets into optimizer steps, rounded up.

    CPT steps are ``cpt_tokens / (global_batch_size * seq_len)`` and OPD steps are
    ``opd_tokens / (opd_global_batch_size * seq_len)`` (OPD has its own, smaller batch;
    it falls back to the CPT batch only when not given). Wave 1 splits CPT into Fill
    (``fill_fraction``) and Polish (the rest); Waves 2-4 put all CPT steps in Fill.
    """
    cpt_tokens_per_step = seq_len * global_batch_size
    opd_tokens_per_step = seq_len * (opd_global_batch_size or global_batch_size)
    if cpt_tokens_per_step <= 0 or opd_tokens_per_step <= 0:
        raise LaunchConfigError("seq_len and the global batch sizes must be positive")
    cpt_steps = int(math.ceil(cpt_tokens_budget / cpt_tokens_per_step)) if cpt_tokens_budget > 0 else 0
    opd_steps = int(math.ceil(opd_tokens_budget / opd_tokens_per_step)) if opd_tokens_budget > 0 else 0
    if wave_id == 1:
        fill = int(math.ceil(cpt_steps * fill_fraction))
        return PhaseSteps(fill=fill, polish=max(cpt_steps - fill, 0), opd=opd_steps)
    return PhaseSteps(fill=cpt_steps, polish=0, opd=opd_steps)


# ----------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------


@dataclasses.dataclass
class WaveLaunchSpec:
    """What one wave hands to the trainer."""

    wave_id: int
    jsonl_data_path: str
    fill_steps: int
    polish_steps: int
    opd_steps: int
    opd_replay_path: str = ""
    # The wave's bank ids (passed as --prm-active-banks); empty: the trainer's contiguous default.
    active_banks: List[int] = dataclasses.field(default_factory=list)
    # KL mode of this wave's OPD (the Stage 1 attestation's selected_kl_mode); "": the config default.
    opd_kl_mode: str = ""
    # Wave 1 Polish / OPD long-sequence mix of this wave; 0 / 0.0: the config's (launcher.polish_long_seq_*).
    polish_long_seq_len: int = 0
    polish_long_seq_ratio: float = 0.0


@dataclasses.dataclass
class PRMLaunchConfig:
    """Cluster, trainer and environment settings for one multi-node trainer launch."""

    hosts: List[str]
    gpus_per_node: int = 8
    master_addr: str = ""
    master_port: int = 29500
    ssh_user: str = ""
    # None leaves the port to ~/.ssh/config (per-host Port / HostKeyAlias, e.g. SSHPiper).
    ssh_port: Optional[int] = None
    ssh_options: List[str] = dataclasses.field(default_factory=lambda: list(DEFAULT_SSH_OPTIONS))
    torchrun_bin: str = "torchrun"
    python_bin: str = "python3"
    trainer_module: str = TRAINER_MODULE
    miles_root: str = "/opt/miles"
    remote_log_dir: str = "/tmp/data/yeto_prm_logs"
    hidden_size: int = 7168
    seq_len: int = 8192
    global_batch_size: int = 2040  # CPT: 2040 x 8192 = 16.7M tokens/step (24 x 85: DP=24, EDP=6)
    opd_global_batch_size: int = 480  # OPD: 480 x 8192 = 3.93M tokens/step (24 x 20)
    total_waves: int = 4
    banks_per_wave: int = 64
    checkpoint_root: str = "/tmp/data/prm_ckpt"
    export_root: str = "/workspace/prm_waves"
    sealed_sha256_path: str = "/workspace/prm_waves/sealed_pre_attn_sha256.json"
    sealed_dense_state_path: str = "/workspace/prm_waves/sealed_pre_attn_dense.pt"
    hf_checkpoint: str = ""
    prm_router_path: str = ""
    opd_kl_report_name: str = "opd_kl_report.json"
    require_native_blackwell_accel: bool = True
    no_moe_recompute: bool = True
    sequence_parallel: bool = False
    block_fp8_backbone: bool = True
    sparse_grad: bool = True  # sparse PRM-table grads; dense ones are ~69 GB per mounted layer
    # Trainer default is every 5 steps (~100 s) of 0.83 TB NVMe snapshots; 250 is ~1.5 h.
    checkpoint_interval: int = 250
    # Always rendered as --lr-pre-attn (never left to the trainer's 1e-4 fallback).
    lr_pre_attn: float = DEFAULT_LR_PRE_ATTN
    # --opd-kl-mode when no Stage 1 attestation selected one (WaveLaunchSpec.opd_kl_mode wins).
    opd_kl_mode: str = DEFAULT_OPD_KL_MODE
    # Wave 1 Polish / OPD long-sequence mixing (--polish-long-seq-len / --polish-long-seq-ratio);
    # 0 / 0.0 leaves both flags out (a trainer without them would reject the launch).
    polish_long_seq_len: int = 0
    polish_long_seq_ratio: float = 0.0
    parallelism: Optional[ParallelTopology] = None
    extra_env: Dict[str, str] = dataclasses.field(default_factory=dict)
    extra_trainer_args: List[str] = dataclasses.field(default_factory=list)
    preflight_report_path: Optional[str] = None
    nccl_ib_hca_default: str = ""
    nccl_ib_hca_per_node: Dict[str, str] = dataclasses.field(default_factory=dict)
    precompile_sparse_adamw: bool = True
    pid_state_dir: str = "/tmp/data/yeto_prm_state/launcher"
    poll_interval_s: float = 5.0
    teardown_grace_s: float = 30.0
    # Where MASTER_ADDR came from: "explicit", "preflight_node_ip" or "hosts[0]" (set in __post_init__).
    master_addr_source: str = dataclasses.field(default="", init=False)

    def __post_init__(self) -> None:
        self.hosts = [str(h).strip() for h in self.hosts if str(h).strip()]
        if not self.hosts:
            raise LaunchConfigError("PRMLaunchConfig needs at least one host")
        if len(set(self.hosts)) != len(self.hosts):
            raise LaunchConfigError(f"Duplicate hosts in launch config: {self.hosts}")
        node_ips: Dict[str, str] = {}
        if self.preflight_report_path:
            info = load_preflight_report(self.preflight_report_path)
            node_ips = info.node_ips
            if not self.nccl_ib_hca_per_node:
                self.nccl_ib_hca_per_node = info.hca_allowlist
        if self.master_addr:
            self.master_addr_source = "explicit"
        elif node_ips.get(self.hosts[0]):
            self.master_addr, self.master_addr_source = node_ips[self.hosts[0]], "preflight_node_ip"
        else:
            self.master_addr, self.master_addr_source = self.hosts[0], "hosts[0]"

    @property
    def num_nodes(self) -> int:
        return len(self.hosts)

    @property
    def topology(self) -> ParallelTopology:
        derived = derive_parallel_topology(self.num_nodes, self.gpus_per_node)
        if self.parallelism is None:
            return derived
        explicit = self.parallelism
        validate_parallel_topology(explicit)
        if (explicit.num_nodes, explicit.gpus_per_node) != (self.num_nodes, self.gpus_per_node):
            raise LaunchConfigError(
                f"Configured parallelism is for {explicit.num_nodes}x{explicit.gpus_per_node}, "
                f"cluster is {self.num_nodes}x{self.gpus_per_node}"
            )
        if explicit != derived:
            raise LaunchConfigError(
                f"Configured parallelism {explicit.as_dict()} differs from the derived layout "
                f"{derived.as_dict()} for {self.num_nodes}x{self.gpus_per_node}"
            )
        return explicit

    def wave_checkpoint_dir(self, wave_id: int) -> str:
        return f"{self.checkpoint_root.rstrip('/')}/wave_{wave_id}"

    def wave_export_dir(self, wave_id: int) -> str:
        return f"{self.export_root.rstrip('/')}/wave_{wave_id}_int4_g32"

    def node_hca(self, host: str) -> str:
        return self.nccl_ib_hca_per_node.get(host) or self.nccl_ib_hca_default

    @classmethod
    def from_plan(
        cls,
        plan: Mapping[str, Any],
        *,
        hosts: Optional[Sequence[str]] = None,
        preflight_report_path: Optional[str] = None,
    ) -> "PRMLaunchConfig":
        """Build from a wave plan dict (``cluster`` + ``launcher`` + ``parallelism`` sections)."""
        cluster = dict(plan.get("cluster") or {})
        launcher = dict(plan.get("launcher") or {})
        par = plan.get("parallelism") or {}

        host_list = list(hosts) if hosts else list(cluster.get("hosts") or [])
        if not host_list:
            raise LaunchConfigError("No hosts: set cluster.hosts in the plan or pass --hosts/--hostfile")
        declared_nodes = cluster.get("num_nodes")
        if declared_nodes is not None and int(declared_nodes) != len(host_list):
            raise LaunchConfigError(
                f"cluster.num_nodes={declared_nodes} but {len(host_list)} hosts were given"
            )
        gpus_per_node = int(cluster.get("gpus_per_node", 8))

        parallelism = None
        if par:
            world = len(host_list) * gpus_per_node
            ep, tp, pp = int(par["ep"]), int(par["tp"]), int(par.get("pp", 1))
            parallelism = ParallelTopology(
                num_nodes=len(host_list),
                gpus_per_node=gpus_per_node,
                ep=ep,
                edp=int(par.get("edp", world // ep)),
                dp=int(par.get("dp", world // (tp * pp))),
                tp=tp,
                pp=pp,
            )

        storage = cluster.get("storage") or {}
        local_nvme = str(storage.get("local_nvme_dir", "/tmp/data")).rstrip("/")
        workspace = str(storage.get("workspace_shared_dir", "/workspace")).rstrip("/")

        known = {f.name for f in dataclasses.fields(cls) if f.init}
        kwargs: Dict[str, Any] = {k: v for k, v in launcher.items() if k in known}
        unknown = sorted(set(launcher) - known)
        if unknown:
            raise LaunchConfigError(f"Unknown launcher keys in plan: {unknown}")
        kwargs.setdefault("checkpoint_root", f"{local_nvme}/prm_ckpt")
        kwargs.setdefault("remote_log_dir", f"{local_nvme}/yeto_prm_logs")
        kwargs.setdefault("pid_state_dir", f"{local_nvme}/yeto_prm_state/launcher")
        kwargs.setdefault("export_root", f"{workspace}/prm_waves")
        kwargs.setdefault("sealed_sha256_path", f"{workspace}/prm_waves/sealed_pre_attn_sha256.json")
        kwargs.setdefault("sealed_dense_state_path", f"{workspace}/prm_waves/sealed_pre_attn_dense.pt")
        weights_dir = ((plan.get("bootstrap") or {}).get("weights") or {}).get("local_dir")
        if not kwargs.get("hf_checkpoint") and weights_dir:
            kwargs["hf_checkpoint"] = str(weights_dir)
        env = {str(k): str(v) for k, v in (plan.get("env") or {}).items()}
        env.update({str(k): str(v) for k, v in (kwargs.pop("extra_env", None) or {}).items()})
        if preflight_report_path:
            kwargs["preflight_report_path"] = preflight_report_path
        if par and "sequence_parallel" in par:
            kwargs.setdefault("sequence_parallel", bool(par["sequence_parallel"]))
        return cls(
            hosts=host_list,
            gpus_per_node=gpus_per_node,
            parallelism=parallelism,
            extra_env=env,
            **kwargs,
        )


# ----------------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------------


@dataclasses.dataclass
class NodeLaunchSpec:
    """Fully rendered launch for one host."""

    host: str
    node_rank: int
    env: Dict[str, str]
    torchrun_argv: List[str]
    trainer_argv: List[str]
    remote_pidfile: str
    remote_logfile: str
    remote_script: str
    ssh_argv: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class LaunchResult:
    wave_id: int
    phase: str
    dry_run: bool
    specs: List[NodeLaunchSpec]
    returncodes: Dict[str, int] = dataclasses.field(default_factory=dict)
    elapsed_s: float = 0.0


PopenFn = Callable[..., Any]


class MultiNodeTorchrunLauncher:
    """Render and run the PRM-V6 trainer on every host with SSH + ``torchrun``."""

    def __init__(
        self,
        config: PRMLaunchConfig,
        *,
        dry_run: bool = False,
        popen_fn: Optional[PopenFn] = None,
        run_fn: Optional[Callable[..., Any]] = None,
        echo: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.dry_run = dry_run
        self._popen = popen_fn or subprocess.Popen
        self._run = run_fn or subprocess.run
        self._echo = echo
        # Validate the topology eagerly so a bad plan fails before anything starts.
        self.topology = config.topology
        if config.checkpoint_interval < 1:
            raise LaunchConfigError(f"checkpoint_interval must be >= 1, got {config.checkpoint_interval}")
        lr = config.lr_pre_attn
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
            raise LaunchConfigError(f"lr_pre_attn must be a positive finite number, got {lr!r}")
        if config.opd_kl_mode not in KNOWN_OPD_KL_MODES:
            raise LaunchConfigError(
                f"opd_kl_mode {config.opd_kl_mode!r} is not one of {list(KNOWN_OPD_KL_MODES)}"
            )
        long_len, long_ratio = config.polish_long_seq_len, config.polish_long_seq_ratio
        if long_len < 0 or not 0.0 <= float(long_ratio) <= 1.0:
            raise LaunchConfigError(
                f"polish_long_seq_len must be >= 0 and polish_long_seq_ratio in [0, 1], got {long_len}, {long_ratio}"
            )
        if (long_len > 0) != (float(long_ratio) > 0.0):
            raise LaunchConfigError(
                "polish_long_seq_len and polish_long_seq_ratio must be set together "
                f"(got {long_len}, {long_ratio})"
            )
        if 0 < long_len <= config.seq_len:
            raise LaunchConfigError(
                f"polish_long_seq_len={long_len} must exceed seq_len={config.seq_len} (it is the long-sequence mix)"
            )
        for name in ("global_batch_size", "opd_global_batch_size"):
            gbs = getattr(config, name)
            for label, degree in (("dense DP", self.topology.dp), ("EDP", self.topology.edp)):
                if gbs <= 0 or gbs % degree != 0:
                    raise LaunchConfigError(f"{name}={gbs} must be a positive multiple of {label}={degree}")
        bad = {k: FORBIDDEN_NODE_ENV[k] for k in config.extra_env if k in FORBIDDEN_NODE_ENV}
        if bad:
            raise LaunchConfigError(f"Forbidden node environment {bad}")
        derived = self.derived_env()
        clash = {k: (v, derived[k]) for k, v in config.extra_env.items() if k in derived and str(v) != derived[k]}
        if clash:
            raise LaunchConfigError(
                f"Plan env contradicts the launcher switches (plan value, config-derived value): {clash}; "
                "set launcher.block_fp8_backbone / launcher.require_native_blackwell_accel instead"
            )

    # ---- rendering --------------------------------------------------------------

    def derived_env(self) -> Dict[str, str]:
        """``"1"`` / ``"0"`` of the env switches that mirror config booleans."""
        return {key: "1" if getattr(self.config, field) else "0" for key, field in CONFIG_DERIVED_ENV.items()}

    def node_env(self, host: str, node_rank: int) -> Dict[str, str]:
        """Fixed B200 set with the config-derived switches, then the plan's ``env`` (may
        override non-forbidden defaults, e.g. ``NCCL_NVLS_ENABLE``), then the per-node HCA
        allowlist and rendezvous vars."""
        cfg = self.config
        env: Dict[str, str] = dict(B200_ACCEL_ENV)
        env.update(self.derived_env())
        env.update(cfg.extra_env)
        hca = cfg.node_hca(host)
        env["NCCL_IB_HCA"] = hca if hca else UNRESOLVED_HCA_MARKER
        env.update(
            {
                "MASTER_ADDR": cfg.master_addr,
                "MASTER_PORT": str(cfg.master_port),
                "NNODES": str(cfg.num_nodes),
                "NODE_RANK": str(node_rank),
            }
        )
        return env

    def metrics_jsonl_path(self, wave_id: int, phase: str) -> str:
        return f"{self.config.remote_log_dir.rstrip('/')}/wave{wave_id}_{phase}_metrics.jsonl"

    def opd_kl_report_path(self, wave_id: int) -> str:
        return f"{self.config.wave_export_dir(wave_id).rstrip('/')}/{self.config.opd_kl_report_name}"

    def opd_kl_mode(self, wave: Optional[WaveLaunchSpec] = None) -> str:
        """``--opd-kl-mode`` of a wave: the Stage 1 selected mode on the spec, else the config default."""
        mode = (wave.opd_kl_mode if wave is not None else "") or self.config.opd_kl_mode
        if mode not in KNOWN_OPD_KL_MODES:
            raise LaunchConfigError(f"OPD KL mode {mode!r} is not one of {list(KNOWN_OPD_KL_MODES)}")
        return mode

    def polish_long_seq(self, wave: WaveLaunchSpec) -> tuple[int, float]:
        """``(long_seq_len, ratio)`` of the Wave 1 Polish / OPD long-sequence mix; ``(0, 0.0)`` when off.

        Only Wave 1 unfreezes pre_attn, so only Wave 1 mixes long sequences. The wave's own values win
        over the config's; both must be set together and the length must exceed ``seq_len``.
        """
        if wave.wave_id != 1:
            return 0, 0.0
        cfg = self.config
        if wave.polish_long_seq_len > 0 or wave.polish_long_seq_ratio > 0:
            long_len, ratio = int(wave.polish_long_seq_len), float(wave.polish_long_seq_ratio)
        else:
            long_len, ratio = int(cfg.polish_long_seq_len), float(cfg.polish_long_seq_ratio)
        if long_len == 0 and ratio == 0.0:
            return 0, 0.0
        if long_len <= cfg.seq_len or not 0.0 < ratio <= 1.0:
            raise LaunchConfigError(
                f"Wave 1 long-sequence mix needs polish_long_seq_len > seq_len={cfg.seq_len} and a ratio in "
                f"(0, 1], got {long_len}, {ratio}"
            )
        return long_len, ratio

    def trainer_args(self, wave: WaveLaunchSpec, phase: str, *, resume: bool = True) -> List[str]:
        """Trainer argv of one phase. Both phases always pass ``--resume``: the trainer starts
        clean when no rank holds a checkpoint (CPT: ``allow_fresh=fill_steps > 0``) and
        otherwise continues from the newest common step after a node failure.

        ``--lr-pre-attn`` and ``--opd-kl-mode`` are always explicit (the trainer's defaults are the old
        ``1e-4`` and ``forward_kl``). Wave 1 also gets the Polish long-sequence mix when configured."""
        if phase not in LAUNCH_PHASES:
            raise LaunchConfigError(f"Unknown launch phase {phase!r}; expected one of {LAUNCH_PHASES}")
        if not wave.jsonl_data_path:
            raise LaunchConfigError(f"Wave {wave.wave_id} has no jsonl_data_path")
        cfg, topo = self.config, self.topology
        if phase == "cpt":
            # Miles runs Fill -> Polish -> int4_sym_g32 export in one lifecycle; OPD stays at 0
            # and --cpt-only keeps Wave 1 from sealing pre_attn before OPD and has the trainer
            # save a resumable checkpoint after export for the separate OPD launch.
            fill, polish, opd = wave.fill_steps, wave.polish_steps, 0
            gbs = cfg.global_batch_size
        else:
            # OPD resumes the wave checkpoint left by the CPT run (phase export_done).
            fill, polish, opd = 0, 0, wave.opd_steps
            gbs = cfg.opd_global_batch_size
        resume = True
        if wave.active_banks and len(set(int(b) for b in wave.active_banks)) != cfg.banks_per_wave:
            raise LaunchConfigError(
                f"Wave {wave.wave_id} lists {len(set(wave.active_banks))} active banks, "
                f"banks_per_wave is {cfg.banks_per_wave}"
            )
        args = [
            "--enable-prm-v6",
            "--wave-id", str(wave.wave_id),
            "--total-waves", str(cfg.total_waves),
            "--banks-per-wave", str(cfg.banks_per_wave),
            "--hidden-size", str(cfg.hidden_size),
            "--jsonl-data", wave.jsonl_data_path,
            "--seq-len", str(cfg.seq_len),
            "--global-batch-size", str(gbs),
            "--fill-steps", str(fill),
            "--polish-steps", str(polish),
            "--opd-steps", str(opd),
            "--checkpoint-dir", cfg.wave_checkpoint_dir(wave.wave_id),
            "--export-dir", cfg.wave_export_dir(wave.wave_id),
            "--sealed-sha256-path", cfg.sealed_sha256_path,
            "--sealed-dense-state-path", cfg.sealed_dense_state_path,
            "--distributed-backend", "nccl",
            "--ep-size", str(topo.ep),
            "--dp-size", str(topo.dp),
            "--edp-size", str(topo.edp),
            "--tp-size", str(topo.tp),
            "--opd-kl-report-path", self.opd_kl_report_path(wave.wave_id),
            "--metrics-jsonl", self.metrics_jsonl_path(wave.wave_id, phase),
            "--lr-pre-attn", format(float(cfg.lr_pre_attn), "g"),
            "--opd-kl-mode", self.opd_kl_mode(wave),
        ]
        long_len, long_ratio = self.polish_long_seq(wave)
        if long_len > 0:
            args += [
                "--polish-long-seq-len", str(long_len),
                "--polish-long-seq-ratio", format(long_ratio, "g"),
            ]
        if wave.active_banks:
            args += ["--prm-active-banks", ",".join(str(b) for b in sorted({int(b) for b in wave.active_banks}))]
        if cfg.hf_checkpoint:
            args += ["--hf-checkpoint", cfg.hf_checkpoint]
        if cfg.prm_router_path:
            args += ["--prm-router-path", cfg.prm_router_path]
        if phase == "cpt":
            args.append("--cpt-only")
        else:
            if not wave.opd_replay_path:
                raise LaunchConfigError(f"Wave {wave.wave_id} OPD launch needs an opd_replay_jsonl path")
            args += ["--opd-replay-jsonl", wave.opd_replay_path]
        if cfg.require_native_blackwell_accel:
            args.append("--require-native-blackwell-accel")
        if cfg.no_moe_recompute:
            args.append("--no-moe-recompute")
        if cfg.sequence_parallel and topo.tp > 1:
            args.append("--sequence-parallel")
        if cfg.block_fp8_backbone:
            args.append("--block-fp8-backbone")
        if cfg.sparse_grad:
            args.append("--sparse-grad")
        args += ["--checkpoint-interval", str(cfg.checkpoint_interval)]
        args.extend(cfg.extra_trainer_args)
        if resume:
            args.append("--resume")
        return args

    def render_node(
        self, node_rank: int, wave: WaveLaunchSpec, phase: str, *, resume: bool = True
    ) -> NodeLaunchSpec:
        return self._render_node_argv(
            node_rank, self.trainer_args(wave, phase, resume=resume), f"wave{wave.wave_id}_{phase}"
        )

    def _render_node_argv(self, node_rank: int, trainer_argv: List[str], tag: str) -> NodeLaunchSpec:
        cfg = self.config
        host = cfg.hosts[node_rank]
        env = self.node_env(host, node_rank)
        torchrun_argv = [
            cfg.torchrun_bin,
            f"--nnodes={cfg.num_nodes}",
            f"--nproc_per_node={cfg.gpus_per_node}",
            f"--node_rank={node_rank}",
            f"--master_addr={cfg.master_addr}",
            f"--master_port={cfg.master_port}",
            "--rdzv_backend=static",
            "-m",
            cfg.trainer_module,
            *trainer_argv,
        ]
        log_dir = cfg.remote_log_dir.rstrip("/")
        pidfile = f"{log_dir}/torchrun_{tag}_node{node_rank}.pid"
        logfile = f"{log_dir}/torchrun_{tag}_node{node_rank}.log"
        exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        # setsid -w: torchrun leads its own session/process group (PID == PGID, recorded in the
        # pid file) and ssh still waits for its exit status.
        inner = f"echo $$ > {shlex.quote(pidfile)}; exec {shlex.join(torchrun_argv)}"
        script = (
            f"set -euo pipefail; mkdir -p {shlex.quote(log_dir)}; "
            f"cd {shlex.quote(cfg.miles_root)}; export {exports}; "
            f"exec setsid -w bash -c {shlex.quote(inner)} >> {shlex.quote(logfile)} 2>&1"
        )
        return NodeLaunchSpec(
            host=host,
            node_rank=node_rank,
            env=env,
            torchrun_argv=torchrun_argv,
            trainer_argv=trainer_argv,
            remote_pidfile=pidfile,
            remote_logfile=logfile,
            remote_script=script,
            ssh_argv=self.ssh_argv(host, script),
        )

    def render_all(self, wave: WaveLaunchSpec, phase: str, *, resume: bool = True) -> List[NodeLaunchSpec]:
        return [self.render_node(r, wave, phase, resume=resume) for r in range(self.config.num_nodes)]

    # ---- SGLang OPD samplers ------------------------------------------------------

    def opd_sampler_prm_args(self, wave_id: int, archive_dir: Optional[str] = None) -> List[str]:
        """PRM-V6 artifact flags every SGLang OPD sampler / rollout runner of a wave must be started with.

        The fitted Stage-1 router, the sealed dense state (pre_attn + Reader + EMA + gamma) with its seal
        JSON, and the int4_sym_g32 archive (the wave's export, or ``archive_dir``, e.g. the Stage 5 merge).
        A plan without ``prm_router_path`` is refused: a sampler must never route with an unfitted router.
        """
        cfg = self.config
        if not cfg.prm_router_path:
            raise LaunchConfigError(
                "OPD samplers need launcher.prm_router_path (the fitted router_hyb13.pt); refusing to render "
                "sampler arguments without it"
            )
        if not cfg.sealed_dense_state_path:
            raise LaunchConfigError("OPD samplers need launcher.sealed_dense_state_path")
        args = [
            "--prm-router-path", cfg.prm_router_path,
            "--prm-sealed-dense-path", cfg.sealed_dense_state_path,
        ]
        if cfg.sealed_sha256_path:
            args += ["--prm-sealed-sha256-path", cfg.sealed_sha256_path]
        args += ["--prm-archive-dir", archive_dir or cfg.wave_export_dir(wave_id)]
        return args

    def render_opd_rollout_runner(
        self,
        wave: WaveLaunchSpec,
        *,
        endpoints: Sequence[str],
        prompts: str,
        output_dir: str,
        archive_dir: Optional[str] = None,
        extra_args: Sequence[str] = (),
    ) -> List[str]:
        """Local argv of the OPD rollout runner for one wave (or a Stage 5 tempering subset)."""
        if not endpoints:
            raise LaunchConfigError("The OPD rollout runner needs at least one SGLang endpoint")
        if not wave.opd_replay_path:
            raise LaunchConfigError(f"Wave {wave.wave_id} OPD rollout needs an opd_replay_jsonl path")
        argv = [
            self.config.python_bin, "-m", OPD_ROLLOUT_RUNNER_MODULE,
            "--endpoints", ",".join(endpoints),
            "--prompts", prompts,
            "--output-dir", output_dir,
            "--output-jsonl", wave.opd_replay_path,
            "--wave-id", str(wave.wave_id),
        ]
        if wave.active_banks:
            argv += ["--wave-active-banks", ",".join(str(b) for b in sorted({int(b) for b in wave.active_banks}))]
        argv += self.opd_sampler_prm_args(wave.wave_id, archive_dir)
        argv.extend(extra_args)
        return argv

    # ---- Stage 5 ------------------------------------------------------------------

    def merge_waves_argv(
        self,
        wave_dirs: Sequence[str],
        output_dir: str,
        *,
        sealed_dense_sha256: Optional[str] = None,
        json_report: Optional[str] = None,
    ) -> List[str]:
        """Argv of the Miles Stage 5 merge CLI (``python -m ...prm_v6.merge_waves``), run in ``miles_root``."""
        argv = [self.config.python_bin, "-m", MERGE_WAVES_MODULE, "--wave-dirs", *[str(d) for d in wave_dirs],
                "--output-dir", str(output_dir)]
        if sealed_dense_sha256:
            argv += ["--sealed-dense-sha256", str(sealed_dense_sha256)]
        if json_report:
            argv += ["--json-report", str(json_report)]
        return argv

    def miles_merge_cli_available(self) -> bool:
        """Whether this host holds the Miles checkout with the merge CLI (``miles_root`` is a local dir)."""
        module_file = Path(self.config.miles_root) / Path(*MERGE_WAVES_MODULE.split(".")).with_suffix(".py")
        return module_file.is_file()

    def run_merge_waves(
        self,
        wave_dirs: Sequence[str],
        output_dir: str,
        *,
        sealed_dense_sha256: Optional[str] = None,
        json_report: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the Miles merge CLI on this host and return its JSON summary; a rejected merge raises."""
        argv = self.merge_waves_argv(wave_dirs, output_dir, sealed_dense_sha256=sealed_dense_sha256,
                                     json_report=json_report)
        if self.dry_run:
            self._echo(f"[dry-run] (cd {self.config.miles_root}) {shlex.join(argv)}")
            return {"status": "dry_run"}
        proc = self._run(argv, capture_output=True, text=True, check=False, cwd=self.config.miles_root)
        if proc.returncode != 0:
            raise LaunchError(
                f"Miles merge_waves rejected the Stage 5 merge (exit {proc.returncode}): "
                f"{str(proc.stderr or '').strip()[-800:]}"
            )
        try:
            report = json.loads(proc.stdout)
        except (TypeError, ValueError) as err:
            raise LaunchError(f"Miles merge_waves printed no JSON summary: {err}") from err
        if not isinstance(report, dict) or report.get("status") != "merged":
            raise LaunchError(f"Miles merge_waves summary does not say status=merged: {report!r}")
        return report

    def temper_checkpoint_dir(self, round_idx: int) -> str:
        return f"{self.config.checkpoint_root.rstrip('/')}/stage5_temper_r{round_idx}"

    def temper_export_dir(self, round_idx: int) -> str:
        return f"{self.config.export_root.rstrip('/')}/stage5_temper_r{round_idx}_int4_g32"

    def temper_trainer_args(
        self,
        banks: Sequence[int],
        *,
        round_idx: int,
        merged_archive_dir: str,
        opd_steps: int,
        opd_replay_path: str,
        jsonl_data_path: str,
        opd_kl_mode: str = "",
    ) -> List[str]:
        """Trainer argv of one Stage 5 subset tempering run: short white-box OPD on the failing banks only.

        The subset is trained as the last wave id (so the sealed dense state is loaded and stays frozen,
        and nothing is re-sealed), warm-started from the merged archive (``--prm-init-archive-dir``), and
        exported to its own directory; the merged archive itself is never written by the trainer.
        """
        cfg, topo = self.config, self.topology
        subset = sorted({int(b) for b in banks})
        if not subset:
            raise LaunchConfigError("Stage 5 tempering needs at least one bank")
        if opd_steps < 1:
            raise LaunchConfigError(f"Stage 5 tempering needs opd_steps >= 1, got {opd_steps}")
        if not opd_replay_path or not jsonl_data_path:
            raise LaunchConfigError("Stage 5 tempering needs the subset replay JSONL and a CPT data path")
        export_dir = self.temper_export_dir(round_idx)
        mode = opd_kl_mode or cfg.opd_kl_mode
        if mode not in KNOWN_OPD_KL_MODES:
            raise LaunchConfigError(f"OPD KL mode {mode!r} is not one of {list(KNOWN_OPD_KL_MODES)}")
        args = [
            "--enable-prm-v6",
            "--wave-id", str(cfg.total_waves),
            "--total-waves", str(cfg.total_waves),
            "--banks-per-wave", str(len(subset)),
            "--prm-active-banks", ",".join(str(b) for b in subset),
            "--hidden-size", str(cfg.hidden_size),
            "--jsonl-data", jsonl_data_path,
            "--seq-len", str(cfg.seq_len),
            "--global-batch-size", str(cfg.opd_global_batch_size),
            "--fill-steps", "0",
            "--polish-steps", "0",
            "--opd-steps", str(opd_steps),
            "--opd-replay-jsonl", opd_replay_path,
            TEMPER_INIT_ARCHIVE_FLAG, merged_archive_dir,
            "--checkpoint-dir", self.temper_checkpoint_dir(round_idx),
            "--export-dir", export_dir,
            "--sealed-sha256-path", cfg.sealed_sha256_path,
            "--sealed-dense-state-path", cfg.sealed_dense_state_path,
            "--distributed-backend", "nccl",
            "--ep-size", str(topo.ep),
            "--dp-size", str(topo.dp),
            "--edp-size", str(topo.edp),
            "--tp-size", str(topo.tp),
            "--opd-kl-report-path", f"{export_dir}/{cfg.opd_kl_report_name}",
            "--metrics-jsonl", f"{cfg.remote_log_dir.rstrip('/')}/stage5_temper_r{round_idx}_metrics.jsonl",
            "--lr-pre-attn", format(float(cfg.lr_pre_attn), "g"),
            "--opd-kl-mode", mode,
        ]
        if cfg.hf_checkpoint:
            args += ["--hf-checkpoint", cfg.hf_checkpoint]
        if cfg.prm_router_path:
            args += ["--prm-router-path", cfg.prm_router_path]
        if cfg.require_native_blackwell_accel:
            args.append("--require-native-blackwell-accel")
        if cfg.no_moe_recompute:
            args.append("--no-moe-recompute")
        if cfg.sequence_parallel and topo.tp > 1:
            args.append("--sequence-parallel")
        if cfg.block_fp8_backbone:
            args.append("--block-fp8-backbone")
        if cfg.sparse_grad:
            args.append("--sparse-grad")
        args += ["--checkpoint-interval", str(cfg.checkpoint_interval)]
        args.extend(cfg.extra_trainer_args)
        args.append("--resume")
        return args

    def ssh_argv(self, host: str, remote_script: str) -> List[str]:
        cfg = self.config
        target = f"{cfg.ssh_user}@{host}" if cfg.ssh_user else host
        port = ["-p", str(cfg.ssh_port)] if cfg.ssh_port else []
        return ["ssh", *cfg.ssh_options, *port, target, f"bash -lc {shlex.quote(remote_script)}"]

    def render_precompile(self, host: str) -> List[str]:
        """Build ``sparse_adamw_avx512`` once per host so 8 local ranks never race the compiler."""
        cfg = self.config
        script = (
            f"set -euo pipefail; cd {shlex.quote(cfg.miles_root)}; "
            f"{shlex.quote(cfg.python_bin)} -c {shlex.quote(SPARSE_ADAMW_PRECOMPILE_PY)}"
        )
        return self.ssh_argv(host, script)

    def accel_selfcheck_table(self) -> List[str]:
        """Human-readable parallel + acceleration table printed before every launch."""
        topo, cfg = self.topology, self.config
        rows = [
            f"cluster       : {topo.num_nodes} nodes x {topo.gpus_per_node} GPUs = {topo.world_size}",
            f"parallelism   : EP={topo.ep} EDP={topo.edp} DP={topo.dp} TP={topo.tp} PP={topo.pp}",
            f"rendezvous    : static {cfg.master_addr}:{cfg.master_port} (node_rank = hostfile order; "
            f"MASTER_ADDR from {cfg.master_addr_source})",
            f"batch         : CPT {cfg.global_batch_size} x {cfg.seq_len} = "
            f"{cfg.global_batch_size * cfg.seq_len / 1e6:.2f}M tok/step, OPD {cfg.opd_global_batch_size} x "
            f"{cfg.seq_len} = {cfg.opd_global_batch_size * cfg.seq_len / 1e6:.2f}M tok/step",
            f"native accel  : require_native_blackwell_accel={cfg.require_native_blackwell_accel}",
            f"moe recompute : {'off' if cfg.no_moe_recompute else 'on'}",
            f"hf checkpoint : {cfg.hf_checkpoint or 'UNSET'}; prm router: {cfg.prm_router_path or 'trainer default'}",
            f"optimization  : lr_pre_attn={format(float(cfg.lr_pre_attn), 'g')}, default opd_kl_mode={cfg.opd_kl_mode}"
            + (f", wave-1 long-seq mix {cfg.polish_long_seq_len} x {format(float(cfg.polish_long_seq_ratio), 'g')}"
               if cfg.polish_long_seq_len > 0 else ""),
            f"sealed state  : {cfg.sealed_sha256_path} + {cfg.sealed_dense_state_path}",
        ]
        derived = self.derived_env()
        for key in B200_ACCEL_ENV:
            default = derived.get(key, B200_ACCEL_ENV[key])
            value = cfg.extra_env.get(key, default)
            if key in derived:
                note = f" (from launcher.{CONFIG_DERIVED_ENV[key]})"
            else:
                note = " (plan override)" if value != B200_ACCEL_ENV[key] else ""
            rows.append(f"{key:<36}= {value}{note}")
        for key in sorted(cfg.extra_env):
            if key not in B200_ACCEL_ENV:
                rows.append(f"{key:<36}= {cfg.extra_env[key]}")
        unresolved = [h for h in cfg.hosts if not cfg.node_hca(h)]
        rows.append(
            "NCCL_IB_HCA                         = per-node preflight allowlist"
            + (f" (UNRESOLVED on {len(unresolved)} node(s))" if unresolved else f" ({len(cfg.hosts)} nodes)")
        )
        return rows

    # ---- execution ---------------------------------------------------------------

    def _pid_manager(self, host: str) -> PIDSessionManager:
        return PIDSessionManager(state_dir=Path(self.config.pid_state_dir) / host)

    def check_master_addr(self) -> None:
        """Refuse an SSH alias as MASTER_ADDR (see the module docstring)."""
        cfg = self.config
        if cfg.master_addr_source != "hosts[0]":
            return
        resolved = ssh_config_hostname(cfg.hosts[0], self._run, cfg.ssh_user, cfg.ssh_options, cfg.ssh_port)
        if resolved is None:
            logger.warning("Could not resolve %s with ssh -G; using it as MASTER_ADDR unchecked", cfg.hosts[0])
            return
        if resolved.strip().lower() != cfg.hosts[0].strip().lower():
            raise LaunchError(
                f"MASTER_ADDR would be {cfg.hosts[0]!r}, but ssh -G maps it to HostName {resolved!r} (an SSH alias, "
                "e.g. an SSHPiper gateway entry, that the other nodes cannot use for the torchrun rendezvous). "
                "Set launcher.master_addr to node 0's internal/IB IP, or pass a --preflight-report whose node "
                "reports carry node_ip (python -m yeto.prm_v6.cluster_preflight --output ...)."
            )

    def _check_ready(self, specs: Sequence[NodeLaunchSpec]) -> None:
        unresolved = [s.host for s in specs if s.env.get("NCCL_IB_HCA", "") in ("", UNRESOLVED_HCA_MARKER)]
        if unresolved:
            raise LaunchError(
                f"NCCL_IB_HCA is unresolved for {len(unresolved)} node(s) {unresolved[:4]}...: run "
                "`python -m yeto.prm_v6.cluster_preflight` and pass its report via --preflight-report "
                "(or set launcher.nccl_ib_hca_default)."
            )
        self.check_master_addr()
        for spec in specs:
            if not self.config.hf_checkpoint:
                raise LaunchError("No --hf-checkpoint: set launcher.hf_checkpoint or bootstrap.weights.local_dir")
            missing = [k for k in REQUIRED_NODE_ENV_KEYS if not spec.env.get(k)]
            if missing:
                raise LaunchError(f"Node {spec.host} misses required env {missing}")
            previous = self._pid_manager(spec.host).load_active_session()
            if previous is not None and is_pid_alive(previous.pid):
                raise LaunchError(
                    f"Node {spec.host} still has a recorded live session (role={previous.role}, "
                    f"pid={previous.pid}); stop it with terminate_all() before relaunching."
                )

    def precompile(self) -> None:
        for host in self.config.hosts:
            argv = self.render_precompile(host)
            if self.dry_run:
                self._echo(shlex.join(argv))
                continue
            proc = self._run(argv, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise LaunchError(f"sparse_adamw_avx512 precompile failed on {host}: {proc.stderr.strip()[-500:]}")

    def launch_phase(self, wave: WaveLaunchSpec, phase: str, *, resume: bool = True) -> LaunchResult:
        """Run one trainer phase on all hosts; block until every node exits 0."""
        specs = self.render_all(wave, phase, resume=resume)
        return self._launch_specs(specs, wave_id=wave.wave_id, phase=phase)

    def launch_tempering(
        self,
        banks: Sequence[int],
        *,
        round_idx: int,
        merged_archive_dir: str,
        opd_steps: int,
        opd_replay_path: str,
        jsonl_data_path: str,
        opd_kl_mode: str = "",
    ) -> LaunchResult:
        """Run one Stage 5 subset tempering (short white-box OPD on ``banks``) on all hosts."""
        argv = self.temper_trainer_args(
            banks, round_idx=round_idx, merged_archive_dir=merged_archive_dir, opd_steps=opd_steps,
            opd_replay_path=opd_replay_path, jsonl_data_path=jsonl_data_path, opd_kl_mode=opd_kl_mode,
        )
        tag = f"stage5_temper_r{round_idx}"
        specs = [self._render_node_argv(r, argv, tag) for r in range(self.config.num_nodes)]
        return self._launch_specs(specs, wave_id=self.config.total_waves, phase=tag)

    def _launch_specs(self, specs: List[NodeLaunchSpec], *, wave_id: int, phase: str) -> LaunchResult:
        for row in self.accel_selfcheck_table():
            self._echo(f"[prm-v6 selfcheck] {row}")
        if self.dry_run:
            for spec in specs:
                self._echo(f"[dry-run] node_rank={spec.node_rank} host={spec.host}: {shlex.join(spec.ssh_argv)}")
            return LaunchResult(wave_id=wave_id, phase=phase, dry_run=True, specs=specs)

        self._check_ready(specs)
        if self.config.precompile_sparse_adamw:
            self.precompile()

        started = time.time()
        procs: Dict[str, Any] = {}
        records: Dict[str, ActiveSessionRecord] = {}
        boot_id = get_current_boot_id()
        try:
            for spec in specs:
                proc = self._popen(spec.ssh_argv, stdin=subprocess.DEVNULL)
                procs[spec.host] = proc
                record = ActiveSessionRecord(
                    node_id=spec.host,
                    role=f"prm_v6_wave{wave_id}_{phase}",
                    boot_id=boot_id,
                    pid=int(proc.pid),
                    child_pids=[],
                    expected_argv0_substr="ssh",
                    started_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    extra_metadata={
                        "node_rank": spec.node_rank,
                        "remote_pidfile": spec.remote_pidfile,  # torchrun PID == its process-group id
                        "remote_logfile": spec.remote_logfile,
                    },
                )
                self._pid_manager(spec.host).save_active_session(record)
                records[spec.host] = record

            returncodes: Dict[str, int] = {}
            while len(returncodes) < len(procs):
                for host, proc in procs.items():
                    if host in returncodes:
                        continue
                    rc = proc.poll()
                    if rc is None:
                        continue
                    returncodes[host] = int(rc)
                    self._pid_manager(host).clear_active_session()
                    if rc != 0:
                        raise LaunchError(
                            f"Wave {wave_id} {phase}: node {host} exited with code {rc}; "
                            f"see {records[host].extra_metadata['remote_logfile']} on that host."
                        )
                if len(returncodes) < len(procs):
                    time.sleep(self.config.poll_interval_s)
        except BaseException:
            self.terminate_all(specs)
            raise
        return LaunchResult(
            wave_id=wave_id,
            phase=phase,
            dry_run=False,
            specs=specs,
            returncodes=returncodes,
            elapsed_s=time.time() - started,
        )

    def teardown_wait_s(self) -> int:
        """Seconds teardown waits after ``SIGTERM`` before escalating to ``SIGKILL``.

        Never below :data:`TEARDOWN_MIN_WAIT_S`, which is strictly above torchrun's own
        SIGTERM->SIGKILL rank grace, so torchrun gets to finish stopping its ranks first.
        """
        return max(int(math.ceil(max(0.0, float(self.config.teardown_grace_s)))), TEARDOWN_MIN_WAIT_S)

    def render_remote_terminate(self, host: str, remote_pidfile: str) -> List[str]:
        """Stop exactly the recorded torchrun and the trainer ranks it started.

        The pid file holds torchrun's PID, which ``setsid`` made its process-group id. The ranks
        are torchrun's direct children but run in their own sessions (torchrun starts them with
        ``start_new_session=True``), so a signal to torchrun's group never reaches them. Only when
        the recorded PID still runs ``torchrun``, the script:

        1. records torchrun's direct children (``ps -o pid= --ppid``) with their ``/proc`` start
           time, so a recycled PID is never mistaken for a rank later;
        2. sends ``SIGTERM`` to torchrun's group (torchrun then sends ``SIGTERM`` to its ranks and
           ``SIGKILL`` after its own 30 s);
        3. waits up to :meth:`teardown_wait_s` (>= 45 s, strictly longer than torchrun's 30 s)
           while torchrun's group or any recorded rank is alive;
        4. sends ``SIGKILL`` to torchrun's group (or the bare PID), then to every recorded rank that
           is still the same live process, by its group first (it leads one) and by PID otherwise.
        """
        pf = shlex.quote(remote_pidfile)
        wait = self.teardown_wait_s()
        script = (
            f"pid=$(cat {pf} 2>/dev/null || true); "
            'if [ -n "$pid" ] && [ -r /proc/$pid/cmdline ] && '
            "tr '\\0' ' ' < /proc/$pid/cmdline | grep -q torchrun; then "
            # /proc/<pid>/stat field 22 (start time); the comm field may hold spaces, so cut after ") ".
            "st() { sed 's/.*) //' \"/proc/$1/stat\" 2>/dev/null | cut -d' ' -f20; }; "
            'tst=$(st "$pid"); kids=""; for c in $(ps -o pid= --ppid "$pid" 2>/dev/null); do '
            's=$(st "$c"); if [ -n "$s" ]; then kids="$kids $c:$s"; fi; done; '
            'same_proc() { [ -n "$2" ] && kill -0 "$1" 2>/dev/null && [ "$(st "$1")" = "$2" ]; }; '
            'any_kid() { for k in $kids; do if same_proc "${k%%:*}" "${k#*:}"; then return 0; fi; done; return 1; }; '
            'kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true; '
            f"i=0; while [ $i -lt {wait} ] && {{ kill -0 -- \"-$pid\" 2>/dev/null || any_kid; }}; do "
            "sleep 1; i=$((i+1)); done; "
            # Escalate on torchrun only while it is the same process or its group still exists.
            'if same_proc "$pid" "$tst" || kill -0 -- "-$pid" 2>/dev/null; then '
            'kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true; fi; '
            'for k in $kids; do c=${k%%:*}; if same_proc "$c" "${k#*:}"; then '
            'kill -KILL -- "-$c" 2>/dev/null || kill -KILL "$c" 2>/dev/null || true; fi; done; '
            "fi"
        )
        return self.ssh_argv(host, script)

    def _terminate_host(self, host: str) -> None:
        mgr = self._pid_manager(host)
        record = mgr.load_active_session()
        if record is None:
            return
        pidfile = record.extra_metadata.get("remote_pidfile")
        if pidfile:
            try:
                self._run(self.render_remote_terminate(host, pidfile), capture_output=True, text=True,
                          check=False, timeout=self.teardown_wait_s() + 60)
            except Exception as err:  # keep tearing down the other nodes
                logger.warning("Remote terminate on %s failed: %s", host, err)
        try:
            mgr.terminate_session(record, grace_period_s=self.config.teardown_grace_s)
        except Exception as err:
            logger.warning("Local session teardown on %s failed: %s", host, err)

    def terminate_all(self, specs: Optional[Sequence[NodeLaunchSpec]] = None) -> None:
        """Stop every recorded session: remote torchrun by pid file, local ssh by exact PID.

        Nodes are torn down concurrently, so a 24-node teardown costs one node's wait, not 24.
        """
        hosts = [s.host for s in specs] if specs else list(self.config.hosts)
        if not hosts:
            return
        workers = min(len(hosts), TEARDOWN_MAX_PARALLEL)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prm-teardown") as pool:
            futures = {pool.submit(self._terminate_host, host): host for host in hosts}
            for fut in concurrent.futures.as_completed(futures):
                try:
                    fut.result()
                except Exception as err:  # noqa: BLE001 - one node never blocks the others' teardown
                    logger.warning("Teardown on %s failed: %s", futures[fut], err)

    def render_wipe(self, host: str, wave_id: int) -> List[str]:
        ckpt = self.config.wave_checkpoint_dir(wave_id)
        if not ckpt.startswith("/") or f"/wave_{wave_id}" not in ckpt or ckpt.count("/") < 3:
            raise LaunchConfigError(f"Refusing to wipe suspicious checkpoint path {ckpt!r}")
        return self.ssh_argv(host, f"rm -rf -- {shlex.quote(ckpt)}")

    def wipe_wave_checkpoints(self, wave_id: int) -> None:
        """Delete the wave's local NVMe optimizer slots on every host (after archive verification)."""
        for host in self.config.hosts:
            argv = self.render_wipe(host, wave_id)
            if self.dry_run:
                self._echo(shlex.join(argv))
                continue
            proc = self._run(argv, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise LaunchError(f"Wiping wave {wave_id} checkpoints failed on {host}: {proc.stderr.strip()[-500:]}")
