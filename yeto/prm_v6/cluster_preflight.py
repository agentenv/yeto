"""Per-node hardware & fabric hard-lock preflight for N x 8 NVIDIA B200 PRM-V6 clusters.

Two input paths feed one set of checks (:func:`run_node_preflight`):

* online (production): :func:`probe_cluster_over_ssh` runs one read-only probe per host
  over concurrent SSH (``nvidia-smi`` GPUs + memory, ``ibstat`` / ``ibv_devinfo -v``
  ports, ``nvidia-smi topo -m`` GPU <-> HCA affinity, ``df -B1`` of the local NVMe /
  shared / ``/dev/shm`` dirs, cgroup v2 ``memory.max`` (``/proc/meminfo`` fallback),
  ``ulimit -l``, the allowed CPU list and the node's real IPv4 from ``hostname -I``) and
  :func:`parse_node_probe_output` turns the recorded text into a node record;
* offline (unit tests / replay): an inventory YAML of the same node records
  (``--inventory``), or a directory of recorded probe outputs (``--replay-dir``).

Per node the preflight keeps only the HCAs that are InfiniBand, ``ACTIVE`` at
>= 400 Gb/s *and* 1:1 PIX-paired with a local GPU, and derives that node's own
``NCCL_IB_HCA`` allowlist from them. A missing GPU, a degraded / DOWN target HCA, a
non-PIX GPU, or too little GPU memory, host memory, disk, ``/dev/shm`` or memlock trips
the breaker with the node name, HCA name and GPU index. The node count is whatever the
host list holds (1 / 2 / 4 / 8 / 24 ...; production is 24 x 8 B200); ``expected_nodes``
pins it exactly.

The same probe also checks each host's GPU runtime stack (:func:`verify_host_stack`): the
NVIDIA driver is >= ``580.82.07`` (the Blackwell Xid 119 fix) and the same on every GPU, the
``nvidia-fabricmanager`` unit and the NVLSM process it starts run, the fabric manager's
version is the driver's own and the NVLink stack packages are of the driver's branch (an
NVLSM version can be pinned), the NVLink fabric is ``Completed/Success``, GPUDirect RDMA works
(``nvidia_peermem`` loaded, or DMA-BUF: the open kernel module on a kernel >= 5.12), the
container runtime can inject the GPUs (nvidia-container-toolkit with a docker ``nvidia``
runtime, a CDI spec or the runtime hook) and the IB devices (``/dev/infiniband`` with
``rdma_cm`` and a ``uverbs`` device per HCA), and ``ulimit -l`` is ``unlimited``. A record of
the SSH probe (online or replayed) always carries ``host_stack`` and is always checked; an
inventory record is checked when it carries ``host_stack``, or always under
``require_host_stack`` (``--require-host-stack``; online runs force it), where a record
without it fails. Across nodes, mixed driver / fabric manager / NVLSM versions fail.

Each node report carries ``node_ip``: the first non-loopback IPv4 the node itself reports,
which the launcher uses as the torchrun ``MASTER_ADDR`` (an SSH alias, e.g. an SSHPiper
gateway entry, is not reachable from the other nodes). The JSON report is
``{"passed": bool, "cluster_failures": [...], "nodes": {name: report}}``.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from yeto.hw.host_probe import (
    IbPort,
    Section,
    natural_order,
    parse_fabric,
    parse_sections,
    ports_of,
    probe_script,
    section_ok,
)

# Standard PRM-V6 hardware targets (all overridable through PreflightThresholds / the CLI)
DEFAULT_PRODUCTION_NODES = 24  # 24 x 8 B200 = 192 GPUs (EP=32, EDP=6, DP=24, TP=8)
EXPECTED_GPUS_PER_NODE = 8
EXPECTED_IB_HCAS_PER_NODE = 8
MIN_IB_RATE_GBPS = 400.0
DEFAULT_NVME_DIR = "/tmp/data"
DEFAULT_SHARED_DIR = "/workspace"
MIN_TMP_DATA_FREE_GIB = 1800.0  # 1.8 TB local NVMe for dual rolling optimizer slots
MIN_WORKSPACE_FREE_GIB = 1000.0  # 1.0 TB JuiceFS safety reserve
MIN_SHM_SIZE_GIB = 32.0
MIN_GPU_MEMORY_GIB = 175.0  # a B200 reports ~179 GiB (183359 MiB) of HBM3e
# Static host DDR floor of a B200 node (the hardware baseline). The floor a run really needs is
# ``required_host_memory_gib``: the HostSparseAdamW host state of the EDP layout plus the reserve and
# the safety factor below. ``PreflightThresholds.effective_min_host_memory_gib`` is the larger of the two.
MIN_HOST_MEMORY_GIB = 1536.0
# HostSparseAdamW host state, same bill as miles ``sharding.estimate_host_optimizer_bytes``: per slot
# row three FP32 tensors (master weight, exp_avg, exp_avg_sq) of ``hidden_size`` and one int32 step
# counter; every bank of a mounted layer holds two tables (u, v) striped over the node's GPUs.
HOST_FP32_TENSORS_PER_SLOT = 3
HOST_FP32_BYTES = 4
HOST_STEP_COUNTER_BYTES = 4
HOST_TABLES_PER_BANK = 2
# 24-node production layout: EP=32 puts 16 of a wave's 64 banks on each node.
HOST_STATE_BANKS_PER_NODE = 16
HOST_STATE_SLOTS_PER_BANK = 194 * 194
HOST_STATE_HIDDEN_SIZE = 7168
HOST_STATE_MOUNT_LAYERS = 16
HOST_STATE_STRIPE_WIDTH = 8
# Host memory next to the optimizer state: data loader workers, page cache of the JSONL shards,
# pinned staging buffers, the zero-copy teacher and 8 rank processes. An estimate until the Stage 2
# 500-step benchmark's measured cgroup peak replaces it (--host-memory-reserve-gib).
HOST_MEMORY_RESERVE_GIB = 256.0
HOST_MEMORY_SAFETY_FACTOR = 1.10
# World size of one EP group in the production layout; ``EDP = world / EP``.
PRODUCTION_EP_SIZE = 32
MIN_MEMLOCK_BYTES = 64 * (1024**3)
DEFAULT_GPU_MODEL = "B200"
# Host GPU runtime stack: the R580 driver that fixes Blackwell Xid 119
MIN_DRIVER_VERSION = "580.82.07"
MIN_DMABUF_KERNEL = (5, 12)  # DMA-BUF GPUDirect RDMA: open kernel module on Linux >= 5.12

SSH_OPTIONS = ("-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
               "-o", "ServerAliveCountMax=3")
DEFAULT_SSH_TIMEOUT_S = 120.0
DEFAULT_MAX_PARALLEL = 32
SECTION_TIMEOUT_S = 30
GPU_QUERY = "index,name,memory.total"
TOPO_RANK = {"PIX": 0, "PXB": 1, "PHB": 2, "NODE": 3, "SYS": 4}
RAW_SUFFIX = ".probe.txt"
ENV_SCHEMA = "yeto.prm_v6.preflight_env/v1"
REPORT_SCHEMA = "yeto.prm_v6.preflight_report/v2"


_VERSION = re.compile(r"\d+(?:\.\d+)+")


def dotted_version(text: Any) -> str:
    """The first dotted version in ``text`` (``580.82.07`` of ``580.82.07-1`` or of
    ``Fabric Manager version is : 580.82.07``), else ``""``."""
    m = _VERSION.search(str(text or ""))
    return m.group(0) if m else ""


def version_tuple(text: Any) -> tuple[int, ...]:
    """``(580, 82, 7)`` of ``580.82.07`` (numeric, so ``580.82.07 > 580.9.1``); ``()`` when none."""
    v = dotted_version(text)
    return tuple(int(x) for x in v.split(".")) if v else ()


class PreflightBreakerError(RuntimeError):
    """Cluster preflight hard-lock breaker tripped."""


def edp_host_slot_range(num_items: int, edp_rank: int, edp_world_size: int) -> tuple[int, int]:
    """``[start, end)`` of the items EDP replica ``edp_rank`` owns (miles ``sharding.edp_host_slot_range``)."""
    if edp_world_size < 1 or not 0 <= edp_rank < edp_world_size:
        raise ValueError(f"Invalid EDP replica: edp_rank={edp_rank}, edp_world_size={edp_world_size}")
    if num_items < 0:
        raise ValueError(f"num_items must be >= 0, got {num_items}")
    return num_items * edp_rank // edp_world_size, num_items * (edp_rank + 1) // edp_world_size


def estimate_host_optimizer_bytes(
    *,
    edp_world_size: int = 1,
    banks_per_node: int = HOST_STATE_BANKS_PER_NODE,
    slots_per_bank: int = HOST_STATE_SLOTS_PER_BANK,
    hidden_size: int = HOST_STATE_HIDDEN_SIZE,
    num_mount_layers: int = HOST_STATE_MOUNT_LAYERS,
    stripe_width: int = HOST_STATE_STRIPE_WIDTH,
) -> int:
    """Bytes of HostSparseAdamW host state on one node, for the EDP replica that owns the most rows.

    The same arithmetic as miles ``sharding.estimate_host_optimizer_bytes`` (``edp_rank=None``):
    ``edp_world_size=1`` is a trainer without EDP ZeRO-1 ownership, every node keeps the full state
    (24-node layout: 1.66 TB); with ZeRO-1 slot ownership a node keeps ``1 / edp_world_size`` of it
    (``2``: 0.83 TB, ``6``: 0.28 TB).
    """
    if min(banks_per_node, slots_per_bank, hidden_size, num_mount_layers, stripe_width) < 1:
        raise ValueError("banks_per_node, slots_per_bank, hidden_size, num_mount_layers, stripe_width must be >= 1")
    if edp_world_size < 1:
        raise ValueError(f"edp_world_size must be >= 1, got {edp_world_size}")
    bytes_per_row = HOST_FP32_TENSORS_PER_SLOT * hidden_size * HOST_FP32_BYTES + HOST_STEP_COUNTER_BYTES

    def owned_rows(rank: int) -> int:
        owned = 0
        for stripe_rank in range(stripe_width):
            local_slots = len(range(stripe_rank, slots_per_bank, stripe_width))
            start, end = edp_host_slot_range(local_slots, rank, edp_world_size)
            owned += end - start
        return owned

    worst_rows = max(owned_rows(rank) for rank in range(edp_world_size))
    return worst_rows * bytes_per_row * HOST_TABLES_PER_BANK * banks_per_node * num_mount_layers


def required_host_memory_gib(
    edp_world_size: int,
    *,
    reserve_gib: float = HOST_MEMORY_RESERVE_GIB,
    safety_factor: float = HOST_MEMORY_SAFETY_FACTOR,
    **layout: int,
) -> float:
    """Host memory one node needs: ``(optimizer state + reserve) x safety factor``, in GiB."""
    if reserve_gib < 0 or safety_factor < 1.0:
        raise ValueError(f"reserve_gib must be >= 0 and safety_factor >= 1, got {reserve_gib}, {safety_factor}")
    state_gib = estimate_host_optimizer_bytes(edp_world_size=edp_world_size, **layout) / float(1024**3)
    return (state_gib + reserve_gib) * safety_factor


def host_memory_bill(
    edp_world_size: int | None,
    *,
    min_host_memory_gib: float = MIN_HOST_MEMORY_GIB,
    reserve_gib: float = HOST_MEMORY_RESERVE_GIB,
    safety_factor: float = HOST_MEMORY_SAFETY_FACTOR,
) -> dict[str, Any]:
    """The host memory floor and how it was derived (printed by the CLI, stored in ``preflight_env.json``)."""
    bill: dict[str, Any] = {
        "edp_world_size": edp_world_size,
        "static_floor_gib": float(min_host_memory_gib),
        "reserve_gib": float(reserve_gib),
        "safety_factor": float(safety_factor),
    }
    if edp_world_size is None:
        bill.update(optimizer_state_gib=None, optimizer_state_tb=None, required_gib=None,
                    effective_floor_gib=float(min_host_memory_gib), host_state="not billed (static floor only)")
        return bill
    state_bytes = estimate_host_optimizer_bytes(edp_world_size=edp_world_size)
    required = required_host_memory_gib(edp_world_size, reserve_gib=reserve_gib, safety_factor=safety_factor)
    bill.update(
        optimizer_state_gib=state_bytes / float(1024**3),
        optimizer_state_tb=state_bytes / 1e12,
        required_gib=required,
        effective_floor_gib=max(float(min_host_memory_gib), required),
        host_state="unsharded (every node keeps the full state)" if edp_world_size == 1
        else f"EDP ZeRO-1 slot ownership, 1/{edp_world_size} per node",
    )
    return bill


def production_edp_world_size(num_nodes: int, gpus_per_node: int = EXPECTED_GPUS_PER_NODE) -> int | None:
    """``EDP = world / 32`` of the production ``EP=32`` layout (24x8 -> 6, 8x8 -> 2), else ``None``."""
    world = num_nodes * gpus_per_node
    if num_nodes < 4 or world % PRODUCTION_EP_SIZE != 0:
        return None
    return world // PRODUCTION_EP_SIZE


@dataclass(frozen=True)
class PreflightThresholds:
    """Every hardware floor of the preflight (one place: the CLI flags map 1:1 here)."""

    gpus_per_node: int = EXPECTED_GPUS_PER_NODE
    ib_hcas_per_node: int = EXPECTED_IB_HCAS_PER_NODE
    min_ib_rate_gbps: float = MIN_IB_RATE_GBPS
    nvme_dir: str = DEFAULT_NVME_DIR
    min_nvme_free_gib: float = MIN_TMP_DATA_FREE_GIB
    shared_dir: str = DEFAULT_SHARED_DIR
    min_shared_free_gib: float = MIN_WORKSPACE_FREE_GIB
    min_shm_gib: float = MIN_SHM_SIZE_GIB
    min_gpu_memory_gib: float = MIN_GPU_MEMORY_GIB
    min_host_memory_gib: float = MIN_HOST_MEMORY_GIB
    min_memlock_bytes: int = MIN_MEMLOCK_BYTES
    min_driver_version: str = MIN_DRIVER_VERSION
    # NVLSM ships with its own (date) version; "" accepts the one installed, else it must match
    nvlsm_version: str = ""
    # How the trainer splits the HostSparseAdamW host state over EDP replicas. None: only the static
    # floor is checked. 1: no ZeRO-1 ownership, every node keeps the full 1.66 TB. 2 / 6: ZeRO-1 slot
    # ownership, a node keeps 0.83 TB / 0.28 TB.
    edp_world_size: int | None = None
    host_memory_reserve_gib: float = HOST_MEMORY_RESERVE_GIB
    host_memory_safety_factor: float = HOST_MEMORY_SAFETY_FACTOR

    @property
    def effective_min_host_memory_gib(self) -> float:
        """The host memory floor: the static one, raised to the billed optimizer state + reserve + margin."""
        return float(self.host_memory_bill()["effective_floor_gib"])

    def host_memory_bill(self) -> dict[str, Any]:
        return host_memory_bill(
            self.edp_world_size,
            min_host_memory_gib=self.min_host_memory_gib,
            reserve_gib=self.host_memory_reserve_gib,
            safety_factor=self.host_memory_safety_factor,
        )

    def __post_init__(self) -> None:
        if self.gpus_per_node < 1 or self.ib_hcas_per_node < 1:
            raise ValueError("gpus_per_node and ib_hcas_per_node must be >= 1")
        if self.edp_world_size is not None and self.edp_world_size < 1:
            raise ValueError(f"edp_world_size must be >= 1, got {self.edp_world_size}")
        if self.host_memory_reserve_gib < 0 or self.host_memory_safety_factor < 1.0:
            raise ValueError("host_memory_reserve_gib must be >= 0 and host_memory_safety_factor >= 1")
        if not version_tuple(self.min_driver_version):
            raise ValueError(f"min_driver_version must be a dotted version, got {self.min_driver_version!r}")
        if self.nvlsm_version and not version_tuple(self.nvlsm_version):
            raise ValueError(f"nvlsm_version must be a dotted version, got {self.nvlsm_version!r}")


DEFAULT_THRESHOLDS = PreflightThresholds()


@dataclass(frozen=True)
class IBHCAStatus:
    """InfiniBand HCA state and rate."""

    name: str
    state: str  # e.g. "ACTIVE", "DOWN"
    rate_gbps: float  # e.g. 400.0, 100.0
    port: int = 1
    is_ethernet: bool = False
    physical_state: str = ""  # e.g. "LinkUp", "Polling", "Disabled"

    def meets(self, min_rate_gbps: float) -> bool:
        return self.state.upper() == "ACTIVE" and self.rate_gbps >= min_rate_gbps and not self.is_ethernet

    @property
    def is_active_400g_ndr(self) -> bool:
        return self.meets(MIN_IB_RATE_GBPS)


@dataclass(frozen=True)
class GPUTopoAffinity:
    """GPU to HCA topology affinity from nvidia-smi topo or sysfs."""

    gpu_index: int
    hca_name: str
    topo_relation: str  # e.g. "PIX", "PHB", "SYS", "NODE"

    @property
    def is_pix(self) -> bool:
        return self.topo_relation.upper() == "PIX"


@dataclass(frozen=True)
class GPUInfo:
    """One GPU of ``nvidia-smi --query-gpu``."""

    index: int
    name: str
    memory_gib: float


@dataclass(frozen=True)
class NodePreflightReport:
    """Consolidated preflight report for one node."""

    node_name: str
    passed: bool
    hcas: list[IBHCAStatus] = field(default_factory=list)
    active_400g_hcas: list[str] = field(default_factory=list)
    topo_affinity: list[GPUTopoAffinity] = field(default_factory=list)
    nccl_env: dict[str, str] = field(default_factory=dict)
    memlock_unlimited: bool = False
    shm_gib: float = 0.0
    cgroup_memory_max_gib: float | None = None
    tmp_data_free_gib: float = 0.0
    workspace_free_gib: float = 0.0
    cpu_affinity_mask: str = ""
    failures: list[str] = field(default_factory=list)
    gpus: list[GPUInfo] = field(default_factory=list)
    gpu_hca_pairs: dict[int, str] = field(default_factory=dict)
    excluded_hcas: list[str] = field(default_factory=list)
    host_memory_source: str = ""
    node_ip: str = ""
    # what the host GPU runtime stack check read (empty: not checked)
    host_stack: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------- checks


def _hca_status(r: Mapping[str, Any] | IBHCAStatus) -> IBHCAStatus:
    if isinstance(r, IBHCAStatus):
        return r
    return IBHCAStatus(
        name=str(r.get("name")),
        state=str(r.get("state", "UNKNOWN")).upper(),
        rate_gbps=float(r.get("rate_gbps") or 0.0),
        port=int(r.get("port", 1)),
        is_ethernet=bool(r.get("is_ethernet", False)),
        physical_state=str(r.get("physical_state", "") or ""),
    )


def _gpu_tag(gpus: Sequence[int] | None) -> str:
    if not gpus:
        return ""
    return " [GPU " + ",".join(str(g) for g in sorted(gpus)) + "]"


def classify_ib_hcas(
    node_name: str,
    hca_records: Sequence[Mapping[str, Any] | IBHCAStatus],
    *,
    target_hcas: Mapping[str, Sequence[int]] | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> tuple[list[str], list[str], list[IBHCAStatus], list[str]]:
    """``(allowlist, failures, statuses, excluded)`` of a node's HCAs.

    ``target_hcas`` maps the HCAs PIX-paired with a GPU to their GPU indices; ``None``
    (no topology known) makes every InfiniBand HCA a target. A target that is not
    ``ACTIVE`` at ``min_ib_rate_gbps`` is a failure naming the HCA and its GPU; an
    Ethernet port, or a non-target port (healthy or not), only stays off the allowlist.
    """
    statuses = [_hca_status(r) for r in hca_records]
    allow: list[str] = []
    failures: list[str] = []
    excluded: list[str] = []
    rate = thresholds.min_ib_rate_gbps
    for hca in statuses:
        if hca.is_ethernet:
            excluded.append(f"{hca.name}: Ethernet link layer")
            continue
        is_target = target_hcas is None or hca.name in target_hcas
        gpus = list(target_hcas.get(hca.name, ())) if target_hcas is not None else []
        if hca.state.upper() != "ACTIVE":
            phys = f" (physical: {hca.physical_state})" if hca.physical_state else ""
            msg = f"Node {node_name}: HCA {hca.name} is in non-ACTIVE state: {hca.state.upper()}{phys}{_gpu_tag(gpus)}"
        elif hca.rate_gbps < rate:
            msg = (
                f"Node {node_name}: HCA {hca.name} is degraded at {hca.rate_gbps:.0f} Gb/s "
                f"(requires >= {rate:.0f} Gb/s NDR){_gpu_tag(gpus)}"
            )
        else:
            msg = ""
        if not is_target:
            excluded.append(f"{hca.name}: no PIX GPU" + (f" ({msg.split(': ', 1)[1]})" if msg else ""))
        elif msg:
            failures.append(msg)
        elif hca.name not in allow:
            allow.append(hca.name)

    if len(allow) < thresholds.ib_hcas_per_node:
        failures.append(
            f"Node {node_name}: found only {len(allow)} active {rate:.0f}G NDR HCAs "
            f"(requires {thresholds.ib_hcas_per_node})"
        )
    return sorted(allow, key=_natural_key), failures, statuses, excluded


def verify_ib_hcas(
    node_name: str,
    hca_records: Sequence[Mapping[str, Any] | IBHCAStatus],
    *,
    target_hcas: Mapping[str, Sequence[int]] | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> tuple[list[str], list[str], list[IBHCAStatus]]:
    """Verify the node's active >= 400 Gb/s NDR InfiniBand HCAs.

    Filters out any Ethernet, 50G, 100G degraded, or DOWN ports.
    Returns (active_hcas, failures, hca_statuses).
    """
    allow, failures, statuses, _ = classify_ib_hcas(
        node_name, hca_records, target_hcas=target_hcas, thresholds=thresholds
    )
    return allow, failures, statuses


def verify_gpu_hca_pix_affinity(
    node_name: str,
    affinity_records: Sequence[Mapping[str, Any] | GPUTopoAffinity],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> tuple[list[GPUTopoAffinity], list[str]]:
    """Verify 1:1 PIX topology affinity between GPU 0..N-1 and HCAs."""
    affinities: list[GPUTopoAffinity] = []
    failures: list[str] = []

    for a in affinity_records:
        if isinstance(a, GPUTopoAffinity):
            aff = a
        else:
            aff = GPUTopoAffinity(
                gpu_index=int(a["gpu_index"]),
                hca_name=str(a["hca_name"]),
                topo_relation=str(a.get("topo_relation", "")).upper(),
            )
        affinities.append(aff)
        if not aff.is_pix:
            failures.append(
                f"Node {node_name}: GPU {aff.gpu_index} has non-PIX affinity to HCA {aff.hca_name} "
                f"(found {aff.topo_relation}, expected PIX)"
            )

    # 1:1: one PIX HCA per GPU and one GPU per PIX HCA
    by_gpu: dict[int, list[str]] = {}
    by_hca: dict[str, list[int]] = {}
    for aff in affinities:
        if aff.is_pix:
            by_gpu.setdefault(aff.gpu_index, []).append(aff.hca_name)
            by_hca.setdefault(aff.hca_name, []).append(aff.gpu_index)
    for gpu, hcas in sorted(by_gpu.items()):
        if len(hcas) > 1:
            failures.append(
                f"Node {node_name}: GPU {gpu} is PIX-paired with {len(hcas)} HCAs {sorted(hcas)} (not 1:1)"
            )
    for hca, gpus in sorted(by_hca.items()):
        if len(gpus) > 1:
            failures.append(f"Node {node_name}: HCA {hca} is PIX-shared by GPUs {sorted(gpus)} (not 1:1)")

    # Coverage of GPU 0..N-1
    missing_gpus = set(range(thresholds.gpus_per_node)) - set(by_gpu)
    if missing_gpus:
        failures.append(
            f"Node {node_name}: GPUs {sorted(missing_gpus)} lack 1:1 PIX HCA affinity mapping"
        )

    return affinities, failures


def generate_nccl_ib_hca_env(active_400g_hcas: Sequence[str]) -> dict[str, str]:
    """Generate exact strict allowlist and enforced NCCL environment variables."""
    hca_allowlist = "=" + ",".join(sorted(active_400g_hcas, key=_natural_key))
    return {
        "NCCL_IB_HCA": hca_allowlist,
        "NCCL_IB_GID_INDEX": "0",
        "NCCL_NET_GDR_LEVEL": "PIX",
        "NCCL_CROSS_NIC": "0",
    }


def _memlock_ok(memlock: Any, min_bytes: int) -> bool:
    if memlock is None:
        return False
    val = str(memlock).strip().lower()
    if val in ("unlimited", "-1", "infinity"):
        return True
    try:
        return int(val) >= min_bytes
    except ValueError:
        return False


def _first_float(data: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        if data.get(key) is not None:
            return float(data[key])
    return 0.0


def verify_node_environment(
    node_name: str,
    data: Mapping[str, Any],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> list[str]:
    """Verify ulimit -l, /dev/shm, host memory, storage partitions, and CPU affinity."""
    failures: list[str] = []
    t = thresholds

    # 1. ulimit -l (memlock): bytes, or "unlimited"
    memlock = data.get("memlock")
    if not _memlock_ok(memlock, t.min_memlock_bytes):
        failures.append(
            f"Node {node_name}: memlock (ulimit -l) is {memlock!r} bytes; requires 'unlimited' or "
            f">= {t.min_memlock_bytes / 1024**3:.0f} GiB ({t.min_memlock_bytes} bytes)"
        )

    # 2. /dev/shm capacity
    shm_gib = float(data.get("shm_gib") or 0.0)
    if shm_gib < t.min_shm_gib:
        failures.append(
            f"Node {node_name}: /dev/shm capacity {shm_gib:.1f} GiB < {t.min_shm_gib:.1f} GiB"
        )

    # 3. local NVMe free space (dual rolling optimizer slots)
    nvme_free = _first_float(data, "tmp_data_free_gib", "nvme_free_gib")
    if nvme_free < t.min_nvme_free_gib:
        failures.append(
            f"Node {node_name}: {t.nvme_dir} free space {nvme_free:.1f} GiB < "
            f"{t.min_nvme_free_gib:.1f} GiB (local NVMe for dual rolling optimizer slots)"
        )

    # 4. shared storage headroom
    shared_free = _first_float(data, "workspace_free_gib", "shared_free_gib")
    if shared_free < t.min_shared_free_gib:
        failures.append(
            f"Node {node_name}: {t.shared_dir} free space {shared_free:.1f} GiB < "
            f"{t.min_shared_free_gib:.1f} GiB (shared storage safety reserve)"
        )

    # 5. Host memory (cgroup v2 memory.max, else MemTotal) when known
    host_mem = data.get("cgroup_memory_max_gib")
    host_floor = t.effective_min_host_memory_gib
    if host_mem is not None and float(host_mem) < host_floor:
        src = data.get("host_memory_source") or "cgroup memory.max"
        detail = ""
        if t.edp_world_size is not None and host_floor > t.min_host_memory_gib:
            bill = t.host_memory_bill()
            detail = (
                f" (HostSparseAdamW host state at edp_world_size={t.edp_world_size}: "
                f"{bill['optimizer_state_tb']:.2f} TB = {bill['optimizer_state_gib']:.1f} GiB, "
                f"+ {t.host_memory_reserve_gib:.0f} GiB reserve, x {t.host_memory_safety_factor:.2f}; "
                f"{bill['host_state']})"
            )
        failures.append(
            f"Node {node_name}: host memory {float(host_mem):.1f} GiB ({src}) < {host_floor:.1f} GiB{detail}"
        )

    # 6. CPU affinity mask / cpulist
    cpu_mask = str(data.get("cpu_affinity_mask", "") or "").strip()
    if not cpu_mask:
        failures.append(f"Node {node_name}: missing or unconfigured CPU affinity mask")

    return failures


def _gpu_infos(records: Sequence[Mapping[str, Any] | GPUInfo]) -> list[GPUInfo]:
    out = []
    for r in records:
        if isinstance(r, GPUInfo):
            out.append(r)
        else:
            mem = r.get("memory_gib")
            if mem is None and r.get("memory_total_mib") is not None:
                mem = float(r["memory_total_mib"]) / 1024.0
            out.append(GPUInfo(index=int(r["index"]), name=str(r.get("name", "")), memory_gib=float(mem or 0.0)))
    return out


def verify_gpus(
    node_name: str,
    gpus: Sequence[GPUInfo],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> list[str]:
    """GPU count (a lost GPU names its index) and per-GPU memory floor."""
    failures: list[str] = []
    seen = {g.index for g in gpus}
    if len(gpus) != thresholds.gpus_per_node:
        missing = sorted(set(range(thresholds.gpus_per_node)) - seen)
        extra = f"; missing GPU indices {missing}" if missing else ""
        failures.append(
            f"Node {node_name}: found {len(gpus)} GPUs (requires {thresholds.gpus_per_node}){extra}"
        )
    for g in sorted(gpus, key=lambda g: g.index):
        if g.memory_gib < thresholds.min_gpu_memory_gib:
            failures.append(
                f"Node {node_name}: GPU {g.index} ({g.name}) memory {g.memory_gib:.1f} GiB < "
                f"{thresholds.min_gpu_memory_gib:.1f} GiB"
            )
    return failures


# ----------------------------------------------------------------------------- host GPU runtime stack


def _memlock_unlimited(memlock: Any) -> bool:
    return str(memlock if memlock is not None else "").strip().lower() in ("unlimited", "-1", "infinity")


def _running(svc: Mapping[str, Any]) -> bool:
    """A service record runs when its unit is ``active`` or a process of it was seen."""
    return str(svc.get("state") or "").strip().lower() == "active" or bool(str(svc.get("pid") or "").strip())


def _driver_versions_of(hs: Mapping[str, Any]) -> list[str]:
    raw = hs.get("driver_versions")
    if raw is None and hs.get("driver_version") is not None:
        raw = [hs["driver_version"]]
    if isinstance(raw, str):
        raw = [raw]
    return [v for v in (dotted_version(x) for x in raw or []) if v]


def _fabric_entry(x: Any) -> tuple[str, str]:
    """``(state, status)`` of a fabric record: ``[state, status]`` or ``{state, status}``."""
    if isinstance(x, Mapping):
        return str(x.get("state") or ""), str(x.get("status") or "")
    if isinstance(x, (list, tuple)):
        return (str(x[0]) if x else ""), (str(x[1]) if len(x) > 1 else "")
    return str(x), ""


def dmabuf_available(hs: Mapping[str, Any]) -> tuple[bool | None, str]:
    """``(available, why)`` of DMA-BUF GPUDirect RDMA: the NVIDIA open kernel module on a kernel
    >= 5.12 whose ``CONFIG_DMA_SHARED_BUFFER`` (when its config is readable) is ``y``. An
    explicit ``dmabuf`` in the record wins; None when neither the module nor the kernel read."""
    if hs.get("dmabuf") is not None:
        return bool(hs["dmabuf"]), "dmabuf: " + ("yes" if hs["dmabuf"] else "no") + " (recorded)"
    module, kernel = str(hs.get("kernel_module") or ""), str(hs.get("kernel") or "")
    if not module and not kernel:
        return None, "kernel module and kernel unread"
    why = []
    if "open kernel module" not in module.lower():
        why.append("the NVIDIA kernel module is not the open one" if module else "NVIDIA kernel module unread")
    kv = version_tuple(kernel)
    if not kv:
        why.append("kernel version unread")
    elif kv[:2] < MIN_DMABUF_KERNEL:
        why.append(f"kernel {kernel} < {'.'.join(map(str, MIN_DMABUF_KERNEL))}")
    cfg = hs.get("dmabuf_kernel_config")
    if cfg is not None and str(cfg).strip().lower() != "y":
        why.append(f"CONFIG_DMA_SHARED_BUFFER={cfg or 'unset'}")
    return (not why), ("; ".join(why) if why else "open kernel module, kernel " + kernel)


def verify_host_stack(
    node_name: str,
    hs: Mapping[str, Any],
    *,
    memlock: Any = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> tuple[list[str], dict[str, Any]]:
    """``(failures, summary)`` of one host's GPU runtime stack (``host_stack`` of a node record).

    Every check names the node and what it read: the driver version (>= the floor, one
    version on every GPU, the loaded kernel module's own), ``nvidia-fabricmanager`` and NVLSM
    running, the fabric manager's version == the driver's, NVLSM's == the pinned one (when
    pinned), the NVLink stack packages of the driver's branch, the NVLink fabric
    ``Completed/Success`` (when read), GPUDirect RDMA (``nvidia_peermem`` or DMA-BUF), the
    container runtime's GPU and IB device injection, and ``ulimit -l`` unlimited (a finite
    value below the memlock floor is already the environment check's failure).
    """
    pre = f"Node {node_name}: "
    unread: Mapping[str, str] = hs.get("unread") or {}
    failures: list[str] = []
    t = thresholds

    def gone(section: str, default: str = "not collected") -> str:
        return unread.get(section, default)

    cont = hs.get("container") or {}
    where = str(cont.get("in_container") or "").strip()
    inside = (where and where.lower() != "none") or str(cont.get("container_marker") or "") == "1"
    hint = (f" (the probe ran inside a container ({where or 'detected'}): the host's services are not visible; "
            "probe the host itself)") if inside else ""

    # 1. driver: >= the Blackwell Xid 119 fix, one version, the loaded module's own
    versions = _driver_versions_of(hs)
    drv = ""
    if not versions:
        failures.append(pre + f"NVIDIA driver version unreadable ({gone('driver')})")
    else:
        distinct = sorted(set(versions), key=version_tuple)
        drv = distinct[0]
        if len(distinct) > 1:
            failures.append(pre + f"GPUs report mixed NVIDIA driver versions {distinct}")
        if version_tuple(drv) < version_tuple(t.min_driver_version):
            failures.append(
                pre + f"NVIDIA driver {drv} < {t.min_driver_version} (required for the Blackwell Xid 119 fix); "
                f"install driver >= {t.min_driver_version} with its matching fabric manager / NVLSM"
            )
        module_v = dotted_version(hs.get("kernel_module"))  # NVRM version: ... Kernel Module for x86_64  580.82.07
        if module_v and module_v != drv:
            failures.append(
                pre + f"loaded NVIDIA kernel module {module_v} != driver {drv} (reboot or reload the driver)"
            )

    # 2. fabric manager + NVLSM: running, versions of the driver's release
    fm = hs.get("fabricmanager")
    if not isinstance(fm, Mapping):
        failures.append(pre + f"nvidia-fabricmanager state unreadable ({gone('fabricmanager')})")
        fm = {}
    else:
        if not _running(fm):
            failures.append(
                pre + f"nvidia-fabricmanager is not running (systemctl: {fm.get('state') or 'unknown'}, "
                f"no nv-fabricmanager process){hint}"
            )
        fm_v = dotted_version(fm.get("version"))
        if not fm_v:
            failures.append(pre + "nvidia-fabricmanager version unreadable (package not installed?)")
        elif drv and fm_v != drv:
            failures.append(
                pre + f"nvidia-fabricmanager {fm_v} does not match NVIDIA driver {drv} (install the same release)"
            )
    nv = hs.get("nvlsm")
    if not isinstance(nv, Mapping):
        failures.append(pre + f"NVLSM state unreadable ({gone('fabricmanager')})")
        nv = {}
    else:
        if not _running(nv):
            failures.append(
                pre + "NVLSM (nvlsm) is not running (the nvidia-fabricmanager unit starts it on HGX B200; "
                f"install nvlsm and restart nvidia-fabricmanager){hint}"
            )
        nv_v = dotted_version(nv.get("version"))
        if not nv_v:
            failures.append(pre + "NVLSM version unreadable (package nvlsm not installed?)")
        elif t.nvlsm_version and version_tuple(nv_v) != version_tuple(t.nvlsm_version):
            failures.append(pre + f"NVLSM {nv_v} != pinned {t.nvlsm_version} (the NVLink stack of driver {drv or '?'})")
    for pkg in hs.get("nvlink_packages") or []:
        m = re.fullmatch(r"nvlink\d*-(\d+)", str(pkg).strip())
        if m and drv and int(m.group(1)) != version_tuple(drv)[0]:
            failures.append(pre + f"NVLink stack package {pkg} is of driver branch {m.group(1)}, driver is {drv}")
    if "fabric" in hs or "fabric" in unread:
        real = [(a, b) for a, b in (_fabric_entry(x) for x in hs.get("fabric") or []) if a.upper() != "N/A"]
        bad = [(a, b) for a, b in real if a.lower() != "completed" or (b and b.lower() != "success")]
        if "fabric" in unread:
            failures.append(pre + f"NVLink fabric state unreadable ({unread['fabric']})")
        elif not real:
            failures.append(pre + "NVLink fabric state not reported (nvidia-smi -q Fabric: N/A): "
                            "fabric manager / NVLSM have not configured the NVSwitch fabric")
        elif bad:
            failures.append(
                pre + f"{len(bad)}/{len(real)} GPUs NVLink fabric {bad[0][0]}/{bad[0][1] or '?'}, expected "
                "Completed/Success (fabric manager / NVLSM / driver not initialized or mismatched)"
            )

    # 3. GPUDirect RDMA: nvidia_peermem, else DMA-BUF
    peermem = hs.get("peermem")
    dmabuf, dmabuf_why = dmabuf_available(hs)
    if peermem is None and dmabuf is None:
        failures.append(pre + f"GPUDirect RDMA state unreadable ({gone('gdr')})")
    elif not peermem and not dmabuf:
        pm = "nvidia_peermem not loaded" if peermem is not None else f"nvidia_peermem state unread ({gone('gdr')})"
        failures.append(
            pre + f"GPUDirect RDMA unavailable: {pm} and DMA-BUF unavailable ({dmabuf_why}); "
            "modprobe nvidia_peermem, or run the open kernel module on a kernel >= 5.12"
        )

    # 4. container runtime: GPUs and the IB devices
    toolkit = str(cont.get("toolkit") or "").strip()
    runtimes = cont.get("docker_runtimes")
    cdi = [str(x) for x in cont.get("cdi") or []]
    hook = str(cont.get("hook") or "").strip()
    podman = str(cont.get("podman") or "").strip()
    if not isinstance(hs.get("container"), Mapping):
        failures.append(pre + f"container runtime unreadable ({gone('container')})")
    else:
        if not toolkit:
            failures.append(pre + "nvidia-container-toolkit not installed (no nvidia-ctk / nvidia-container-cli)")
        if runtimes is None and not podman:
            failures.append(pre + "no container engine answered (docker info / podman)")
        elif not ((runtimes is not None and ("nvidia" in runtimes or hook or cdi)) or (podman and cdi)):
            failures.append(
                pre + "container runtime cannot inject GPUs: no docker 'nvidia' runtime, nvidia-container-runtime-hook "
                "or CDI spec (nvidia-ctk runtime configure --runtime=docker, or nvidia-ctk cdi generate)"
            )
    dev = hs.get("dev_infiniband")
    uverbs = [d for d in dev or [] if re.fullmatch(r"uverbs\d+", str(d))]
    if dev is None:
        failures.append(pre + f"/dev/infiniband unreadable ({gone('devib')})")
    elif "rdma_cm" not in dev or len(uverbs) < t.ib_hcas_per_node:
        missing = "" if "rdma_cm" in dev else ", no rdma_cm"
        failures.append(
            pre + f"/dev/infiniband has {len(uverbs)} uverbs device(s){missing} (requires >= {t.ib_hcas_per_node} "
            "uverbs and rdma_cm to map the IB HCAs into the container with --device /dev/infiniband)"
            + (f" ({unread['devib']})" if "devib" in unread else "")
        )

    # 5. memlock: unlimited (a finite value under the floor is verify_node_environment's failure)
    if not _memlock_unlimited(memlock) and _memlock_ok(memlock, t.min_memlock_bytes):
        failures.append(
            pre + f"memlock (ulimit -l) is {memlock!r} bytes, not 'unlimited' (the host GPU runtime stack requires "
            "unlimited locked memory for GPUDirect RDMA registrations)"
        )

    summary = {
        "checked": True,
        "driver_version": drv,
        "kernel": str(hs.get("kernel") or ""),
        "open_kernel_module": "open kernel module" in str(hs.get("kernel_module") or "").lower(),
        "fabricmanager_running": _running(fm),
        "fabricmanager_version": dotted_version(fm.get("version")),
        "nvlsm_running": _running(nv),
        "nvlsm_version": dotted_version(nv.get("version")),
        "nvidia_peermem": bool(peermem),
        "dmabuf": dmabuf,
        "container_toolkit": toolkit,
        "docker_runtimes": list(runtimes) if runtimes is not None else None,
        "ib_uverbs_devices": len(uverbs),
        "memlock_unlimited": _memlock_unlimited(memlock),
    }
    return failures, summary


def run_node_preflight(
    node_data: Mapping[str, Any],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    require_host_stack: bool = False,
) -> NodePreflightReport:
    """Run full hardware, fabric, environment and host GPU runtime stack preflight on one node.

    The host stack is checked when the record carries ``host_stack`` (every SSH probe
    record does) or ``require_host_stack`` is set, where a record without it fails.
    """
    node_name = str(node_data.get("name") or node_data.get("node_name") or "unknown_node")
    all_failures: list[str] = [str(f) for f in node_data.get("probe_failures", []) or []]

    # GPU inventory (only when the record carries one: the SSH probe always does)
    gpus = _gpu_infos(node_data.get("gpus", []) or [])
    if "gpus" in node_data:
        all_failures.extend(verify_gpus(node_name, gpus, thresholds=thresholds))

    # GPU-HCA 1:1 PIX affinity verification
    topo_records = node_data.get("topo_affinity", []) or []
    topo_statuses, topo_fails = verify_gpu_hca_pix_affinity(node_name, topo_records, thresholds=thresholds)
    target: dict[str, list[int]] | None = None
    if topo_statuses:
        target = {}
        for aff in topo_statuses:
            if aff.is_pix:
                target.setdefault(aff.hca_name, []).append(aff.gpu_index)

    # IB HCA verification: only the PIX-paired, ACTIVE, >= 400G InfiniBand HCAs are allowed
    hca_records = node_data.get("hcas", []) or []
    active_hcas, hca_fails, hca_statuses, excluded = classify_ib_hcas(
        node_name, hca_records, target_hcas=target, thresholds=thresholds
    )
    all_failures.extend(hca_fails)
    all_failures.extend(topo_fails)

    # Environment verification
    all_failures.extend(verify_node_environment(node_name, node_data, thresholds=thresholds))

    # Host GPU runtime stack (driver, fabric manager / NVLSM, GPUDirect RDMA, container runtime, memlock)
    host_summary: dict[str, Any] = {}
    hs = node_data.get("host_stack")
    if isinstance(hs, Mapping):
        hs_fails, host_summary = verify_host_stack(
            node_name, hs, memlock=node_data.get("memlock"), thresholds=thresholds
        )
        all_failures.extend(hs_fails)
    elif hs is not None or require_host_stack:
        host_summary = {"checked": False}
        all_failures.append(
            f"Node {node_name}: host GPU runtime stack not collected (driver / fabric manager / NVLSM / "
            "GPUDirect RDMA / container runtime / memlock); probe the node over SSH or add host_stack to its record"
        )

    nccl_env = generate_nccl_ib_hca_env(active_hcas) if active_hcas else {}
    pairs = {
        aff.gpu_index: aff.hca_name
        for aff in topo_statuses
        if aff.is_pix and aff.hca_name in active_hcas
    }

    memlock_val = str(node_data.get("memlock", "")).strip().lower()
    host_mem = node_data.get("cgroup_memory_max_gib")

    return NodePreflightReport(
        node_name=node_name,
        passed=len(all_failures) == 0,
        hcas=hca_statuses,
        active_400g_hcas=active_hcas,
        topo_affinity=topo_statuses,
        nccl_env=nccl_env,
        memlock_unlimited=memlock_val in ("unlimited", "-1", "infinity"),
        shm_gib=float(node_data.get("shm_gib") or 0.0),
        cgroup_memory_max_gib=float(host_mem) if host_mem is not None else None,
        tmp_data_free_gib=_first_float(node_data, "tmp_data_free_gib", "nvme_free_gib"),
        workspace_free_gib=_first_float(node_data, "workspace_free_gib", "shared_free_gib"),
        cpu_affinity_mask=str(node_data.get("cpu_affinity_mask", "") or ""),
        failures=all_failures,
        gpus=gpus,
        gpu_hca_pairs=dict(sorted(pairs.items())),
        excluded_hcas=excluded,
        host_memory_source=str(node_data.get("host_memory_source", "") or ""),
        node_ip=str(node_data.get("node_ip", "") or ""),
        host_stack=host_summary,
    )


def evaluate_cluster(
    cluster_nodes: Sequence[Mapping[str, Any]],
    *,
    expected_nodes: int | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    require_host_stack: bool = False,
) -> tuple[dict[str, NodePreflightReport], list[str]]:
    """Every node's report (host-list order) and the cluster's breaker failures."""
    reports: dict[str, NodePreflightReport] = {}
    failures: list[str] = []
    if expected_nodes is not None and expected_nodes < 1:
        failures.append(f"expected_nodes must be >= 1, got {expected_nodes}")
    if not cluster_nodes:
        failures.append("Cluster has 0 nodes; PRM-V6 preflight needs at least 1 node")

    for node_data in cluster_nodes:
        report = run_node_preflight(node_data, thresholds=thresholds, require_host_stack=require_host_stack)
        if report.node_name in reports:
            failures.append(f"Node {report.node_name}: listed more than once in the host list")
            continue
        reports[report.node_name] = report
        failures.extend(report.failures)

    if expected_nodes is not None and len(cluster_nodes) != expected_nodes:
        failures.append(
            f"Cluster has {len(cluster_nodes)} nodes; PRM-V6 requires exactly {expected_nodes} nodes "
            f"({expected_nodes}x{thresholds.gpus_per_node} B200)"
        )

    models = {n: gpu_model_of(r.gpus) for n, r in reports.items() if r.gpus}
    if len(set(models.values())) > 1:
        failures.append(f"Cluster mixes GPU models: {dict(sorted(models.items()))}")
    # one host GPU runtime stack across the cluster: the 24 probes must not differ
    for key, what in (("driver_version", "NVIDIA driver"), ("fabricmanager_version", "nvidia-fabricmanager"),
                      ("nvlsm_version", "NVLSM")):
        by_version: dict[str, list[str]] = {}
        for n, r in reports.items():
            v = r.host_stack.get(key) if r.host_stack.get("checked") else ""
            if v:
                by_version.setdefault(v, []).append(n)
        if len(by_version) > 1:
            groups = {v: sorted(ns, key=_natural_key) for v, ns in sorted(by_version.items())}
            failures.append(f"Cluster mixes {what} versions: {groups}")
    return reports, failures


def run_cluster_preflight(
    cluster_nodes: Sequence[Mapping[str, Any]],
    *,
    expected_nodes: int | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    require_host_stack: bool = False,
) -> dict[str, NodePreflightReport]:
    """Run full cluster preflight across every node of the host list.

    The node count is the host list's own unless ``expected_nodes`` pins it.
    Raises PreflightBreakerError if any node fails any preflight check.
    """
    reports, breaker_failures = evaluate_cluster(
        cluster_nodes, expected_nodes=expected_nodes, thresholds=thresholds, require_host_stack=require_host_stack
    )
    if breaker_failures:
        header = f"Cluster preflight failed with {len(breaker_failures)} breaker error(s):"
        bullet_list = "\n".join(f"  - {f}" for f in breaker_failures)
        raise PreflightBreakerError(f"{header}\n{bullet_list}")
    return reports


# ----------------------------------------------------------------------------- env output


def gpu_model_of(gpus: Sequence[GPUInfo]) -> str:
    """``B200`` of ``NVIDIA B200`` (the first model token of the first GPU), else the name."""
    for g in gpus:
        m = re.search(r"\b([A-Z]{1,3}\d{2,4}[A-Za-z]*)\b", g.name)
        return m.group(1) if m else g.name.strip()
    return ""


def cluster_label(num_nodes: int, gpus_per_node: int, gpu_model: str = DEFAULT_GPU_MODEL) -> str:
    """``24x8_B200_192GPU``: the cluster id the Stage 2 attestation and the env carry."""
    if num_nodes < 1 or gpus_per_node < 1:
        raise ValueError(f"cluster label needs positive sizes, got {num_nodes}x{gpus_per_node}")
    return f"{num_nodes}x{gpus_per_node}_{gpu_model}_{num_nodes * gpus_per_node}GPU"


def build_preflight_env(
    reports: Mapping[str, NodePreflightReport],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """The ``preflight_env.json`` document: per-node NCCL env in node-rank order."""
    gpus_per_node = thresholds.gpus_per_node
    models = [gpu_model_of(r.gpus) for r in reports.values() if r.gpus]
    model = models[0] if models else DEFAULT_GPU_MODEL
    n = len(reports)
    nodes: dict[str, Any] = {}
    for rank, (name, rep) in enumerate(reports.items()):
        nodes[name] = {
            "node_rank": rank,
            "env": dict(rep.nccl_env),
            "nccl_ib_hca": rep.nccl_env.get("NCCL_IB_HCA", ""),
            "gpu_hca_pairs": {str(g): h for g, h in rep.gpu_hca_pairs.items()},
            "excluded_hcas": list(rep.excluded_hcas),
            "node_ip": rep.node_ip,
        }
    return {
        "schema": ENV_SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cluster": {
            "num_nodes": n,
            "gpus_per_node": gpus_per_node,
            "world_size": n * gpus_per_node,
            "gpu_model": model,
            "cluster_label": cluster_label(n, gpus_per_node, model) if n else "",
            "master_addr": next((r.node_ip or name for name, r in reports.items()), ""),
        },
        "nccl_common": {"NCCL_IB_GID_INDEX": "0", "NCCL_NET_GDR_LEVEL": "PIX", "NCCL_CROSS_NIC": "0"},
        "thresholds": asdict(thresholds),
        "host_memory_bill": thresholds.host_memory_bill(),
        "nodes": nodes,
    }


def write_preflight_env(env_doc: Mapping[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(env_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def write_node_env_files(env_doc: Mapping[str, Any], env_dir: str | Path) -> list[Path]:
    """``<env_dir>/<node>.env``: ``export`` lines a launcher sources on that node."""
    d = Path(env_dir)
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for name, node in env_doc.get("nodes", {}).items():
        lines = [f"# yeto PRM-V6 preflight env for {name} (node_rank {node['node_rank']})"]
        lines += [f"export {k}={shlex.quote(str(v))}" for k, v in sorted(node["env"].items())]
        p = d / f"{_safe_file(name)}.env"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out.append(p)
    return out


# ----------------------------------------------------------------------------- SSH probe


def _natural_key(name: str) -> list[Any]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def _safe_file(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._@-]", "_", name)


def _installed_version(deb_glob: str, rpm_name: str) -> str:
    """Shell: the installed version of a package (dpkg, else rpm); nothing when not installed."""
    return (
        f"dpkg-query -W -f='${{db:Status-Abbrev}} ${{Version}}\\n' {deb_glob} 2>/dev/null "
        "| sed -n 's/^ii *//p' | head -n1; "
        f"rpm -q --qf '%{{VERSION}}\\n' {rpm_name} 2>/dev/null | grep -v 'not installed' | head -n1"
    )


# The host GPU runtime stack sections (read-only; key=value lines, each ends rc 0 unless cut off).
# fabricmanager: the unit's state, the nv-fabricmanager and nvlsm processes (the unit starts both
# on HGX B200), the installed fabric manager version (package, else the binary's --version), the
# installed nvlsm version and the NVLink stack meta packages (nvlink5-<branch>).
FM_PROBE = "\n".join((
    'echo "unit=$(systemctl is-active nvidia-fabricmanager 2>/dev/null)"',
    'echo "fm_pid=$(pidof nv-fabricmanager nv-fabricmanage 2>/dev/null)"',
    'echo "nvlsm_pid=$(pidof nvlsm 2>/dev/null)"',
    "v=$( { " + _installed_version("'nvidia-fabricmanager*'", "nvidia-fabric-manager") + "; } | head -n1)",
    '[ -n "$v" ] || v=$($T nv-fabricmanager --version 2>/dev/null | head -n1)',
    'echo "fm_version=$v"',
    "v=$( { " + _installed_version("nvlsm", "nvlsm") + "; } | head -n1)",
    'echo "nvlsm_version=$v"',
    "echo \"nvlink_pkgs=$(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\\n' 'nvlink5-*' 'nvlink-*' 2>/dev/null "
    "| sed -n 's/^ii *//p' | tr '\\n' ' ')\"",
    "true",
))
# gdr: nvidia_peermem (or the legacy nv_peer_mem) loaded, and the kernel's DMA-BUF config
GDR_PROBE = "\n".join((
    "if [ -d /sys/module/nvidia_peermem ] || [ -d /sys/module/nv_peer_mem ]; then echo peermem=1; "
    "else echo peermem=0; fi",
    'c="/boot/config-$(uname -r)"',
    "if [ -r \"$c\" ]; then echo \"dmabuf_config=$(grep -E '^CONFIG_DMA_SHARED_BUFFER=' \"$c\" | cut -d= -f2)\"; fi",
    "true",
))
# container: whether the probe itself runs in a container, nvidia-container-toolkit, the runtime
# hook docker --gpus uses, docker's registered runtimes (sudo -n when the user is not in the
# docker group), the CDI specs of the GPUs and podman.
CONTAINER_PROBE = "\n".join((
    'echo "in_container=$(systemd-detect-virt -c 2>/dev/null)"',
    "if [ -e /.dockerenv ] || [ -e /run/.containerenv ]; then echo container_marker=1; fi",
    'echo "ctk=$(nvidia-ctk --version 2>/dev/null | head -n1)"',
    'echo "nvcli=$(nvidia-container-cli --version 2>/dev/null | head -n1)"',
    'echo "hook=$(command -v nvidia-container-runtime-hook 2>/dev/null)"',
    "r=$($T docker info --format '{{json .Runtimes}}' 2>/dev/null) "
    "|| r=$($T sudo -n docker info --format '{{json .Runtimes}}' 2>/dev/null) || r=",
    'echo "docker_runtimes=$r"',
    "echo \"cdi=$(ls -1 /etc/cdi /var/run/cdi 2>/dev/null | grep -i nvidia | tr '\\n' ' ')\"",
    'echo "podman=$(command -v podman 2>/dev/null)"',
    "true",
))
HOST_STACK_SECTIONS = (
    ("driver", "$T nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
    ("kernel", "uname -r"),
    ("nvrm", "cat /proc/driver/nvidia/version"),
    ("fabric", "set -o pipefail; $T nvidia-smi -q | grep -A3 -E '^ *Fabric *$'"),
    ("fabricmanager", FM_PROBE),
    ("gdr", GDR_PROBE),
    ("container", CONTAINER_PROBE),
    ("devib", "ls -1 /dev/infiniband"),
)


def probe_sections(thresholds: PreflightThresholds = DEFAULT_THRESHOLDS) -> list[tuple[str, str]]:
    """The read-only ``(section, command)`` pairs of one node's probe."""
    nvme, shared = shlex.quote(thresholds.nvme_dir), shlex.quote(thresholds.shared_dir)
    return [
        ("gpu", f"$T nvidia-smi --query-gpu={GPU_QUERY} --format=csv,noheader,nounits"),
        ("topo", "$T nvidia-smi topo -m"),
        ("ibstat", "$T ibstat"),
        ("ibv_devinfo", "$T ibv_devinfo -v"),
        ("df_nvme", f"$T df -B1 -P {nvme}"),
        ("df_shared", f"$T df -B1 -P {shared}"),
        ("df_shm", "$T df -B1 -P /dev/shm"),
        ("cgroup_mem", "cat /sys/fs/cgroup/memory.max"),
        ("meminfo", "grep -E '^MemTotal:' /proc/meminfo"),
        ("memlock", "ulimit -l"),
        ("cpus", "grep -E '^Cpus_allowed_list:' /proc/self/status"),
        ("node_ip", "hostname -I 2>/dev/null || ip -4 -o addr show scope global"),
        *HOST_STACK_SECTIONS,
    ]


def build_probe_script(thresholds: PreflightThresholds = DEFAULT_THRESHOLDS) -> str:
    """The single read-only bash script one SSH session runs on a node."""
    prelude = (
        f"if command -v timeout >/dev/null 2>&1; then T='timeout -k 5 {SECTION_TIMEOUT_S}'; else T=''; fi\n"
    )
    return prelude + probe_script(probe_sections(thresholds))


_DF = re.compile(r"^(.*?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)%\s+(.+)$")


def _df_line(text: str) -> tuple[int, int, str] | None:
    """``(size_bytes, avail_bytes, mount)`` of ``df -B1 -P``."""
    for line in reversed(text.splitlines()):
        m = _DF.match(line.strip())
        if m:
            return int(m.group(2)), int(m.group(4)), m.group(6)
    return None


def parse_node_ip(text: str) -> str:
    """First non-loopback, non-link-local IPv4 of ``hostname -I`` (or ``ip -4 -o addr``) output."""
    for token in re.split(r"[\s/]+", text or ""):
        try:
            addr = ipaddress.ip_address(token)
        except ValueError:
            continue
        if addr.version == 4 and not (addr.is_loopback or addr.is_link_local or addr.is_unspecified):
            return str(addr)
    return ""


def _tail(text: str, n: int = 160) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else "..." + t[-n:]


def parse_gpu_query(text: str) -> list[GPUInfo]:
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        try:
            mem_mib = float(parts[-1])
        except ValueError:
            continue
        out.append(GPUInfo(index=int(parts[0]), name=",".join(parts[1:-1]), memory_gib=mem_mib / 1024.0))
    return out


def parse_topo_matrix(text: str) -> dict[int, dict[str, str]]:
    """``{gpu_index: {hca_name: relation}}`` of ``nvidia-smi topo -m`` (NIC legend resolved)."""
    from yeto.launch.preflight.cluster import parse_topo  # the yeto preflight's parser

    topo = parse_topo(text)
    out: dict[int, dict[str, str]] = {}
    for g in topo.gpus:
        idx = int(g[3:])
        out[idx] = {topo.nic_names.get(n, n): topo.link.get((g, n), "?").upper() for n in topo.nics}
    return out


def derive_topo_affinity(
    matrix: Mapping[int, Mapping[str, str]],
    hcas: Sequence[IBHCAStatus],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> list[dict[str, Any]]:
    """One affinity record per GPU: its PIX InfiniBand HCA.

    Several PIX candidates: the healthy one (several healthy ones are all kept, which
    the 1:1 check fails); no healthy one: the first PIX one (its failure then names the
    GPU); no PIX one: the nearest InfiniBand HCA with its relation (a non-PIX failure).
    """
    ib = {h.name: h for h in hcas if not h.is_ethernet}

    def relations(gpu: int) -> dict[str, str]:
        # topo names the CA (mlx5_0); a multi-port CA's records are mlx5_0:1, mlx5_0:2
        return {h: matrix[gpu][h.split(":", 1)[0]] for h in ib if h.split(":", 1)[0] in matrix[gpu]}

    pix_owned = {h for g in matrix for h, r in relations(g).items() if r == "PIX"}
    records: list[dict[str, Any]] = []
    for gpu in sorted(matrix):
        rel = relations(gpu)
        pix = sorted((h for h, r in rel.items() if r == "PIX"), key=_natural_key)
        healthy = [h for h in pix if ib[h].meets(thresholds.min_ib_rate_gbps)]
        if healthy:
            chosen = [(h, "PIX") for h in healthy]
        elif pix:
            chosen = [(pix[0], "PIX")]
        elif rel:
            # the nearest HCA no other GPU owns at PIX: the likely mis-seated partner
            near = min(rel, key=lambda h: (TOPO_RANK.get(rel[h], 9), h in pix_owned, _natural_key(h)))
            chosen = [(near, rel[near])]
        else:
            chosen = []
        records += [{"gpu_index": gpu, "hca_name": h, "topo_relation": r} for h, r in chosen]
    return records


def _hca_records(ports: Sequence[IbPort]) -> list[dict[str, Any]]:
    multi = {p.ca for p in ports if sum(q.ca == p.ca for q in ports) > 1}
    out = []
    for p in natural_order(ports):
        out.append(
            {
                # a multi-port CA is addressed port by port (NCCL_IB_HCA=mlx5_0:1)
                "name": f"{p.ca}:{p.port}" if p.ca in multi else p.ca,
                "state": (p.state or "UNKNOWN").upper(),
                "rate_gbps": float(p.rate_gbps or 0.0),
                "port": p.port,
                "is_ethernet": p.link_layer.lower() == "ethernet",
                "physical_state": p.physical,
            }
        )
    return out


def parse_node_probe_output(
    host: str,
    stdout: str,
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """The node record (the inventory schema) of one node's recorded probe output.

    Pure: no SSH. A section that could not be read becomes a ``probe_failures`` entry
    naming the host and the tool, so the breaker reports it like any other failure.
    """
    secs = parse_sections(stdout)
    probe_failures: list[str] = []
    node: dict[str, Any] = {"name": host}
    if not secs:
        return {"name": host, "probe_failures": [f"Node {host}: probe produced no output ({_tail(stdout)})"]}

    def bad(name: str, what: str) -> None:
        sec = secs.get(name)
        why = "missing" if sec is None else f"rc {sec.rc}: {_tail(sec.text)}"
        probe_failures.append(f"Node {host}: {what} unreadable ({why})")

    # GPUs
    gpus: list[GPUInfo] = []
    if section_ok(secs.get("gpu")):
        gpus = parse_gpu_query(secs["gpu"].text)
    else:
        bad("gpu", "nvidia-smi GPU query")
    node["gpus"] = [asdict(g) for g in gpus]

    # IB ports: ibstat, else ibv_devinfo -v
    ports = ports_of(secs)
    if not ports:
        probe_failures.append(f"Node {host}: no IB port read (ibstat / ibv_devinfo -v)")
    hca_recs = _hca_records(ports)
    node["hcas"] = hca_recs

    # GPU <-> HCA affinity
    if section_ok(secs.get("topo")):
        matrix = parse_topo_matrix(secs["topo"].text)
        if not matrix:
            probe_failures.append(f"Node {host}: nvidia-smi topo -m has no GPU rows")
        node["topo_affinity"] = derive_topo_affinity(
            matrix, [_hca_status(r) for r in hca_recs], thresholds=thresholds
        )
    else:
        bad("topo", "nvidia-smi topo -m")
        node["topo_affinity"] = []

    # Disks
    for sec_name, key, path in (
        ("df_nvme", "tmp_data_free_gib", thresholds.nvme_dir),
        ("df_shared", "workspace_free_gib", thresholds.shared_dir),
        ("df_shm", "shm_gib", "/dev/shm"),
    ):
        parsed = _df_line(secs[sec_name].text) if section_ok(secs.get(sec_name)) else None
        if parsed is None:
            bad(sec_name, f"df -B1 {path}")
            node[key] = 0.0
            continue
        size, avail, _mount = parsed
        node[key] = (size if key == "shm_gib" else avail) / float(1024**3)

    # Host memory: min(cgroup v2 memory.max, MemTotal)
    mem_total = None
    if section_ok(secs.get("meminfo")):
        m = re.search(r"MemTotal:\s*(\d+)\s*kB", secs["meminfo"].text)
        mem_total = int(m.group(1)) * 1024 if m else None
    cg = None
    if section_ok(secs.get("cgroup_mem")):
        val = secs["cgroup_mem"].text.strip().splitlines()[-1].strip() if secs["cgroup_mem"].text.strip() else ""
        cg = int(val) if val.isdigit() else None  # "max": no cgroup limit
    if cg is not None and (mem_total is None or cg <= mem_total):
        node["cgroup_memory_max_gib"], node["host_memory_source"] = cg / float(1024**3), "cgroup memory.max"
    elif mem_total is not None:
        node["cgroup_memory_max_gib"], node["host_memory_source"] = mem_total / float(1024**3), "/proc/meminfo MemTotal"
    else:
        node["cgroup_memory_max_gib"], node["host_memory_source"] = 0.0, "unreadable"
        probe_failures.append(f"Node {host}: host memory unreadable (cgroup memory.max and /proc/meminfo)")

    # ulimit -l: KiB (or unlimited) -> bytes
    if section_ok(secs.get("memlock")):
        val = secs["memlock"].text.strip().splitlines()[-1].strip().lower() if secs["memlock"].text.strip() else ""
        node["memlock"] = "unlimited" if val == "unlimited" else (str(int(val) * 1024) if val.isdigit() else val)
    else:
        bad("memlock", "ulimit -l")
        node["memlock"] = None

    if section_ok(secs.get("cpus")):
        m = re.search(r"Cpus_allowed_list:\s*(\S+)", secs["cpus"].text)
        node["cpu_affinity_mask"] = m.group(1) if m else ""
    else:
        node["cpu_affinity_mask"] = ""

    # The node's own routable IPv4 (MASTER_ADDR candidate); optional, never a breaker.
    node["node_ip"] = parse_node_ip(secs["node_ip"].text) if section_ok(secs.get("node_ip")) else ""

    # Host GPU runtime stack: always recorded, so a probe record is always checked
    node["host_stack"] = parse_host_stack(secs)

    node["probe_failures"] = probe_failures
    return node


def _kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and key.strip() not in out:
            out[key.strip()] = value.strip()
    return out


def parse_host_stack(secs: Mapping[str, Section]) -> dict[str, Any]:
    """The ``host_stack`` record (:func:`verify_host_stack`) of a probe's sections.

    A section that did not read leaves its fields empty (``None`` / ``[]``) and its reason
    in ``unread``, which the check reports as that item's failure.
    """
    from yeto.launch.preflight.cluster import driver_versions  # the yeto preflight's parser

    unread: dict[str, str] = {}

    def text(name: str) -> str | None:
        sec = secs.get(name)
        if section_ok(sec):
            return sec.text
        unread[name] = "missing" if sec is None else f"rc {sec.rc}: {_tail(sec.text)}"
        return None

    hs: dict[str, Any] = {}
    drv = text("driver")
    hs["driver_versions"] = driver_versions(drv) if drv is not None else []
    if drv is not None and not hs["driver_versions"]:
        unread["driver"] = f"no version in {_tail(drv)!r}"
    kernel = text("kernel")
    hs["kernel"] = kernel.strip().splitlines()[-1].strip() if kernel and kernel.strip() else ""
    nvrm = text("nvrm")
    hs["kernel_module"] = next((ln.strip() for ln in (nvrm or "").splitlines() if "NVRM" in ln), "")
    fabric = text("fabric")
    hs["fabric"] = [list(x) for x in parse_fabric(fabric)] if fabric is not None else []
    fm = text("fabricmanager")
    if fm is not None:
        kv = _kv(fm)
        hs["fabricmanager"] = {"state": kv.get("unit", ""), "pid": kv.get("fm_pid", ""),
                               "version": kv.get("fm_version", "")}
        hs["nvlsm"] = {"pid": kv.get("nvlsm_pid", ""), "version": kv.get("nvlsm_version", "")}
        hs["nvlink_packages"] = kv.get("nvlink_pkgs", "").split()
    else:
        hs["fabricmanager"] = hs["nvlsm"] = None
        hs["nvlink_packages"] = []
    gdr = text("gdr")
    gkv = _kv(gdr) if gdr is not None else {}
    hs["peermem"] = (gkv.get("peermem") == "1") if "peermem" in gkv else None
    hs["dmabuf_kernel_config"] = gkv.get("dmabuf_config")
    cont = text("container")
    if cont is not None:
        ckv = _kv(cont)
        runtimes: list[str] | None = None
        try:
            parsed = json.loads(ckv.get("docker_runtimes") or "null")
            runtimes = sorted(parsed) if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            runtimes = None
        hs["container"] = {
            "in_container": ckv.get("in_container", ""),
            "container_marker": ckv.get("container_marker", ""),
            "toolkit": ckv.get("ctk") or ckv.get("nvcli") or "",
            "hook": ckv.get("hook", ""),
            "docker_runtimes": runtimes,
            "cdi": ckv.get("cdi", "").split(),
            "podman": ckv.get("podman", ""),
        }
    else:
        hs["container"] = None
    devib = text("devib")
    hs["dev_infiniband"] = devib.split() if devib is not None else []
    hs["unread"] = unread
    return hs


Runner = Callable[[str, str, float], tuple[int, str, str]]


def ssh_runner(ssh_options: Sequence[str] = ()) -> Runner:
    """``(host, script, timeout) -> (rc, stdout, stderr)`` over ``ssh -T host bash -s``."""

    def run(host: str, script: str, timeout: float) -> tuple[int, str, str]:
        argv = ["ssh", *SSH_OPTIONS, *ssh_options, host, "bash", "-s"]
        done = subprocess.run(argv, input=script, capture_output=True, text=True, timeout=timeout, check=False)
        return done.returncode, done.stdout or "", done.stderr or ""

    return run


def validate_hosts(hosts: Sequence[str]) -> list[str]:
    out = []
    for h in hosts:
        h = h.strip()
        if not h:
            continue
        if h.startswith("-") or any(c.isspace() for c in h):
            raise ValueError(f"invalid SSH host {h!r}")
        out.append(h)
    dupes = sorted({h for h in out if out.count(h) > 1})
    if dupes:
        raise ValueError(f"duplicate hosts in the host list: {dupes}")
    return out


def read_hostfile(path: str | Path) -> list[str]:
    """Hosts of a hostfile: one per line, the first token (``host slots=8`` works), ``#`` comments."""
    hosts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            hosts.append(line.split()[0])
    return hosts


def probe_cluster_over_ssh(
    hosts: Sequence[str],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    runner: Runner | None = None,
    ssh_options: Sequence[str] = (),
    max_parallel: int = DEFAULT_MAX_PARALLEL,
    timeout_s: float = DEFAULT_SSH_TIMEOUT_S,
    raw_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Probe every host concurrently (one read-only SSH session each); node records in host order.

    A host that does not answer (SSH error, timeout) gets a record whose only content
    is the failure, so the breaker names it instead of the run crashing.
    """
    hosts = validate_hosts(hosts)
    run = runner or ssh_runner(ssh_options)
    script = build_probe_script(thresholds)

    def one(host: str) -> dict[str, Any]:
        try:
            rc, out, err = run(host, script, timeout_s)
        except subprocess.TimeoutExpired:
            return {"name": host, "probe_failures": [f"Node {host}: SSH probe timed out after {timeout_s:.0f} s"]}
        except Exception as exc:  # noqa: BLE001 - an unreachable node is a finding, not a crash
            return {"name": host, "probe_failures": [f"Node {host}: SSH probe failed: {type(exc).__name__}: {exc}"]}
        if raw_dir is not None:
            d = Path(raw_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{_safe_file(host)}{RAW_SUFFIX}").write_text(out, encoding="utf-8")
        if rc != 0 and not parse_sections(out):
            return {"name": host, "probe_failures": [f"Node {host}: SSH probe failed (rc {rc}): {_tail(err or out)}"]}
        return parse_node_probe_output(host, out, thresholds=thresholds)

    if not hosts:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(max_parallel, len(hosts)))) as pool:
        return list(pool.map(one, hosts))


def replay_probe_dir(
    replay_dir: str | Path,
    *,
    hosts: Sequence[str] | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Node records of recorded probe outputs (``--raw-dir`` of an earlier run)."""
    d = Path(replay_dir)
    files = {p.name[: -len(RAW_SUFFIX)]: p for p in d.glob(f"*{RAW_SUFFIX}")}
    names = list(hosts) if hosts else sorted(files, key=_natural_key)
    out = []
    for h in names:
        p = files.get(_safe_file(h))
        if p is None:
            out.append({"name": h, "probe_failures": [f"Node {h}: no recorded probe in {d}"]})
        else:
            out.append(parse_node_probe_output(h, p.read_text(encoding="utf-8"), thresholds=thresholds))
    return out


# ----------------------------------------------------------------------------- CLI


def build_cli_parser() -> argparse.ArgumentParser:
    """Build command-line parser for Cluster Preflight."""
    from yeto.exact_argparse import ExactArgumentParser

    parser = ExactArgumentParser(
        description=(
            "Cluster hardware & InfiniBand fabric preflight for N x 8 B200 PRM-V6 nodes "
            f"(production: {DEFAULT_PRODUCTION_NODES} nodes). Online: --ssh-hosts / --hostfile; "
            "offline: --inventory / --replay-dir."
        )
    )
    src = parser.add_argument_group("node source (one of)")
    src.add_argument("--inventory", type=str, default=None,
                     help="Offline: cluster inventory YAML of node records (tests / replay).")
    src.add_argument("--ssh-hosts", type=str, action="append", default=None, metavar="H1,H2,...",
                     help="Online: comma-separated SSH hosts (repeatable); order = node rank.")
    src.add_argument("--hostfile", type=str, default=None,
                     help="Online: hostfile, one SSH host per line (first token; '#' comments).")
    src.add_argument("--replay-dir", type=str, default=None,
                     help="Offline: re-check the probe outputs a --raw-dir run recorded.")

    lim = parser.add_argument_group("thresholds")
    lim.add_argument("--expected-nodes", type=int, default=None,
                     help="Require exactly this many nodes (default: the host list's own count).")
    lim.add_argument("--gpus-per-node", type=int, default=EXPECTED_GPUS_PER_NODE)
    lim.add_argument("--ib-hcas-per-node", type=int, default=EXPECTED_IB_HCAS_PER_NODE)
    lim.add_argument("--min-ib-rate-gbps", type=float, default=MIN_IB_RATE_GBPS)
    lim.add_argument("--nvme-dir", type=str, default=DEFAULT_NVME_DIR, help="Local NVMe dir (default: %(default)s).")
    lim.add_argument("--min-nvme-free-gib", type=float, default=MIN_TMP_DATA_FREE_GIB)
    lim.add_argument("--shared-dir", type=str, default=DEFAULT_SHARED_DIR,
                     help="Shared storage dir (default: %(default)s).")
    lim.add_argument("--min-shared-free-gib", type=float, default=MIN_WORKSPACE_FREE_GIB)
    lim.add_argument("--min-shm-gib", type=float, default=MIN_SHM_SIZE_GIB)
    lim.add_argument("--min-gpu-memory-gib", type=float, default=MIN_GPU_MEMORY_GIB)
    lim.add_argument("--min-host-memory-gib", type=float, default=MIN_HOST_MEMORY_GIB,
                     help="Static host memory floor (default: %(default)s); the billed HostSparseAdamW host "
                     "state + reserve + margin raises it (see --edp-world-size).")
    lim.add_argument("--edp-world-size", type=int, default=None,
                     help="EDP replicas the trainer splits the HostSparseAdamW host state over (ZeRO-1 slot "
                     "ownership): 6 on 24 nodes (~0.28 TB/node), 2 on 8 nodes (0.83 TB/node). 1 bills a trainer "
                     "without that ownership (the full 1.66 TB/node). Default: 1 on an EP=32 production layout "
                     "(the conservative bill), no bill on other cluster shapes.")
    lim.add_argument("--host-memory-reserve-gib", type=float, default=HOST_MEMORY_RESERVE_GIB,
                     help="Host memory next to the optimizer state (default: %(default)s GiB).")
    lim.add_argument("--host-memory-safety-factor", type=float, default=HOST_MEMORY_SAFETY_FACTOR,
                     help="Margin over optimizer state + reserve (default: %(default)s).")

    host = parser.add_argument_group("host GPU runtime stack")
    host.add_argument("--min-driver-version", type=str, default=MIN_DRIVER_VERSION,
                      help="NVIDIA driver floor (default: %(default)s, the Blackwell Xid 119 fix).")
    host.add_argument("--nvlsm-version", type=str, default="",
                      help="Pin the NVLSM version every node must run (default: the installed one).")
    host.add_argument("--require-host-stack", action="store_true",
                      help="Offline: fail inventory records without host_stack (online probes always check it).")

    ssh = parser.add_argument_group("ssh")
    ssh.add_argument("--ssh-option", type=str, action="append", default=None,
                     help="Extra ssh argv words, shell-split (repeatable), e.g. '-o ProxyJump=bastion'.")
    ssh.add_argument("--ssh-timeout", type=float, default=DEFAULT_SSH_TIMEOUT_S)
    ssh.add_argument("--max-parallel", type=int, default=DEFAULT_MAX_PARALLEL)
    ssh.add_argument("--raw-dir", type=str, default=None, help="Save each host's raw probe output here.")

    out = parser.add_argument_group("output")
    out.add_argument("--output", type=str, default=None,
                     help="Path to write the preflight JSON report file (written on PASS and FAIL).")
    out.add_argument("--env-out", type=str, default=None,
                     help="preflight_env.json path (PASS only; default: next to --output).")
    out.add_argument("--env-dir", type=str, default=None,
                     help="Write <node>.env export files (PASS only) into this dir.")
    out.add_argument("--check-node", type=str, default=None,
                     help="Check only a specific node name from the inventory.")
    return parser


def _thresholds_of(args: argparse.Namespace) -> PreflightThresholds:
    return PreflightThresholds(
        gpus_per_node=args.gpus_per_node,
        ib_hcas_per_node=args.ib_hcas_per_node,
        min_ib_rate_gbps=args.min_ib_rate_gbps,
        nvme_dir=args.nvme_dir,
        min_nvme_free_gib=args.min_nvme_free_gib,
        shared_dir=args.shared_dir,
        min_shared_free_gib=args.min_shared_free_gib,
        min_shm_gib=args.min_shm_gib,
        min_gpu_memory_gib=args.min_gpu_memory_gib,
        min_host_memory_gib=args.min_host_memory_gib,
        min_driver_version=args.min_driver_version,
        nvlsm_version=args.nvlsm_version,
        edp_world_size=args.edp_world_size,
        host_memory_reserve_gib=args.host_memory_reserve_gib,
        host_memory_safety_factor=args.host_memory_safety_factor,
    )


def resolve_host_state_thresholds(thresholds: PreflightThresholds, num_nodes: int) -> PreflightThresholds:
    """Fill ``edp_world_size`` for the cluster actually probed.

    An explicit value must not exceed the layout's EDP (24x8: 6): a node cannot own less than
    ``1 / EDP`` of the host state. Without one, an ``EP=32`` production layout is billed unsharded
    (``edp_world_size=1``, the full 1.66 TB per node) so a trainer build without EDP ZeRO-1 ownership
    never passes on too little DDR; other cluster shapes keep the static floor only.
    """
    layout_edp = production_edp_world_size(num_nodes, thresholds.gpus_per_node)
    if thresholds.edp_world_size is not None:
        if layout_edp is not None and thresholds.edp_world_size > layout_edp:
            raise ValueError(
                f"--edp-world-size {thresholds.edp_world_size} exceeds the layout's EDP={layout_edp} "
                f"({num_nodes}x{thresholds.gpus_per_node} GPUs / EP={PRODUCTION_EP_SIZE})"
            )
        return thresholds
    if layout_edp is None:
        return thresholds
    return replace(thresholds, edp_world_size=1)


def _inventory_nodes(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw_nodes = data.get("nodes", [])
    if isinstance(raw_nodes, list):
        return raw_nodes
    if isinstance(raw_nodes, dict):
        return [{"name": k, **v} for k, v in raw_nodes.items()]
    return []


def build_report_document(
    reports: Mapping[str, NodePreflightReport], cluster_failures: Sequence[str]
) -> dict[str, Any]:
    """The ``--output`` JSON: top-level verdict, every breaker failure, per-node reports."""
    failures = [str(f) for f in cluster_failures]
    return {
        "schema": REPORT_SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": not failures and all(r.passed for r in reports.values()) and bool(reports),
        "cluster_failures": failures,
        "nodes": {k: asdict(v) for k, v in reports.items()},
    }


def _write_report(path: str, reports: Mapping[str, NodePreflightReport], cluster_failures: Sequence[str]) -> None:
    out_file = Path(path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    doc = build_report_document(reports, cluster_failures)
    out_file.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Cluster Preflight."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    try:
        thresholds = _thresholds_of(args)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    online = bool(args.ssh_hosts or args.hostfile)
    sources = sum(bool(x) for x in (args.inventory, online, args.replay_dir))
    if sources > 1:
        print("Error: pass one node source: --inventory, --ssh-hosts/--hostfile, or --replay-dir.", file=sys.stderr)
        return 2

    hosts: list[str] = []
    try:
        for chunk in args.ssh_hosts or []:
            hosts += chunk.split(",")
        if args.hostfile:
            if not Path(args.hostfile).exists():
                print(f"Error: Hostfile not found: {args.hostfile}", file=sys.stderr)
                return 1
            hosts += read_hostfile(args.hostfile)
        hosts = validate_hosts(hosts)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    nodes: list[dict[str, Any]] = []
    if args.inventory:
        inv_path = Path(args.inventory)
        if not inv_path.exists():
            print(f"Error: Inventory file not found: {inv_path}", file=sys.stderr)
            return 1
        nodes = _inventory_nodes(inv_path)
    elif args.replay_dir:
        nodes = replay_probe_dir(args.replay_dir, thresholds=thresholds)
    elif online:
        if not hosts:
            print("Error: --ssh-hosts / --hostfile gave no host.", file=sys.stderr)
            return 1
        ssh_opts = [w for opt in (args.ssh_option or []) for w in shlex.split(opt)]
        print(f"[prm-v6 preflight] probing {len(hosts)} node(s) over SSH (max {args.max_parallel} parallel)")
        nodes = probe_cluster_over_ssh(
            hosts, thresholds=thresholds, ssh_options=ssh_opts, max_parallel=args.max_parallel,
            timeout_s=args.ssh_timeout, raw_dir=args.raw_dir,
        )

    if not nodes:
        print("Error: No cluster nodes provided for preflight verification.", file=sys.stderr)
        return 1
    try:
        thresholds = resolve_host_state_thresholds(thresholds, len(nodes))
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2
    bill = thresholds.host_memory_bill()
    if bill["required_gib"] is not None:
        print(
            f"[prm-v6 preflight] host memory floor {bill['effective_floor_gib']:.1f} GiB/node: HostSparseAdamW "
            f"host state {bill['optimizer_state_tb']:.2f} TB at edp_world_size={bill['edp_world_size']} "
            f"({bill['host_state']}) + {bill['reserve_gib']:.0f} GiB reserve, x {bill['safety_factor']:.2f}; "
            f"static floor {bill['static_floor_gib']:.0f} GiB"
        )
    # the online probe always checks the host GPU runtime stack; offline only when asked (or recorded)
    require_host_stack = online or bool(args.require_host_stack)

    if args.check_node:
        nodes = [n for n in nodes if n.get("name") == args.check_node or n.get("node_name") == args.check_node]
        if not nodes:
            print(f"Error: Node '{args.check_node}' not found in inventory.", file=sys.stderr)
            return 1
        report = run_node_preflight(nodes[0], thresholds=thresholds, require_host_stack=require_host_stack)
        reports, failures = {report.node_name: report}, list(report.failures)
    else:
        reports, failures = evaluate_cluster(nodes, expected_nodes=args.expected_nodes, thresholds=thresholds,
                                             require_host_stack=require_host_stack)

    if args.output:
        _write_report(args.output, reports, failures)
        print(f"Preflight report written to: {args.output}")

    if failures:
        print(f"Breaker Error: Cluster preflight failed with {len(failures)} breaker error(s):", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    print(f"Cluster preflight PASSED for {len(reports)} node(s).")
    env_doc = build_preflight_env(reports, thresholds=thresholds)
    env_out = args.env_out or (str(Path(args.output).with_name("preflight_env.json")) if args.output else None)
    if env_out:
        write_preflight_env(env_doc, env_out)
        print(f"Preflight env written to: {env_out} ({env_doc['cluster']['cluster_label']})")
    if args.env_dir:
        files = write_node_env_files(env_doc, args.env_dir)
        print(f"Per-node env files written: {len(files)} under {args.env_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
