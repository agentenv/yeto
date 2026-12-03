"""Bare-metal cluster preflight for SSH trainer nodes (``yeto preflight``).

Before a multi-node trainer starts on nodes of the SSH node inventory
(:mod:`.node_inventory`), this finds what would make it fail or run slowly,
node by node and across nodes, and writes a PASS / WARN / FAIL table with the
fix for every finding into the run directory.

Per node (one SSH call runs every host probe; a second one runs the trainer
image with the inventory's ``docker_args``, as the trainer would):

- NVIDIA driver (>= 580 for the CUDA 13 trainer image), GPU count, model and
  HBM (``card_tools.check_cards``), NVSwitch fabric state, the NVLink matrix
  and the GPU -> NIC PCIe affinity (``nvidia-smi topo -m``);
- IB / RoCE HCAs (``ibstat``, else ``ibv_devinfo``): port state, link layer,
  rate and MTU of the HCAs NCCL will use (``NCCL_IB_HCA`` of the inventory
  ``env``, else every HCA on the fabric's link layer); RoCE v2 GIDs and
  ``NCCL_IB_GID_INDEX``;
- ``/dev/infiniband`` and the locked-memory limit on the host and inside the
  container (a container inherits dockerd's limit unless ``--ulimit memlock``);
- host memory, free space of the mounted host paths, the Docker data root and
  ``/var/lib/containerd``; Docker version, storage driver (overlay2 or the
  containerd snapshotter: images with a same-layer whiteout do not unpack
  there), NVIDIA runtime; the trainer image pull; clock sync and skew to the
  head; the rendezvous ``address`` on the node's interface.

Across nodes (inside the trainer container, the scripts of
:mod:`.bench` and ``ib_write_bw`` of the image):

- TCP reachability of the Ray / torch rendezvous ports between every pair;
- ``ib_write_bw`` between every pair of nodes, rail by rail (HCA i to HCA i),
  in GB/s;
- NCCL ``all_reduce`` / ``all_to_all`` / ``sendrecv`` on disjoint node pairs and
  on all nodes, with ``NCCL_DEBUG=INFO``: a collective that runs over
  ``NET/Socket`` instead of ``NET/IB`` is a FAIL, a missing GPUDirect RDMA a WARN.

Bandwidth limits are fractions of the HCAs' link rate (``Requirements``); they
flag a rail or a node far below its link, not a few percent of tuning.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ...names import name_arg
from ...hw import card_tools
from ...hw.host_probe import (  # noqa: F401 - re-exported: the preflight's parsers live there
    RC,
    SECTION,
    IbPort,
    Section,
    hca_filter,
    link_layer_ports,
    parse_fabric,
    parse_ibstat,
    parse_ibv_devinfo,
    parse_sections,
    ports_of,
    probe_script,
)
from ...hw.host_probe import natural_order as _natural
from ...hw.host_probe import section_ok as _ok
from ..node_inventory import InventoryError, Node, island_nodes, load_inventory
from ..ssh_trainer_island import (
    CUDA_RDMA_DOCKER_ARGS,
    RDMA_FABRICS,
    SshIslandError,
    SshOps,
    cuda_docker_problems,
    inventory_trainer_nodes,
    rendezvous_address,
)
from ..topology import island_comm_env

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
_ORDER = {FAIL: 0, WARN: 1, SKIP: 2, PASS: 3}
BENCH = "@@yeto-bench"
IB_MARK = "@@yeto-ib"
CONTAINER_DIR = "/yeto-preflight"
BENCH_FILE = "preflight_bench.py"
_DELIM = "__YETO_PREFLIGHT_EOF__"
# yeto-miles-k31 images whose layer 115 whites out a directory and writes it again in the
# same layer: overlay appliers (moby overlay2, the containerd overlayfs snapshotter) refuse
# to unpack it ("not a directory"); docker/miles-ports/make_layer.py builds a fixed layer.
# The same set as the miles pins' OVERLAY_SAFE_DIGESTS keys plus OVERLAY_UNSAFE_UNREPACKED.
OVERLAY_UNSAFE_DIGESTS = (
    "63ad0d2a9e70a139221050f51214f073a5bc53f66c0c57090ae926012e439c04",
    "2de5d796de19d38f4e3165efce2a9528a7f7d3e60e3cb32fe29fd00c6abf9b5b",
    "028e505de58552e6ede8926c8bf8ab8451e8e749cfc35afc1eb70e8d362c65b3",
    "fa70fe28c05d0c0933f740d0ba712b8e08e9ed9062acb44a1b5a9266200ba325",
)
OVERLAY_DRIVERS = ("overlay2", "overlayfs", "overlay")
TOPO_RANK = {"PIX": 0, "PXB": 1, "PHB": 2, "NODE": 3, "SYS": 4}


def _overlay_fix(image: str) -> str:
    """The fix line of an overlay-unsafe image: the overlay-safe digest to use (miles pins
    ``overlay_safe_alternative``), else the rebuild hint."""
    from ...rl.engine import backends

    try:
        other = backends.module("pins", "miles").overlay_safe_alternative(image)
    except Exception:  # noqa: BLE001 - a hint only
        other = None
    if other:
        return f"use {other[0]} ({other[1]})"
    return "use an image rebuilt with docker/miles-ports/make_layer.py (or a repacked layer)"


@dataclass(frozen=True)
class Requirements:
    """Limits of the checks (the defaults: the K3.1 6 x 8 B300 trainer)."""

    min_driver_major: int = 580  # the trainer image is CUDA 13.0 (NVIDIA_REQUIRE_CUDA=cuda>=13.0)
    min_host_memory_gib: float = 1554.0  # PP3 x 48 cards x 262k, measured fit per node
    rec_host_memory_gib: float = 1800.0  # headroom below this is a WARN
    min_disk_free_gib: float = 2000.0  # weights ~1.5 TB + one cut stage ~0.9 TB
    # the scratch floor of a node without scratch_min_free_gib (None: min_disk_free_gib); a
    # launch plan sets it from its release size (k31_checks.scratch_need), with its basis
    min_scratch_free_gib: float | None = None
    scratch_basis: str = ""
    rec_disk_free_gib: float = 6000.0  # weights, two cut stages, releases, Ray spill
    min_image_root_free_gib: float = 120.0  # an unpacked trainer image ~85-100 GB
    warn_clock_skew_s: float = 1.0
    fail_clock_skew_s: float = 60.0
    ib_pass_fraction: float = 0.8  # ib_write_bw of a rail vs its link rate
    ib_fail_fraction: float = 0.5
    all_reduce_fraction: float = 0.6  # busbw vs the node's HCA aggregate
    all_to_all_fraction: float = 0.5  # busbw vs the HCA bound of all_to_all
    sendrecv_fraction: float = 0.6  # busbw of one GPU vs one HCA
    min_mtu: int = 4096  # IB / RoCE active MTU
    # Ray head (GCS, dashboard, client), torch rendezvous, samples of the worker and
    # ephemeral ranges, and Ray's per-node agent ports (52365 fixed by Ray; 52366-52368
    # pinned on SSH nodes, rl_island_task.RAY_AGENT_PORTS)
    ports: tuple[int, ...] = (6379, 8265, 10001, 29500, 20000, 40000, 60000, 52365, 52366, 52367, 52368)


# Site overrides of the host memory / disk limits, read by ``yeto preflight`` and by the
# launch gate (which builds its own Requirements): a cluster whose fit was measured with
# less memory, or that copies only its pipeline stage's weights, sets them instead of
# skipping the whole preflight.
REQ_ENV = {"min_host_memory_gib": "YETO_PREFLIGHT_MIN_HOST_MEMORY_GIB",
           "min_disk_free_gib": "YETO_PREFLIGHT_MIN_DISK_FREE_GIB"}


def requirements_from_env(environ: Mapping[str, str] | None = None) -> Requirements:
    """:class:`Requirements` with the :data:`REQ_ENV` overrides that are set."""
    import os

    environ = os.environ if environ is None else environ
    kwargs: dict[str, float] = {}
    for name, var in REQ_ENV.items():
        raw = str(environ.get(var, "") or "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{var} must be a number of GiB, got {raw!r}") from None
        if not value >= 0:
            raise ValueError(f"{var} must be >= 0, got {raw!r}")
        kwargs[name] = value
    return Requirements(**kwargs)


def plan_floors(plan: Mapping[str, Any] | None) -> dict[str, Any]:
    """The node floors a launch dry-run plan (``yeto launch --dry-run`` JSON) carries: the
    Kimi-K3.1 full form's ``kimi_k31_full.memory.host_need_gib_per_node`` and
    ``scratch_need_gib`` (with its basis); {} for a plan without them."""
    memory = ((plan or {}).get("kimi_k31_full") or {}).get("memory") or {}
    out: dict[str, Any] = {}
    if memory.get("host_need_gib_per_node") is not None:
        out["min_host_memory_gib"] = float(memory["host_need_gib_per_node"])
    if memory.get("scratch_need_gib") is not None:
        out["min_scratch_free_gib"] = float(memory["scratch_need_gib"])
        out["scratch_basis"] = str((memory.get("scratch") or {}).get("basis") or "")
    return out


def load_plan(path: str | Path) -> dict[str, Any]:
    """A launch dry-run plan file (``yeto launch --dry-run --dry-run-plan-file``, or the JSON
    ``yeto launch --dry-run`` prints)."""
    try:
        text = Path(path).expanduser().read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"--plan {path}: {exc.strerror or exc}") from None
    try:
        plan = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        raise ValueError(f"--plan {path}: not a launch dry-run plan (no JSON object)") from None
    if not isinstance(plan, dict):
        raise ValueError(f"--plan {path}: not a launch dry-run plan (no JSON object)")
    return plan


def requirements_for(plan: Mapping[str, Any] | None = None, *, environ: Mapping[str, str] | None = None,
                     min_host_memory_gib: float | None = None, min_disk_free_gib: float | None = None,
                     **fixed: Any) -> tuple[Requirements, dict[str, str]]:
    """``(Requirements, sources)``: each floor from an explicit value (``yeto preflight
    --min-host-memory-gib`` / ``--min-disk-free-gib``) or its :data:`REQ_ENV` variable, else the
    launch plan (:func:`plan_floors`), else the default; an explicit or environment disk floor
    also stands for the scratch. ``sources`` names where the host-memory and scratch floors came
    from (``explicit`` / ``env`` / ``plan`` / ``default``)."""
    import os

    environ = os.environ if environ is None else environ
    env_req = requirements_from_env(environ)
    floors = plan_floors(plan)
    kwargs: dict[str, Any] = dict(fixed)
    sources: dict[str, str] = {}
    for name, given in (("min_host_memory_gib", min_host_memory_gib), ("min_disk_free_gib", min_disk_free_gib)):
        if given is not None:
            kwargs[name], sources[name] = float(given), "explicit"
        elif str(environ.get(REQ_ENV[name], "") or "").strip():
            kwargs[name], sources[name] = getattr(env_req, name), "env"
        elif name in floors:
            kwargs[name], sources[name] = floors[name], "plan"
        else:
            sources[name] = "default"
    if sources["min_host_memory_gib"] == "plan":  # the headroom WARN keeps the defaults' ratio (1800 / 1554)
        default = Requirements()
        kwargs.setdefault("rec_host_memory_gib", round(
            kwargs["min_host_memory_gib"] * default.rec_host_memory_gib / default.min_host_memory_gib, 1))
    if sources["min_disk_free_gib"] in ("explicit", "env"):
        sources["scratch"] = sources["min_disk_free_gib"]
    elif "min_scratch_free_gib" in floors:
        kwargs.update(min_scratch_free_gib=floors["min_scratch_free_gib"], scratch_basis=floors["scratch_basis"])
        sources["scratch"] = "plan"
    else:
        sources["scratch"] = "default"
    return Requirements(**kwargs), sources


@dataclass
class Check:
    scope: str  # node name, "a<->b", "cluster" or "inventory"
    name: str
    status: str
    detail: str
    fix: str = ""
    data: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ parsers
# (the section, fabric and IB port parsers: yeto.hw.host_probe, shared with yeto.hw.node_health)
def driver_versions(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if re.fullmatch(r"\d+(\.\d+)+", line.strip())]


def driver_major(version: str) -> int:
    return int(version.split(".")[0])


@dataclass
class Topo:
    gpus: list[str]
    nics: list[str]
    link: dict[tuple[str, str], str]
    nic_names: dict[str, str]  # NIC0 -> mlx5_0


def parse_topo(text: str) -> Topo:
    """The matrix of ``nvidia-smi topo -m`` (GPU and NIC rows) and its NIC legend."""
    lines = text.splitlines()
    header: list[str] | None = None
    link: dict[tuple[str, str], str] = {}
    names: dict[str, str] = {}
    for line in lines:
        legend = re.match(r"\s*(NIC\d+)\s*:\s*(\S+)\s*$", line)
        if legend:
            names[legend.group(1)] = legend.group(2)
            continue
        if header is None:
            tokens = line.split()
            if tokens and tokens[0] == "GPU0":
                header = [t for t in tokens if re.fullmatch(r"(GPU|NIC)\d+", t)]
            continue
        tokens = line.split()
        if not tokens or not re.fullmatch(r"(GPU|NIC)\d+", tokens[0]) or tokens[0] in {r for r, _ in link}:
            continue
        for col, value in zip(header, tokens[1:1 + len(header)]):
            link[(tokens[0], col)] = value
    header = header or []
    return Topo(gpus=[h for h in header if h.startswith("GPU")], nics=[h for h in header if h.startswith("NIC")],
                link=link, nic_names=names)


@dataclass(frozen=True)
class Gid:
    dev: str
    port: int
    index: int
    gid: str
    ndev: str
    type: str

    @property
    def ipv4(self) -> str | None:
        parts = self.gid.split(":")
        if len(parts) == 8 and all(p == "0000" for p in parts[:5]) and parts[5] == "ffff":
            hi, lo = int(parts[6], 16), int(parts[7], 16)
            return f"{hi >> 8}.{hi & 255}.{lo >> 8}.{lo & 255}"
        return None


def parse_gids(text: str) -> list[Gid]:
    out = []
    for line in text.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) < 6 or not parts[1].isdigit() or not parts[2].isdigit():
            continue
        out.append(Gid(dev=parts[0], port=int(parts[1]), index=int(parts[2]), gid=parts[3], ndev=parts[4],
                       type=parts[5].strip()))
    return out


def roce_v2_index(gids: Iterable[Gid], dev: str) -> int | None:
    """The lowest RoCE v2 GID index with an IPv4 address on ``dev``."""
    found = sorted(g.index for g in gids if g.dev == dev and "v2" in g.type.lower() and g.ipv4)
    return found[0] if found else None


def parse_meminfo(text: str) -> tuple[float | None, float | None]:
    """``(MemTotal, MemAvailable)`` in GiB."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"(MemTotal|MemAvailable):\s+(\d+)\s*kB", line.strip())
        if m:
            values[m.group(1)] = int(m.group(2)) / (1 << 20)
    return values.get("MemTotal"), values.get("MemAvailable")


def memlock_unlimited(text: str) -> bool | None:
    words = text.split()
    if not words:
        return None
    return words[-1] == "unlimited"


@dataclass(frozen=True)
class Disk:
    path: str
    fstype: str
    device: str
    size_gib: float
    free_gib: float
    mountpoint: str


def parse_disks(text: str) -> tuple[list[Disk], list[str]]:
    """Rows ``path<TAB>fstype<TAB><df -P -k line>``; paths that do not exist come back apart."""
    disks, missing = [], []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        path, fstype, df = parts[0], parts[1], parts[2].split()
        if parts[2].strip() == "missing" or len(df) < 6:
            missing.append(path)
            continue
        try:
            size, free = int(df[1]) / (1 << 20), int(df[3]) / (1 << 20)
        except ValueError:
            missing.append(path)
            continue
        disks.append(Disk(path=path, fstype=fstype or "?", device=df[0], size_gib=size, free_gib=free,
                          mountpoint=df[5]))
    return disks, missing


def parse_docker_info(text: str) -> dict[str, Any] | None:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return None
    return None


def docker_snapshotter(info: Mapping[str, Any]) -> bool:
    """True when docker stores images in the containerd image store (Docker 29 default)."""
    status = info.get("DriverStatus") or []
    return any(isinstance(row, (list, tuple)) and len(row) == 2 and row[0] == "driver-type"
               and "snapshotter" in str(row[1]) for row in status)


def parse_clock(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("ntp="):
            value = line[4:].strip().lower()
            out["ntp_synced"] = {"yes": True, "no": False}.get(value)
        elif line.startswith("System time"):
            m = re.search(r"([\d.]+) seconds (fast|slow)", line)
            if m:
                out["chrony_offset_s"] = float(m.group(1)) * (1 if m.group(2) == "fast" else -1)
        elif line.startswith("Leap status"):
            out["leap"] = line.partition(":")[2].strip()
    return out


def parse_ib_write_bw(text: str) -> tuple[float | None, str]:
    """``(BW average in Gb/s, error)`` of one ``ib_write_bw`` run."""
    unit_gbit = None
    col = None
    for line in text.splitlines():
        if "BW average" in line:
            heads = re.findall(r"#?[A-Za-z]+(?: [A-Za-z]+)?\[[^\]]+\]|#bytes|#iterations", line)
            for i, h in enumerate(heads):
                if h.startswith("BW average"):
                    col, unit_gbit = i, "Gb/sec" in h
            continue
        if col is not None:
            nums = line.split()
            if len(nums) > col and all(re.fullmatch(r"[\d.]+", n) for n in nums[:col + 1]):
                value = float(nums[col])
                return (value if unit_gbit else value * 8 * 1.048576 / 1000.0), ""
    errors = [ln.strip() for ln in text.splitlines()
              if re.search(r"(?i)couldn't|unable|failed|error|no such|not found|refused", ln)]
    return None, (errors[0] if errors else (text.strip().splitlines() or ["no output"])[-1])[:200]


@dataclass
class NcclTransport:
    ib: bool = False
    socket: bool = False
    gdr: bool = False
    no_ib_device: bool = False
    warnings: list[str] = field(default_factory=list)
    devices: list[str] = field(default_factory=list)


def parse_nccl_log(text: str) -> NcclTransport:
    t = NcclTransport()
    for line in text.splitlines():
        if "NCCL" not in line:
            continue
        if re.search(r"Using network IB|via NET/IB|NET/IB : Using", line):
            t.ib = True
        if re.search(r"Using network Socket|via NET/Socket", line):
            t.socket = True
        if "GDRDMA" in line:
            t.gdr = True
        if re.search(r"NET/IB : No device found", line):
            t.no_ib_device = True
        m = re.search(r"NET/IB : Using (.*)", line)
        if m:
            t.devices = re.findall(r"\[\d+\]([A-Za-z0-9_.]+:\d+)", m.group(1))
        if "NCCL WARN" in line and len(t.warnings) < 5:
            t.warnings.append(line.strip()[-240:])
    return t


def bench_records(text: str) -> list[dict[str, Any]]:
    out = []
    for line in text.splitlines():
        idx = line.find(BENCH + " ")
        if idx < 0:
            continue
        try:
            out.append(json.loads(line[idx + len(BENCH) + 1:]))
        except json.JSONDecodeError:
            continue
    return out


def ib_blocks(text: str) -> dict[int, str]:
    """``ib_write_bw`` output of every rail (``@@yeto-ib <rail> <hca>`` blocks)."""
    out: dict[int, str] = {}
    rail, lines = None, []
    for line in text.splitlines():
        if line.startswith(IB_MARK + " "):
            if rail is not None:
                out[rail] = "\n".join(lines)
            rail, lines = int(line.split()[1]), []
        elif rail is not None:
            lines.append(line)
    if rail is not None:
        out[rail] = "\n".join(lines)
    return out


def compute_ports(node: Node, ports: Sequence[IbPort]) -> tuple[list[IbPort], list[str], str]:
    """The HCA ports NCCL will use on ``node``: ``(ports, names missing, how chosen)``."""
    spec = node.env.get("NCCL_IB_HCA")
    if spec:
        selected, missing = hca_filter(spec, ports)
        return _natural(selected), missing, f"NCCL_IB_HCA={spec}"
    layer = "infiniband" if node.fabric == "ib" else "ethernet"
    return link_layer_ports(ports, node.fabric), [], f"link layer {layer}"


def round_robin(n: int) -> list[list[tuple[int, int]]]:
    """Rounds of disjoint pairs that cover every pair of ``n`` nodes once (circle method)."""
    ids = list(range(n)) + ([None] if n % 2 else [])
    m = len(ids)
    rounds = []
    for _ in range(m - 1):
        pairs = [(ids[i], ids[m - 1 - i]) for i in range(m // 2)]
        rounds.append([tuple(sorted(p)) for p in pairs if None not in p])
        ids = [ids[0], ids[-1], *ids[1:-1]]
    return [r for r in rounds if r]


def disjoint_pairs(n: int) -> list[list[tuple[int, int]]]:
    """``(0,1), (2,3), ...`` in one round; an odd last node pairs with node 0 in a second round."""
    first = [(i, i + 1) for i in range(0, n - 1, 2)]
    return [first] + ([[(0, n - 1)]] if n % 2 and n > 1 else [])


# --------------------------------------------------------------- node probe
HOST_SECTIONS_BASE = (
    ("uname", "uname -m; uname -r"),
    ("gpus", "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits"),
    ("driver", "nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
    ("fabric", "nvidia-smi -q | grep -A3 -E '^ *Fabric *$'"),
    ("fabricmanager", "systemctl is-active nvidia-fabricmanager"),
    ("topo", "nvidia-smi topo -m"),
    ("ibstat", "ibstat"),
    ("ibv_devinfo", "ibv_devinfo -v"),
    ("gids", ("for d in /sys/class/infiniband/*; do [ -d \"$d\" ] || continue; dev=${d##*/}; "
             "for p in \"$d\"/ports/*; do port=${p##*/}; for g in \"$p\"/gids/*; do i=${g##*/}; "
             "gid=$(cat \"$g\" 2>/dev/null) || continue; "
             "case $gid in 0000:0000:0000:0000:0000:0000:0000:0000|fe80:0000:0000:0000:0000:0000:0000:0000) continue;; esac; "
             "t=$(cat \"$p/gid_attrs/types/$i\" 2>/dev/null); n=$(cat \"$p/gid_attrs/ndevs/$i\" 2>/dev/null); "
             "echo \"$dev $port $i $gid ${n:--} ${t:-?}\"; done; done; done")),
    ("devib", "ls -1 /dev/infiniband"),
    ("memlock", "ulimit -l"),
    ("meminfo", "grep -E '^(MemTotal|MemAvailable):' /proc/meminfo"),
    ("addr", "ip -o -4 addr show"),
    ("peermem", "uname -r; lsmod | grep -E '^(nvidia_peermem|nv_peer_mem) ' || echo 'peermem: not loaded'"),
    ("docker", "docker info --format '{{json .}}'"),
    ("clock", ("echo ntp=$(timedatectl show -p NTPSynchronized --value 2>/dev/null); "
              "chronyc tracking 2>/dev/null | grep -E '^(System time|Leap status)'; true")),
)


def engine_command(engine: str = "docker", sudo: bool = False) -> str:
    """The container engine as a node runs it: ``sudo -n <engine>`` with ``sudo`` (the
    rootful store of an ssh sampler pool's ``container.sudo``), else ``<engine>``."""
    return ("sudo -n " if sudo else "") + engine


def podman_root(sudo: bool = False) -> str:
    """podman's storage graphroot (nothing printed when podman does not say: the image
    store's disk is then not confirmed, :func:`host_checks`)."""
    return f"{engine_command('podman', sudo)} info --format '{{{{.Store.GraphRoot}}}}' 2>/dev/null"



def host_sections(node: Node, *, engine: str = "docker", sudo: bool = False) -> list[tuple[str, str]]:
    """The host probe's sections. ``engine`` ``podman``: the image root read is podman's
    storage graphroot (section ``podman_root``) instead of docker's data root; ``sudo``:
    the engine runs as ``sudo -n <engine>`` (its rootful store). docker without sudo:
    the sections of the preflight, unchanged."""
    if engine == "podman":
        root = f"$({podman_root(sudo)})"
    elif sudo:
        root = f"$({engine_command(engine, sudo)} info -f '{{{{.DockerRootDir}}}}' 2>/dev/null || echo /var/lib/docker)"
    else:
        root = "$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
    paths = ["/", "/var/lib/containerd", root, *[shlex.quote(p) for p in sorted(node.mounts)]]
    if node.scratch and node.scratch not in node.mounts:  # the run's node-local data (ssh_node_storage)
        paths.append(shlex.quote(node.scratch))
    extra = [("podman_root", podman_root(sudo))] if engine == "podman" else []
    base = list(HOST_SECTIONS_BASE)
    if sudo and engine == "docker":  # the docker info the image root and docker checks read: through sudo too
        base = [(name, f"{engine_command(engine, sudo)} info --format '{{{{json .}}}}'" if name == "docker" else cmd)
                for name, cmd in base]
    disk = ("for p in " + " ".join(f'"{p}"' if p.startswith("$(") else p for p in paths) + "; do "
            "if [ -e \"$p\" ]; then printf '%s\\t%s\\t%s\\n' \"$p\" \"$(findmnt -n -o FSTYPE -T \"$p\" 2>/dev/null)\" "
            "\"$(df -P -k \"$p\" | tail -1)\"; else printf '%s\\t-\\tmissing\\n' \"$p\"; fi; done")
    return [*base, *extra, ("disk", disk)]


CONTAINER_SECTIONS = (
    ("memlock", "ulimit -l"),
    ("devib", "ls -1 /dev/infiniband"),
    ("gpus", "nvidia-smi -L"),
    ("ibstat", "ibstat"),
    ("ibv_devinfo", "ibv_devinfo -v"),
    ("tools", "for t in ib_write_bw torchrun python3 python; do printf '%s=%s\\n' $t \"$(command -v $t)\"; done"),
    ("torch", ("$(command -v python3 || command -v python) -c \"import torch; "
              "print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), "
              "'devices', torch.cuda.device_count(), 'nccl', '.'.join(map(str, torch.cuda.nccl.version())))\"")),
)


@dataclass
class NodeState:
    node: Node
    reachable: bool = False
    host: dict[str, Section] = field(default_factory=dict)
    container: dict[str, Section] = field(default_factory=dict)
    container_ok: bool = False
    ports: list[IbPort] = field(default_factory=list)
    compute: list[IbPort] = field(default_factory=list)
    gids: list[Gid] = field(default_factory=list)
    tools: dict[str, str] = field(default_factory=dict)
    ports_from_container: bool = False
    pulled: bool = True
    engine: str = "docker"  # the container engine whose image root and pull are checked
    sudo: bool = False  # the engine runs as sudo -n <engine> (a pool's container.sudo: its rootful store)
    # the node takes part by its profile's container engine, whatever its runtime (yeto image adopt);
    # False: the preflight's own rule, the nodes of runtime docker
    by_engine: bool = False

    @property
    def name(self) -> str:
        return self.node.name

    @property
    def hca_gbps(self) -> float | None:
        rates = [p.rate_gbps for p in self.compute if p.active and p.rate_gbps]
        return sum(rates) if rates else None

    @property
    def min_rail_gbps(self) -> float | None:
        rates = [p.rate_gbps for p in self.compute if p.active and p.rate_gbps]
        return min(rates) if rates else None


def _tail(text: str, n: int = 300) -> str:
    text = " ".join((text or "").split())
    return text[-n:]


def _dialable(node: Node) -> bool:
    try:
        rendezvous_address(node)
    except SshIslandError:
        return False
    return True


def rdma_island(nodes: Sequence[Node]) -> bool:
    return len(nodes) > 1 and any(n.fabric in RDMA_FABRICS for n in nodes)


# --------------------------------------------------------- inventory checks
def fabric_check(nodes: Sequence[Node], inventory: Sequence[Node] | None = None) -> list[Check]:
    """The nodes of a multi-node island in a grouped inventory (``fabric_group``,
    :mod:`..fabric_groups`) are one group: a FAIL when not, the other checks still run
    (the preflight diagnoses the nodes). Nothing for an inventory without groups."""
    from .. import fabric_groups

    every = list(nodes if inventory is None else inventory)
    if len(nodes) < 2 or not fabric_groups.grouped(every):
        return []
    ok, message, _ = fabric_groups.check_placement(list(nodes), len(nodes), inventory=every)
    if ok:
        return [Check("inventory", "fabric_group", PASS, message)]
    return [Check("inventory", "fabric_group", FAIL, message,
                  "run `yeto cluster probe` on these nodes, or take trainer nodes of one fabric group")]


def inventory_checks(nodes: Sequence[Node], image: str | None, *,
                     inventory: Sequence[Node] | None = None) -> list[Check]:
    out: list[Check] = fabric_check(nodes, inventory)
    rdma = rdma_island(nodes)
    for node in nodes:
        if node.runtime == "docker" and node.device_family == "cuda":
            missing = cuda_docker_problems(node.docker_args, rdma=rdma and node.fabric in RDMA_FABRICS)
            if missing:
                out.append(Check(node.name, "docker_args", FAIL, "docker_args lack " + "; ".join(missing),
                                 f"docker_args: {list(CUDA_RDMA_DOCKER_ARGS)}"))
            else:
                out.append(Check(node.name, "docker_args", PASS, " ".join(node.docker_args)))
        if len(nodes) > 1:
            try:
                rendezvous_address(node)
            except SshIslandError as exc:
                out.append(Check(node.name, "address", FAIL, str(exc), "set address: <cluster-network IP>"))
            if not node.interface:
                out.append(Check(node.name, "interface", WARN,
                                 "no interface: NCCL/Gloo pick the bootstrap interface themselves "
                                 "(may be docker0 or a management network)",
                                 "set interface: <cluster-network interface> (exported as NCCL_SOCKET_IFNAME)"))
        if rdma and node.fabric not in RDMA_FABRICS:
            out.append(Check(node.name, "fabric", FAIL, f"fabric {node.fabric}: NCCL runs over TCP sockets",
                             "set fabric: ib or roce"))
        env = node.env
        if env.get("NCCL_IB_DISABLE") == "1" and rdma:
            out.append(Check(node.name, "env", FAIL, "env sets NCCL_IB_DISABLE=1 on an RDMA island",
                             "remove NCCL_IB_DISABLE from the inventory env"))
        if node.fabric == "roce" and rdma and "NCCL_IB_GID_INDEX" not in env:
            out.append(Check(node.name, "env", WARN, "RoCE without NCCL_IB_GID_INDEX: NCCL picks a GID itself",
                             "set env NCCL_IB_GID_INDEX to the RoCE v2 IPv4 GID index (see the gid check)"))
        img = image or node.image or ""
        bad = [d for d in OVERLAY_UNSAFE_DIGESTS if d in img]
        if bad:
            out.append(Check(node.name, "image", WARN,
                             f"image {img[:80]} has a same-layer whiteout that overlay2 / containerd "
                             "overlayfs cannot unpack ('not a directory')",
                             _overlay_fix(img)))
    return out


# -------------------------------------------------------------- host checks
def host_checks(state: NodeState, req: Requirements, *, multi: bool, image: str | None) -> list[Check]:
    node, h = state.node, state.host
    name = node.name
    out: list[Check] = []
    rdma = multi and node.fabric in RDMA_FABRICS

    def add(check: str, status: str, detail: str, fix: str = "", **data: Any) -> None:
        out.append(Check(name, check, status, detail, fix, data))

    # cpu arch
    uname = h.get("uname")
    if _ok(uname):
        lines = uname.text.split()
        try:
            node.check_cpu_arch(lines[0] if lines else "")
            add("cpu_arch", PASS, f"{lines[0]}, kernel {lines[1] if len(lines) > 1 else '?'}")
        except InventoryError as exc:
            add("cpu_arch", FAIL, str(exc), "fix cpu_arch in the inventory or use the right node")
    if node.device_family == "cuda":
        _cuda_checks(state, req, add, rdma=rdma)
    # /dev/infiniband and memlock on the host
    devib = h.get("devib")
    if rdma or node.fabric in RDMA_FABRICS:
        entries = devib.text.split() if _ok(devib) else []
        if any(e.startswith("uverbs") for e in entries):
            add("dev_infiniband", PASS, f"{sum(e.startswith('uverbs') for e in entries)} uverbs devices"
                + (", rdma_cm" if "rdma_cm" in entries else ""))
        else:
            add("dev_infiniband", FAIL if rdma else WARN, "/dev/infiniband has no uverbs devices",
                "load the RDMA stack (MLNX_OFED / DOCA host or rdma-core: ib_uverbs, mlx5_ib)")
    lock = memlock_unlimited(h["memlock"].text) if _ok(h.get("memlock")) else None
    if lock is not None:
        if lock:
            add("memlock_host", PASS, "unlimited")
        else:
            value = h["memlock"].text.strip()
            status = FAIL if (rdma and node.runtime != "docker") else (WARN if rdma else PASS)
            add("memlock_host", status,
                f"ulimit -l {value} KiB in the SSH session" + (
                    " (the container's limit comes from dockerd and --ulimit; see memlock_container)"
                    if node.runtime == "docker" else ""),
                "set '* - memlock unlimited' in /etc/security/limits.conf and LimitMEMLOCK=infinity "
                "for dockerd (systemctl edit docker)")
    # host memory
    total, avail = parse_meminfo(h["meminfo"].text) if _ok(h.get("meminfo")) else (None, None)
    if total is not None:
        detail = f"MemTotal {total:.0f} GiB, MemAvailable {avail or 0:.0f} GiB (inventory {node.host_memory_gib:g})"
        if total < req.min_host_memory_gib:
            add("host_memory", FAIL, detail + f" < {req.min_host_memory_gib:g} GiB needed",
                f"use nodes with >= {req.min_host_memory_gib:g} GiB of host memory "
                f"({req.rec_host_memory_gib:g} GiB recommended)", total_gib=total)
        elif avail is not None and avail < req.min_host_memory_gib:
            add("host_memory", WARN, detail + f": less than {req.min_host_memory_gib:g} GiB available",
                "stop what holds host memory (page cache is fine; check for leftover trainers / ray)",
                total_gib=total)
        elif total < req.rec_host_memory_gib:
            add("host_memory", WARN, detail + f": little headroom (< {req.rec_host_memory_gib:g} GiB)",
                total_gib=total)
        elif node.host_memory_gib > total * 1.05:
            add("host_memory", WARN, detail + ": the inventory declares more than the node has",
                "set host_memory_gib to the node's MemTotal", total_gib=total)
        else:
            add("host_memory", PASS, detail, total_gib=total)
    # disks
    if h.get("disk") is not None:
        disks, missing = parse_disks(h["disk"].text)
        by_path = {d.path: d for d in disks}
        mounts = [d for p, d in by_path.items() if p in node.mounts]
        for p in sorted(node.mounts):
            if p in missing:
                add("disk", FAIL, f"mounted host path {p} does not exist", f"mkdir -p {p} on a local NVMe")
        if not node.mounts and node.runtime == "docker":
            add("disk", WARN, "no mounts: weights, cut stages and caches land in the container's writable layer",
                "mounts: {/mnt/nvme/yeto: /root/.cache, /mnt/nvme/models: /data/models}")
        seen: dict[str, Disk] = {}
        for d in mounts:
            seen.setdefault(d.device + d.mountpoint, d)
        if seen:
            free = sum(d.free_gib for d in seen.values())
            where = ", ".join(f"{d.mountpoint} ({d.fstype} {d.device}) {d.free_gib:.0f} GiB free" for d in seen.values())
            fs_bad = [d for d in seen.values() if d.fstype in ("tmpfs", "overlay")]
            if free < req.min_disk_free_gib:
                add("disk", FAIL, f"{free:.0f} GiB free on the mounted paths: {where}",
                    f"free or add local NVMe (>= {req.rec_disk_free_gib / 1000:g} TB recommended)", free_gib=free)
            elif free < req.rec_disk_free_gib or fs_bad:
                add("disk", WARN, f"{free:.0f} GiB free on the mounted paths: {where}"
                    + ("; tmpfs/overlay mount" if fs_bad else ""),
                    f">= {req.rec_disk_free_gib / 1000:g} TB local NVMe recommended", free_gib=free)
            else:
                add("disk", PASS, f"{free:.0f} GiB free: {where}", free_gib=free)
        if node.scratch:
            _scratch_check(node, req, by_path, missing, add)
        info = parse_docker_info(h["docker"].text) if _ok(h.get("docker")) else None
        image_roots = {}
        if info is not None and (state.engine == "docker" if state.by_engine else node.runtime == "docker"):
            # the containerd image store (Docker 29 default) keeps images and container layers
            # under /var/lib/containerd, which does not follow docker's data-root
            snap = docker_snapshotter(info)
            want = "/var/lib/containerd" if snap else str(info.get("DockerRootDir") or "/var/lib/docker")
            label = f"{want} ({'containerd image store' if snap else 'docker data root'})"
            image_roots = {label: d for d in disks if d.path == want}  # noqa: B035 - one path
            data_root = str(info.get("DockerRootDir") or "/var/lib/docker")
            other = next((d for d in disks if d.path == data_root), None)
            if snap and other is not None and all(other.device + other.mountpoint != d.device + d.mountpoint
                                                  for d in image_roots.values()):
                # the containers' writable layers and volumes stay under the data root: its own disk
                image_roots[f"{data_root} (docker data root)"] = other
        fix = "move it to NVMe (docker data-root; bind-mount /var/lib/containerd: it does not follow data-root)"
        if state.engine == "podman":
            root = h["podman_root"].text.strip() if _ok(h.get("podman_root")) else ""
            image_roots = {f"{root} (podman graphroot)": d for d in disks if root and d.path == root}
            fix = "move it to NVMe (graphroot in /etc/containers/storage.conf)"
            if not image_roots:
                who = engine_command("podman", state.sudo)
                why = (f"`{who} info` printed no storage graphroot" if not root
                       else f"the graphroot {root} that `{who} info` printed is not on the node")
                add("disk_images", FAIL, f"cannot confirm the disk of the image store: {why}",
                    f"check that `{who} info` runs on the node" + (" (sudo -n: passwordless sudo)" if state.sudo
                                                                    else ""))
        for label, d in image_roots.items():
            if d.free_gib < req.min_image_root_free_gib:
                add("disk_images", FAIL, f"{label} on {d.mountpoint}: {d.free_gib:.0f} GiB free",
                    _on_nvme_fix(d, req) if _on_nvme(d) else fix, free_gib=d.free_gib)
            else:
                add("disk_images", PASS, f"{label} on {d.mountpoint}: {d.free_gib:.0f} GiB free")
    # docker
    if node.runtime == "docker":
        _docker_checks(state, req, add, image=image)
    # clock
    clock = parse_clock(h["clock"].text) if h.get("clock") is not None else {}
    if clock.get("ntp_synced") is False:
        add("clock_sync", WARN, "NTPSynchronized=no", "enable chrony / systemd-timesyncd")
    elif clock.get("ntp_synced"):
        offset = clock.get("chrony_offset_s")
        add("clock_sync", PASS, "NTP synchronized" + (f", chrony offset {offset * 1e3:.2f} ms"
                                                     if offset is not None else ""))
    # rendezvous address on the node
    if multi and _ok(h.get("addr")) and node.address:
        rows = h["addr"].text.splitlines()
        hit = [r for r in rows if re.search(rf"\binet {re.escape(node.address)}/", r)]
        if not hit:
            add("address", FAIL, f"address {node.address} is not assigned on the node",
                "set address to the node's IP on the cluster network")
        elif node.interface and not any(r.split()[1].rstrip(":").split("@")[0] == node.interface for r in hit):
            add("address", FAIL, f"address {node.address} is on {hit[0].split()[1]}, not interface {node.interface}",
                "fix interface / address in the inventory")
        else:
            add("address", PASS, f"{node.address} on {hit[0].split()[1]}")
    return out


def _on_nvme(d: Disk) -> bool:
    """The disk's device is an NVMe namespace (``/dev/nvme0n1p1``): moving to NVMe is no fix."""
    return "nvme" in d.device.rsplit("/", 1)[-1].lower()


def _on_nvme_fix(d: Disk, req: Requirements) -> str:
    return (f"{d.mountpoint} is already on NVMe ({d.device}): free space there (unused images and build "
            f"cache) or give it a larger NVMe (>= {req.min_image_root_free_gib:g} GiB free)")


def _scratch_check(node: Node, req: Requirements, by_path: Mapping[str, Disk], missing: Sequence[str],
                   add: Callable[..., None]) -> None:
    """The inventory's ``scratch`` (the run's node-local data): its disk, whatever disk it is on.
    The floor: the node's ``scratch_min_free_gib``, else the plan's (``min_scratch_free_gib``,
    its basis in the detail), else ``min_disk_free_gib``."""
    basis = ""
    if node.scratch_min_free_gib is not None:
        want = node.scratch_min_free_gib
    elif req.min_scratch_free_gib is not None:
        want = req.min_scratch_free_gib
        basis = f"; floor from the launch plan: {req.scratch_basis}" if req.scratch_basis else ""
    else:
        want = req.min_disk_free_gib
    d = by_path.get(str(node.scratch))
    if d is None:
        if node.scratch in missing:
            add("disk_scratch", FAIL, f"scratch {node.scratch} does not exist", f"mkdir -p {node.scratch} on a "
                "local NVMe (or fix scratch in the inventory)")
        return
    detail = f"scratch {node.scratch} on {d.mountpoint} ({d.fstype} {d.device}) {d.free_gib:.0f} GiB free"
    if d.free_gib < want:
        add("disk_scratch", FAIL, detail + f" < {want:g} GiB needed" + basis,
            (f"free space on {d.mountpoint}" if _on_nvme(d) else "put scratch on a local NVMe")
            + f" (>= {want:g} GiB free; scratch_min_free_gib in the inventory sets the limit)", free_gib=d.free_gib)
    elif d.fstype in ("tmpfs", "overlay"):
        add("disk_scratch", WARN, detail + f"; {d.fstype}" + basis, "put scratch on a local NVMe",
            free_gib=d.free_gib)
    else:
        add("disk_scratch", PASS, detail + (f" (>= {want:g} GiB{basis})" if basis else ""), free_gib=d.free_gib)


def _cuda_checks(state: NodeState, req: Requirements, add: Callable[..., None], *, rdma: bool) -> None:
    node, h = state.node, state.host
    gpus = h.get("gpus")
    if gpus is None or gpus.rc != 0:
        add("gpus", FAIL, f"nvidia-smi failed: {_tail(gpus.text if gpus else 'no output')}",
            "install the NVIDIA driver (>= 580, open kernel module) and reboot")
        return
    try:
        records = node.check_cards(gpus.text)
        hbm = min((r.hbm_gib for r in records if r.hbm_gib), default=0.0)
        add("gpus", PASS, f"{len(records)} x {node.card}, {hbm:.1f} GiB HBM each")
    except (card_tools.CardMismatch, InventoryError, ValueError) as exc:
        add("gpus", FAIL, str(exc), "fix the inventory (card, cards_per_node, hbm_gib) or the node's GPUs")
    versions = driver_versions(h["driver"].text) if h.get("driver") is not None else []
    if versions:
        majors = {driver_major(v) for v in versions}
        if len(set(versions)) > 1:
            add("driver", WARN, f"mixed driver versions {sorted(set(versions))}", "reinstall one driver version")
        elif min(majors) < req.min_driver_major:
            add("driver", FAIL, f"driver {versions[0]} < {req.min_driver_major} (the image needs CUDA 13)",
                f"install NVIDIA driver >= {req.min_driver_major} (open kernel module)", version=versions[0])
        else:
            add("driver", PASS, f"driver {versions[0]}", version=versions[0])
    fabric = parse_fabric(h["fabric"].text) if h.get("fabric") is not None else []
    real = [(s, st) for s, st in fabric if s.upper() != "N/A"]
    fm = (h.get("fabricmanager").text.strip() if h.get("fabricmanager") is not None else "")
    if real:
        bad = [(s, st) for s, st in real if s.lower() != "completed" or (st and st.lower() != "success")]
        if bad:
            add("nvlink_fabric", FAIL, f"{len(bad)}/{len(real)} GPUs fabric state {bad[0][0]}/{bad[0][1]} "
                f"(fabric manager: {fm or '?'})",
                "start nvidia-fabricmanager (and NVLSM on Blackwell HGX), versions matching the driver; "
                "CUDA init fails or hangs until the fabric is Completed")
        else:
            add("nvlink_fabric", PASS, f"{len(real)} GPUs fabric Completed/Success (fabric manager: {fm or '?'})")
    topo = parse_topo(h["topo"].text) if _ok(h.get("topo")) else None
    if topo and topo.gpus:
        pairs = [(a, b, topo.link.get((a, b), "?")) for a in topo.gpus for b in topo.gpus if a < b]
        bad = [(a, b, v) for a, b, v in pairs if not v.startswith("NV")]
        kinds = sorted({v for _, _, v in pairs if v.startswith("NV")})
        if not pairs:  # one GPU: nothing to connect (the detail was "1 GPUs, all pairs " before)
            add("nvlink", SKIP, "1 GPU: no GPU pair to connect")
        elif bad:
            add("nvlink", FAIL, f"{len(bad)} GPU pairs without NVLink, e.g. {bad[0][0]}-{bad[0][1]} {bad[0][2]}",
                "check NVLink / NVSwitch health (nvidia-smi nvlink -s, fabric manager)")
        else:
            add("nvlink", PASS, f"{len(topo.gpus)} GPUs, all pairs {'/'.join(kinds)}")
        compute_names = {p.ca for p in state.compute}
        nics = [n for n in topo.nics if not compute_names or topo.nic_names.get(n, n) in compute_names]
        if rdma and nics:
            far = []
            for g in topo.gpus:
                best = min((TOPO_RANK.get(topo.link.get((g, n), "SYS"), 4) for n in nics), default=4)
                if best >= TOPO_RANK["NODE"]:
                    far.append(g)
            if far:
                add("gpu_nic_affinity", WARN, f"{len(far)} GPUs have no NIC on their PCIe switch / host bridge "
                    f"({', '.join(far[:4])}): GPUDirect RDMA crosses the CPU",
                    "use a rail-aligned topology (one NIC per GPU under the same PCIe switch)")
            else:
                add("gpu_nic_affinity", PASS, f"every GPU has a NIC at PIX/PXB/PHB ({len(nics)} NICs)")
    peer = h.get("peermem")
    if rdma and peer is not None and peer.rc == 0:
        text = peer.text
        kernel = text.split()[0] if text.split() else "?"
        loaded = "not loaded" not in text
        m = re.match(r"(\d+)\.(\d+)", kernel)
        dmabuf = bool(m and (int(m.group(1)), int(m.group(2))) >= (5, 12))
        if loaded or dmabuf:
            add("gpudirect", PASS, ("nvidia_peermem loaded" if loaded else "") + (", " if loaded and dmabuf else "")
                + (f"kernel {kernel} (DMA-BUF)" if dmabuf else ""))
        else:
            add("gpudirect", WARN, f"kernel {kernel} < 5.12 and nvidia_peermem not loaded: no GPUDirect RDMA",
                "modprobe nvidia_peermem, or a kernel >= 5.12 with the open driver (DMA-BUF)")


def ib_checks(state: NodeState, req: Requirements, *, multi: bool) -> list[Check]:
    """The HCAs NCCL will use on the node (``state.ports``: from the host, else the container)."""
    out: list[Check] = []

    def add(check: str, status: str, detail: str, fix: str = "", **data: Any) -> None:
        out.append(Check(state.name, check, status, detail + (" (read in the container)" if state.ports_from_container
                                                              else ""), fix, data))

    _ib_checks(state, req, add, rdma=multi and state.node.fabric in RDMA_FABRICS)
    return out


def _ib_checks(state: NodeState, req: Requirements, add: Callable[..., None], *, rdma: bool) -> None:
    node = state.node
    if not rdma and node.fabric not in RDMA_FABRICS:
        return
    ports = state.ports
    if not ports:
        add("ib_ports", FAIL if rdma else WARN, "no IB/RoCE port found (ibstat / ibv_devinfo on the host and "
            "in the container)", "install the RDMA stack and check the HCAs (ibstat)")
        return
    compute, missing, how = compute_ports(node, ports)
    state.compute = compute
    if missing:
        add("ib_hca", FAIL, f"NCCL_IB_HCA names {missing}, which no port matches",
            f"set NCCL_IB_HCA to HCAs of the node: {sorted({p.ca for p in ports})}")
    if not compute:
        layers = sorted({p.link_layer for p in ports})
        add("ib_ports", FAIL, f"no HCA selected by {how} (ports: {len(ports)}, link layers {layers})",
            f"fabric {node.fabric} but the HCAs are {layers}: fix fabric or NCCL_IB_HCA")
        return
    down = [f"{p.ca}:{p.port} {p.state}" for p in compute if not p.active]
    active = [p for p in compute if p.active]
    rates = sorted({p.rate_gbps for p in active if p.rate_gbps})
    detail = (f"{len(active)}/{len(compute)} active ({how})" + (f", rate {'/'.join(f'{r:g}' for r in rates)} Gb/s"
                                                                if rates else ""))
    if down:
        add("ib_ports", FAIL if (rdma and not active) or node.env.get("NCCL_IB_HCA") else WARN,
            detail + f"; down: {', '.join(down[:8])}",
            "bring the ports up (cable, switch port, subnet manager for IB: opensm / UFM) or drop them from "
            "NCCL_IB_HCA")
    elif len(active) < node.cards_per_node and node.device_family == "cuda":
        add("ib_ports", WARN, detail + f": fewer HCAs than {node.cards_per_node} GPUs (GPUs share NICs)",
            "check that every compute HCA is on the fabric")
    elif len(rates) > 1:
        add("ib_ports", WARN, detail + ": mixed link rates (a frontend / storage NIC among them?)",
            "check cables / switch port speeds; set NCCL_IB_HCA to the compute HCAs only")
    elif not node.env.get("NCCL_IB_HCA") and len(active) > node.cards_per_node and node.device_family == "cuda":
        add("ib_ports", WARN, detail + f": more HCAs than {node.cards_per_node} GPUs and no NCCL_IB_HCA, NCCL "
            f"also uses {', '.join(p.ca for p in active[node.cards_per_node:])}",
            "set env NCCL_IB_HCA to the compute HCAs (e.g. =mlx5_0,...,mlx5_7)")
    else:
        add("ib_ports", PASS, detail, hca_gbps=state.hca_gbps)
    mtus = sorted({p.active_mtu for p in active if p.active_mtu})
    if mtus and mtus[0] < req.min_mtu:
        add("ib_mtu", WARN, f"active MTU {mtus[0]} < {req.min_mtu}",
            "raise the MTU (IB: subnet manager MTU 4096; RoCE: interface MTU 9000)")
    if node.fabric == "roce" and active:
        want = node.env.get("NCCL_IB_GID_INDEX")
        found = {p.ca: roce_v2_index(state.gids, p.ca) for p in active}
        if not state.gids:
            add("gid", WARN, "no GID table read from /sys/class/infiniband", "check the RoCE GIDs (show_gids)")
        elif want is not None:
            bad = [ca for ca in found if not any(g.dev == ca and g.index == int(want) and "v2" in g.type.lower()
                                                 and g.ipv4 for g in state.gids)]
            if bad:
                add("gid", FAIL, f"NCCL_IB_GID_INDEX={want} is not a RoCE v2 IPv4 GID on {bad[:4]}",
                    f"set NCCL_IB_GID_INDEX to {sorted({v for v in found.values() if v is not None})}")
            else:
                add("gid", PASS, f"GID index {want} is RoCE v2 IPv4 on {len(found)} HCAs")
        else:
            idx = sorted({v for v in found.values() if v is not None})
            none = [ca for ca, v in found.items() if v is None]
            if none:
                add("gid", FAIL, f"no RoCE v2 IPv4 GID on {none[:4]}",
                    "assign an IPv4 address to the RoCE interfaces")
            else:
                add("gid", WARN if len(idx) == 1 else FAIL, f"RoCE v2 IPv4 GID index {idx}",
                    f"set env NCCL_IB_GID_INDEX: {idx[0]}" if len(idx) == 1
                    else "make the GID index the same on every HCA")


def _docker_checks(state: NodeState, req: Requirements, add: Callable[..., None], *, image: str | None) -> None:
    sec = state.host.get("docker")
    if sec is None:
        return
    if sec.rc != 0:
        text = sec.text.lower()
        if "permission denied" in text:
            add("docker", FAIL, "the SSH user cannot reach the docker daemon (permission denied)",
                "usermod -aG docker <user> (and log in again)")
        elif "not found" in text:
            add("docker", FAIL, "docker is not installed", "install Docker Engine and nvidia-container-toolkit")
        else:
            add("docker", FAIL, f"docker info failed: {_tail(sec.text)}", "start dockerd")
        return
    info = parse_docker_info(sec.text) or {}
    version = str(info.get("ServerVersion", "?"))
    driver = str(info.get("Driver", "?"))
    snap = docker_snapshotter(info)
    runtimes = sorted((info.get("Runtimes") or {}).keys())
    detail = (f"Docker {version}, storage {driver}" + (" (containerd image store)" if snap else "")
              + f", root {info.get('DockerRootDir', '?')}, runtimes {runtimes}")
    img = image or state.node.image or ""
    bad = any(d in img for d in OVERLAY_UNSAFE_DIGESTS)
    if driver in OVERLAY_DRIVERS and bad:
        add("docker", FAIL, detail + f": the image cannot unpack on {driver}",
            _overlay_fix(img))
    elif driver in OVERLAY_DRIVERS:
        add("docker", PASS, detail + ": overlay storage refuses images with a same-layer whiteout "
            "('not a directory' on pull); the pull check below confirms the image")
    else:
        add("docker", PASS, detail)


def container_checks(state: NodeState, req: Requirements, *, multi: bool) -> list[Check]:
    node, c = state.node, state.container
    rdma = multi and node.fabric in RDMA_FABRICS
    out: list[Check] = []

    def add(check: str, status: str, detail: str, fix: str = "", **data: Any) -> None:
        out.append(Check(node.name, check, status, detail, fix, data))

    lock = memlock_unlimited(c["memlock"].text) if _ok(c.get("memlock")) else None
    if lock is not None:
        if lock:
            add("memlock_container", PASS, "unlimited")
        else:
            add("memlock_container", FAIL if rdma else WARN,
                f"ulimit -l {c['memlock'].text.strip()} KiB in the container: NCCL cannot register IB memory",
                "docker_args: --ulimit memlock=-1:-1 (--privileged does not lift it)")
    if rdma or node.fabric in RDMA_FABRICS:
        entries = c["devib"].text.split() if _ok(c.get("devib")) else []
        if any(e.startswith("uverbs") for e in entries):
            add("dev_infiniband_container", PASS, f"{sum(e.startswith('uverbs') for e in entries)} uverbs devices")
        else:
            add("dev_infiniband_container", FAIL if rdma else WARN,
                "no /dev/infiniband in the container: NCCL falls back to TCP sockets",
                "docker_args: --device /dev/infiniband")
    if node.device_family == "cuda":
        gpus = c.get("gpus")
        count = len([ln for ln in (gpus.text if gpus else "").splitlines() if ln.startswith("GPU ")])
        if not _ok(gpus) or count != node.cards_per_node:
            add("gpus_container", FAIL, f"{count} GPUs visible in the container: {_tail(gpus.text if gpus else '')[:200]}",
                "docker_args: --gpus all (nvidia-container-toolkit)")
        else:
            add("gpus_container", PASS, f"{count} GPUs")
        torch = c.get("torch")
        if torch is not None:
            m = re.search(r"torch (\S+) cuda (\S+) available (\S+) devices (\d+) nccl (\S+)", torch.text)
            if m and m.group(3) == "True" and int(m.group(4)) == node.cards_per_node:
                add("torch_cuda", PASS, f"torch {m.group(1)}, CUDA {m.group(2)}, NCCL {m.group(5)}, "
                    f"{m.group(4)} devices")
            else:
                add("torch_cuda", FAIL, f"torch cannot use the GPUs: {_tail(torch.text, 240)}",
                    "a driver older than the image's CUDA (driver >= 580 for CUDA 13) or missing --gpus")
    tools = state.tools
    if rdma and not tools.get("ib_write_bw"):
        add("tools", WARN, "no ib_write_bw in the image: the IB bandwidth check is skipped",
            "install perftest in the image")
    return out


# ------------------------------------------------------------- the executor
NO_IMAGE = "no trainer image resolved"
NO_IMAGE_FIX = ("pass --image with the trainer image (yeto run up passes the image the trainer's launch "
                "resolves); an inventory image: / images: stands in for it only when it names that same image")


def container_job(node: Node, *, image: str | None, inner: str, env: Mapping[str, str], tag: str,
                  timeout_s: float, files: Mapping[str, str] | None = None) -> str:
    """Bash for one node: write ``files`` to a temp dir and run ``inner`` there, in the
    trainer image with the node's ``docker_args`` (docker nodes) or on the host (rootfs).
    ``$YETO_PF_DIR`` names the dir inside the job; the job ends after ``timeout_s``."""
    lines = ["set -u", "d=$(mktemp -d \"${TMPDIR:-/tmp}/yeto-preflight.XXXXXX\")"]
    name = re.sub(r"[^A-Za-z0-9_.-]", "-", f"yeto-preflight-{tag}-{node.name}")
    if node.runtime == "docker":
        lines.append(f"trap 'docker rm -f {name} >/dev/null 2>&1; rm -rf \"$d\"' EXIT")
    else:
        lines.append("trap 'rm -rf \"$d\"' EXIT")
    for fname, content in (files or {}).items():
        if _DELIM in content:
            raise ValueError(f"{fname} contains the heredoc delimiter")
        lines.append(f"cat > \"$d/{fname}\" <<'{_DELIM}'\n{content.rstrip()}\n{_DELIM}")
    t = int(timeout_s)
    if node.runtime == "docker":
        # --pull never: the pull check fetched the image; a missing one fails here at once
        argv = ["docker", "run", "--rm", "--pull", "never", "--name", name, "--network", "host", "--ipc", "host",
                *node.docker_args]
        for k, v in sorted({**env, "YETO_PF_DIR": CONTAINER_DIR}.items()):
            argv += ["-e", f"{k}={v}"]
        lines.append(f"docker rm -f {name} >/dev/null 2>&1 || true")
        lines.append(f"{shlex.join(argv)} -v \"$d:{CONTAINER_DIR}\" -w {CONTAINER_DIR} "
                     f"{shlex.quote(str(image or node.image))} timeout -k 10 {t} bash -c {shlex.quote(inner)}")
    else:
        lines.append("export YETO_PF_DIR=\"$d\"")
        lines += [f"export {k}={shlex.quote(str(v))}" for k, v in sorted(env.items())]
        lines.append(f"cd \"$d\" && timeout -k 10 {t} bash -c {shlex.quote(inner)}")
    return "\n".join(lines) + "\n"


def bench_source() -> str:
    """The benchmark script (:mod:`.bench`), shipped to the nodes as ``BENCH_FILE``."""
    return Path(__file__).with_name("bench.py").read_text()


PY = "PY=$(command -v python3 || command -v python); "


@dataclass
class Report:
    checks: list[Check]
    out_dir: Path | None = None

    @property
    def counts(self) -> dict[str, int]:
        out = {PASS: 0, WARN: 0, FAIL: 0, SKIP: 0}
        for c in self.checks:
            out[c.status] += 1
        return out

    @property
    def ok(self) -> bool:
        return not any(c.status == FAIL for c in self.checks)

    def table(self) -> str:
        rows = [("SCOPE", "CHECK", "STATUS", "DETAIL")] + [(c.scope, c.name, c.status, c.detail)
                                                          for c in self.checks]
        w = [max(len(r[i]) for r in rows) for i in range(3)]
        lines = [f"{r[0]:<{w[0]}}  {r[1]:<{w[1]}}  {r[2]:<{w[2]}}  {r[3]}" for r in rows]
        lines.insert(1, "-" * min(160, sum(w) + 6 + 40))
        fixes = [c for c in sorted(self.checks, key=lambda c: _ORDER[c.status]) if c.status in (FAIL, WARN) and c.fix]
        if fixes:
            lines += ["", "FIXES"]
            lines += [f"[{c.status}] {c.scope} {c.name}: {c.fix}" for c in fixes]
        n = self.counts
        verdict = FAIL if not self.ok else (WARN if n[WARN] else PASS)
        lines += ["", f"RESULT: {verdict} ({n[PASS]} pass, {n[WARN]} warn, {n[FAIL]} fail, {n[SKIP]} skip)"]
        return "\n".join(lines) + "\n"

    def to_json(self) -> dict[str, Any]:
        return {"ok": self.ok, "counts": self.counts, "checks": [asdict(c) for c in self.checks]}


@dataclass(frozen=True)
class Steps:
    pull: bool = True
    container: bool = True
    ports: bool = True
    ib: bool = True
    nccl: bool = True
    ib_pairs: str = "all"  # all | ring
    ib_seconds: int = 3
    nccl_sizes: str = "16M,128M,1G"
    nccl_iters: int = 20
    nccl_all: bool = True  # also run the collectives on every node at once
    # the node pairs of the NCCL collectives: disjoint (0,1), (2,3), ...; or every pair,
    # in rounds of disjoint pairs (``yeto cluster probe``: the transport of each pair)
    nccl_pairs: str = "disjoint"  # disjoint | all
    master_port: int = 29611
    ib_port: int = 18515


class ClusterPreflight:
    """Runs every check over ``ops`` (an :class:`SshOps`; tests pass a fake)."""

    def __init__(self, nodes: Sequence[Node], *, image: str | None = None, ops: SshOps | None = None,
                 req: Requirements | None = None, steps: Steps | None = None, out_dir: Path | None = None,
                 log: Callable[[str], None] = lambda m: print(m, file=sys.stderr, flush=True),
                 clock: Callable[[], float] = time.time, max_parallel: int = 32,
                 inventory: Sequence[Node] | None = None, engine: str = "docker", sudo: bool = False,
                 by_engine: bool = False, ray_cpus: Any = None) -> None:
        """``engine``: the container engine whose image root the host probe checks and
        that :meth:`pull` pulls with (``docker``, the trainer's; ``podman`` for
        ``yeto image adopt`` on podman nodes); ``sudo``: it runs as ``sudo -n <engine>``
        (an ssh sampler pool's ``container.sudo``: the rootful store); ``by_engine``: the
        nodes were chosen by their container engine (``yeto image adopt``): every one is
        pulled and has its engine's image root checked, whatever its ``runtime`` (default:
        the preflight's rule, the nodes of ``runtime: docker``)."""
        self.nodes = list(nodes)
        # ray_cpu_check.RayCpuNeed of the island the launch starts on these nodes (None: not
        # checked): a FAIL when their vCPUs sum below it, no line when they fit
        self.ray_cpus = ray_cpus
        self.engine = engine
        self.sudo = bool(sudo)
        self.by_engine = bool(by_engine)
        self.inventory = list(inventory) if inventory is not None else None  # decides "grouped"
        # nodes, or node pairs, at once. At least 2: the two ends of a pair (ib_write_bw
        # server and client, the two NCCL ranks) must run together, or the server waits
        # alone and the pair FAILs falsely. The all-node NCCL round (nccl_all) needs every
        # node at once, so it holds only with max_parallel >= the node count (the default
        # 32; ``yeto cluster probe`` runs nccl_all=False).
        self.max_parallel = max(2, int(max_parallel))
        self.image = image
        self.ops = ops or SshOps()
        self.req = req or Requirements()
        self.steps = steps or Steps()
        self.out_dir = Path(out_dir) if out_dir else None
        self.log = log
        self.clock = clock
        self.multi = len(self.nodes) > 1
        self.states = [NodeState(n, engine=engine, sudo=self.sudo, by_engine=self.by_engine) for n in self.nodes]

    # -- helpers
    def _raw(self, step: str, name: str, text: str) -> None:
        if self.out_dir is None:
            return
        path = self.out_dir / "raw" / step / f"{name}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text or "")

    def _run(self, node: Node, script: str, timeout: float, step: str) -> tuple[int, str]:
        try:
            done = self.ops.run(node, script, timeout=timeout)
            text = (done.stdout or "") + (("\n" + done.stderr) if getattr(done, "stderr", "") else "")
            rc = done.returncode
        except Exception as exc:  # noqa: BLE001 - a timeout or a dead ssh is a finding, not a crash
            rc, text = 255, f"{type(exc).__name__}: {exc}"
        self._raw(step, node.name, text)
        return rc, text

    def _image_of(self, state: NodeState) -> str:
        """The image a docker node pulls and runs: ``image``, else the node's own ("" for
        none: the pull and the container probe FAIL, nothing named "None" is pulled)."""
        image = self.image or state.node.image
        return str(image).strip() if image else ""

    def _parallel(self, fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
        if not items:
            return []
        with ThreadPoolExecutor(max_workers=max(1, min(self.max_parallel, len(items)))) as pool:
            return list(pool.map(fn, items))

    def _env(self, node: Node, n: int, **extra: str) -> dict[str, str]:
        return {**island_comm_env(node.device_family, node.fabric, node.interface, num_nodes=n), **node.env,
                **extra}

    # -- steps
    def run(self) -> Report:
        checks = inventory_checks(self.nodes, self.image, inventory=self.inventory)
        checks += self._reach()
        live = [s for s in self.states if s.reachable]
        checks += self._host(live)
        checks += self._ray_cpus(live)
        if self.steps.pull and any(s.node.runtime == "docker" for s in live):
            checks += self._pull(live)
        if self.steps.container:
            checks += self._container([s for s in live if s.pulled])
        for state in live:
            checks += ib_checks(state, self.req, multi=self.multi)
        checks += self._cluster(live)
        ready = [s for s in live if (s.container_ok or (s.node.runtime != "docker" and self.steps.container))
                 and _dialable(s.node)]  # a node without a rendezvous address failed the inventory check
        if self.multi and self.steps.container:
            if self.steps.ports:
                checks += self._ports(ready)
            if self.steps.ib and rdma_island(self.nodes):
                checks += self._ib(ready)
            if self.steps.nccl and self.nodes[0].device_family == "cuda":
                checks += self._nccl(ready)
        report = Report(checks, self.out_dir)
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / "preflight.json").write_text(json.dumps(report.to_json(), indent=2) + "\n")
            (self.out_dir / "preflight.txt").write_text(report.table())
        return report

    def _ray_cpus(self, live: Sequence[NodeState]) -> list[Check]:
        """The FAIL of a Miles island whose Ray CPU need exceeds the nodes' vCPUs
        (:mod:`yeto.launch.ray_cpu_check`); nothing when it fits or is not checked."""
        if self.ray_cpus is None or not live:
            return []
        from ..ray_cpu_check import CHECK_NAME, check_nodes

        found = check_nodes(self.ray_cpus, [s.node for s in live],
                            lambda node, script: self._run(node, script, 60.0, CHECK_NAME))
        if found is None:
            return []
        detail, fix = found
        return [Check("cluster", CHECK_NAME, FAIL, detail, fix, {"need": self.ray_cpus.total})]

    def pull(self, *, blocking: Sequence[str] = ("ssh", "host_probe", "disk_images")) -> tuple[list[Check], bool]:
        """``(checks, pulled)``: ssh and the host probes on every node, then, when no node
        failed a ``blocking`` check (an unreachable node, an image root without room for
        the image), the image pull on every docker node (``yeto image adopt``'s pre-pull).
        ``pulled`` is False when the pull was not run or a node's pull failed."""
        checks = self.hosts()
        if any(c.status == FAIL and c.name in blocking for c in checks):
            return checks, False
        checks += self._pull([s for s in self.states if s.reachable])
        return checks, all(c.status != FAIL for c in checks if c.name == "image_pull")

    def hosts(self) -> list[Check]:
        """ssh and the host probes on every node (the disk, docker and card checks of the
        host): what ``yeto image adopt`` asks of its probe node before the image runs there."""
        checks = self._reach()
        return checks + self._host([s for s in self.states if s.reachable])

    def _reach(self) -> list[Check]:
        self.log(f"[preflight] ssh + clock on {len(self.states)} node(s)")

        def one(state: NodeState) -> Check:
            t0 = self.clock()
            rc, text = self._run(state.node, "date +%s.%N", 60.0, "ssh")
            t1 = self.clock()
            if rc != 0:
                return Check(state.name, "ssh", FAIL, f"ssh {state.node.host} failed (rc {rc}): {_tail(text, 200)}",
                             "key login with BatchMode (ssh-copy-id), known_hosts written, proxy_jump if needed")
            state.reachable = True
            try:
                remote = float(text.split()[0])
            except (ValueError, IndexError):
                return Check(state.name, "ssh", PASS, f"reachable ({t1 - t0:.2f} s)")
            # the remote clock was read between t0 and t1: the skew is known to +-(t1 - t0) / 2
            skew, slack = remote - (t0 + t1) / 2, (t1 - t0) / 2
            beyond = abs(skew) - slack
            if beyond > self.req.fail_clock_skew_s:
                return Check(state.name, "ssh", FAIL, f"reachable; clock {skew:+.1f} s off the head",
                             "sync the clock (chrony); object-store request signatures and timeouts break",
                             {"skew_s": skew})
            if beyond > self.req.warn_clock_skew_s:
                return Check(state.name, "ssh", WARN, f"reachable; clock {skew:+.2f} s off the head (+-{slack:.2f})",
                             "sync the clock (chrony)", {"skew_s": skew})
            return Check(state.name, "ssh", PASS, f"reachable ({t1 - t0:.2f} s), clock {skew:+.2f} s +-{slack:.2f}",
                         data={"skew_s": skew})

        return self._parallel(one, self.states)

    def _host(self, live: Sequence[NodeState]) -> list[Check]:
        self.log(f"[preflight] host probes on {len(live)} node(s)")

        def one(state: NodeState) -> list[Check]:
            _, text = self._run(state.node, probe_script(host_sections(state.node, engine=state.engine,
                                                                       sudo=state.sudo)), 300.0, "host")
            state.host = parse_sections(text)
            if not state.host:
                return [Check(state.name, "host_probe", FAIL, f"the host probe printed nothing: {_tail(text, 200)}",
                              "check that bash runs on the node")]
            state.ports = ports_of(state.host)
            state.compute = compute_ports(state.node, state.ports)[0]
            state.gids = parse_gids(state.host["gids"].text) if state.host.get("gids") else []
            return host_checks(state, self.req, multi=self.multi, image=self.image)

        return [c for cs in self._parallel(one, live) for c in cs]

    def _pull(self, live: Sequence[NodeState]) -> list[Check]:
        engine, command = self.engine, engine_command(self.engine, self.sudo)
        # docker: the nodes that run docker (the trainer's); another engine: every node it was asked for
        docker = ([s for s in live if s.node.runtime == "docker"] if engine == "docker" and not self.by_engine
                  else list(live))
        self.log(f"[preflight] {command} pull on {len(docker)} node(s)")

        def one(state: NodeState) -> Check:
            image = self._image_of(state)
            if not image:
                state.pulled = False
                return Check(state.name, "image_pull", FAIL, NO_IMAGE, NO_IMAGE_FIX)
            t0 = self.clock()
            rc, text = self._run(state.node, f"{command} pull -q {shlex.quote(image)}", 3600.0, "pull")
            if rc == 0:
                return Check(state.name, "image_pull", PASS, f"{image[:90]} ({self.clock() - t0:.0f} s)")
            state.pulled = False
            fix = "check registry access (ghcr.io), credentials and disk space"
            if "not a directory" in text:
                fix = ("the image has a layer that whites out a path and writes it again: rebuild it with "
                       "docker/miles-ports/make_layer.py")
            elif "no space left" in text.lower():
                fix = "free the docker data root / /var/lib/containerd (put them on NVMe)"
            return Check(state.name, "image_pull", FAIL, f"{command} pull failed (rc {rc}): {_tail(text, 240)}", fix)

        return self._parallel(one, docker)

    def _container(self, live: Sequence[NodeState]) -> list[Check]:
        docker = [s for s in live if s.node.runtime == "docker"]
        self.log(f"[preflight] container probes on {len(docker)} node(s)")

        def one(state: NodeState) -> list[Check]:
            if not self._image_of(state):
                return [Check(state.name, "container", FAIL, NO_IMAGE, NO_IMAGE_FIX)]
            job = container_job(state.node, image=self.image, inner=probe_script(CONTAINER_SECTIONS),
                                env=self._env(state.node, len(self.nodes)), tag="probe", timeout_s=240)
            rc, text = self._run(state.node, job, 600.0, "container")
            state.container = parse_sections(text)
            if not state.container:
                fix = "check docker_args, the image and nvidia-container-toolkit"
                if "No such image" in text or "pull access denied" in text:
                    fix = "the image is not on the node: run without --no-pull"
                return [Check(state.name, "container", FAIL, f"the trainer image did not start (rc {rc}): "
                              f"{_tail(text, 300)}", fix)]
            state.container_ok = True
            if _ok(state.container.get("tools")):
                for line in state.container["tools"].text.splitlines():
                    k, _, v = line.partition("=")
                    state.tools[k.strip()] = v.strip()
            if not state.ports:  # no ibstat / ibv_devinfo on the host: the image has them
                state.ports = ports_of(state.container)
                state.ports_from_container = bool(state.ports)
                state.compute = compute_ports(state.node, state.ports)[0]
            return container_checks(state, self.req, multi=self.multi)

        return [c for cs in self._parallel(one, docker) for c in cs]

    def _cluster(self, live: Sequence[NodeState]) -> list[Check]:
        out: list[Check] = []
        drivers = {}
        for s in live:
            v = driver_versions(s.host["driver"].text) if s.host.get("driver") else []
            if v:
                drivers[s.name] = v[0]
        if len(set(drivers.values())) > 1:
            out.append(Check("cluster", "driver", WARN, f"driver versions differ: {drivers}",
                             "install one driver version on every node"))
        fws = {s.name: sorted({p.firmware for p in s.compute if p.firmware}) for s in live if s.compute}
        if len({tuple(v) for v in fws.values()}) > 1:
            out.append(Check("cluster", "hca_firmware", WARN, f"HCA firmware differs: {fws}",
                             "flash one firmware version (mlxfwmanager)"))
        return out

    def _ports(self, ready: Sequence[NodeState]) -> list[Check]:
        if len(ready) < 2:
            return [Check("cluster", "tcp_ports", SKIP, "fewer than two nodes can run the container")]
        ports = ",".join(str(p) for p in self.req.ports)
        addresses = {s.name: rendezvous_address(s.node) for s in ready}
        self.log(f"[preflight] TCP ports {ports} between {len(ready)} node(s)")
        files = {BENCH_FILE: bench_source()}

        def one(state: NodeState) -> tuple[NodeState, int, str]:
            peers = ",".join(a for n, a in addresses.items() if n != state.name)
            inner = (PY + f"$PY \"$YETO_PF_DIR/{BENCH_FILE}\" ports --ports {ports} --peers {peers} "
                     f"--me {shlex.quote(state.name)} --wait 10 --hold 30 --dial-timeout 3")
            job = container_job(state.node, image=self.image, inner=inner, env={}, tag="ports", timeout_s=120,
                                files=files)
            rc, text = self._run(state.node, job, 300.0, "ports")
            return state, rc, text

        results = self._parallel(one, ready)
        by_addr = {a: n for n, a in addresses.items()}
        out: list[Check] = []
        bad: list[str] = []
        listen: dict[str, dict[str, str]] = {}
        for state, rc, text in results:
            recs = [r for r in bench_records(text) if r.get("mode") == "ports"]
            if not recs:
                out.append(Check(state.name, "tcp_ports", FAIL, f"the port probe did not run (rc {rc}): "
                                 f"{_tail(text, 200)}", "check that python3 runs in the image"))
                continue
            rec = recs[-1]
            listen[state.name] = rec.get("listen", {})
            busy = [p for p, v in rec.get("listen", {}).items() if str(v).startswith("busy")]
            if busy:
                out.append(Check(state.name, "tcp_ports", WARN, f"ports {busy} already in use on the node",
                                 "stop leftover ray / trainers (ray stop; docker ps) before the launch"))
            for addr, dials in (rec.get("dial") or {}).items():
                for port, result in dials.items():
                    if result != "ok":
                        bad.append(f"{state.name}->{by_addr.get(addr, addr)}:{port} {result}")
        if bad:
            out.append(Check("cluster", "tcp_ports", FAIL, f"{len(bad)} blocked: {', '.join(bad[:8])}",
                             "open all TCP ports between the nodes on the cluster network (Ray, NCCL bootstrap, "
                             "torch rendezvous use random ports)", data={"blocked": bad}))
        elif len(listen) == len(ready):
            out.append(Check("cluster", "tcp_ports", PASS,
                             f"ports {ports} open between all {len(ready)} nodes"))
        return out

    def _ib(self, ready: Sequence[NodeState]) -> list[Check]:
        # only nodes that declare an RDMA fabric (ib / roce): a tcp node is not measured, even with
        # an active HCA (yeto cluster probe groups ib / roce nodes only, and plans the pairs so)
        usable = [s for s in ready if s.node.fabric in RDMA_FABRICS and s.compute and any(p.active for p in s.compute)
                  and (s.node.runtime != "docker" or s.tools.get("ib_write_bw"))]
        if len(usable) < 2:
            return [Check("cluster", "ib_write_bw", SKIP, "fewer than two nodes with active HCAs and ib_write_bw"
                          + ("" if all(s.node.fabric in RDMA_FABRICS for s in ready)
                             else " (nodes that declare no RDMA fabric, ib / roce, are not measured)"))]
        rounds = round_robin(len(usable)) if self.steps.ib_pairs == "all" else (
            [[(i, (i + 1) % len(usable))] for i in range(len(usable))] if len(usable) > 2 else [[(0, 1)]])
        self.log(f"[preflight] ib_write_bw: {sum(len(r) for r in rounds)} pair(s) in {len(rounds)} round(s)")
        out: list[Check] = []
        for pairs in rounds:
            out += [c for cs in self._parallel(lambda p: self._ib_pair(usable[p[0]], usable[p[1]]), pairs)
                    for c in cs]
        return out

    def _ib_cmd(self, state: NodeState, rails: Sequence[IbPort], server: str | None) -> str:
        parts = []
        for i, p in enumerate(rails):
            gid = ""
            if state.node.fabric == "roce":
                idx = state.node.env.get("NCCL_IB_GID_INDEX")
                idx = idx if idx is not None else roce_v2_index(state.gids, p.ca)
                gid = f" -x {idx}" if idx is not None else ""
            cmd = (f"ib_write_bw -d {p.ca} -i {p.port} -p {self.steps.ib_port + i} -D {self.steps.ib_seconds} "
                   f"-s 1048576 -q 4 -F --report_gbits{gid}")
            if server:  # the client retries while the server's container starts
                parts.append(f"( for _ in $(seq 15); do {cmd} {server} > /tmp/yeto-ib-{i}.log 2>&1 && break; "
                             f"sleep 2; done ) &")
            else:
                parts.append(f"{cmd} > /tmp/yeto-ib-{i}.log 2>&1 &")
        body = ("sleep 3\n" if server else "") + "\n".join(parts) + "\nwait\n"
        body += "".join(f"echo '{IB_MARK} {i} {p.ca}'; cat /tmp/yeto-ib-{i}.log\n" for i, p in enumerate(rails))
        return body

    def _ib_pair(self, a: NodeState, b: NodeState) -> list[Check]:
        rails = min(len([p for p in a.compute if p.active]), len([p for p in b.compute if p.active]))
        ra = [p for p in a.compute if p.active][:rails]
        rb = [p for p in b.compute if p.active][:rails]
        scope = f"{a.name}<->{b.name}"
        t = self.steps.ib_seconds + 60
        jobs = [(a, container_job(a.node, image=self.image, inner=self._ib_cmd(a, ra, None), env={},
                                  tag=f"ibs-{b.name}", timeout_s=t)),
                (b, container_job(b.node, image=self.image, inner=self._ib_cmd(b, rb, rendezvous_address(a.node)),
                                  env={}, tag=f"ibc-{a.name}", timeout_s=t))]
        results = self._parallel(lambda j: self._run(j[0].node, j[1], t + 120, f"ib/{scope}"), jobs)
        client_text = results[1][1]
        blocks = ib_blocks(client_text)
        values, errors = [], []
        for i in range(rails):
            gbps, err = parse_ib_write_bw(blocks.get(i, ""))
            if gbps is None:
                errors.append(f"{ra[i].ca}->{rb[i].ca}: {err or 'no result'}")
            values.append(gbps)
        link = [min(x.rate_gbps or 0, y.rate_gbps or 0) for x, y in zip(ra, rb)]
        got = [v for v in values if v is not None]
        detail_rails = ", ".join(f"{ra[i].ca}:{(values[i] or 0) / 8:.1f}" for i in range(rails))
        total = sum(got) / 8
        data = {"rails_gbps": values, "link_gbps": link, "total_GBps": total}
        if errors:
            return [Check(scope, "ib_write_bw", FAIL, f"{len(errors)}/{rails} rails failed: {errors[0]}",
                          "check the HCA ports, GID index (RoCE), the subnet / VLAN and that the peer is reachable",
                          data)]
        fr = [v / lk for v, lk in zip(values, link) if lk]
        worst = min(fr) if fr else None
        detail = f"{rails} rails, {total:.1f} GB/s total; GB/s per rail: {detail_rails}"
        if worst is None:
            return [Check(scope, "ib_write_bw", PASS, detail + " (link rate unknown)", data=data)]
        status = PASS if worst >= self.req.ib_pass_fraction else (WARN if worst >= self.req.ib_fail_fraction else FAIL)
        return [Check(scope, "ib_write_bw", status, detail + f"; worst rail {worst:.0%} of link",
                      "" if status == PASS else "check that rail: cable, switch port, PCIe width (lspci -vv), "
                      "congestion control / PFC (RoCE)", data)]

    def _nccl(self, ready: Sequence[NodeState]) -> list[Check]:
        if len(ready) < 2:
            return [Check("cluster", "nccl", SKIP, "fewer than two nodes can run the container")]
        rounds = round_robin(len(ready)) if self.steps.nccl_pairs == "all" else disjoint_pairs(len(ready))
        groups: list[list[list[NodeState]]] = [[[ready[i], ready[j]] for i, j in r] for r in rounds]
        if self.steps.nccl_all and len(ready) > 2:
            groups.append([list(ready)])
        files = {BENCH_FILE: bench_source()}
        out: list[Check] = []
        for k, round_groups in enumerate(groups):
            self.log(f"[preflight] NCCL collectives: {', '.join('+'.join(s.name for s in g) for g in round_groups)}")
            def one(gi: tuple[int, list[NodeState]], k: int = k) -> list[Check]:
                return self._nccl_group(gi[1], files, port_off=gi[0] + k * 10)

            out += [c for cs in self._parallel(one, list(enumerate(round_groups))) for c in cs]
        return out

    def _nccl_group(self, group: Sequence[NodeState], files: Mapping[str, str], *, port_off: int) -> list[Check]:
        n = len(group)
        master = rendezvous_address(group[0].node)
        port = self.steps.master_port + port_off
        scope = "+".join(s.name for s in group) if n <= 2 else f"all {n} nodes"
        timeout = 900

        def job(rank: int) -> tuple[int, str]:
            s = group[rank]
            inner = (PY + f"$PY -m torch.distributed.run --nnodes={n} --node-rank={rank} "
                     f"--nproc-per-node={s.node.cards_per_node} --master-addr={master} --master-port={port} "
                     f"\"$YETO_PF_DIR/{BENCH_FILE}\" collectives --sizes {self.steps.nccl_sizes} "
                     f"--iters {self.steps.nccl_iters}")
            env = self._env(s.node, n, NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET")
            script = container_job(s.node, image=self.image, inner=inner, env=env, tag=f"nccl{port}", timeout_s=timeout,
                                   files=files)
            return self._run(s.node, script, timeout + 120, f"nccl/{scope.replace(' ', '-')}")

        results = self._parallel(job, list(range(n)))
        text = "\n".join(t for _, t in results)
        recs = bench_records(results[0][1])
        transport = parse_nccl_log(text)
        out: list[Check] = []
        done = [r for r in recs if r.get("event") == "done"]
        res = [r for r in recs if r.get("event") == "result"]
        rails = [s.min_rail_gbps for s in group if s.min_rail_gbps]
        aggs = [s.hca_gbps for s in group if s.hca_gbps]
        agg_GBps = min(aggs) / 8 if aggs else None
        rail_GBps = min(rails) / 8 if rails else None
        local = group[0].node.cards_per_node
        world = local * n
        # all_to_all: a rank sends (world - local) / world of its bytes off the node, so the
        # HCAs bound busbw at agg x (world - 1) / (local x (world - local))
        a2a_GBps = (agg_GBps * (world - 1) / (local * (world - local))
                    if agg_GBps and world > local else None)
        rdma = any(s.node.fabric in RDMA_FABRICS for s in group)
        if not done or any(rc != 0 for rc, _ in results):
            bad = [group[i].name for i, (rc, _) in enumerate(results) if rc != 0]
            out.append(Check(scope, "nccl", FAIL, f"the collectives did not finish (nodes {bad or '?'}): "
                             f"{'; '.join(transport.warnings[:2]) or _tail(text, 240)}",
                             "read raw/nccl logs; check the tcp_ports and ib checks first"))
        # transport
        if transport.socket or (rdma and transport.no_ib_device) or (rdma and not transport.ib and res):
            out.append(Check(scope, "nccl_transport", FAIL if rdma else WARN,
                             "NCCL runs over NET/Socket (TCP), not NET/IB",
                             "docker_args --device /dev/infiniband --ulimit memlock=-1:-1; NCCL_IB_HCA matching the "
                             "HCAs; NCCL_IB_GID_INDEX on RoCE; NCCL_IB_DISABLE unset"))
        elif transport.ib:
            if transport.gdr:
                out.append(Check(scope, "nccl_transport", PASS, "NET/IB with GPUDirect RDMA"
                                 + (f" ({', '.join(transport.devices[:8])})" if transport.devices else "")))
            else:
                out.append(Check(scope, "nccl_transport", WARN, "NET/IB without GPUDirect RDMA (GDRDMA): host bounce",
                                 "load nvidia_peermem or use DMA-BUF (kernel >= 5.12, open driver); check "
                                 "gpu_nic_affinity"))
        for op, frac, base, ref in (("all_reduce", self.req.all_reduce_fraction, agg_GBps, "per-node HCA aggregate"),
                                    ("all_to_all", self.req.all_to_all_fraction, a2a_GBps, "HCA bound"),
                                    ("sendrecv", self.req.sendrecv_fraction, rail_GBps, "one HCA")):
            rows = sorted((r for r in res if r.get("op") == op), key=lambda r: r.get("bytes", 0))
            if not rows:
                continue
            top = rows[-1]
            sizes = ", ".join(f"{_size(r['bytes'])}:{r['busbw_gbps']:.1f}" for r in rows)
            detail = f"busbw GB/s {sizes}"
            if not all(r.get("correct", True) for r in rows):
                out.append(Check(scope, f"nccl_{op}", FAIL, detail + ": wrong results",
                                 "a broken GPU / NIC / driver: rerun per pair to isolate the node"))
                continue
            if base is None or not rdma:
                out.append(Check(scope, f"nccl_{op}", PASS, detail, data={"rows": rows}))
                continue
            ratio = top["busbw_gbps"] / base if base else 0
            status = PASS if ratio >= frac else WARN
            out.append(Check(scope, f"nccl_{op}", status, detail + f" ({ratio:.0%} of {base:.0f} GB/s {ref})",
                             "" if status == PASS else "compare the ib_write_bw pairs; check NCCL_IB_HCA covers "
                             "every rail and the GPU-NIC affinity", data={"rows": rows}))
        init = [r for r in recs if r.get("event") == "init"]
        if init:
            out.append(Check(scope, "nccl_init", PASS, f"NCCL {init[0].get('nccl')}, {init[0].get('world')} ranks, "
                             f"init {init[0].get('init_s')} s"))
        return out


def _size(nbytes: int) -> str:
    for unit, scale in (("G", 1 << 30), ("M", 1 << 20), ("K", 1 << 10)):
        if nbytes >= scale:
            return f"{nbytes / scale:g}{unit}"
    return str(nbytes)


# ------------------------------------------------------------ egress checks
REACH_CONNECT_S = 10
REACH_TOTAL_S = 20  # curl -m: one attempt's whole time
REACH_RETRIES = 2  # curl --retry (with --retry-connrefused): a timeout, a 5xx or a refused connect is retried
DOCKER_INFO_S = 5  # docker info (the daemon's proxy): a hung dockerd costs this, not the whole probe
DOCKER_DAEMON_JSON = "/etc/docker/daemon.json"  # insecure-registries: the registry is reached over http
_HOST = re.compile(r"[a-z0-9.:-]+")
_NETLOC = re.compile(r"[a-z0-9.:\[\]-]+")  # host[:port], an IPv6 host in brackets; no user part
# curl exit codes of a TLS failure (handshake, certificate, CA file)
TLS_RCS = frozenset({35, 51, 53, 54, 58, 59, 60, 64, 66, 77, 80, 82, 83, 90, 91})


@dataclass(frozen=True)
class Endpoint:
    """One address the nodes reach from their own network: the run store's object API
    (``role`` ``store``) or the image registry (``registry``). ``source``: what it serves
    (the store URI, the image), for the finding."""
    role: str
    url: str
    source: str = ""

    @property
    def host_port(self) -> tuple[str, int]:
        from urllib.parse import urlparse

        parsed = urlparse(self.url)
        return parsed.hostname or "", parsed.port or (80 if parsed.scheme == "http" else 443)

    @property
    def netloc(self) -> str:
        from urllib.parse import urlparse

        return urlparse(self.url).netloc.lower()

    def problem(self) -> str | None:
        """Why the URL is no endpoint to probe (None: it is one): an ``http(s)`` URL whose
        host has only ``a-z 0-9 . : -`` (what goes into the node's shell)."""
        from urllib.parse import urlparse

        try:
            parsed = urlparse(self.url)
            host, _port = self.host_port
        except ValueError as error:
            return f"not a URL ({error})"
        if parsed.scheme not in ("http", "https"):
            return f"scheme {parsed.scheme!r} is not http or https"
        if not host or not _HOST.fullmatch(host) or not _NETLOC.fullmatch(self.netloc):
            return f"host {host!r} is not a host name (only a-z 0-9 . : -)"
        return None


ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
UNCHECKED = "YETO_REACH_UNCHECKED"


def reach_command(endpoint: Endpoint) -> str:
    """Bash that reaches ``endpoint`` from the node, exit 0 when it did (``endpoint`` passes
    :meth:`Endpoint.problem`). With ``curl``: a request (``-m`` bounds each attempt;
    ``--retry`` retries a timeout, a 5xx and a refused connect, not a DNS failure, rc 6);
    any HTTP answer (401, 403, 404 included) means the
    network path works, and the certificate is not verified (``-k``: a proxy that
    intercepts TLS is a path that works). The proxy is the shell's (``https_proxy``, the
    inventory env exported before), else for the registry the docker daemon's own
    (``docker info`` under ``timeout``: what ``docker pull`` uses). A registry the daemon lists in
    ``insecure-registries`` (``/etc/docker/daemon.json``), or a loopback one, is reached
    over ``http``; an unreadable file means https. Without ``curl``: a TCP connect by
    bash's ``/dev/tcp``, or, with a proxy set, no check (:data:`UNCHECKED`: a direct
    connect says nothing about the proxied path)."""
    if endpoint.problem():
        raise ValueError(f"{endpoint.url!r}: {endpoint.problem()}")
    host, port = endpoint.host_port
    proxied = '"${HTTPS_PROXY:-${https_proxy:-${ALL_PROXY:-${all_proxy:-}}}}"'
    url = f"u={shlex.quote(endpoint.url)}; p=; "
    if endpoint.role == "registry":
        netloc = shlex.quote(endpoint.netloc)
        plain = shlex.quote(f"http://{endpoint.netloc}/")
        daemon = shlex.quote(DOCKER_DAEMON_JSON)
        url += (f"case {shlex.quote(host)} in localhost|127.*) u={plain};; *) "
                f"if [ -r {daemon} ] && tr -d ' \\t\\r\\n' < {daemon} "
                "| sed -n 's/.*\"insecure-registries\":\\[\\([^]]*\\)\\].*/\\1/p' | tr ',' '\\n' | tr -d '\"' "
                f"| sed -e 's#^https*://##' -e 's#/*$##' | grep -qxF {netloc}; then u={plain}; fi;; esac; "
                f"[ -z {proxied} ] && command -v timeout >/dev/null 2>&1 "
                f"&& p=$(timeout {DOCKER_INFO_S} docker info --format '{{{{.HTTPSProxy}}}}' 2>/dev/null); ")
    return (f"if command -v curl >/dev/null 2>&1; then {url}curl -sS -k -o /dev/null "
            f"--connect-timeout {REACH_CONNECT_S} -m {REACH_TOTAL_S} --retry {REACH_RETRIES} --retry-connrefused "
            f"-w 'http %{{http_code}}\\n' ${{p:+--proxy \"$p\"}} \"$u\"; "
            f"elif [ -n {proxied} ]; then echo '{UNCHECKED}: no curl on the node and a proxy is set'; "
            f"else timeout {REACH_CONNECT_S} bash -c 'exec 3<>\"/dev/tcp/$1/$2\"' _ {shlex.quote(host)} {port} "
            "&& echo 'tcp open (no curl on the node)'; fi")


def env_exports(node: Node) -> str:
    """``export`` of the inventory env (what the node's containers get: the proxy too)."""
    return "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in sorted(node.env.items())
                   if ENV_NAME.fullmatch(str(k)))


def reach_sections(endpoints: Sequence[Endpoint]) -> list[tuple[str, str]]:
    return [(f"reach{i}", reach_command(e)) for i, e in enumerate(endpoints)]


def _reach_fix(e: Endpoint, rc: int | None) -> str:
    if rc in TLS_RCS:
        return ("TLS to it fails on the node: install the CA the endpoint (or the proxy that re-signs TLS) "
                "uses in the node's CA bundle, and check the node's clock")
    if e.role == "store":
        return "open the node's egress to it (firewall, proxy: https_proxy in the node's environment, DNS)"
    return ("open the node's egress to the registry, or mirror the image to a registry the node reaches; dockerd "
            "may pull through a proxy of its own (a systemd drop-in: systemctl show docker -p Environment) that "
            "this probe did not see, so docker pull may still work")


def reach_checks(name: str, endpoints: Sequence[Endpoint], sections: Mapping[str, Section]) -> list[Check]:
    """One check per endpoint of node ``name`` from its probe (:func:`reach_sections`): a
    store not reached is a FAIL, a registry not reached a WARN (the probe cannot see every
    proxy dockerd uses; the image pull says it then)."""
    out = []
    for i, e in enumerate(endpoints):
        sec = sections.get(f"reach{i}")
        what = f"the {e.role} endpoint {e.url}" + (f" ({e.source})" if e.source else "")
        missed = FAIL if e.role == "store" else WARN
        if sec is None or sec.rc is None:
            out.append(Check(name, f"reach_{e.role}", missed, f"{what}: the probe printed nothing",
                             _reach_fix(e, None), {"url": e.url}))
        elif sec.rc != 0:
            out.append(Check(name, f"reach_{e.role}", missed,
                             f"{name} cannot reach {what} (rc {sec.rc}): {_tail(sec.text, 200)}",
                             _reach_fix(e, sec.rc), {"url": e.url}))
        elif UNCHECKED in sec.text:
            out.append(Check(name, f"reach_{e.role}", WARN, f"{what}: not checked ({_tail(sec.text, 80)})",
                             "install curl on the node to check it", {"url": e.url}))
        else:
            out.append(Check(name, f"reach_{e.role}", PASS, f"{what}: {_tail(sec.text, 60)}", data={"url": e.url}))
    return out


def egress_preflight(nodes: Sequence[Node], endpoints: Sequence[Endpoint], *, ops: SshOps | None = None,
                     log: Callable[[str], None] = lambda m: print(m, file=sys.stderr, flush=True),
                     clock: Callable[[], float] = time.time) -> Report:
    """Whether every node of ``nodes`` reaches ``endpoints`` from its own network: the
    ssh check of :class:`ClusterPreflight`, then one probe per reachable node (the
    inventory env exported first). A node that takes no ssh fails its ssh check (nothing
    else runs there); an endpoint that is no URL to probe fails without a probe. Writes
    no report file."""
    bad = [(e, e.problem()) for e in endpoints if e.problem()]
    endpoints = [e for e in endpoints if not e.problem()]
    run = ClusterPreflight(nodes, ops=ops, log=log, clock=clock)
    checks = [Check("egress", f"reach_{e.role}", FAIL, f"the {e.role} endpoint {e.url!r}: {problem}",
                    "give the endpoint as https://<host>[:<port>]/ in the run config") for e, problem in bad]
    checks += run._reach()
    live = [s for s in run.states if s.reachable]
    if endpoints and live:
        log(f"[preflight] egress to {len(endpoints)} endpoint(s) from {len(live)} node(s)")
        script = probe_script(reach_sections(endpoints))
        timeout = (REACH_TOTAL_S * (REACH_RETRIES + 1) + 15.0) * len(endpoints) + 60.0

        def one(state: NodeState) -> list[Check]:
            _, text = run._run(state.node, env_exports(state.node) + script, timeout, "reach")
            return reach_checks(state.name, endpoints, parse_sections(text))

        checks += [c for cs in run._parallel(one, live) for c in cs]
    return Report(checks)


# --------------------------------------------------------------------- CLI
class ResolvedNodes(list):
    """The nodes :func:`resolve_nodes` returns; ``inventory``: the whole inventory they
    come from (which decides whether it is grouped, :func:`fabric_check`)."""

    inventory: list[Node] | None = None


def resolve_nodes(gpu: str, inventory: str | None) -> list[Node]:
    """The trainer nodes of ``--gpu ssh:<NxMxCARD>`` with ``--rl-node-inventory``, or of
    ``--gpu ssh:<inventory file>`` (a :class:`ResolvedNodes`)."""
    nodes, every = resolve_inventory(gpu, inventory)
    out = ResolvedNodes(nodes)
    out.inventory = every
    return out


def resolve_inventory(gpu: str, inventory: str | None) -> tuple[list[Node], list[Node]]:
    """:func:`resolve_nodes` and the whole inventory they come from. Nodes that are not
    one fabric group of a grouped inventory are returned all the same: the preflight
    reports it as a check (:func:`fabric_check`) and still checks the nodes."""
    if not gpu.startswith("ssh:"):
        raise InventoryError(f"--gpu {gpu!r}: preflight runs on ssh: nodes (ssh:NxMxCARD or ssh:<inventory>)")
    rest = gpu[4:]
    path = Path(rest).expanduser()
    if rest.endswith((".yaml", ".yml", ".json")) or path.is_file():
        if inventory and Path(inventory).expanduser() != path:
            raise InventoryError("give the inventory once: --gpu ssh:<inventory> or --rl-node-inventory")
        from .. import fabric_groups

        every = load_inventory(path)
        nodes = island_nodes(every, "trainer")
        if len(nodes) > 1 and not fabric_groups.grouped(every):
            fabric_groups.placement_hint(fabric_groups.HINT, log_only=True)
        return nodes, list(every)
    if not inventory:
        raise InventoryError(f"--gpu {gpu} needs --rl-node-inventory (the nodes to check)")
    from ...gpu_spec import parse_gpu_spec

    (island,) = parse_gpu_spec(gpu)
    every = load_inventory(inventory)
    args = argparse.Namespace(rl_node_inventory_nodes=every)
    try:
        return list(inventory_trainer_nodes(args, island, hint_to_log=True, refuse_split=False)), list(every)
    except SshIslandError as exc:
        raise InventoryError(str(exc)) from None


def add_parser(sub: Any) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "preflight", help="check SSH bare-metal trainer nodes before a launch (drivers, GPUs, IB, NCCL)",
        description=(__doc__ or "").split("\n\n")[0] + " Exit 1 when a check fails.")
    p.add_argument("--gpu", required=True, help="ssh:NxMxCARD (with --rl-node-inventory) or ssh:<inventory file>")
    p.add_argument("--rl-node-inventory", default=None, help="the SSH node inventory (YAML / JSON)")
    p.add_argument("--image", default=None, help="trainer image (default: the inventory's)")
    p.add_argument("--cluster-prefix", default="baremetal", type=name_arg("--cluster-prefix"),
                   help="run name: the report goes to <runs dir>/<name>/preflight/<time>")
    p.add_argument("--run-dir", default=None, help="write the report here instead")
    p.add_argument("--no-pull", action="store_true", help="do not docker pull the image")
    p.add_argument("--no-container", action="store_true", help="host checks only (no container, no benchmarks)")
    p.add_argument("--no-bench", action="store_true",
                   help="skip the bandwidth benchmarks (ib_write_bw, NCCL); the TCP port check still runs "
                   "(what a launch of an ssh: trainer island runs first)")
    p.add_argument("--no-ports", action="store_true", help="skip the cross-node TCP port check")
    p.add_argument("--no-nccl", action="store_true", help="skip the NCCL collectives")
    p.add_argument("--no-ib", action="store_true", help="skip ib_write_bw")
    p.add_argument("--ib-pairs", choices=("all", "ring"), default="all", help="ib_write_bw: every pair or a ring")
    p.add_argument("--nccl-sizes", default="16M,128M,1G", help="message sizes of the collectives")
    p.add_argument("--nccl-iters", type=int, default=20)
    p.add_argument("--nccl-pairs-only", action="store_true", help="skip the all-node collectives run")
    p.add_argument("--min-driver", type=int, default=Requirements.min_driver_major)
    p.add_argument("--min-host-memory-gib", type=float, default=None,
                   help=f"host memory floor per node; else ${REQ_ENV['min_host_memory_gib']}, else the --plan's "
                   f"estimate, else {Requirements.min_host_memory_gib:g}")
    p.add_argument("--min-disk-free-gib", type=float, default=None,
                   help=f"free disk floor of the mounts (and of a scratch without scratch_min_free_gib); else "
                   f"${REQ_ENV['min_disk_free_gib']}, else {Requirements.min_disk_free_gib:g} (the scratch: the "
                   "--plan's floor)")
    p.add_argument("--plan", default=None, metavar="JSON",
                   help="the trainer's launch dry-run plan (yeto launch ... --dry-run --dry-run-plan-file JSON; "
                   "yeto run up passes it): a Kimi-K3.1 full-form plan sets the host memory floor "
                   "(kimi_k31_full.memory.host_need_gib_per_node) and the scratch floor of nodes without "
                   "scratch_min_free_gib (scratch_need_gib); an explicit floor or its environment variable wins")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    return p


FLOOR_SOURCES = {"explicit": "--min-host-memory-gib", "env": f"${REQ_ENV['min_host_memory_gib']}",
                 "default": "the default"}


def floor_line(req: Requirements, sources: Mapping[str, str], plan: str = "the launch plan") -> str:
    """One line naming the host memory and scratch floors and where each came from."""
    where = FLOOR_SOURCES.get(sources["min_host_memory_gib"], plan)
    line = f"[yeto] preflight: host memory floor {req.min_host_memory_gib:g} GiB per node ({where})"
    if sources.get("scratch") == "plan":
        line += f"; scratch floor {req.min_scratch_free_gib:g} GiB where the inventory sets none ({req.scratch_basis})"
    return line


def trainer_image(image: str | None, nodes: Sequence[Node]) -> str | None:
    """The image the launcher would run on these nodes (``ssh_trainer_island.run_image``):
    ``--image`` else the inventory's, a pinned image that overlay appliers refuse mapped
    to its overlay-safe repack, so the pull and the probes check what the trainer runs."""
    from types import SimpleNamespace

    from ..ssh_trainer_island import run_image

    return run_image(SimpleNamespace(rl_image=image), nodes) or image


def main(args: argparse.Namespace, *, ops: SshOps | None = None) -> int:
    try:
        nodes = resolve_nodes(args.gpu, args.rl_node_inventory)
        every = getattr(nodes, "inventory", None)
        image = trainer_image(args.image, nodes)
    except (InventoryError, SshIslandError, ValueError) as exc:
        print(f"[yeto] preflight: {exc}", file=sys.stderr)
        return 2
    if not image and not (args.no_pull and args.no_container) and any(
            n.runtime == "docker" and not n.image for n in nodes):  # the pull and the probes need one
        print(f"[yeto] preflight: {NO_IMAGE} for the docker nodes: {NO_IMAGE_FIX}", file=sys.stderr)
        return 2
    if args.run_dir:
        out_dir = Path(args.run_dir).expanduser()
    else:
        from ... import runs

        out_dir = runs.run_dir(args.cluster_prefix) / "preflight" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    bench = not (args.no_bench or args.no_container)
    steps = Steps(pull=not args.no_pull, container=not args.no_container,
                  ports=not (getattr(args, "no_ports", False) or args.no_container), ib=bench and not args.no_ib,
                  nccl=bench and not args.no_nccl, ib_pairs=args.ib_pairs, nccl_sizes=args.nccl_sizes,
                  nccl_iters=args.nccl_iters, nccl_all=not args.nccl_pairs_only)
    try:
        plan_path = getattr(args, "plan", None)
        plan = load_plan(plan_path) if plan_path else None
        req, sources = requirements_for(plan, min_host_memory_gib=args.min_host_memory_gib,
                                        min_disk_free_gib=args.min_disk_free_gib, min_driver_major=args.min_driver)
    except ValueError as exc:
        print(f"[yeto] preflight: {exc}", file=sys.stderr)
        return 2
    print(floor_line(req, sources, f"the launch plan {plan_path}"), file=sys.stderr)
    pf = ClusterPreflight(nodes, image=image, ops=ops, req=req, steps=steps, out_dir=out_dir, inventory=every)
    report = pf.run()
    print(json.dumps(report.to_json(), indent=2) if args.json else report.table(), end="" if not args.json else "\n")
    print(f"[yeto] preflight report: {out_dir}", file=sys.stderr)
    return 0 if report.ok else 1
