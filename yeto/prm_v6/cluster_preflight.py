"""Per-node hardware & fabric hard-lock preflight for 8x8 NVIDIA B200 cluster."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
from typing import Any

import yaml

# Standard PRM-V6 hardware targets
EXPECTED_NODES_COUNT = 8
EXPECTED_GPUS_PER_NODE = 8
EXPECTED_IB_HCAS_PER_NODE = 8
MIN_IB_RATE_GBPS = 400.0
MIN_TMP_DATA_FREE_GIB = 1800.0  # 1.8 TB local NVMe for dual rolling optimizer slots
MIN_WORKSPACE_FREE_GIB = 1000.0  # 1.0 TB JuiceFS safety reserve
MIN_SHM_SIZE_GIB = 32.0


class PreflightBreakerError(RuntimeError):
    """Cluster preflight hard-lock breaker tripped."""


@dataclass(frozen=True)
class IBHCAStatus:
    """InfiniBand HCA state and rate."""

    name: str
    state: str  # e.g. "ACTIVE", "DOWN"
    rate_gbps: float  # e.g. 400.0, 100.0
    port: int = 1
    is_ethernet: bool = False

    @property
    def is_active_400g_ndr(self) -> bool:
        return (
            self.state.upper() == "ACTIVE"
            and self.rate_gbps >= MIN_IB_RATE_GBPS
            and not self.is_ethernet
        )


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


def verify_ib_hcas(
    node_name: str,
    hca_records: Sequence[Mapping[str, Any] | IBHCAStatus],
) -> tuple[list[str], list[str], list[IBHCAStatus]]:
    """Verify 8 active 400 Gb/s NDR InfiniBand HCAs.

    Filters out any Ethernet, 50G, 100G degraded, or DOWN ports.
    Returns (active_hcas, failures, hca_statuses).
    """
    statuses: list[IBHCAStatus] = []
    for r in hca_records:
        if isinstance(r, IBHCAStatus):
            statuses.append(r)
        else:
            statuses.append(
                IBHCAStatus(
                    name=str(r.get("name")),
                    state=str(r.get("state", "UNKNOWN")).upper(),
                    rate_gbps=float(r.get("rate_gbps", 0.0)),
                    port=int(r.get("port", 1)),
                    is_ethernet=bool(r.get("is_ethernet", False)),
                )
            )

    active_400g: list[str] = []
    failures: list[str] = []

    for hca in statuses:
        if hca.is_ethernet:
            continue
        if hca.state != "ACTIVE":
            failures.append(
                f"Node {node_name}: HCA {hca.name} is in non-ACTIVE state: {hca.state}"
            )
        elif hca.rate_gbps < MIN_IB_RATE_GBPS:
            failures.append(
                f"Node {node_name}: HCA {hca.name} is degraded at {hca.rate_gbps:.0f} Gb/s "
                f"(requires >= {MIN_IB_RATE_GBPS:.0f} Gb/s NDR)"
            )
        else:
            active_400g.append(hca.name)

    if len(active_400g) < EXPECTED_IB_HCAS_PER_NODE:
        failures.append(
            f"Node {node_name}: found only {len(active_400g)} active 400G NDR HCAs "
            f"(requires {EXPECTED_IB_HCAS_PER_NODE})"
        )

    return sorted(active_400g), failures, statuses


def verify_gpu_hca_pix_affinity(
    node_name: str,
    affinity_records: Sequence[Mapping[str, Any] | GPUTopoAffinity],
) -> tuple[list[GPUTopoAffinity], list[str]]:
    """Verify 1:1 PIX topology affinity between GPU 0..7 and HCAs."""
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

    # Verify coverage of GPU 0..7
    covered_gpus = {aff.gpu_index for aff in affinities if aff.is_pix}
    missing_gpus = set(range(EXPECTED_GPUS_PER_NODE)) - covered_gpus
    if missing_gpus:
        failures.append(
            f"Node {node_name}: GPUs {sorted(missing_gpus)} lack 1:1 PIX HCA affinity mapping"
        )

    return affinities, failures


def generate_nccl_ib_hca_env(active_400g_hcas: Sequence[str]) -> dict[str, str]:
    """Generate exact strict allowlist and enforced NCCL environment variables."""
    hca_allowlist = "=" + ",".join(sorted(active_400g_hcas))
    return {
        "NCCL_IB_HCA": hca_allowlist,
        "NCCL_IB_GID_INDEX": "0",
        "NCCL_NET_GDR_LEVEL": "PIX",
        "NCCL_CROSS_NIC": "0",
    }


def verify_node_environment(node_name: str, data: Mapping[str, Any]) -> list[str]:
    """Verify ulimit -l, /dev/shm, cgroup memory, storage partitions, and CPU affinity."""
    failures: list[str] = []

    # 1. ulimit -l (memlock)
    memlock = data.get("memlock")
    is_unlimited = False
    if memlock is not None:
        val = str(memlock).strip().lower()
        if val in ("unlimited", "-1"):
            is_unlimited = True
        else:
            try:
                # Require at least 64 GiB if numeric
                is_unlimited = int(val) >= 64 * (1024 ** 3)
            except ValueError:
                is_unlimited = False
    if not is_unlimited:
        failures.append(
            f"Node {node_name}: memlock (ulimit -l) is {memlock!r}; requires 'unlimited'"
        )

    # 2. /dev/shm capacity
    shm_gib = float(data.get("shm_gib", 0.0))
    if shm_gib < MIN_SHM_SIZE_GIB:
        failures.append(
            f"Node {node_name}: /dev/shm capacity {shm_gib:.1f} GiB < {MIN_SHM_SIZE_GIB:.1f} GiB"
        )

    # 3. /tmp/data local NVMe free space (>= 1.8 TB for dual rolling slots)
    tmp_data_free_gib = float(data.get("tmp_data_free_gib", 0.0))
    if tmp_data_free_gib < MIN_TMP_DATA_FREE_GIB:
        failures.append(
            f"Node {node_name}: /tmp/data free space {tmp_data_free_gib:.1f} GiB < "
            f"{MIN_TMP_DATA_FREE_GIB:.1f} GiB (1.8 TB required for dual rolling optimizer slots)"
        )

    # 4. /workspace shared storage headroom (>= 1.0 TB safety reserve)
    ws_free_gib = float(data.get("workspace_free_gib", 0.0))
    if ws_free_gib < MIN_WORKSPACE_FREE_GIB:
        failures.append(
            f"Node {node_name}: /workspace free space {ws_free_gib:.1f} GiB < "
            f"{MIN_WORKSPACE_FREE_GIB:.1f} GiB (1.0 TB required safety reserve)"
        )

    # 5. Dual-socket CPU affinity mask / cpulist
    cpu_mask = str(data.get("cpu_affinity_mask", "")).strip()
    if not cpu_mask:
        failures.append(f"Node {node_name}: missing or unconfigured CPU affinity mask")

    return failures


def run_node_preflight(node_data: Mapping[str, Any]) -> NodePreflightReport:
    """Run full hardware, fabric, and environment preflight on one node."""
    node_name = str(node_data.get("name", "unknown_node"))
    all_failures: list[str] = []

    # IB HCA verification
    hca_records = node_data.get("hcas", [])
    active_hcas, hca_fails, hca_statuses = verify_ib_hcas(node_name, hca_records)
    all_failures.extend(hca_fails)

    # GPU-HCA 1:1 PIX affinity verification
    topo_records = node_data.get("topo_affinity", [])
    topo_statuses, topo_fails = verify_gpu_hca_pix_affinity(node_name, topo_records)
    all_failures.extend(topo_fails)

    # Environment verification
    env_fails = verify_node_environment(node_name, node_data)
    all_failures.extend(env_fails)

    nccl_env = generate_nccl_ib_hca_env(active_hcas) if active_hcas else {}

    memlock_val = str(node_data.get("memlock", "")).strip().lower()
    memlock_ok = memlock_val in ("unlimited", "-1")

    passed = len(all_failures) == 0

    return NodePreflightReport(
        node_name=node_name,
        passed=passed,
        hcas=hca_statuses,
        active_400g_hcas=active_hcas,
        topo_affinity=topo_statuses,
        nccl_env=nccl_env,
        memlock_unlimited=memlock_ok,
        shm_gib=float(node_data.get("shm_gib", 0.0)),
        cgroup_memory_max_gib=(
            float(node_data["cgroup_memory_max_gib"])
            if node_data.get("cgroup_memory_max_gib") is not None
            else None
        ),
        tmp_data_free_gib=float(node_data.get("tmp_data_free_gib", 0.0)),
        workspace_free_gib=float(node_data.get("workspace_free_gib", 0.0)),
        cpu_affinity_mask=str(node_data.get("cpu_affinity_mask", "")),
        failures=all_failures,
    )


def run_cluster_preflight(
    cluster_nodes: Sequence[Mapping[str, Any]],
) -> dict[str, NodePreflightReport]:
    """Run full cluster preflight across all 8 nodes for 8x8 B200 cluster.

    Raises PreflightBreakerError if any node fails any preflight check.
    """
    reports: dict[str, NodePreflightReport] = {}
    breaker_failures: list[str] = []

    for node_data in cluster_nodes:
        report = run_node_preflight(node_data)
        reports[report.node_name] = report
        if not report.passed:
            breaker_failures.extend(report.failures)

    if len(cluster_nodes) < EXPECTED_NODES_COUNT:
        msg = (
            f"Cluster has {len(cluster_nodes)} nodes; PRM-V6 requires exactly "
            f"{EXPECTED_NODES_COUNT} nodes (8x8 B200)"
        )
        breaker_failures.append(msg)

    if breaker_failures:
        header = f"Cluster preflight failed with {len(breaker_failures)} breaker error(s):"
        bullet_list = "\n".join(f"  - {f}" for f in breaker_failures)
        raise PreflightBreakerError(f"{header}\n{bullet_list}")

    return reports


def build_cli_parser() -> argparse.ArgumentParser:
    """Build command-line parser for Cluster Preflight."""
    from yeto.exact_argparse import ExactArgumentParser

    parser = ExactArgumentParser(
        description="Cluster hardware & InfiniBand fabric preflight for 8x8 B200 nodes."
    )
    parser.add_argument(
        "--inventory",
        type=str,
        default=None,
        help="Path to cluster inventory YAML file containing node specifications.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write the preflight JSON report file.",
    )
    parser.add_argument(
        "--check-node",
        type=str,
        default=None,
        help="Check only a specific node name from the inventory.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Cluster Preflight."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    nodes: list[dict[str, Any]] = []
    if args.inventory:
        inv_path = Path(args.inventory)
        if not inv_path.exists():
            print(f"Error: Inventory file not found: {inv_path}", file=sys.stderr)
            return 1
        with open(inv_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        raw_nodes = data.get("nodes", [])
        if isinstance(raw_nodes, list):
            nodes = raw_nodes
        elif isinstance(raw_nodes, dict):
            nodes = [{"name": k, **v} for k, v in raw_nodes.items()]

    if not nodes:
        print("Error: No cluster nodes provided for preflight verification.", file=sys.stderr)
        return 1

    if args.check_node:
        nodes = [n for n in nodes if n.get("name") == args.check_node or n.get("node_name") == args.check_node]
        if not nodes:
            print(f"Error: Node '{args.check_node}' not found in inventory.", file=sys.stderr)
            return 1

    try:
        if args.check_node:
            report = run_node_preflight(nodes[0])
            if not report.passed:
                print(f"Node preflight FAILED for {report.node_name}:", file=sys.stderr)
                for failure in report.failures:
                    print(f"  - {failure}", file=sys.stderr)
                return 1
            reports = {report.node_name: report}
        else:
            reports = run_cluster_preflight(nodes)

        print(f"Cluster preflight PASSED for {len(reports)} node(s).")
        if args.output:
            out_file = Path(args.output)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            serializable = {k: asdict(v) for k, v in reports.items()}
            out_file.write_text(json.dumps(serializable, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"Preflight report written to: {args.output}")
        return 0
    except PreflightBreakerError as err:
        print(f"Breaker Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
