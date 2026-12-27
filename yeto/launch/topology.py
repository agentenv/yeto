"""RL island topology: island specs, placement, trainer shape and node counts."""

from __future__ import annotations

import dataclasses
import json
import shlex

from ..gpu_spec import DEVICE_FAMILIES, parse_gpu_spec
from .rl_backend import _rl_backend_module


# Per-cloud NCCL/GLOO socket settings for a multi-node island.
# "auto": the first non-virtual interface that is up, resolved on the node
# (a Nebius L40S node's NIC is "network-interface-0", shown
# truncated as "network-interfa"; "eth0" made gloo fail with "Unable to find
# address for: eth0" in the SGLang scheduler).  "" leaves NCCL/gloo to their
# own detection.  NCCL_SOCKET_IFNAME in the environment always wins.
MULTINODE_SOCKET_IFNAME = {"nebius": "auto", "aws": "", "gcp": "", "ssh": ""}

# The inter-node fabric of a multi-node cloud island, from (device family, fabric,
# source) instead of the cloud name alone (multinode_fabric):
#  - "rdma": Modal clustered islands request RDMA (ModalIslandConfig.rdma);
#  - "ib": a Nebius node ordered with sky's network_tier="best" (InfiniBand,
#    NETWORK_TIER_BEST_SHAPES: 8x H100 / H200 only);
#  - "efa": an AWS EFA instance (AWS_EFA_SHAPES) ordered with network_tier="best"
#    (NCCL reaches it through the aws-ofi-nccl plugin, which NCCL_IB_DISABLE does not
#    turn off);
#  - "tcp": anything else (NCCL over sockets).
# One vocabulary with the SSH-pool inventory (node_inventory.FABRICS): its "ib" and
# "roce" (RDMA_FABRICS) keep NCCL's IB transport on, as "rdma" does here.
FABRIC_RDMA, FABRIC_IB, FABRIC_ROCE, FABRIC_EFA, FABRIC_TCP = "rdma", "ib", "roce", "efa", "tcp"
RDMA_FABRICS = frozenset({FABRIC_ROCE, FABRIC_IB})
MULTINODE_FABRICS = (FABRIC_RDMA, FABRIC_IB, FABRIC_ROCE, FABRIC_EFA, FABRIC_TCP)
IB_FABRICS = RDMA_FABRICS | {FABRIC_RDMA}
# AWS instances with EFA, by (gpu, gpus per node): p4d/p4de (A100), p5 (H100),
# p5e/p5en (H200), p6 (B200). Any other AWS shape has no EFA and runs over TCP.
AWS_EFA_SHAPES = frozenset({("A100", 8), ("A100-80GB", 8), ("H100", 8), ("H200", 8), ("B200", 8)})
MULTINODE_IB_CLOUDS = frozenset({"modal", "together"})
_TOGETHER_IB = '''if [ -z "${NCCL_IB_HCA:-}" ]; then
  _hcas=
  for _dev in /sys/class/infiniband/mlx5_*; do
    _port="$_dev/ports/1"
    [ -r "$_port/rate" ] && [ -r "$_port/state" ] || continue
    grep -Eq '^400 Gb/sec([[:space:]]|$)' "$_port/rate" || continue
    grep -Eq '(^|[[:space:]])ACTIVE$' "$_port/state" || continue
    if [ -r "$_port/link_layer" ]; then
      grep -qx InfiniBand "$_port/link_layer" || continue
    fi
    _hcas="${_hcas:+$_hcas,}${_dev##*/}"
  done
  if [ -n "$_hcas" ]; then
    export NCCL_IB_HCA="=$_hcas"
  else
    export NCCL_IB_DISABLE=1
    echo "[yeto-island] No active 400G InfiniBand ports, using sockets" >&2
  fi
fi
unset NCCL_IB_GID_INDEX
if [ -f /var/run/nvidia-topologyd/virtualTopology.xml ]; then
  export NCCL_TOPO_FILE="${NCCL_TOPO_FILE:-/var/run/nvidia-topologyd/virtualTopology.xml}"
fi
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"'''
# A node ordered with IB may still not reach it from the container (no /dev/infiniband,
# or a limited memlock, where NCCL fails hard instead of falling back): turn IB off there
# and say why.
_IB_GUARD = (
    'if [ ! -d /dev/infiniband ] || [ "$(ulimit -l)" != unlimited ]; then export NCCL_IB_DISABLE=1; '
    'echo "[yeto-island] NCCL IB off: /dev/infiniband $([ -d /dev/infiniband ] && echo present || echo missing),'
    ' memlock $(ulimit -l)"; fi'
)
# EFA shows as uverbs devices; without one, libfabric is not pointed at EFA.
_EFA_GUARD = (
    'if ls /dev/infiniband/uverbs* >/dev/null 2>&1; then export FI_PROVIDER=${FI_PROVIDER:-efa}; '
    'else echo "[yeto-island] no EFA device: NCCL runs over TCP sockets"; fi'
)
_DETECT_IFACE = (
    "YETO_IFACE=${NCCL_SOCKET_IFNAME:-}; [ -n \"$YETO_IFACE\" ] || "
    "YETO_IFACE=$(for d in /sys/class/net/*; do n=$(basename \"$d\"); "
    "case \"$n\" in (lo|docker*|veth*|br-*|virbr*) continue;; esac; "
    "[ \"$(cat \"$d/operstate\" 2>/dev/null)\" = up ] && { echo \"$n\"; break; }; done)"
)



# Collective-communication variables of an SSH-pool
# island, from the inventory's device family and fabric instead of a cloud
# name. The cloud path above is unchanged.
#
# Variable names per family:
#  - cuda: NCCL/GLOO, as the cloud path already writes them.
#  - npu: HCCL. HCCL_SOCKET_IFNAME, GLOO_SOCKET_IFNAME and HCCL_CONNECT_TIMEOUT
#    are confirmed: the Ascend deployment guides in
#    sglang/docs/hardware-platforms/ascend-npus export HCCL_SOCKET_IFNAME next
#    to GLOO_SOCKET_IFNAME, and HCCL_CONNECT_TIMEOUT / HCCL_EXEC_TIMEOUT appear
#    in the CANN collective-communication variable reference. ``HCCL_IF_IP``
#    is NOT confirmed, so this module does not write it.
#  - ppu: ACCL-P keeps the NCCL names (T-PPU-gaps.md 2.3), so a PPU island
#    exports NCCL/GLOO variables; a 16-card node uses interface hpn0.
HCCL_CONNECT_TIMEOUT_S = 1800


def island_comm_env(device_family: str, fabric: str = "tcp", interface: str | None = None,
                    *, num_nodes: int = 1) -> dict[str, str]:
    """Collective-communication variables for one island node (pure function).

    ``{}`` for a single-node island, as on the cloud path. A fabric the
    inventory declares is never disabled: ``roce`` and ``ib`` keep NCCL's IB
    transport on.
    """
    if device_family not in DEVICE_FAMILIES:
        raise ValueError(f"unknown device family {device_family!r} "
                         f"(known: {DEVICE_FAMILIES})")
    if num_nodes <= 1:
        return {}
    if device_family == "npu":
        env = {"HCCL_CONNECT_TIMEOUT": str(HCCL_CONNECT_TIMEOUT_S)}
        if interface:
            env["HCCL_SOCKET_IFNAME"] = interface
            env["GLOO_SOCKET_IFNAME"] = interface
        return env
    env = {"NCCL_IB_DISABLE": "0" if fabric in RDMA_FABRICS else "1",
           "NCCL_DEBUG": "WARN"}
    if interface:
        env["NCCL_SOCKET_IFNAME"] = interface
        env["GLOO_SOCKET_IFNAME"] = interface
    return env


def island_comm_env_prelude(device_family: str, fabric: str = "tcp",
                            interface: str | None = None, *, num_nodes: int = 1) -> str:
    """:func:`island_comm_env` as shell exports; "" on a single node.

    An existing value in the environment wins, as in the cloud prelude.
    """
    env = island_comm_env(device_family, fabric, interface, num_nodes=num_nodes)
    if not env:
        return ""
    lines = [f"export {name}=${{{name}:-{value}}}" for name, value in sorted(env.items())]
    return "\n".join(lines) + "\n"


def multinode_fabric(cloud: str, gpu: str | None = None, gpus_per_node: int | None = None, *,
                     num_nodes: int = 2, network_tier: str = "auto") -> str:
    """The inter-node fabric of a cloud island (one of :data:`MULTINODE_FABRICS`).

    Derived from the source (``cloud``), the device family (``gpu``) and what the order
    asked for: ``network_tier`` is the island's ``--rl-island-network-tier`` ("none"
    orders no fabric tier), and the cloud's tier is the one :func:`multinode_network_tier`
    requests for this shape. Modal and Together supply their own fabric."""
    if cloud in MULTINODE_IB_CLOUDS:
        return FABRIC_IB if cloud == "together" else FABRIC_RDMA
    best, shapes = _TIER_BEST_FABRIC.get(cloud, (None, frozenset()))
    if best is None or gpu is None or gpus_per_node is None or int(num_nodes) <= 1:
        return FABRIC_TCP
    from ..gpu_spec import device_family_of

    if device_family_of(gpu) != "cuda" or network_tier == "none":
        return FABRIC_TCP
    if (gpu.upper(), int(gpus_per_node)) not in shapes:
        return FABRIC_TCP
    return best if multinode_network_tier(cloud, gpu, gpus_per_node) == "best" else FABRIC_TCP


def island_fabric(args, spec) -> str:
    """:func:`multinode_fabric` of an island ``spec`` (a ``ClusterSpec``) under ``args``:
    the same order ``rl_island_task`` places (``network_tier`` when it asks for one)."""
    return multinode_fabric(spec.cloud, spec.gpu, spec.gpus_per_node, num_nodes=spec.num_nodes,
                            network_tier=getattr(args, "rl_island_network_tier", "auto") or "auto")


def _tcp_reason(args, spec) -> str:
    """Why :func:`island_fabric` gave a multi-node cloud island no fabric (for the note)."""
    if spec.cloud in MULTINODE_IB_CLOUDS:
        return ""
    if (getattr(args, "rl_island_network_tier", "auto") or "auto") == "none":
        return "--rl-island-network-tier none orders no fabric tier"
    best, shapes = _TIER_BEST_FABRIC.get(spec.cloud, (None, frozenset()))
    if best is None:
        return f"yeto orders no IB or EFA tier on {spec.cloud}"
    offered = ", ".join(f"{gpu}:{n}" for gpu, n in sorted(shapes))
    return f"{spec.cloud} offers {best.upper()} for {offered} only"


def fabric_bandwidth_notes(args, specs) -> list[str]:
    """The dry-run notes for multi-node trainer islands whose nodes talk over TCP: NCCL runs
    over sockets there, so cross-node bandwidth is limited (an all-reduce per step crosses
    it). A cloud island: :func:`island_fabric` gave ``tcp``. An ``ssh:`` island: an
    inventory trainer node declares ``fabric: tcp``. Islands on IB, RoCE, RDMA or EFA, and
    one-node islands, get no note."""
    notes = []
    for learner_id, spec in enumerate(specs):
        if spec.num_nodes <= 1:
            continue
        if spec.cloud == "ssh":
            from .node_inventory import island_nodes

            nodes = island_nodes(list(getattr(args, "rl_node_inventory_nodes", None) or ()), "trainer")
            tcp = sorted(n.name for n in nodes if n.fabric == FABRIC_TCP)
            if not tcp:
                continue
            why = f"inventory trainer node(s) {tcp} declare fabric: tcp"
        else:
            if island_fabric(args, spec) != FABRIC_TCP:
                continue
            why = _tcp_reason(args, spec)
        notes.append(f"[preflight] note: island {learner_id} ({spec}) runs NCCL between its {spec.num_nodes} "
                     f"nodes over TCP sockets (no IB or EFA: {why}); cross-node bandwidth is limited")
    return notes


def multinode_env_prelude(cloud: str, num_nodes: int, *, fabric: str | None = None) -> str:
    """Shell exports every island node runs before Ray starts; "" on one node.

    ``fabric`` (:func:`island_fabric`): NCCL's IB transport stays on over RDMA, IB or
    RoCE and is off otherwise (an IB / RoCE node without ``/dev/infiniband`` or with a
    limited memlock turns it off and says so); over EFA libfabric is pointed at it
    (``FI_PROVIDER``) when an EFA device is present. None:
    :func:`multinode_fabric` of the cloud alone (Modal RDMA, Together IB, TCP elsewhere)."""
    if num_nodes <= 1:
        return ""
    fabric = multinode_fabric(cloud, num_nodes=num_nodes) if fabric is None else fabric
    if fabric not in MULTINODE_FABRICS:
        raise ValueError(f"unknown multi-node fabric {fabric!r} (known: {MULTINODE_FABRICS})")
    ib_default = 0 if fabric in IB_FABRICS else 1
    lines = [f"export NCCL_IB_DISABLE=${{NCCL_IB_DISABLE:-{ib_default}}}",
             "export NCCL_DEBUG=${NCCL_DEBUG:-WARN}"]
    if fabric in RDMA_FABRICS:  # ordered, not proven reachable (Modal's RDMA is)
        lines.append(_IB_GUARD)
        if cloud == "together":
            lines.append(_TOGETHER_IB)
    if fabric == FABRIC_EFA:
        lines.append(_EFA_GUARD)
    iface = MULTINODE_SOCKET_IFNAME.get(cloud, "")
    if iface == "auto":
        lines += [_DETECT_IFACE,
                  'echo "[yeto-island] socket interface: ${YETO_IFACE:-<none>}"',
                  'export NCCL_SOCKET_IFNAME="$YETO_IFACE" GLOO_SOCKET_IFNAME="$YETO_IFACE"']
    elif iface:
        lines += [f"export NCCL_SOCKET_IFNAME={iface}", f"export GLOO_SOCKET_IFNAME={iface}"]
    return "\n".join(lines) + "\n"


# Clouds that accept sky's ``network_tier="best"`` only for some shapes: Nebius
# offers the InfiniBand tier for H100:8 / H200:8 nodes only and REJECTS the
# request for anything else ("Catalog does not contain any instances"), so a
# 2x1xL40S island must not ask for it (the multi-node
# prelude then runs NCCL over TCP with NCCL_IB_DISABLE=1 there; an 8x H100 / H200
# island that orders the tier keeps NCCL's IB transport on, multinode_fabric).
NETWORK_TIER_BEST_SHAPES = {"nebius": {("H100", 8), ("H200", 8)}}
# the fabric a cloud's network_tier="best" order gives a cuda node, and its shapes
_TIER_BEST_FABRIC = {"nebius": (FABRIC_IB, frozenset(NETWORK_TIER_BEST_SHAPES["nebius"])),
                     "aws": (FABRIC_EFA, AWS_EFA_SHAPES)}


def multinode_network_tier(cloud: str, gpu: str, gpus_per_node: int) -> str | None:
    """``"best"`` for a multi-node island when the cloud can honor it, else None."""
    shapes = NETWORK_TIER_BEST_SHAPES.get(cloud)
    if shapes is not None and (gpu.upper(), int(gpus_per_node)) not in shapes:
        return None
    return "best"


def rl_island_spec(args, spec):
    """The island view of ``spec`` under ``--rl-island-use-gpus-per-node M`` (m5 on
    8-GPU machines: provision N physical GPUs per node, give the island only local
    GPUs ``0..M-1``). Every island-side rule (trainer shape, layout, colocated
    engine check, gpu_pool, learner ``--rl-island-gpus-per-node``) sees M; the sky
    resources keep the physical ``spec``. Unset -> ``spec`` itself (no change)."""
    m = getattr(args, "rl_island_use_gpus_per_node", None)
    if m is None:
        return spec
    m = int(m)
    if m < 1 or m > spec.gpus_per_node:
        raise ValueError(f"--rl-island-use-gpus-per-node {m} must be in 1..{spec.gpus_per_node} "
                         f"(physical GPUs per node of {spec})")
    if spec.cloud == "modal":
        raise ValueError("--rl-island-use-gpus-per-node is not supported on Modal islands")
    if m == spec.gpus_per_node:
        return spec
    return dataclasses.replace(spec, gpus_per_node=m)


def rl_island_count(args) -> int:
    """The number of learner islands of the launch (one per ``--gpu`` entry)."""
    return len(parse_gpu_spec(args.gpu)) if getattr(args, "gpu", None) else 1


def rl_island_args(args, learner_id: int):
    """``args`` as island ``learner_id`` sees it (rl-mixed-island-placement): a
    copy with its per-island placement values, or ``args`` itself without any.
    Every island-side rule below (trainer shape, layout, minimum nodes, learner
    command) reads the placement from these args, never from the run-wide ones.
    ``--rl-island-engine`` (hetero-1114 A22) adds the island's own image and
    backend on top; without it the result is unchanged."""
    from ..rl.engine import island_engine, island_placement

    count = rl_island_count(args)
    placed = island_placement.island_args(args, learner_id, count)
    if not island_engine.requested(args):
        return placed
    return island_engine.island_args(placed, learner_id, count)


def rl_island_placement_args(args) -> list:
    """One island args copy per distinct placement value set of the launch."""
    seen, out = set(), []
    for m in range(rl_island_count(args)):
        iargs = rl_island_args(args, m)
        # rollout_num_gpus is included because a colocated island of a mixed
        # run drops it (island_placement.island_args); the other fields follow.
        key = (getattr(iargs, "rl_placement", "colocated"),
               getattr(iargs, "rl_standby_gpus", 0), getattr(iargs, "rollout_num_gpus", None),
               getattr(iargs, "rl_island_use_gpus_per_node", None),
               getattr(iargs, "rl_backend", None), getattr(iargs, "rl_image", None))
        if key not in seen:
            seen.add(key)
            out.append(iargs)
    return out


def rl_island_placement_records(args) -> list[dict]:
    """Run manifest / dry-run rows: every island's placement values and the
    AlgorithmSpec hash it receives (the same on every island)."""
    from ..rl.engine import island_placement

    algorithm = getattr(args, "rl_expected_algorithm_sha256", None)
    return [{**p.record(), "algorithm_sha256": algorithm}
            for p in island_placement.island_placements(args, rl_island_count(args))]


def rl_island_gpu_env(args, spec) -> str:
    """Shell exports pinning the island to local GPUs ``0..M-1`` (exported before
    ``ray start`` so Ray, the learner, Miles actors and the sglang subprocesses all
    inherit them); "" without ``--rl-island-use-gpus-per-node`` or when M equals the
    physical count."""
    island = rl_island_spec(args, spec)
    if island is spec:
        return ""
    m = island.gpus_per_node
    return (f"export CUDA_VISIBLE_DEVICES={','.join(str(i) for i in range(m))} "
            f"YETO_ISLAND_USE_GPUS_PER_NODE={m}\n"
            f'echo "[yeto-island] GPUs: physical {spec.gpus_per_node}/node, allocated {m}/node '
            f'(CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"\n')


# Clouds whose RL island runs in sky's docker runtime with a fixed /dev/shm:
# Ray refuses an object store larger than /dev/shm at `ray start`. Nebius gives
# the container 200 GB ("configured object store size (644 GB)
# exceeds /dev/shm size (200 GB)").
SHM_CAPPED_STORE_CLOUDS = frozenset({"nebius"})
SHM_STORE_FRACTION = (9, 10)  # the store gets at most 90% of /dev/shm


def shm_capped_store_bytes(requested: int) -> str:
    """Shell for ``min(requested, 90% of /dev/shm)`` in bytes, evaluated on the node
    at ``ray start`` (the requested size when /dev/shm cannot be read); prints a
    note to stderr when it lowers the size."""
    num, den = SHM_STORE_FRACTION
    return ("$(r=%d; s=$(df -B1 --output=size /dev/shm 2>/dev/null | tail -1 | tr -dc 0-9); "
            "s=$(( ${s:-0} * %d / %d )); "
            "if [ \"$s\" -gt 0 ] && [ \"$s\" -lt \"$r\" ]; then "
            "echo \"[yeto-island] Ray object store lowered from $r to $s bytes (90%% of /dev/shm)\" >&2; "
            "echo \"$s\"; else echo \"$r\"; fi)") % (requested, num, den)


def rl_island_ray_storage(args, *, head: bool, cloud: str | None = None) -> str:
    """``ray start`` flags for the island's object store size and spill dir.

    The spill directory is a cluster setting, so only the head gets it (its
    raylets read it from the GCS); every node gets the store size. On a cloud in
    :data:`SHM_CAPPED_STORE_CLOUDS` the size is capped at 90% of the node's
    /dev/shm when the node starts Ray."""
    flags = ""
    store_gib = getattr(args, "rl_island_ray_object_store_gib", None)
    if store_gib is not None and int(store_gib) < 1:
        raise ValueError("--rl-island-ray-object-store-gib must be >= 1")
    head_gib = getattr(args, "rl_island_ray_head_object_store_gib", None)
    if head_gib is not None and int(head_gib) < 1:
        raise ValueError("--rl-island-ray-head-object-store-gib must be >= 1")
    if head and head_gib is not None:
        store_gib = head_gib
    if store_gib is not None:
        requested = int(store_gib) << 30
        if cloud in SHM_CAPPED_STORE_CLOUDS:
            flags += f' --object-store-memory="{shm_capped_store_bytes(requested)}"'
        else:
            flags += f" --object-store-memory={requested}"
    spill_dir = getattr(args, "rl_island_ray_spill_dir", None)
    if head and spill_dir:
        spilling = json.dumps({"type": "filesystem", "params": {"directory_path": spill_dir}})
        flags += " --system-config=" + shlex.quote(json.dumps({"object_spilling_config": spilling}))
    return flags


RAY_HEAD_START_WAIT_DEFAULT_S = 120  # Ray 2.58's raylet_start_wait_time_s when preallocating


def rl_island_ray_head_env(args) -> str:
    """Environment prefix for the head's ``ray start`` ("" when unset).

    ``--rl-island-ray-head-preallocate`` sets RAY_preallocate_plasma_memory=1:
    the head raylet's plasma store maps its whole store with MAP_POPULATE at
    start.  In Ray 2.58 the store binds its socket only
    after that populate, while the raylet connects to it with
    raylet_client_num_connect_attempts tries 1 s apart (default 10) and
    aborts on failure; ``ray start`` waits raylet_start_wait_time_s for the
    node to register (read from the Ray source).  Both get the start-wait
    seconds.  On a Modal CPU container (gVisor) the populate returned at once
    and a 300 GiB preallocated head started in 8.4 s."""
    prealloc = bool(getattr(args, "rl_island_ray_head_preallocate", False))
    wait_s = getattr(args, "rl_island_ray_head_start_wait_s", None)
    if wait_s is not None and int(wait_s) < 1:
        raise ValueError("--rl-island-ray-head-start-wait-s must be >= 1")
    if prealloc and getattr(args, "rl_island_ray_head_object_store_gib", None) is None \
            and getattr(args, "rl_island_ray_object_store_gib", None) is None:
        raise ValueError("--rl-island-ray-head-preallocate needs --rl-island-ray-head-object-store-gib "
                         "or --rl-island-ray-object-store-gib (Ray's default store size would be "
                         "populated in full)")
    env = "RAY_preallocate_plasma_memory=1 " if prealloc else ""
    if prealloc and wait_s is None:
        wait_s = RAY_HEAD_START_WAIT_DEFAULT_S
    if wait_s is not None:
        env += (f"RAY_raylet_start_wait_time_s={int(wait_s)} "
                f"RAY_raylet_client_num_connect_attempts={int(wait_s)} ")
    return env


def rl_island_ray_spill_dir_prelude(args) -> str:
    """Create the spill dir before ``ray start`` ("" when unset)."""
    spill_dir = getattr(args, "rl_island_ray_spill_dir", None)
    return f"mkdir -p {shlex.quote(spill_dir)}\n" if spill_dir else ""


def rl_island_ray_gpus(args, spec) -> str:
    island = rl_island_spec(args, spec)
    return "" if island is spec else f" --num-gpus={island.gpus_per_node}"


def rl_actor_gpus_per_node(args, spec) -> int:
    """Trainer GPUs per node: all of them when colocated; under
    ``--rl-placement fixed-partition`` the rest after rollout and standby."""
    if getattr(args, "rl_placement", "colocated") != "fixed-partition":
        return spec.gpus_per_node
    rollout = int(getattr(args, "rollout_num_gpus", 0) or 0)
    standby = int(getattr(args, "rl_standby_gpus", 0) or 0)
    if rollout < 1:
        raise ValueError("--rl-placement fixed-partition needs --rollout-num-gpus >= 1")
    if spec.num_nodes == 1:
        return spec.gpus_per_node - rollout - standby
    return rl_trainer_shape(args, spec)[1]


def rl_trainer_shape(args, spec) -> tuple[int, int]:
    """``(actor_num_nodes, actor_num_gpus_per_node)`` of the island's trainer
    Colocated: every GPU. Fixed partition: the island
    total minus ``--rl-rollout-gpus`` and ``--rl-standby-gpus`` (island totals),
    laid out as the leading logical bundles; it must occupy the same number of
    GPUs on every node it uses (Miles' rectangle) and keep every TP*PP group
    on one node."""
    if getattr(args, "rl_placement", "colocated") != "fixed-partition":
        return spec.num_nodes, spec.gpus_per_node
    rollout = int(getattr(args, "rollout_num_gpus", 0) or 0)
    standby = int(getattr(args, "rl_standby_gpus", 0) or 0)
    if rollout < 1:
        raise ValueError("--rl-placement fixed-partition needs --rollout-num-gpus >= 1")
    trainer = spec.total_gpus - rollout - standby
    if trainer < 1:
        raise ValueError(
            "--rl-placement fixed-partition needs --rl-rollout-gpus + --rl-standby-gpus "
            f"< island GPUs ({spec.total_gpus})"
        )
    layout = rl_island_layout(args, spec)
    if layout is not None:
        return layout[0], layout[1]
    from ..rl.engine.multinode import Topology, TopologyError, rectangular_trainer

    topology = Topology(spec.num_nodes, spec.gpus_per_node)
    try:
        return rectangular_trainer([topology.slot_of(b) for b in range(trainer)])
    except TopologyError as exc:
        raise ValueError(f"--rl-placement fixed-partition on {spec}: {exc}") from None


def rl_cross_node_switches(args) -> tuple[bool, bool]:
    """``(allow_cross_node_tp, allow_cross_node_engine_tp)`` (ruling 2026-10-04 v2):
    the CLI flags ``--rl-allow-cross-node-tp`` / ``--rl-allow-cross-node-engine-tp`` OR
    the initial elastic cfg's ``parallel.allow_cross_node_*`` (set by
    ``_check_ports_infra_switches``); either spelling lifts the default preference and
    both are forwarded to the learner."""
    cfg = getattr(args, "rl_elastic_initial_cfg_switches", None) or {}
    return (bool(getattr(args, "rl_allow_cross_node_tp", False) or cfg.get("allow_cross_node_tp")),
            bool(getattr(args, "rl_allow_cross_node_engine_tp", False) or cfg.get("allow_cross_node_engine_tp")))


def rl_colocated_engine_check(args, spec) -> list[dict[str, int]]:
    """m5: node rules of a colocated multi-node island's rollout engines (ruling
    2026-10-04 v2): engine i = logical bundles ``i*g .. i*g+g-1`` of the island; one
    node by default, a cross-node engine only with ``--rl-allow-cross-node-engine-tp``
    and as whole nodes. Returns the expected sglang TP rank map of engine 0 (the
    m5 judge's rank -> GPU reconciliation reference); raises ValueError otherwise."""
    from ..rl.engine.multinode import (Topology, TopologyError, colocated_engine_slots,
                                      node_placement_rejection, sglang_tp_rank_map)

    g = int(getattr(args, "rollout_num_gpus_per_engine", 1) or 1)
    topology = Topology(spec.num_nodes, spec.gpus_per_node)
    _tp, cross_engine = rl_cross_node_switches(args)
    try:
        engines = colocated_engine_slots(topology.total, g, topology)
    except TopologyError as exc:
        raise ValueError(f"colocated rollout engines on {spec}: {exc}") from None
    why = node_placement_rejection({"trainer": [], "rollout": engines, "standby": []},
                                   gpus_per_engine=g, allow_cross_node_engine=cross_engine,
                                   gpus_per_node=spec.gpus_per_node)
    if why:
        raise ValueError(f"colocated rollout engines on {spec}: {why}")
    if cross_engine and g > spec.gpus_per_node:
        print("[launcher] WARNING: --rl-allow-cross-node-engine-tp: a colocated rollout engine of "
              f"{g} GPUs spans {g // spec.gpus_per_node} whole nodes (sglang nnodes>1; scales "
              "as one replica)")
    return sglang_tp_rank_map(engines[0])


def rl_cross_node_flags(args) -> str:
    tp, engine = rl_cross_node_switches(args)
    return _rl_backend_module(args, "launch_flags").cross_node_flags(tp, engine)


def rl_island_layout(args, spec) -> tuple[int, int, dict[str, tuple[int, ...]]] | None:
    """Q2 (2026-10-04 ruling, mixed rollout/trainer nodes): the trainer shape and
    role -> logical bundle map derived from the ``--rl-elastic-initial-config``'s
    explicit ``placement`` (``args.rl_elastic_initial_placement_slots``, set by
    ``_check_ports_infra_switches``), or None when the manifest declares no
    placement (the leading-bundle layout of :func:`rl_trainer_shape` stays).
    The placement must match ``--gpu`` / ``--rl-rollout-gpus`` / ``--rl-standby-gpus``
    (island totals), be a rectangle of contiguous per-node runs
    (``multinode.trainer_layout``) and agree with ``PlacementRequest.trainer_shape``
    (the learner-side rule set); any disagreement fails here, before any cloud work."""
    slots = getattr(args, "rl_elastic_initial_placement_slots", None)
    if slots is None or getattr(args, "rl_placement", "colocated") != "fixed-partition":
        return None
    PlacementRequest = _rl_backend_module(args, "placement").PlacementRequest
    from ..rl.engine.multinode import Topology, TopologyError, trainer_layout

    rollout = int(getattr(args, "rollout_num_gpus", 0) or 0)
    standby = int(getattr(args, "rl_standby_gpus", 0) or 0)
    name = getattr(args, "rl_elastic_initial_config", None)
    counts = (len(slots["trainer"]), sum(len(e) for e in slots["rollout"]), len(slots["standby"]))
    if counts[1] != rollout or counts[2] != standby or sum(counts) != spec.total_gpus:
        raise ValueError(
            f"--rl-elastic-initial-config {name!r} placement is T{counts[0]} R{counts[1]} "
            f"S{counts[2]} but the launch asks for --rl-rollout-gpus {rollout} "
            f"--rl-standby-gpus {standby} on {spec} ({spec.total_gpus} GPUs)")
    topology = Topology(spec.num_nodes, spec.gpus_per_node)
    try:
        nodes, per_node, bundle_map = trainer_layout(slots, topology)
    except TopologyError as exc:
        raise ValueError(f"--rl-elastic-initial-config {name!r} placement on {spec}: {exc}") from None
    engine = int(getattr(args, "rollout_num_gpus_per_engine", 1) or 1)
    tp = int(getattr(args, "tensor_parallel", 1) or 1)
    pp = int(getattr(args, "pipeline_parallel", 1) or 1)
    cp = int(getattr(args, "context_parallel", 1) or 1)
    ep = int(getattr(args, "expert_parallel", 1) or 1)
    try:
        # Q1/Q3: only the in-node group tp*cp must stay on one node; PP and EP
        # groups may span nodes (M1: T2 = n0:0 + n1:0 with --pipeline-parallel 2).
        request = PlacementRequest(
            kind="fixed-partition", trainer_gpus=counts[0], rollout_gpus=rollout,
            gpus_per_engine=engine, standby_gpus=standby,
            gpus_per_node=spec.gpus_per_node if spec.num_nodes > 1 else None,
            model_parallel=tp * pp * cp, node_parallel=tp * cp, expert_parallel=ep,
            bundle_map=bundle_map, allow_cross_node_tp=rl_cross_node_switches(args)[0],
            allow_cross_node_engine_tp=rl_cross_node_switches(args)[1])
        shape = request.trainer_shape()
    except ValueError as exc:
        raise ValueError(f"--rl-elastic-initial-config {name!r} placement on {spec}: {exc}") from None
    if shape != (nodes, per_node):
        raise ValueError(
            f"--rl-elastic-initial-config {name!r}: launcher trainer shape {(nodes, per_node)} "
            f"disagrees with PlacementRequest.trainer_shape {shape}")
    return nodes, per_node, bundle_map


def rl_island_bundle_map_flag(args, spec) -> str:
    """`` --rl-island-bundle-map JSON`` for the learner when the cfg placement differs
    from the leading-bundle layout; "" otherwise (single node and whole-node
    trainer layouts are byte-identical to the pre-Q2 launcher)."""
    layout = rl_island_layout(args, spec)
    if layout is None:
        return ""
    from ..rl.engine.multinode import leading_bundle_map

    bundle_map = layout[2]
    counts = tuple(len(bundle_map[r]) for r in ("trainer", "rollout", "standby"))
    if bundle_map == leading_bundle_map(*counts):
        return ""
    return _rl_backend_module(args, "launch_flags").bundle_map_flag(bundle_map)


def rl_min_nodes(args, spec) -> int:
    """Minimum learner nodes: one trainer model-parallel
    replica + one rollout engine + standby, or ``--rl-min-nodes-per-learner``
    when that is larger."""
    from ..rl.engine.multinode import TopologyError, min_nodes, trainer_replica_gpus

    explicit = int(getattr(args, "rl_min_nodes_per_learner", 0) or 0)
    if getattr(args, "rl_placement", "colocated") != "fixed-partition":
        return max(1, explicit)
    tp = int(getattr(args, "tensor_parallel", 1) or 1)
    pp = int(getattr(args, "pipeline_parallel", 1) or 1)
    cp = int(getattr(args, "context_parallel", 1) or 1)
    ep = int(getattr(args, "expert_parallel", 1) or 1)
    etp = int(getattr(args, "expert_tensor_parallel", 1) or 1)  # the learner pins --expert-tensor-parallel-size 1
    engine = int(getattr(args, "rollout_num_gpus_per_engine", 1) or 1)
    try:
        # Q1/Q3 ruling 2026-10-04: the smallest replica may span nodes (EP/PP
        # cross nodes); only tp*cp must stay inside a node. EP shares ranks with
        # TP x DP (trainer_replica_gpus), it is not a further multiplier.
        replica = trainer_replica_gpus({"tp": tp, "cp": cp, "pp": pp, "ep": ep, "etp": etp})
        cross_tp, cross_engine = rl_cross_node_switches(args)
        derived = min_nodes(trainer_min_gpus=replica, rollout_min_gpus=engine,
                            standby_gpus=int(getattr(args, "rl_standby_gpus", 0) or 0),
                            gpus_per_node=spec.gpus_per_node, node_parallel=tp * cp,
                            allow_cross_node_tp=cross_tp, allow_cross_node_engine=cross_engine)
    except TopologyError as exc:
        raise ValueError(f"recipe parallelism does not fit {spec}: {exc}") from None
    return max(derived, explicit)


# Per-node vCPU floor for RL (miles/ports) islands. Ray must fit every CPU
# actor next to the GPU workers; on a 1-GPU island miles requests roughly:
# InferenceController 1 + TrainerController 1 + RolloutExecutor 1 +
# registration reporter 1 (inference deploys) + MegatronTrainRayActor 0.4/GPU
# + RayWorkerManager helpers 0.2 each + CommandActor/router 0.001 each, i.e.
# ~4+ CPUs before sglang's own processes. A 4-vCPU node (AWS g5.xlarge /
# g6e.xlarge) left Ray with "Pending Demands: {'CPU': 1.0}" and the job hung
# 8+ keeps headroom; Nebius' smallest L40S (8 vCPU) and
# H100/H200 shapes (16/128 vCPU) already satisfy it, so they are unchanged.
# Applies per node, so multi-node islands get the same floor. An explicit
# --learner-cpus or --learner-instance-type wins. Pre-provisioned pools
# (ssh/kubernetes) and Modal size themselves and are left untouched.
RL_ISLAND_MIN_CPUS = "8+"

# Island roles. A "train" island trains,
# publishes and joins the merge pool; an "eval" island only serves inference for
# the eval store (yeto.cloud.modal_eval_island) and never joins the pool or
# submits a delta (yeto.rl.engine.island_ledger refuses it).
ISLAND_ROLE_ENV = "YETO_RL_ISLAND_ROLE"
ISLAND_ROLE_TRAIN = "train"
ISLAND_ROLE_EVAL = "eval"
ISLAND_ROLES = (ISLAND_ROLE_TRAIN, ISLAND_ROLE_EVAL)


def island_role_env(role: str) -> dict[str, str]:
    """Container env naming the island's role; unknown roles fail before any cloud call."""
    if role not in ISLAND_ROLES:
        raise ValueError(f"unknown island role {role!r} (known: {ISLAND_ROLES})")
    return {ISLAND_ROLE_ENV: role}


def rl_island_cpus(args, cloud: str | None = None):
    if getattr(args, "learner_cpus", None):
        return args.learner_cpus
    if getattr(args, "learner_instance_type", None):
        return None
    if cloud in ("ssh", "kubernetes", "modal"):
        return None
    return RL_ISLAND_MIN_CPUS
