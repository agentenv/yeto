"""Checks of a run's own (SSH inventory) nodes across its pools and its trainer islands.

``yeto run up`` (and its dry run) checks, before anything starts:

* two ``provider.kind: ssh`` pools of the run that may take one node of one lease store
  (``lease_store``: a node lease is held per node name). A pool skips a node another
  pool holds and takes another free one of its slots, so this is refused only when
  there are not enough nodes: both pools name the node (``provider.nodes``), or their
  targets together exceed the nodes the two pools can take. Otherwise a note says it.
  Two pools may share a node's cards (``provider.devices``) through an inventory
  without ``lease_store``;
* an ssh pool on a node of the run's own ``ssh:`` trainer islands (their nodes and their
  ``trainer-spare`` nodes). Without node leases common to both (one lease store, one
  node name) the trainer takes every card of its nodes: refused. With them, the
  trainer picks free nodes and skips one a pool holds: refused only when the trainer
  nodes left after the pools' (quarantined nodes not counted) are fewer than the
  islands need; otherwise a warning.

One machine is one SSH host (``host`` after any ``user@``), one cluster address
(``address``, a loopback one excepted: it is each container's own), or one node name of
one inventory file.
"""

from __future__ import annotations

import ipaddress
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .node_inventory import Node

ERROR, WARN, NOTE = "error", "warn", "note"


@dataclass(frozen=True)
class Finding:
    level: str  # ERROR refuses the run; WARN / NOTE are preflight lines
    text: str


@dataclass(frozen=True)
class OwnPool:
    """An ssh pool of the run: the nodes its slots may take, its target, and whether it
    names them (``provider.nodes``)."""

    name: str
    nodes: tuple[Node, ...]
    target: int
    named: bool
    store: str | None
    inventory: str | None
    role: str = "sampler"
    allow_trainer_spares: bool = False
    spare_reclaim_mode: str = "turn_cut"


@dataclass
class TrainerSide:
    """The ``ssh:`` trainer islands of one inventory file: their entries (one per island),
    the nodes they may take (``nodes``; every trainer node when they are picked at launch),
    the inventory's spares, its lease store and the nodes the islands need."""

    inventory: str | None
    store: str | None
    entries: list[str] = field(default_factory=list)
    nodes: list[Node] = field(default_factory=list)
    spares: list[Node] = field(default_factory=list)
    need: int = 0
    quarantined: set[str] = field(default_factory=set)


def _path(value: Any) -> str | None:
    if not value:
        return None
    try:
        return str(Path(os.path.expanduser(str(value))).resolve())
    except OSError:
        return str(value)


def store_key(value: Any) -> str | None:
    """A lease store as one key (:func:`~.node_inventory.parse_lease_store`; ``file://``
    and the bare directory are one store)."""
    from .node_inventory import InventoryError, parse_lease_store  # noqa: PLC0415

    try:
        uri = parse_lease_store(value)
    except InventoryError:
        return None
    if uri is not None and uri.startswith("file://"):
        uri = uri[len("file://"):]
    return uri


class DuplicatePhysicalHostError(ValueError):
    """Multiple inventory nodes point to the same physical host."""


def parse_ssh_config_file(path: str | Path) -> dict[str, dict[str, str]]:
    """Parse an OpenSSH config file into a mapping of host patterns to options."""
    p = Path(path).expanduser()
    if not p.is_file():
        return {}
    try:
        text = p.read_text()
    except OSError:
        return {}
    entries: dict[str, dict[str, str]] = {}
    current_hosts: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition(" ")
        if not value:
            key, _, value = line.partition("\t")
        key = key.strip().lower()
        value = value.strip()
        if key == "host":
            current_hosts = [h.strip().lower() for h in value.split()]
            for h in current_hosts:
                entries.setdefault(h, {})
        elif current_hosts:
            for h in current_hosts:
                entries[h][key] = value
    return entries


def resolve_ssh_identity(
    node: Node | str,
    *,
    ssh_config: str | Path | None = None,
) -> tuple[str, int, str | None, str | None]:
    """Resolve (hostname, port, user, host_key_alias) for an SSH node or target string.

    Returns:
        (hostname.lower(), port, user, host_key_alias)
    """
    options: list[str] = []
    if isinstance(node, Node):
        raw_target = str(node.host).strip()
        options = list(node.ssh_options())
    else:
        raw_target = str(node).strip()

    opt_user: str | None = None
    opt_port: int | None = None
    opt_alias: str | None = None
    for i, opt in enumerate(options):
        if opt == "-o" and i + 1 < len(options):
            val = options[i + 1]
            k, _, v = val.partition("=")
            k, v = k.strip().lower(), v.strip()
            if k == "user" and v:
                opt_user = v
            elif k == "port" and v:
                try:
                    opt_port = int(v)
                except ValueError:
                    pass
            elif k == "hostkeyalias" and v:
                opt_alias = v

    cfg_user: str | None = None
    cfg_port: int | None = None
    cfg_alias: str | None = None
    cfg_hostname: str | None = None

    config_path = Path(ssh_config).expanduser() if ssh_config else Path("~/.ssh/config").expanduser()
    if config_path.is_file():
        entries = parse_ssh_config_file(config_path)
        match = entries.get(raw_target.lower())
        if match:
            cfg_hostname = match.get("hostname")
            if match.get("port"):
                try:
                    cfg_port = int(match["port"])
                except ValueError:
                    pass
            cfg_user = match.get("user")
            cfg_alias = match.get("hostkeyalias")

    target_user: str | None = None
    target_port: int | None = None
    target_host = raw_target

    if "@" in target_host:
        target_user, target_host = target_host.split("@", 1)
    if ":" in target_host and not target_host.startswith("["):
        target_host, p_str = target_host.rsplit(":", 1)
        try:
            target_port = int(p_str)
        except ValueError:
            target_host = raw_target

    hostname = (cfg_hostname or target_host).strip().lower()
    port = opt_port or cfg_port or target_port or 22
    user = opt_user or cfg_user or target_user
    host_key_alias = opt_alias or cfg_alias

    return (hostname, port, user, host_key_alias)


def static_identity_key(
    node: Node | str,
    *,
    ssh_config: str | Path | None = None,
) -> tuple[str, int, str | None, str | None]:
    """Static identity key (hostname, port, user, host_key_alias) for host deduplication."""
    return resolve_ssh_identity(node, ssh_config=ssh_config)


def check_gateway_host_key_alias(
    nodes: Sequence[Node],
    *,
    ssh_config: str | Path | None = None,
) -> list[Finding]:
    """Emit an actionable diagnostic/hint if multiple nodes share (hostname, port) with different users

    without distinct HostKeyAlias to prevent known_hosts collisions.
    """
    by_endpoint: dict[tuple[str, int], list[tuple[Node, tuple[str, int, str | None, str | None]]]] = {}
    for node in nodes:
        ident = resolve_ssh_identity(node, ssh_config=ssh_config)
        by_endpoint.setdefault((ident[0], ident[1]), []).append((node, ident))

    findings: list[Finding] = []
    for (host, port), entries in by_endpoint.items():
        if len(entries) <= 1:
            continue
        if port == 22 and not ("gateway" in host or "piper" in host):
            continue
        users = {ident[2] for _, ident in entries if ident[2] is not None}
        if len(users) > 1:
            aliases = [ident[3] for _, ident in entries]
            if any(a is None for a in aliases) or len(set(aliases)) < len(entries):
                node_names = [node.name for node, _ in entries]
                hints = [f"  Host {node.name}\n    HostName {host}\n    Port {port}\n    HostKeyAlias {node.name}"
                         for node, _ in entries]
                msg = (
                    f"nodes {', '.join(node_names)} share gateway {host}:{port} with different SSH users "
                    f"({', '.join(sorted(users))}) but lack distinct HostKeyAlias. "
                    f"Configure distinct HostKeyAlias in ~/.ssh/config or pass '-o HostKeyAlias=<node_id>' "
                    f"to prevent known_hosts host-key conflict:\n" + "\n".join(hints)
                )
                findings.append(Finding(WARN, msg))
    return findings


def verify_distinct_physical_hosts(probes: Sequence[Mapping[str, Any] | Any]) -> list[Finding]:
    """Dynamic physical-host probe dedup: verify remote boot_id and GPU UUID set intersection.

    Raises DuplicatePhysicalHostError if two nodes point to the same physical GPU box.
    """
    records: list[tuple[str, str | None, set[str]]] = []
    for p in probes:
        if isinstance(p, Mapping):
            name = str(p.get("node") or p.get("name") or "unknown")
            boot_id = str(p.get("boot_id")).strip() if p.get("boot_id") else None
            uuids_raw = p.get("gpu_uuids") or p.get("uuids") or []
        else:
            name = str(getattr(p, "node", None) or getattr(p, "name", "unknown"))
            boot_id = str(getattr(p, "boot_id", "")).strip() or None
            uuids_raw = getattr(p, "gpu_uuids", None) or getattr(p, "uuids", [])
        gpu_uuids = {str(u).strip() for u in uuids_raw if str(u).strip()}
        records.append((name, boot_id, gpu_uuids))

    findings: list[Finding] = []
    for i in range(len(records)):
        name_a, boot_a, gpus_a = records[i]
        for j in range(i + 1, len(records)):
            name_b, boot_b, gpus_b = records[j]
            shared_gpus = gpus_a & gpus_b
            if shared_gpus:
                msg = (f"nodes {name_a} and {name_b} point to the same physical host: "
                       f"shared GPU UUID(s) {sorted(shared_gpus)}")
                raise DuplicatePhysicalHostError(msg)
            if boot_a and boot_b and boot_a == boot_b:
                msg = (f"nodes {name_a} and {name_b} point to the same physical host: "
                       f"identical boot_id {boot_a}")
                raise DuplicatePhysicalHostError(msg)

    return findings


def _host(node: Node) -> str:
    return str(node.host).rsplit("@", 1)[-1].strip().lower()


def _address(node: Node) -> str | None:
    address = getattr(node, "address", None)
    if not address:
        return None
    try:
        return None if ipaddress.ip_address(address).is_loopback else str(address)
    except ValueError:
        return str(address)


def same_machine(a: Node, a_inventory: str | None, b: Node, b_inventory: str | None,
                 *, ssh_config: str | Path | None = None) -> bool:
    """One machine (module doc): one SSH host (any user), one address, or one name of one inventory."""
    id_a = resolve_ssh_identity(a, ssh_config=ssh_config)
    id_b = resolve_ssh_identity(b, ssh_config=ssh_config)

    # 1. Distinct explicit HostKeyAliases mean distinct endpoints
    if id_a[3] is not None and id_b[3] is not None:
        if id_a[3] != id_b[3]:
            return False
        if id_a[3] == id_b[3] and id_a[0] == id_b[0] and id_a[1] == id_b[1]:
            return True

    # 2. Shared gateway handling: same hostname and port
    if id_a[0] == id_b[0] and id_a[1] == id_b[1]:
        # Distinct users on gateway port (!= 22) or when either has HostKeyAlias
        if id_a[2] != id_b[2] and (id_a[1] != 22 or id_a[3] is not None or id_b[3] is not None):
            return False
        # Exact match on all resolved static identity elements
        if id_a == id_b:
            return True
        # Traditional same machine check on standard port 22 without HostKeyAlias
        if id_a[1] == 22 and id_a[3] is None and id_b[3] is None:
            return True

    if _host(a) == _host(b):
        if (id_a[3] and id_b[3] and id_a[3] != id_b[3]) or (id_a[2] != id_b[2] and id_a[1] != 22):
            return False
        return True
    if _address(a) is not None and _address(a) == _address(b):
        return True
    return a.name == b.name and a_inventory is not None and a_inventory == b_inventory


def _own_pools_with_errors(pools: Sequence[tuple[str, Mapping[str, Any]]]) -> tuple[list[OwnPool], list[Finding]]:
    """The run's ssh pools (``(name, pool config)``) plus static errors for pools that
    enable ``allow_trainer_spares`` without a ``lease_store``."""
    from .nc.cli import slot_list  # noqa: PLC0415
    from .ssh_sampler_pool import parse_config  # noqa: PLC0415

    out: list[OwnPool] = []
    errors: list[Finding] = []
    for name, cfg in pools:
        provider = cfg.get("provider") if isinstance(cfg.get("provider"), Mapping) else {}
        if provider.get("kind") != "ssh":
            continue
        try:
            conf = parse_config(dict(cfg))
            slots = slot_list(dict(cfg)) if ("slots" in cfg or "accounts" in cfg) else list(range(len(conf.nodes)))
            target = int(cfg.get("target", 1))
        except ValueError as error:
            if provider.get("allow_trainer_spares") is True and "lease_store" in str(error):
                errors.append(Finding(ERROR, f"pool {name}: {error}"))
            continue
        except (TypeError, KeyError, OSError):
            continue
        nodes = tuple(conf.nodes[s] for s in dict.fromkeys(slots) if 0 <= int(s) < len(conf.nodes))
        role = str(cfg.get("role", "sampler"))
        out.append(OwnPool(name, nodes, target, provider.get("nodes") is not None, store_key(conf.lease_store),
                           _path(provider.get("inventory")), role=role,
                           allow_trainer_spares=conf.allow_trainer_spares,
                           spare_reclaim_mode=conf.spare_reclaim_mode))
    return out, errors


def own_pools(pools: Sequence[tuple[str, Mapping[str, Any]]]) -> list[OwnPool]:
    """The run's ssh pools (``(name, pool config)``; another kind, or a config its own
    checks refuse, is skipped: its pool dry run says why)."""
    return _own_pools_with_errors(pools)[0]


def _pool_pair(a: OwnPool, b: OwnPool) -> Finding | None:
    if a.store is None or a.store != b.store:
        return None  # a node lease is taken per node in one lease store: no common store, no wait
    shared = [n.name for n in a.nodes if any(m.name == n.name for m in b.nodes)]
    if not shared:
        return None
    union = {n.name for n in a.nodes} | {n.name for n in b.nodes}
    ways = ("Either give the pools an inventory without lease_store and split the nodes' cards with "
            "provider.devices, or put the pools on different nodes")
    if a.named and b.named:
        return Finding(ERROR, f"pools {a.name} and {b.name} both name node(s) {', '.join(shared)} in provider.nodes "
                              f"on an inventory with node leases (lease_store {a.store}): a node lease is held per "
                              f"node, so the pool that does not hold one waits for it while the other runs. {ways}")
    if a.target + b.target > len(union):
        return Finding(ERROR, f"pools {a.name} and {b.name} share node(s) {', '.join(shared)} of an inventory with "
                              f"node leases (lease_store {a.store}): their targets ({a.target} + {b.target}) are "
                              f"more than the {len(union)} node(s) the two can take, so a pool waits for a node "
                              f"the other holds. {ways}")
    return Finding(NOTE, f"pools {a.name} and {b.name} may both take node(s) {', '.join(shared)} (lease_store "
                         f"{a.store}): a pool skips a node the other holds; their targets ({a.target} + {b.target}) "
                         f"fit the {len(union)} node(s) they can take")


def _protected(pool: OwnPool, side: TrainerSide, pool_node: Node, trainer_node: Node) -> bool:
    """The pool's and the trainer's leases see each other on this node: one lease store, one name."""
    return side.store is not None and pool.store == side.store and pool_node.name == trainer_node.name


def _trainer_findings(pools: Sequence[OwnPool], side: TrainerSide,
                      quarantined: Callable[[TrainerSide], set[str]]) -> list[Finding]:
    out: list[Finding] = []
    entries = ", ".join(dict.fromkeys(side.entries))
    overlap: dict[str, list[str]] = {}  # pool -> its nodes on the trainer's (leased: may share)
    leased_nodes: set[str] = set()
    for pool in pools:
        for node in pool.nodes:
            for t, spare in [(t, False) for t in side.nodes] + [(t, True) for t in side.spares]:
                if not same_machine(node, pool.inventory, t, side.inventory):
                    continue
                what = "a trainer-spare node" if spare else "a node"
                if not _protected(pool, side, node, t):
                    out.append(Finding(ERROR, f"pool {pool.name} starts samplers on node {node.name}, which is {what} "
                                              f"of this run's trainer island {entries} ({t.name}): the trainer takes "
                                              "every card of its nodes. Put the pool on nodes with the sampler role "
                                              "only (inventory roles), or name them in provider.nodes"))
                elif spare and pool.role == "engine" and pool.allow_trainer_spares:
                    out.append(Finding(NOTE, f"pool {pool.name} (role engine, allow_trainer_spares) may borrow "
                                             f"trainer-spare node {node.name} of this run's trainer island {entries} "
                                             f"while idle (lease_store {side.store}); the trainer reclaims it via "
                                             f"{pool.spare_reclaim_mode} if a trainer node is lost"))
                elif spare:
                    out.append(Finding(WARN, f"pool {pool.name} may take node {node.name}, a trainer-spare node of "
                                             f"this run's trainer island {entries}: while the pool holds its lease "
                                             f"(lease_store {side.store}) it cannot replace a lost trainer node"))
                else:
                    overlap.setdefault(pool.name, []).append(node.name)
                    leased_nodes.add(node.name)
                break
    if not overlap:
        return out
    gone = quarantined(side)
    candidates = [t.name for t in side.nodes if t.name not in gone]
    by_pool = {p.name: p for p in pools}
    held = min(len(leased_nodes & set(candidates)),
               sum(min(by_pool[name].target, len(set(nodes) & set(candidates))) for name, nodes in overlap.items()))
    left = len(candidates) - held
    shown = "; ".join(f"pool {name} on {', '.join(nodes)}" for name, nodes in overlap.items())
    counted = (f"{len(candidates)} trainer node(s)" + (f" ({len(gone)} quarantined not counted)" if gone else "")
               + f", the pools may hold {held} of them, {left} left for the {side.need} node(s) the islands need")
    if left < side.need:
        out.append(Finding(ERROR, f"{shown}: trainer nodes of this run's trainer island(s) {entries} (lease_store "
                                  f"{side.store}): {counted}; the trainer would wait for a node a pool holds. Put "
                                  "the pools on nodes with the sampler role only, or lower their targets"))
    else:
        out.append(Finding(WARN, f"{shown}: trainer nodes of this run's trainer island(s) {entries}; the trainer "
                                 f"skips a node a pool holds (lease_store {side.store}): {counted}"))
    return out


def findings(pools: Sequence[tuple[str, Mapping[str, Any]]], sides: Sequence[TrainerSide] = (), *,
             quarantined: Callable[[TrainerSide], set[str]] | None = None,
             ssh_config: str | Path | None = None) -> list[Finding]:
    """The checks of the module doc for the run's ``(pool name, pool config)`` against
    its trainer side ``sides`` (:func:`trainer_sides`). ``quarantined``: the quarantined
    nodes of a leased side (default :func:`lease_quarantines`; read only when a pool
    may share its nodes)."""
    own, out = _own_pools_with_errors(pools)
    all_nodes: list[Node] = []
    for p in own:
        all_nodes.extend(p.nodes)
    for s in sides:
        all_nodes.extend(s.nodes)
        all_nodes.extend(s.spares)
    if all_nodes:
        out += check_gateway_host_key_alias(all_nodes, ssh_config=ssh_config)
    for i, a in enumerate(own):
        for b in own[i + 1:]:
            found = _pool_pair(a, b)
            if found is not None:
                out.append(found)
    for side in sides:
        out += _trainer_findings(own, side, quarantined or lease_quarantines)
    return out


def lease_quarantines(side: TrainerSide) -> set[str]:
    """The side's trainer nodes quarantined in its lease store (``node_quarantine``: any
    run's record); none when the store cannot be opened (the launch reads it again)."""
    if side.store is None:
        return set()
    from .node_lease import open_objects  # noqa: PLC0415
    from .node_quarantine import shared_quarantines  # noqa: PLC0415

    try:
        return set(shared_quarantines(open_objects(side.store), [n.name for n in side.nodes]))
    except Exception:  # noqa: BLE001 - not read here: every node counts (the launch reads it)
        return set()


def _need(entry: str, every: Sequence[Node]) -> int:
    from ..gpu_spec import parse_gpu_spec  # noqa: PLC0415
    from .node_inventory import island_nodes  # noqa: PLC0415

    try:
        (spec,) = parse_gpu_spec(entry)
        return int(spec.num_nodes)
    except (ValueError, TypeError):  # ssh:<inventory file>: every trainer node of it
        return len(island_nodes(list(every), "trainer"))


def trainer_sides(entries: Sequence[str], inventory: str | None) -> list[TrainerSide]:
    """The trainer side of the run's ``ssh:`` island entries (``--gpu``, one per island),
    by inventory file: the nodes the islands take and the inventory's ``trainer-spare``
    nodes. Every trainer node of the inventory counts when the islands' nodes are picked
    at launch (a leased inventory, or several islands of one inventory) or the entry is
    refused there. An entry whose inventory does not load is skipped (the trainer
    launch's own dry run says why)."""
    from .node_inventory import InventoryError, island_nodes, lease_store_of, load_inventory  # noqa: PLC0415
    from .node_quarantine import SPARE_ROLE  # noqa: PLC0415
    from .preflight.cluster import resolve_inventory  # noqa: PLC0415

    sides: dict[str | None, TrainerSide] = {}
    every_of: dict[str | None, Any] = {}
    picked: dict[str | None, list[list[Node]] | None] = {}
    for entry in entries:
        rest = entry[4:]
        own_file = rest.endswith((".yaml", ".yml", ".json")) or Path(rest).expanduser().is_file()
        source = rest if own_file else inventory
        path = _path(source)
        if path not in every_of:
            try:
                every_of[path] = load_inventory(Path(str(source)).expanduser())
            except (InventoryError, OSError, ValueError, TypeError):
                every_of[path] = None
        every = every_of[path]
        if every is None:
            continue
        side = sides.setdefault(path, TrainerSide(path, store_key(lease_store_of(every))))
        side.entries.append(entry)
        side.need += _need(entry, every)
        try:
            nodes, _every = resolve_inventory(entry, inventory)
            if picked.get(path, []) is not None:
                picked.setdefault(path, []).append(list(nodes))
        except (InventoryError, OSError, ValueError):  # refused at launch, or picked there
            picked[path] = None
    for path, side in sides.items():
        every = every_of[path]
        rows = picked.get(path)
        if side.store is not None or rows is None or len(rows) > 1:  # picked at launch: any trainer node
            side.nodes = island_nodes(list(every), "trainer")
        else:
            side.nodes = list(rows[0])
        side.spares = [n for n in every if SPARE_ROLE in n.roles and n.name not in {t.name for t in side.nodes}]
    return list(sides.values())


def island_entries(argv_gpu: str | None, island_gpus: Sequence[str] = ()) -> list[str]:
    """The ``ssh:`` entries of the run's trainer islands, one per island: the trainer's
    ``--gpu`` (a fleet's compile lists every island's cluster there) and the fleet
    islands' own (each counted once, however many lists name it)."""
    from .preflight.gate import ssh_entries  # noqa: PLC0415

    counts = Counter(ssh_entries(argv_gpu))
    for entry, n in Counter(e for gpu in island_gpus for e in ssh_entries(gpu)).items():
        counts[entry] = max(counts[entry], n)
    return [e for e, n in counts.items() for _ in range(n)]
