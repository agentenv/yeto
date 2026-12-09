"""Spare nodes of a resident ``ssh:`` trainer island (own-cluster-fleet-stability D3).

An inventory may hold more machines than the trainer island needs: a node with the role
``trainer-spare`` (:data:`SPARE_ROLE`) is no island node (``island_nodes(..., "trainer")``
does not match it), so the island's node count and its dry run are what they were. It is a
machine the island may take when one of its own nodes is lost. An inventory without spare
nodes (e.g. the K3.1 bare-metal layouts, whose N x 8 cards take every one of the N nodes:
6 x 8 B300, 48 cards, PP3; 16 x 8 B300, 128 cards, PP4) runs exactly as before: a lost
node fails the island and the fleet relaunches it on the same nodes. Which pipeline stage
a lost node held follows from its ranks: ``stage = rank // (world / PP)`` (6 nodes: 16
ranks, two nodes per stage; 16 nodes: 32 ranks, four nodes per stage).

With spare nodes, :class:`~.ssh_resident.SshIslandOps` replaces a lost node:

1. **lost**: a node is lost once its log stream over SSH (the heartbeat: ServerAlive
   keepalives) ended and it then failed ``unreachable_polls`` SSH checks in a row, or once
   its health turned bad twice in a row (``yeto.hw.node_health.HealthTracker`` returned
   ``lost``). An SSH check that fails while the node's stream still flows is no loss. The
   island writes ``island_node_lost`` and stops every other node (its island STOP: the
   incarnation is released on every node but the lost one, which is not waited for);
2. **pick**: a spare of the same ``fabric_group`` (``fabric_groups.check_placement`` on
   the new node set), whose health check passes now, that no other island of this run
   holds (its claim ``fleet/nodes/<name>/claim.json`` in the run store, an exclusive
   create), that is not quarantined, and whose cross-run lease (``node_lease.NodeLeases``,
   when the inventory names a ``lease_store``) is free. Candidates go by node name, so the
   pick is reproducible;
3. **resume**: the island is rendered again with the spare in the lost node's place
   (same learner id, same layout; the rendezvous address is node 0's, so a lost rank 0
   is replaced by the spare as the new node 0) and its next incarnation starts; the
   trainer resumes from the newest checkpoint of its store (:func:`latest_checkpoint_step`
   names it in the event). To the syncer this is an absence of the island and its re-JOIN
   under the same learner id: it catches up to the newest outer weights, then merges;
4. ``island_node_replaced`` names the old node, the new one and the resume step. The lost
   node is **quarantined** (``fleet/nodes/<name>/quarantine.json`` in the run store, with
   the stop it still owes; with a ``lease_store`` also ``nodes/<name>/quarantine.json``
   there, which every run's pick skips): no island picks it until ``yeto cluster
   release-node <name>`` (:func:`release_node`) checked it, ran that stop and removed the
   record. Nothing lifts a quarantine on its own.

A node whose stop is not confirmed when the island fails (rank 0 often exits first on a
power loss; the lost node's stream only ends minutes later) keeps its stream and is checked
with ``ssh true`` at every relaunch poll: ``unreachable_polls`` checks in a row without an
answer make it lost too. A lost node that still answers (a health loss) is stopped at once
in the background; when that stop is confirmed it owes nothing.

No spare: the island waits (``waiting_spare``) and checks again after 60 s, 120 s, ... at
most 900 s, with an ``island_waiting_spare`` event (``elapsed_s``) every hour; past
``--spare-max-wait-s`` (default 24 h) the relaunch is refused and the island is given up.
The fleet controller does not give it up on ``--recover-timeout`` meanwhile; a waiting
island counts as absent for ``fleet.min_islands``. At most
:data:`MAX_REPLACEMENTS` replacements per island within :data:`REPLACEMENT_WINDOW_S`: the next
loss stops the island (its relaunch is refused) and names every node it replaced.
"""

from __future__ import annotations

import base64
import json
import re
import shlex
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..names import check_name
from .node_inventory import Node
from .node_quarantine import (  # noqa: F401 - the shared names here too
    JOURNAL_SUFFIX,
    QUARANTINE_NAME,
    RELEASE_NODE_HINT,
    RUN_NODES_DIR,
    SHARED_NODES_DIR,
    SPARE_ROLE,
    describe,
    release_how,
    shared_quarantined_names,
    unreadable,
)

NODES_DIR = RUN_NODES_DIR  # under the run store
CLAIM_NAME = "claim.json"
RECLAIM_NAME = "reclaim.json"  # atomic preemptible-spare handoff record (fleet/nodes/<name>/reclaim.json)
RELEASED_NAME = "released.json"  # release-node's record of the release (fleet/nodes/<name>/; nothing reads it)
SETTLED_DIR = "settled"  # fleet/nodes/<name>/settled/<marker>.json (settled_key): a stop owed no more
CLAIM_SCHEMA = "yeto.fleet.node-claim/v1"
QUARANTINE_SCHEMA = "yeto.fleet.node-quarantine/v1"
RECLAIM_SCHEMA = "yeto.fleet.spare-reclaim/v1"
RECLAIM_REQUESTED = "requested"
RECLAIM_HANDED_OFF = "handed_off"
RECLAIM_TIMED_OUT = "timed_out"
RECLAIM_CANCELLED = "cancelled"
RECLAIM_STATES = (RECLAIM_REQUESTED, RECLAIM_HANDED_OFF, RECLAIM_TIMED_OUT, RECLAIM_CANCELLED)
RECLAIM_TERMINAL_STATES = frozenset({RECLAIM_HANDED_OFF, RECLAIM_TIMED_OUT, RECLAIM_CANCELLED})
RECLAIM_TRANSITIONS: Mapping[str, frozenset[str]] = {
    RECLAIM_REQUESTED: frozenset({RECLAIM_HANDED_OFF, RECLAIM_TIMED_OUT, RECLAIM_CANCELLED}),
    RECLAIM_TIMED_OUT: frozenset({RECLAIM_CANCELLED}),
}
RECLAIM_MODE_TURN_CUT = "turn_cut"
RECLAIM_MODE_GRACEFUL = "graceful_drain"
RECLAIM_MODES = (RECLAIM_MODE_TURN_CUT, RECLAIM_MODE_GRACEFUL)
DEFAULT_RECLAIM_MODE = RECLAIM_MODE_TURN_CUT
DEFAULT_DRAIN_TIMEOUT_S = 30.0
DEFAULT_RECLAIM_TIMEOUT_S = 120.0
DEFAULT_RECLAIM_POLL_S = 2.0
RECLAIM_CLEANUP_MARK = "yeto-reclaim-cleanup"
GPU_IDLE_MARK = "yeto-gpu-idle"
GPU_IDLE_MAX_MIB = 512.0  # driver/fabric-manager baseline slack; compute apps must be empty
_ENGINE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
WAIT_FIRST_S = 60.0
WAIT_MAX_S = 900.0
MAX_REPLACEMENTS = 3
REPLACEMENT_WINDOW_S = 24 * 3600.0
MAX_WAIT_S = 24 * 3600.0  # --spare-max-wait-s: waiting for a spare longer gives the island up
WAIT_REPORT_S = 3600.0  # an island_waiting_spare event this often while it waits
SSH_FAILED = 255  # the exit code of ssh itself (no connection, no session)
# the inventory fields a spare must share with the island's nodes (the island's layout,
# image and device flags take it as one of them)
SAME_AS_ISLAND = ("device_family", "cpu_arch", "card", "cards_per_node", "runtime")

# Event kinds (fleet.jsonl and the island's record)
NODE_LOST = "island_node_lost"
NODE_REPLACED = "island_node_replaced"
WAITING_SPARE = "island_waiting_spare"
REPLACEMENT_LIMIT = "island_replacement_limit"
SPARE_RECLAIMED_FROM_ROLLOUT = "island_spare_reclaimed_from_rollout"


class SpareError(RuntimeError):
    """The spare nodes of an inventory cannot serve the island."""


def spare_nodes(nodes: Iterable[Node]) -> list[Node]:
    """The inventory's spare nodes of ``ssh:`` trainer islands (role :data:`SPARE_ROLE`)."""
    return [n for n in nodes if SPARE_ROLE in tuple(getattr(n, "roles", ()) or ())]


def check_spares(island: Sequence[Node], spares: Sequence[Node]) -> None:
    """Every spare must be able to take any island node's place: the same device family, CPU
    architecture, card, card count and runtime (raises :class:`SpareError`)."""
    if not island:
        return
    ref = island[0]
    names = {n.name for n in island}
    for node in spares:
        if node.name in names:
            raise SpareError(f"node {node.name} is both an island node and a {SPARE_ROLE}")
        if "trainer" in node.roles:
            raise SpareError(f"node {node.name}: roles trainer and {SPARE_ROLE} exclude each other")
        wrong = [f"{key} {getattr(node, key)!r} (island: {getattr(ref, key)!r})" for key in SAME_AS_ISLAND
                 if getattr(node, key) != getattr(ref, key)]
        if bool(node.store_env_file) != bool(ref.store_env_file):
            wrong.append("store_env_file " + ("set" if node.store_env_file else "unset")
                         + f" (island: {'set' if ref.store_env_file else 'unset'})")
        if wrong:
            raise SpareError(f"{SPARE_ROLE} node {node.name} cannot take an island node's place: "
                             + "; ".join(wrong))


def spares_from_args(args: Any, spec: Any, *, objects: Any = None, leases: Any = None,
                     log: Callable[[str], None] | None = None, island_index: int | None = None,
                     num_islands: int | None = None, shared: Any = None) -> IslandSpares | None:
    """The :class:`IslandSpares` of the resident ``ssh:`` island ``spec`` (an
    ``SshTrainerSpec``) from ``--rl-node-inventory``; None when the inventory has no spare
    node, or the island's device family has no node health check (a WARN says the spares
    do not apply): nothing changes then, as on main. Every spare must fit the island (:func:`check_spares`)
    and the island's spec must take it in any node's place (its rendezvous address, docker
    flags); raises :class:`SpareError`. ``objects``: the run store's object API (claims,
    quarantine, the resume point; None: :func:`store_objects_of` ``--rl-checkpoint-store``).
    ``island_index`` / ``num_islands``: the island's index among the launch's islands (its
    own checkpoint keys, :func:`resume_keys`, which finds its learner id). ``shared``: the inventory's ``lease_store``
    object API (None: :func:`lease_store_objects_of`), where a quarantine is shared."""
    import dataclasses  # noqa: PLC0415

    spares = spare_nodes(getattr(args, "rl_node_inventory_nodes", None) or ())
    if not spares:
        return None
    check_spares(spec.nodes, spares)
    for node in spares:
        try:
            dataclasses.replace(spec, nodes=(node, *spec.nodes[1:]))
        except Exception as error:  # noqa: BLE001 - SshIslandError: the spare as the island sees it
            raise SpareError(f"{SPARE_ROLE} node {node.name}: {error}") from None
    note = no_checker_note(spec)
    if note is not None:  # no spare without a health check: the island runs as on main
        (log or (lambda m: print(m, file=sys.stderr, flush=True)))(note)
        return None
    if objects is None:
        objects = store_objects_of(args)
    if shared is None:
        shared = lease_store_objects_of(args)
    keys = resume_keys(args, island_index, num_islands)
    max_wait = getattr(args, "spare_max_wait_s", None)
    return IslandSpares(pool=(*spec.nodes, *spares),
                        records=NodeRecords(objects, run_id=str(getattr(args, "cluster_prefix", "") or spec.run_id),
                                            log=log, shared=shared),
                        leases=leases, resume_probe=lambda: latest_checkpoint_step(objects, keys),
                        max_wait_s=float(MAX_WAIT_S if max_wait is None else max_wait))


def no_checker_note(spec: Any) -> str | None:
    """The one line said when an island has spare nodes but its device family has no node
    health check here (``yeto.hw.node_health``): no spare is picked without one, so the
    spares do not apply at all (:func:`spares_from_args` returns None)."""
    family = spec.nodes[0].device_family if getattr(spec, "nodes", None) else None
    if family is None or _checker_for(family) is not None:
        return None
    return (f"[launcher] WARN: the inventory declares {SPARE_ROLE} nodes, but device family {family} has no node "
            "health check in this version (yeto.hw.node_health): the spare nodes do not apply; a failed island "
            "is relaunched on its own nodes, as without spares")


def spare_view(args: Any, spec: Any) -> dict[str, Any] | None:
    """The dry run's ``spares`` of a resident ``ssh:`` island (None: no spare node, the
    record is unchanged): the spare nodes, their fabric groups and the replacement rules.
    Without a health check for the island's device family it says so (:func:`no_checker_note`)."""
    spares = spare_nodes(getattr(args, "rl_node_inventory_nodes", None) or ())
    if not spares:
        return None
    note = no_checker_note(spec)
    if note is not None:
        print(note, file=sys.stderr, flush=True)
    return {"nodes": [n.name for n in spares], **({"note": note} if note is not None else {}),
            "fabric_groups": {n.name: fabric_group(n) for n in (*spec.nodes, *spares)},
            "lost": "stream ended and no SSH answer unreachable_polls times in a row, or health bad twice",
            "pick": "same fabric group, health check passed now, not held by another island of the run "
                    f"({NODES_DIR}/<name>/{CLAIM_NAME}), not quarantined, cross-run lease free; by name",
            "quarantine": f"{NODES_DIR}/<name>/{QUARANTINE_NAME} until released by hand: {RELEASE_NODE_HINT}",
            "waiting_spare_s": [WAIT_FIRST_S, WAIT_MAX_S],
            "max_wait_s": float(MAX_WAIT_S if getattr(args, "spare_max_wait_s", None) is None
                                else args.spare_max_wait_s),
            "max_replacements": {"count": MAX_REPLACEMENTS, "window_h": REPLACEMENT_WINDOW_S / 3600}}


def store_objects_of(args: Any) -> Any:
    """The object API of the run's ``--rl-checkpoint-store`` (None: none here)."""
    from .island_lifecycle import store_objects  # noqa: PLC0415

    try:
        from .storage import store_client_environ  # noqa: PLC0415

        return store_objects(getattr(args, "rl_checkpoint_store", None), store_client_environ(args))
    except Exception:  # noqa: BLE001 - no object API: the records stay with this launcher
        return None


def lease_store_objects_of(args: Any) -> Any:
    """The object API of the inventory's ``lease_store`` (``node_inventory.lease_store_of``;
    None: not declared, or no object API here)."""
    uri = getattr(getattr(args, "rl_node_inventory_nodes", None), "lease_store", None)
    if not uri:
        return None
    try:
        from .node_lease import open_objects  # noqa: PLC0415

        return open_objects(str(uri))
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 - no object API: the run store's record still holds
        return None
    from .island_lifecycle import store_objects  # noqa: PLC0415

    try:
        from .storage import store_client_environ  # noqa: PLC0415

        return store_objects(str(uri), store_client_environ(args))
    except Exception:  # noqa: BLE001 - as above
        return None


def fabric_group(node: Node) -> str | None:
    return getattr(node, "fabric_group", None)


# -- the dependencies of other groups (node health, fabric groups) ------------------------
def _checker_for(family: str, **options: Any) -> Any:
    """The device family's node health checker (``yeto.hw.node_health.checker_for``); None
    for a family without one (its ``NullChecker``: nothing run, nothing judged)."""
    from yeto.hw import node_health  # noqa: PLC0415

    checker = node_health.checker_for(family, **options)
    return checker if getattr(checker, "enabled", True) else None


UNAVAILABLE_GROUP = "unavailable"  # fabric_groups' reserved group: never a node of a multi-node island


def _unavailable(node: Node) -> bool:
    return str(fabric_group(node) or "").lower() == UNAVAILABLE_GROUP


def _pick_placement(candidates: Sequence[Node], need: int, *, excluded: Mapping[str, str] | None = None,
                    required: Sequence[Node] = (), inventory: Sequence[Node] | None = None) -> tuple[Node | None, str]:
    """``(node, why)``: the node ``fabric_groups.pick_placement`` adds to the ``required``
    ones (the island's nodes that stay: the island is never moved to other nodes);
    ``excluded``: node name -> why it is out. No node: ``why`` is the
    :class:`~.fabric_groups.PlacementError`'s text (it goes into the wait reason); any other
    error (a ``TypeError``) is raised. A placement that drops a required node is refused."""
    from .fabric_groups import PlacementError, pick_placement  # noqa: PLC0415

    required = list(required)
    names = {r.name for r in required}
    pool = [*required, *(n for n in candidates if n.name not in names)]
    try:
        placement = pick_placement(pool, need, excluded=dict(excluded or {}), required=required,
                                   inventory=list(candidates) if inventory is None else list(inventory))
    except PlacementError as error:
        return None, str(error)
    nodes = list(placement.nodes)
    if any(r.name not in {n.name for n in nodes} for r in required):  # the nodes that stay never move
        return None, f"the placement {[n.name for n in nodes]} drops a node that stays ({sorted(names)})"
    added = [n for n in nodes if n.name not in names]
    return (added[0], "") if added else (None, f"the placement {[n.name for n in nodes]} adds no node")


def hcas_of(node: Node, env: Mapping[str, str] | None = None) -> list[str]:
    """The job ports of the node as the island's health watch reads them: ``NCCL_IB_HCA``
    of the node's inventory env with the island's job ``env`` over it (the job's own
    order), ``node_health.hcas_of``."""
    from yeto.hw import node_health  # noqa: PLC0415

    return node_health.hcas_of({**dict(node.env or {}), **dict(env or {})}.get("NCCL_IB_HCA"))


def node_check(node: Node, ops: Any, *, multi: bool, timeout: float = 120.0,
               env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """Whether ``node`` may take an island node's place now: its health check (one SSH
    call, ``yeto.hw.node_health``) ran (``checked``) and passes for a multi-node (``multi``)
    or single-node island. An answer over SSH alone is not enough: a family without a
    checker, or a check that did not run, is refused. ``env``: the island's job env (its
    ``NCCL_IB_HCA`` names the ports checked, as the island's own health watch does)."""
    from .ssh_trainer_island import RDMA_FABRICS  # noqa: PLC0415

    checker = _checker_for(node.device_family, expect_gpus=node.cards_per_node,
                           fabric=node.fabric if node.fabric in RDMA_FABRICS else None)
    if checker is None:
        return False, f"no health check for device family {node.device_family} here (yeto.hw.node_health)"
    hcas = hcas_of(node, env) if multi else []
    script = checker.script(hcas)
    if not script:
        return False, f"the health check of device family {node.device_family} runs nothing"
    try:
        done = ops.run(node, script, timeout=timeout)
    except Exception as error:  # noqa: BLE001 - a timeout is an unreachable node
        return False, f"unreachable ({type(error).__name__})"
    if done.returncode == SSH_FAILED:
        return False, f"unreachable (rc {done.returncode})"  # 255: ssh itself failed, no output to judge
    # no previous check of this node here: every hardware XID of this boot counts, as at an
    # island join (``node_health.NO_PREV_CHECK``). With no previous check the parse took the XIDs
    # already in the log for history, so a node with a live XID 79 passed the pick and the
    # island's own health watch judged it lost two checks later (rehearsal N5).
    from yeto.hw.node_health import NO_PREV_CHECK  # noqa: PLC0415

    result = checker.parse(getattr(done, "stdout", "") or "", hcas, dict(NO_PREV_CHECK))
    if not getattr(result, "checked", False):
        return False, f"health not checked (rc {done.returncode})"
    ok = result.ok_multi if multi else result.ok_single
    if ok:
        return True, "healthy"
    return False, "unhealthy: " + ("; ".join(result.reasons) or "check failed")


# -- atomic preemptible-spare reclaim protocol (fleet/nodes/<name>/reclaim.json) -----------
def reclaim_key(name: str) -> str:
    """Object key of ``name``'s atomic reclaim record in the run store."""
    return f"{NODES_DIR}/{name}/{RECLAIM_NAME}"


def _parse_reclaim(raw: bytes | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        doc = json.loads(raw)
    except ValueError:
        doc = None
    return doc if isinstance(doc, dict) else {"unreadable": True,
                                              "reason": "reclaim record unreadable: not a JSON object"}


def _atomic_create_object(objects: Any, key: str, data: bytes) -> bool:
    """Exclusive create on ``objects`` (S3/R2 ``If-None-Match: *`` or directory hard link);
    raises :class:`SpareError` when the store does not guarantee atomic creation."""
    from yeto.rl.engine.object_store import atomic_create  # noqa: PLC0415

    refused = SpareError("the run store has no atomic exclusive create (a check-then-write store such as "
                         "the OSS relay, or an endpoint that refuses If-None-Match): two islands could "
                         "claim or reclaim one spare node there; use an s3:// / r2:// store or a local directory")
    if not atomic_create(objects):
        raise refused
    created = bool(objects.create(key, data))
    if created and not atomic_create(objects):  # the store found out on this create
        objects.delete(key)
        raise refused
    return created


def _validate_reclaim_args(mode: str, drain_timeout_s: float, reclaim_timeout_s: float) -> tuple[str, float, float]:
    mode_s = str(mode)
    if mode_s not in RECLAIM_MODES:
        raise SpareError(f"reclaim mode must be one of {RECLAIM_MODES}, got {mode!r}")
    drain_s = float(drain_timeout_s)
    reclaim_s = float(reclaim_timeout_s)
    if drain_s <= 0:
        raise SpareError(f"drain_timeout_s must be positive, got {drain_timeout_s!r}")
    if reclaim_s <= 0:
        raise SpareError(f"reclaim_timeout_s must be positive, got {reclaim_timeout_s!r}")
    return mode_s, drain_s, reclaim_s


def _build_reclaim_doc(name: str, *, run_id: str, requested_by: str, engine_id: str | None = None,
                       lease_holder: str | None = None, mode: str = DEFAULT_RECLAIM_MODE,
                       drain_timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S,
                       reclaim_timeout_s: float = DEFAULT_RECLAIM_TIMEOUT_S,
                       requested_at: float) -> dict[str, Any]:
    mode_s, drain_s, reclaim_s = _validate_reclaim_args(mode, drain_timeout_s, reclaim_timeout_s)
    return {
        "schema": RECLAIM_SCHEMA,
        "node": str(name),
        "run_id": str(run_id),
        "requested_by": str(requested_by),
        "engine_id": None if not engine_id else str(engine_id),
        "lease_holder": None if not lease_holder else str(lease_holder),
        "mode": mode_s,
        "drain_timeout_s": drain_s,
        "reclaim_timeout_s": reclaim_s,
        "requested_at": float(requested_at),
        "state": RECLAIM_REQUESTED,
    }


def _transition_reclaim_doc(doc: Mapping[str, Any] | None, new_state: str, *,
                            expected_states: Sequence[str] = (RECLAIM_REQUESTED,),
                            run_id: str | None = None, requested_by: str | None = None,
                            by: str | None = None, reason: str | None = None,
                            at: float) -> dict[str, Any] | None:
    if new_state not in RECLAIM_STATES:
        raise SpareError(f"reclaim state must be one of {RECLAIM_STATES}, got {new_state!r}")
    if doc is None or doc.get("unreadable"):
        return None
    cur = str(doc.get("state") or "")
    if cur not in expected_states:
        return None
    allowed = RECLAIM_TRANSITIONS.get(cur, frozenset())
    if new_state not in allowed:
        raise SpareError(f"invalid reclaim state transition {cur!r} -> {new_state!r}")
    if run_id is not None and str(doc.get("run_id") or "") != str(run_id):
        return None
    if requested_by is not None and str(doc.get("requested_by") or "") != str(requested_by):
        return None
    updated = dict(doc)
    updated["state"] = new_state
    updated["updated_at"] = float(at)
    updated[f"{new_state}_at"] = float(at)
    if by is not None:
        updated["updated_by"] = str(by)
    if reason is not None:
        updated["reason"] = str(reason)[:500]
    return updated


def read_reclaim(objects: Any, name: str) -> dict[str, Any] | None:
    """Read ``fleet/nodes/<name>/reclaim.json`` from ``objects`` (None when absent)."""
    return _parse_reclaim(objects.read(reclaim_key(name)))


def list_reclaims(objects: Any, *, run_id: str | None = None,
                  state: str | None = None) -> list[dict[str, Any]]:
    """List reclaim records under ``fleet/nodes/*/reclaim.json``, optionally filtered by
    ``run_id`` and ``state`` (used by the engine pool / registry watchers)."""
    prefix = f"{NODES_DIR}/"
    suffix = f"/{RECLAIM_NAME}"
    out: list[dict[str, Any]] = []
    for key in sorted(objects.list(prefix)):
        if not key.endswith(suffix):
            continue
        doc = _parse_reclaim(objects.read(key))
        if doc is None or doc.get("unreadable"):
            continue
        if run_id is not None and str(doc.get("run_id") or "") != str(run_id):
            continue
        if state is not None and str(doc.get("state") or "") != str(state):
            continue
        out.append(doc)
    return out


def request_reclaim(objects: Any, name: str, *, run_id: str, requested_by: str,
                    engine_id: str | None = None, lease_holder: str | None = None,
                    mode: str = DEFAULT_RECLAIM_MODE,
                    drain_timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S,
                    reclaim_timeout_s: float = DEFAULT_RECLAIM_TIMEOUT_S,
                    wall: Callable[[], float] = time.time) -> tuple[bool, dict[str, Any] | None]:
    """Atomically create ``fleet/nodes/<name>/reclaim.json`` (``If-None-Match`` / exclusive
    store create) so two trainer islands cannot reclaim the same spare node concurrently.

    Returns ``(True, doc)`` when this caller won the exclusive create, or ``(False, existing)``
    when a reclaim record already existed."""
    doc = _build_reclaim_doc(name, run_id=run_id, requested_by=requested_by, engine_id=engine_id,
                             lease_holder=lease_holder, mode=mode, drain_timeout_s=drain_timeout_s,
                             reclaim_timeout_s=reclaim_timeout_s, requested_at=wall())
    data = json.dumps(doc, sort_keys=True).encode()
    if _atomic_create_object(objects, reclaim_key(name), data):
        return True, doc
    return False, read_reclaim(objects, name)


def advance_reclaim(objects: Any, name: str, new_state: str, *,
                    expected_states: Sequence[str] = (RECLAIM_REQUESTED,),
                    run_id: str | None = None, requested_by: str | None = None,
                    by: str | None = None, reason: str | None = None,
                    wall: Callable[[], float] = time.time) -> dict[str, Any] | None:
    """Advance ``fleet/nodes/<name>/reclaim.json`` along the reclaim state machine
    (``requested`` -> ``handed_off`` / ``timed_out`` / ``cancelled``, ``timed_out`` ->
    ``cancelled``). Returns the updated record, or None when absent or preconditions fail."""
    current = read_reclaim(objects, name)
    updated = _transition_reclaim_doc(current, new_state, expected_states=expected_states,
                                      run_id=run_id, requested_by=requested_by, by=by,
                                      reason=reason, at=wall())
    if updated is None:
        return None
    objects.write(reclaim_key(name), json.dumps(updated, sort_keys=True).encode())
    return updated


def clear_reclaim(objects: Any, name: str, *, requested_by: str | None = None,
                  run_id: str | None = None) -> bool:
    """Remove ``fleet/nodes/<name>/reclaim.json`` (when ``requested_by`` / ``run_id`` is
    given, only when the current record matches so another island's reclaim is never removed)."""
    if requested_by is not None or run_id is not None:
        doc = read_reclaim(objects, name)
        if doc is None:
            return False
        if doc.get("unreadable"):
            return False
        if requested_by is not None and str(doc.get("requested_by") or "") != str(requested_by):
            return False
        if run_id is not None and str(doc.get("run_id") or "") != str(run_id):
            return False
    objects.delete(reclaim_key(name))
    return True


# -- deterministic timeout cleanup & GPU idle verification ---------------------------------
def reclaim_cleanup_script(run_id: str, engine_id: str | None = None, *, grace_s: int = 10) -> str:
    """Deterministic shell script to stop and remove only this run's engine-role containers
    on a spare node after a reclaim timeout (``yeto-engine-*``, ``yeto-engine-tunnel-vllm``,
    ``yeto-engine-tunnel-agent``, and legacy ``yeto-engine-tunnel``).

    Never uses fuzzy process matching (no ``pkill`` / ``pgrep`` / ``killall``). Containers
    labelled with another run's ``yeto.run`` are never touched."""
    from .nc import engine_role  # noqa: PLC0415
    from .node_lease import RUN_LABEL  # noqa: PLC0415

    check_name(run_id, "run", error=SpareError)
    eng = None if not engine_id else str(engine_id)
    if eng is not None and not _ENGINE_ID_RE.fullmatch(eng):
        raise SpareError(f"invalid engine_id for deterministic cleanup: {engine_id!r}")
    grace = max(1, int(grace_s))
    exact_engine = engine_role.container_name(eng) if eng is not None else ""
    tunnels = " ".join((*engine_role.TUNNEL_CONTAINERS, engine_role.TUNNEL_CONTAINER))
    q_run = shlex.quote(str(run_id))
    q_eng = shlex.quote(exact_engine)
    return (
        f"run_id={q_run}\n"
        f"exact_engine={q_eng}\n"
        f"tunnels={shlex.quote(tunnels)}\n"
        "seen=' '\n"
        "stop_one() {\n"
        "  c=\"$1\"; shift\n"
        "  case \"$c\" in '') return;; esac\n"
        "  # Never touch a container labelled for a different run.\n"
        f"  lbl=$(\"$@\" inspect --format '{{{{index .Config.Labels \"{RUN_LABEL}\"}}}}' \"$c\" 2>/dev/null || true)\n"
        "  if [ -n \"$lbl\" ] && [ \"$lbl\" != \"<no value>\" ] && [ \"$lbl\" != \"$run_id\" ]; then return; fi\n"
        f"  \"$@\" stop -t {grace} \"$c\" >/dev/null 2>&1 || true\n"
        "  \"$@\" rm -f \"$c\" >/dev/null 2>&1 || true\n"
        "  case \"$seen\" in *\" $c \"*) ;; *) seen=\"$seen$c \"; "
        f"echo \"{RECLAIM_CLEANUP_MARK} stopped=$c\";; esac\n"
        "}\n"
        "clean_view() {\n"
        f"  labelled=$(\"$@\" ps -a --filter label={RUN_LABEL}={run_id} --format '{{{{.Names}}}}' 2>/dev/null) || return 0\n"
        "  for n in $labelled; do\n"
        "    case \"$n\" in\n"
        f"      {engine_role.ENGINE_CONTAINER_PREFIX}*|{engine_role.VLLM_TUNNEL_CONTAINER}"
        f"|{engine_role.AGENT_TUNNEL_CONTAINER}|{engine_role.TUNNEL_CONTAINER})\n"
        "        stop_one \"$n\" \"$@\";;\n"
        "    esac\n"
        "  done\n"
        "  if [ -n \"$exact_engine\" ]; then\n"
        "    for n in \"$exact_engine\" $tunnels; do\n"
        "      \"$@\" inspect \"$n\" >/dev/null 2>&1 && stop_one \"$n\" \"$@\"\n"
        "    done\n"
        "  fi\n"
        "}\n"
        "sudo_ok=0; command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null && sudo_ok=1\n"
        "for e in docker podman; do\n"
        "  command -v \"$e\" >/dev/null 2>&1 || continue\n"
        "  clean_view \"$e\"\n"
        "  if [ \"$sudo_ok\" = 1 ]; then clean_view sudo -n \"$e\"; fi\n"
        "done\n"
        f"echo \"{RECLAIM_CLEANUP_MARK} done\"\n"
    )


def parse_reclaim_cleanup(stdout: str, returncode: int) -> tuple[bool, list[str], str]:
    """Parse :func:`reclaim_cleanup_script` output into ``(ok, stopped_containers, detail)``."""
    if returncode != 0:
        return False, [], f"cleanup exited rc {returncode}"
    stopped: list[str] = []
    done = False
    for line in str(stdout or "").splitlines():
        if line.startswith(f"{RECLAIM_CLEANUP_MARK} stopped="):
            name = line.split("=", 1)[1].strip()
            if name:
                stopped.append(name)
        elif line.strip() == f"{RECLAIM_CLEANUP_MARK} done":
            done = True
    if not done:
        return False, sorted(set(stopped)), "cleanup did not complete (missing done marker)"
    return True, sorted(set(stopped)), "ok"


def gpu_idle_check_script(device_family: str = "cuda") -> str:
    """Shell script verifying that no GPU compute processes remain and GPU memory is idle."""
    family = str(device_family or "cuda").lower()
    if family == "cuda":
        return (
            "out=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory "
            "--format=csv,noheader 2>&1)\n"
            "rc=$?\n"
            f"echo \"{GPU_IDLE_MARK} rc=$rc\"\n"
            "if [ \"$rc\" -eq 0 ]; then\n"
            "  printf '%s\\n' \"$out\" | sed '/^[[:space:]]*$/d' | while IFS= read -r line; do\n"
            f"    echo \"{GPU_IDLE_MARK} proc=$line\"\n"
            "  done\n"
            "  mem=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>&1)\n"
            "  mrc=$?\n"
            f"  echo \"{GPU_IDLE_MARK} mem_rc=$mrc\"\n"
            "  if [ \"$mrc\" -eq 0 ]; then\n"
            "    printf '%s\\n' \"$mem\" | sed '/^[[:space:]]*$/d' | while IFS= read -r line; do\n"
            f"      echo \"{GPU_IDLE_MARK} mem=$line\"\n"
            "    done\n"
            "  else\n"
            f"    echo \"{GPU_IDLE_MARK} mem_err=$mem\"\n"
            "  fi\n"
            "else\n"
            f"  echo \"{GPU_IDLE_MARK} err=$out\"\n"
            "fi\n"
            f"echo \"{GPU_IDLE_MARK} done\"\n"
        )
    if family == "rocm":
        return (
            "out=$(rocm-smi --showpids 2>&1)\n"
            "rc=$?\n"
            f"echo \"{GPU_IDLE_MARK} rc=$rc\"\n"
            "if [ \"$rc\" -eq 0 ]; then\n"
            "  printf '%s\\n' \"$out\" | awk '/^[[:space:]]*[0-9]+[[:space:]]+/ {print}' | "
            "while IFS= read -r line; do\n"
            f"    echo \"{GPU_IDLE_MARK} proc=$line\"\n"
            "  done\n"
            "else\n"
            f"  echo \"{GPU_IDLE_MARK} err=$out\"\n"
            "fi\n"
            f"echo \"{GPU_IDLE_MARK} done\"\n"
        )
    raise SpareError(f"GPU idle verification is not supported for device family {device_family!r}")


def parse_gpu_idle_check(stdout: str, returncode: int, *,
                         max_mib: float = GPU_IDLE_MAX_MIB) -> tuple[bool, str]:
    """Parse :func:`gpu_idle_check_script` output into ``(idle, detail)``."""
    if returncode != 0:
        return False, f"GPU idle check SSH/command failed (rc {returncode})"
    rc: int | None = None
    mem_rc: int | None = None
    procs: list[str] = []
    mem_busy: list[str] = []
    err: list[str] = []
    done = False
    for raw in str(stdout or "").splitlines():
        line = raw.strip()
        if line == f"{GPU_IDLE_MARK} done":
            done = True
        elif line.startswith(f"{GPU_IDLE_MARK} rc="):
            try:
                rc = int(line.split("=", 1)[1].strip())
            except ValueError:
                rc = -1
        elif line.startswith(f"{GPU_IDLE_MARK} mem_rc="):
            try:
                mem_rc = int(line.split("=", 1)[1].strip())
            except ValueError:
                mem_rc = -1
        elif line.startswith(f"{GPU_IDLE_MARK} proc="):
            entry = line.split("=", 1)[1].strip()
            if entry and "no running processes found" not in entry.lower():
                procs.append(entry)
        elif line.startswith(f"{GPU_IDLE_MARK} mem="):
            entry = line.split("=", 1)[1].strip()
            parts = [p.strip() for p in entry.split(",")]
            if len(parts) >= 2:
                try:
                    used = float(parts[1].split()[0])
                except ValueError:
                    mem_busy.append(entry)
                else:
                    if used > float(max_mib):
                        mem_busy.append(f"gpu{parts[0]}={used:.0f}MiB")
        elif line.startswith(f"{GPU_IDLE_MARK} err=") or line.startswith(f"{GPU_IDLE_MARK} mem_err="):
            err.append(line.split("=", 1)[1].strip())
    if not done:
        return False, "GPU idle check did not complete (missing done marker)"
    if rc != 0:
        detail = "; ".join(err) if err else f"rc={rc}"
        return False, f"GPU idle check failed ({detail})"
    if procs:
        return False, f"residual GPU compute process(es): {'; '.join(procs[:8])}"
    if mem_rc is not None and mem_rc != 0:
        detail = "; ".join(err) if err else f"mem_rc={mem_rc}"
        return False, f"GPU memory idle check failed ({detail})"
    if mem_busy:
        return False, f"residual GPU memory in use (>{max_mib:g} MiB): {', '.join(mem_busy[:8])}"
    return True, "GPU idle (0 compute processes)"


def verify_gpu_idle(node: Node, ops: Any, *, timeout: float = 60.0,
                    max_mib: float = GPU_IDLE_MAX_MIB) -> tuple[bool, str]:
    """Run :func:`gpu_idle_check_script` on ``node`` over ``ops`` and confirm 0 compute
    processes and idle GPU memory before allowing trainer takeover."""
    try:
        script = gpu_idle_check_script(node.device_family)
    except SpareError as error:
        return False, str(error)
    try:
        done = ops.run(node, script, timeout=timeout)
    except Exception as error:  # noqa: BLE001 - unconfirmed GPU state blocks takeover
        return False, f"GPU idle check unreachable ({type(error).__name__}: {error})"
    if getattr(done, "returncode", None) == SSH_FAILED:
        return False, f"GPU idle check unreachable (rc {SSH_FAILED})"
    return parse_gpu_idle_check(getattr(done, "stdout", "") or "", int(getattr(done, "returncode", 0)),
                                max_mib=max_mib)


# -- the run store's node records ---------------------------------------------------------
class NodeRecords:
    """Claims, reclaim requests and quarantine records of nodes in the run store
    (``fleet/nodes/<name>/``).

    A claim says which island of the run holds the node (an exclusive create, so two islands
    of one run never take one spare; a store whose create is check-then-write, e.g. the OSS
    relay, is refused); a reclaim record coordinates atomic handoff of a same-run preemptible
    spare engine back to a trainer island; a quarantine record keeps a lost node out of every
    pick until :func:`release_node`. ``objects``: the run store's object API; None keeps the
    records in this process only (said once). ``shared``: the object API of the inventory's
    ``lease_store``, where a quarantine is written too (``nodes/<name>/quarantine.json``),
    so another run's pick skips the node."""

    def __init__(self, objects: Any, *, run_id: str, log: Callable[[str], None] | None = None,
                 wall: Callable[[], float] = time.time, shared: Any = None) -> None:
        self.objects = objects
        self.shared = shared
        self.run_id = str(run_id)
        self.log = log or (lambda m: print(m, file=sys.stderr, flush=True))
        self.wall = wall
        self._memory: dict[str, bytes] = {}
        self._mem_lock = threading.Lock()
        if objects is None:
            self.log("[launcher] spare nodes: the run store has no object API here; node claims and "
                     "quarantine records are kept by this launcher only")

    @staticmethod
    def key(name: str, what: str) -> str:
        return f"{NODES_DIR}/{name}/{what}"

    @staticmethod
    def shared_key(name: str) -> str:
        return f"{SHARED_NODES_DIR}/{name}/{QUARANTINE_NAME}"

    # -- raw access
    @staticmethod
    def _parse(raw: bytes | None) -> dict[str, Any] | None:
        if raw is None:
            return None
        try:
            doc = json.loads(raw)
        except ValueError:
            doc = None
        return doc if isinstance(doc, dict) else {"unreadable": True,
                                                  "reason": "quarantine record unreadable: not a JSON object"}

    def _read(self, key: str) -> dict[str, Any] | None:
        if self.objects is None:
            with self._mem_lock:
                raw = self._memory.get(key)
        else:
            raw = self.objects.read(key)
        return self._parse(raw)

    def _write(self, key: str, doc: Mapping[str, Any]) -> None:
        data = json.dumps(dict(doc), sort_keys=True).encode()
        if self.objects is None:
            with self._mem_lock:
                self._memory[key] = data
        else:
            self.objects.write(key, data)

    def _create(self, key: str, doc: Mapping[str, Any]) -> bool:
        data = json.dumps(dict(doc), sort_keys=True).encode()
        if self.objects is None:
            with self._mem_lock:
                if key in self._memory:
                    return False
                self._memory[key] = data
                return True
        return _atomic_create_object(self.objects, key, data)

    def _delete(self, key: str) -> None:
        if self.objects is None:
            with self._mem_lock:
                self._memory.pop(key, None)
        else:
            self.objects.delete(key)

    # -- claims
    def holder(self, name: str) -> str | None:
        """The island of this run that holds ``name`` (None: free)."""
        doc = self._read(self.key(name, CLAIM_NAME))
        if doc is None:
            return None
        return f"{doc.get('run')}/{doc.get('island')}" if doc.get("run") != self.run_id else str(doc.get("island"))

    def claim(self, name: str, island: str) -> str | None:
        """Take ``name`` for ``island``; None when it is the island's now, else its holder.
        Raises :class:`SpareError` on a store without an atomic create."""
        doc = {"schema": CLAIM_SCHEMA, "node": name, "run": self.run_id, "island": island, "at": self.wall()}
        if self._create(self.key(name, CLAIM_NAME), doc):
            return None
        held = self.holder(name)
        return None if held == island else (held or "unknown")

    def unclaim(self, name: str, island: str) -> None:
        if self.holder(name) == island:
            self._delete(self.key(name, CLAIM_NAME))

    # -- atomic reclaim records (fleet/nodes/<name>/reclaim.json)
    def reclaim_record(self, name: str) -> dict[str, Any] | None:
        """Current reclaim record for ``name`` (None when absent)."""
        if self.objects is None:
            with self._mem_lock:
                return _parse_reclaim(self._memory.get(reclaim_key(name)))
        return read_reclaim(self.objects, name)

    def request_reclaim(self, name: str, *, island: str, engine_id: str | None = None,
                        lease_holder: str | None = None, mode: str = DEFAULT_RECLAIM_MODE,
                        drain_timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S,
                        reclaim_timeout_s: float = DEFAULT_RECLAIM_TIMEOUT_S) -> tuple[bool, dict[str, Any] | None]:
        """Atomically create ``fleet/nodes/<name>/reclaim.json`` for ``island``."""
        if self.objects is None:
            doc = _build_reclaim_doc(name, run_id=self.run_id, requested_by=island, engine_id=engine_id,
                                     lease_holder=lease_holder, mode=mode, drain_timeout_s=drain_timeout_s,
                                     reclaim_timeout_s=reclaim_timeout_s, requested_at=self.wall())
            if self._create(reclaim_key(name), doc):
                return True, doc
            return False, self.reclaim_record(name)
        return request_reclaim(self.objects, name, run_id=self.run_id, requested_by=island,
                               engine_id=engine_id, lease_holder=lease_holder, mode=mode,
                               drain_timeout_s=drain_timeout_s, reclaim_timeout_s=reclaim_timeout_s,
                               wall=self.wall)

    def advance_reclaim(self, name: str, new_state: str, *,
                        expected_states: Sequence[str] = (RECLAIM_REQUESTED,),
                        requested_by: str | None = None, by: str | None = None,
                        reason: str | None = None) -> dict[str, Any] | None:
        """Advance ``name``'s reclaim record to ``new_state``."""
        if self.objects is None:
            with self._mem_lock:
                cur = _parse_reclaim(self._memory.get(reclaim_key(name)))
                updated = _transition_reclaim_doc(cur, new_state, expected_states=expected_states,
                                                  run_id=self.run_id, requested_by=requested_by,
                                                  by=by, reason=reason, at=self.wall())
                if updated is None:
                    return None
                self._memory[reclaim_key(name)] = json.dumps(updated, sort_keys=True).encode()
                return updated
        return advance_reclaim(self.objects, name, new_state, expected_states=expected_states,
                               run_id=self.run_id, requested_by=requested_by, by=by,
                               reason=reason, wall=self.wall)

    def clear_reclaim(self, name: str, *, island: str | None = None) -> bool:
        """Delete ``name``'s reclaim record (when ``island`` is set, only if requested by it)."""
        if self.objects is None:
            with self._mem_lock:
                if island is not None:
                    doc = _parse_reclaim(self._memory.get(reclaim_key(name)))
                    if doc is None or doc.get("unreadable") or str(doc.get("requested_by") or "") != str(island):
                        return False
                return self._memory.pop(reclaim_key(name), None) is not None
        return clear_reclaim(self.objects, name, requested_by=island, run_id=self.run_id)

    def list_reclaims(self, *, state: str | None = None) -> list[dict[str, Any]]:
        """List this run's reclaim records (optionally filtered by ``state``)."""
        if self.objects is None:
            prefix = f"{NODES_DIR}/"
            suffix = f"/{RECLAIM_NAME}"
            out: list[dict[str, Any]] = []
            with self._mem_lock:
                items = sorted((k, v) for k, v in self._memory.items()
                               if k.startswith(prefix) and k.endswith(suffix))
            for _k, raw in items:
                doc = _parse_reclaim(raw)
                if doc is None or doc.get("unreadable"):
                    continue
                if str(doc.get("run_id") or "") != self.run_id:
                    continue
                if state is not None and str(doc.get("state") or "") != str(state):
                    continue
                out.append(doc)
            return out
        return list_reclaims(self.objects, run_id=self.run_id, state=state)

    # -- quarantine
    def shared_quarantined(self, name: str) -> dict[str, Any] | None:
        """The node's quarantine in the lease store (any run's; None: none, or no lease store)."""
        if self.shared is None:
            return None
        from .node_quarantine import read_record  # noqa: PLC0415

        return read_record(self.shared, name)  # unreadable: a quarantine (with that reason)

    def own_quarantine(self, name: str) -> dict[str, Any] | None:
        """The node's quarantine record in this run store (None: not quarantined here); its
        ``owed`` leaves out every stop a :meth:`settle` marker says went through. A record the
        store fails to read is ``unreadable`` (with ``read_error``); when only its markers cannot
        be listed, the record comes back unfiltered (every stop it lists owed) with ``read_error``."""
        try:
            doc = self._read(self.key(name, QUARANTINE_NAME))
        except Exception as error:  # noqa: BLE001 - unknown is not free
            return unreadable(error)
        if doc is None or not doc.get("owed"):
            return doc
        try:
            done = self._settled(name)
        except Exception as error:  # noqa: BLE001 - every listed stop counts as owed (each is idempotent)
            return {**doc, "read_error": True,
                    "settled_unread": f"its settled stops not listed: {type(error).__name__}: {error}"[:300]}
        if not done:
            return doc
        return {**doc, "owed": [o for o in doc["owed"] if _owed_key(o) not in done]}

    def _settled(self, name: str) -> set[tuple[str, str, int]]:
        prefix = f"{NODES_DIR}/{name}/{SETTLED_DIR}/"
        out = set()
        for key in self._list(prefix):
            doc = self._read(key)
            if doc is not None and not doc.get("unreadable"):
                out.add((str(doc.get("run_id")), str(doc.get("island")), int(doc.get("incarnation", -1))))
        return out

    def _list(self, prefix: str) -> list[str]:
        if self.objects is None:
            return sorted(k for k in self._memory if k.startswith(prefix))
        return list(self.objects.list(prefix))

    def quarantined(self, name: str) -> dict[str, Any] | None:
        """The node's quarantine record: this run's, else another run's in the lease store."""
        return self.own_quarantine(name) or self.shared_quarantined(name)

    def quarantine(self, name: str, *, island: str, reason: str, owed: Sequence[Mapping[str, Any]] = (),
                   lease_holder: str | None = None) -> None:
        """Keep ``name`` out of every pick; ``owed``: the stops it never got (run by release);
        ``lease_holder``: who holds its cross-run lease (kept until release-node ends it)."""
        earlier = self.own_quarantine(name) or {}
        if earlier.get("unreadable") and earlier.get("read_error"):  # its owed stops would be lost
            raise SpareError(f"node {name}: its quarantine record could not be read ({earlier.get('reason')}); "
                             "not written over")
        doc = {"schema": QUARANTINE_SCHEMA, "node": name, "run": self.run_id, "island": island,
               "reason": str(reason)[:500], "at": self.wall(),
               "owed": [*list(earlier.get("owed") or ()), *map(dict, owed)]}
        if earlier.get("unreadable"):  # a broken record: what it held is not known
            doc["earlier_unreadable"] = str(earlier.get("reason") or "")[:300]
            self.log(f"[launcher] WARN: node {name}: its quarantine record was broken ({earlier.get('reason')}); "
                     "written anew, the stops it listed are not known (check the node for the run's containers)")
        holder = lease_holder or earlier.get("lease_holder")
        if holder:
            doc["lease_holder"] = str(holder)
        self._write(self.key(name, QUARANTINE_NAME), doc)
        self._share(name, doc)

    def _share(self, name: str, doc: Mapping[str, Any]) -> None:
        if self.shared is None:
            return
        try:
            self.shared.write(self.shared_key(name), json.dumps(dict(doc), sort_keys=True).encode())
        except Exception as error:  # noqa: BLE001 - the run store's record still holds it in this run
            self.log(f"[launcher] WARN: quarantine of {name} not written to the lease store ({error}): "
                     "another run may pick it")

    def settle(self, name: str, *, run_id: str, island: str, incarnation: int) -> None:
        """The stop ``name`` owed for that incarnation is confirmed: it owes it no more (the
        node stays quarantined). Written as a marker of its own (``settled/``, an exclusive
        create), never into the quarantine record, so a release-node that removes the record
        meanwhile is never undone, here or in the lease store. The record is read again after
        the marker is created: once it no longer lists that stop (released meanwhile, maybe
        quarantined anew), the marker is removed, so none is left behind. No clock is
        compared: a launcher and a release-node whose clocks disagree settle alike. A node whose
        record never listed that stop gets no marker either."""
        mine = (str(run_id), str(island), int(incarnation))

        def lists() -> bool:
            doc = self._read(self.key(name, QUARANTINE_NAME))
            return (doc is not None and not doc.get("unreadable")
                    and any(_owed_key(o) == mine for o in doc.get("owed") or ()))

        marker = self.settled_key(name, run_id, island, incarnation)
        if not self._create(marker, {"run_id": mine[0], "island": mine[1], "incarnation": mine[2],
                                     "at": self.wall()}):
            return  # settled already
        try:
            listed = lists()
        except BaseException:  # not known whether the record still lists it: no marker left behind
            self._delete(marker)
            raise
        if not listed:
            self._delete(marker)

    @staticmethod
    def settled_key(name: str, run_id: str, island: str, incarnation: int) -> str:
        """``fleet/nodes/<name>/settled/<run>.<island>.<k>.json``, each field urlsafe base64
        (no ``.`` in it): two stops never share a marker, whatever their names hold."""
        parts = (str(run_id), str(island), str(int(incarnation)))
        enc = ".".join(base64.urlsafe_b64encode(p.encode()).decode().rstrip("=") for p in parts)
        return f"{NODES_DIR}/{name}/{SETTLED_DIR}/{enc}.json"

    def release(self, name: str) -> None:
        """Remove the node's quarantine (run store and lease store) and its settle markers; a
        ``released.json`` (who, when) stays in the run store. Raises when the store fails."""
        self._write(self.key(name, RELEASED_NAME), {"node": name, "run": self.run_id, "at": self.wall()})
        self._delete(self.key(name, QUARANTINE_NAME))  # first: a settle from now on removes its own marker
        if self.shared is not None:
            self.shared.delete(self.shared_key(name))
        for key in self._list(f"{NODES_DIR}/{name}/{SETTLED_DIR}/"):
            self._delete(key)


def _owed_key(row: Mapping[str, Any]) -> tuple[str, str, int]:
    return str(row.get("run_id")), str(row.get("island")), int(row.get("incarnation", -1))


def owed_kill_script(run_id: str, island: str, incarnation: int, grace_s: int, container: str | None) -> str:
    """The stop a lost node owes (``kill_script``). Once a stop went through, the pid file
    is removed and a ``stopped`` marker written in its state dir: a later stop of that
    incarnation (a release-node after a settle that failed, ``yeto cleanup``) exits 0
    without a pid, and never signals a process group whose pid was reused (a rebooted
    node). The process group itself is not checked against the run: the pid file in the
    run's own state dir names it."""
    from .ssh_trainer_island import (  # noqa: PLC0415
        STATE_HOME_VAR,
        STOPPED_MARKER,
        _pin_state_home,
        kill_script,
        remote_paths,
    )

    paths = remote_paths(run_id, island, int(incarnation))
    pinned = _pin_state_home(paths)
    var = "$" + STATE_HOME_VAR

    def word(path: str) -> str:  # the state home expands at the trap, the rest is literal
        if path.startswith(var):
            return f'"{var}"' + shlex.quote(path[len(var):])
        return shlex.quote(path)

    sdir = word(pinned["dir"])
    body = (f"rc=$?; if [ $rc -eq 0 ] && [ -d {sdir} ]; then rm -f {word(pinned['pid'])}; "
            f": > {word(pinned['dir'] + '/' + STOPPED_MARKER)}; fi; exit $rc")
    return (f"{STATE_HOME_VAR}=\"$HOME\"\n"
            f"trap {shlex.quote(body)} EXIT\n"  # one word: a name with quotes, $(...) or `...` expands nothing
            + kill_script(paths, int(grace_s), container=container or None))


def lease_holder_id(leases: Any) -> str | None:
    """Who this launcher's leases are held as (``NodeLeases.holder_id``, ``<run>/<part>@<identity>``;
    an older lease API: its ``run_id``)."""
    return getattr(leases, "holder_id", None) or getattr(leases, "run_id", None)


def release_node(records: NodeRecords, node: Node, ssh: Any, *, kill_grace_s: int | None = None,
                 leases: Any = None, probe: Callable[[Any, str], str | None] | None = None) -> tuple[bool, str]:
    """``yeto cluster release-node``: run every stop the quarantined ``node`` still owes
    (the incarnations it ran when it was lost; each confirmed stop closes its owed ledger
    row), give up the cross-run lease the run kept on it while it was quarantined
    (``leases.force_release`` as the holder its record names, else this launcher's: a lease
    another run holds is not touched; a kept or run-out lease ends at once, a live one only
    after ``probe(node, holder)`` (``node_lease.ssh_probe``) found nothing of that run on the
    node, then with ``force``), then remove its quarantine record so the islands may pick it
    again.
    ``(ok, message)``; the record stays while a stop or the lease release fails."""
    from . import ssh_trainer_ledger  # noqa: PLC0415
    from .ssh_trainer_island import KILL_GRACE_S  # noqa: PLC0415

    doc = records.quarantined(node.name)
    if doc is None:
        return True, f"node {node.name} is not quarantined"
    grace = int(KILL_GRACE_S if kill_grace_s is None else kill_grace_s)
    ledger_notes: list[str] = []
    for owed in doc.get("owed") or ():
        run_id = str(owed.get("run_id") or records.run_id)
        script = owed_kill_script(run_id, str(owed["island"]), int(owed["incarnation"]), grace, owed.get("container"))
        try:
            done = ssh.run(node, script, timeout=grace + 60.0)
        except Exception as error:  # noqa: BLE001 - reported, the record stays
            return False, f"node {node.name}: the stop of {owed['island']} incarnation {owed['incarnation']} failed: {error}"
        if done.returncode != 0:
            err = (getattr(done, "stderr", "") or "").strip()[-300:]
            return False, (f"node {node.name}: the stop of {owed['island']} incarnation {owed['incarnation']} "
                           f"ended rc {done.returncode} {err}").rstrip()
        status, ledger_path = ssh_trainer_ledger.release_owed(run_id=run_id, island=str(owed["island"]),
                                                              incarnation=int(owed["incarnation"]), node=node.name)
        if status != ssh_trainer_ledger.OWED_RELEASED:
            ledger_notes.append(_owed_row_note(run_id, str(owed["island"]), int(owed["incarnation"]), node.name,
                                               ledger_path))
    lease_note = ""
    if leases is not None:
        holder = doc.get("lease_holder") or lease_holder_id(leases)
        try:
            released = leases.force_release(node, holder=holder)  # kept or run out
            current = None if released else leases.holder(node)
            if not released and current is not None and current == holder:  # a live lease of that run
                why = "no probe of the node" if probe is None else probe(node, holder)
                if why is not None:
                    return False, (f"node {node.name}: its lease of {holder} still runs and the node is not "
                                   f"confirmed free ({why}); it stays quarantined")
                released = leases.force_release(node, holder=holder, force=True)
            elif not released and current is not None:  # another run holds it now: left alone
                lease_note = f"; its lease is held by {current}, not released"
        except Exception as error:  # noqa: BLE001 - reported, the record stays
            return False, (f"node {node.name}: its lease could not be released ({type(error).__name__}: "
                           f"{error}); it stays quarantined")
    try:
        records.release(node.name)
    except Exception as error:  # noqa: BLE001 - reported (exit 1): its record may stay, run it again
        return False, (f"node {node.name}: its owed stops ran and its lease is given up, but its quarantine record "
                       f"could not be removed ({type(error).__name__}: {error}); run release-node again")
    return True, (f"node {node.name} released ({len(doc.get('owed') or ())} owed stop(s) run){lease_note}"
                  + "".join(f"; {n}" for n in ledger_notes))


def _lease_plan(records: NodeRecords, node: Node, doc: Mapping[str, Any], leases: Any) -> str:
    """What release-node would do with the node's cross-run lease (its dry run)."""
    if leases is None:
        return "no lease store: no lease to end"
    holder = doc.get("lease_holder") or lease_holder_id(leases)
    try:
        current = leases.holder(node)
    except Exception as error:  # noqa: BLE001 - the dry run reads only
        return f"the lease of {node.name} could not be read ({type(error).__name__}: {error})"
    if current is None:
        return f"no lease held on {node.name}: none to end"
    if current != holder:
        return f"the lease of {node.name} is held by {current}, not {holder}: it is left alone"
    return (f"would end the lease of {holder} on {node.name} (a kept one at once; a live one only after a "
            "probe over SSH finds nothing of that run on the node)")


def _owed_row_note(run_id: str, island: str, incarnation: int, node: str, path: str) -> str:
    """Where the owed ledger row of a stop release-node ran lives when this machine has none open."""
    from yeto.cost.ledger import LEDGER_FILE  # noqa: PLC0415

    from . import ssh_trainer_ledger  # noqa: PLC0415

    rid = ssh_trainer_ledger.owed_id(run_id, island, incarnation, node)
    return (f"WARN: its owed ledger row {rid} is not open in {path or 'any ledger here'}: the row is in the run "
            f"dir of the machine that ran the launcher of run {run_id} (runs/{run_id}/{LEDGER_FILE}); the "
            "launcher closes it (released elsewhere) when it picks the node again, or close it there with "
            f"`yeto cleanup --run {run_id}` once the run has ended")


RELEASE_NODE_RUN = "yeto-cluster-release-node"  # who ends a lease (its released_by)


def release_leases_of(nodes: Any, say: Callable[[str], None]) -> Any:
    """The :class:`~.node_lease.NodeLeases` of the inventory's ``lease_store`` for release-node
    (None: none declared, or it does not open)."""
    from .node_inventory import lease_store_of  # noqa: PLC0415

    store = lease_store_of(nodes)
    if not store:
        return None
    from .node_lease import NodeLeases  # noqa: PLC0415

    try:
        return NodeLeases(str(store), RELEASE_NODE_RUN)
    except Exception as error:  # noqa: BLE001 - reported: the lease is left to its holder
        say(f"[yeto] WARN: the lease store {store} does not open ({error}); the node's lease is not released")
        return None


def release_node_main(*, inventory: str, name: str, store: str, ssh: Any = None, dry_run: bool = False,
                      force: bool = False, kill_grace_s: int | None = None, leases: Any = None,
                      objects: Any = None, shared: Any = None, say: Callable[[str], None] | None = None) -> int:
    """``yeto cluster release-node <name>`` (``inventory``: the inventory file, ``store``: the run
    store): show the
    node's quarantine record, check the node (its health check ran and passes; an answer
    over SSH alone is not enough, and a family without a checker is refused), run the stops
    it still owes and remove the record, so the islands may pick it again; its kept
    cross-run lease is given up (``leases``). ``force``: release without the health check
    (a WARN says so). ``dry_run``: the record and the stops that would run, no SSH, nothing
    removed. Exit 0 released (or not quarantined), 1 the check, a stop or the lease release
    failed (the record stays), 2 a usage error."""
    from .node_inventory import InventoryError, island_nodes, load_inventory  # noqa: PLC0415

    say = say or (lambda line: print(line, flush=True))
    try:
        nodes = load_inventory(inventory)
    except (InventoryError, OSError) as error:
        say(f"[yeto] cluster release-node: {error}")
        return 2
    node = next((n for n in nodes if n.name == name), None)
    if node is None:
        say(f"[yeto] cluster release-node: node {name!r} is not in {inventory}")
        return 2
    if objects is None:
        objects = store_objects_of(type("Args", (), {"rl_checkpoint_store": store})())
    if objects is None:
        say(f"[yeto] cluster release-node: the run store {store!r} has no object API here (s3://, r2://, oss:// "
            "or a local directory)")
        return 2
    if leases is None:
        leases = release_leases_of(nodes, say)
    if shared is None and leases is not None:
        shared = getattr(leases, "objects", None)
    records = NodeRecords(objects, run_id="", log=say, shared=shared)
    doc = records.quarantined(name)  # a store that fails to read: unreadable (needs --force)
    if doc is None:
        say(f"[yeto] node {name} is not quarantined in {store}")
        return 0
    if doc.get("read_error"):  # the store did not answer: nothing is known, nothing is forced
        say(f"[yeto] node {name}: its quarantine records could not be read "
            f"({doc.get('settled_unread') or doc.get('reason')}): the store did not answer; run "
            "`yeto cluster release-node` again later")
        return 1
    if doc.get("unreadable"):  # a broken record: which stops the node owes is not known
        say(f"[yeto] node {name}: its quarantine record is unreadable ({doc.get('reason')}): the stops it still owes "
            "cannot be known")
        if not force:
            say(f"[yeto] node {name} stays quarantined: check it by hand for containers or processes of the run "
                "(yeto-<run>-*), then release it with --force")
            return 1
        say(f"[yeto] WARN: --force: node {name} is released without running any owed stop")
        doc = {**doc, "owed": []}
    owed = list(doc.get("owed") or ())
    if not doc.get("unreadable"):
        say(f"[yeto] node {name}: quarantined by island {doc.get('island')} of run {doc.get('run')}: "
            f"{doc.get('reason')}")
    for row in owed:
        say(f"[yeto]   owes the stop of {row.get('island')} incarnation {row.get('incarnation')} (rank "
            f"{row.get('rank')}" + (f", container {row['container']}" if row.get("container") else "") + ")")
    if dry_run:
        say(f"[yeto] dry run: would {'skip the health check of' if force else 'check'} {name}, run {len(owed)} "
            f"stop(s) and remove {NODES_DIR}/{name}/{QUARANTINE_NAME}")
        say(f"[yeto]   would remove {records.key(name, QUARANTINE_NAME)} in the run store {store}"
            + (f" and {records.shared_key(name)} in the lease store {getattr(leases, 'store_uri', '')}".rstrip()
               if records.shared is not None else ""))
        say(f"[yeto]   {_lease_plan(records, node, doc, leases)}")
        return 0
    if ssh is None:
        from .ssh_trainer_island import SshOps  # noqa: PLC0415

        ssh = SshOps()
    if force:
        say(f"[yeto] WARN: --force: node {name} is released without its health check; an island may pick a "
            "broken node")
    else:
        healthy, why = node_check(node, ssh, multi=len(island_nodes(nodes, "trainer")) > 1)
        if not healthy:
            say(f"[yeto] node {name} stays quarantined: {why} (--force releases it without the check)")
            return 1
        say(f"[yeto] node {name}: {why}")
    probe = None
    if leases is not None:
        from .node_lease import ssh_probe  # noqa: PLC0415

        probe = ssh_probe(lambda n, script: ssh.run(n, script, timeout=120.0))
    try:
        ok, message = release_node(records, node, ssh, kill_grace_s=kill_grace_s, leases=leases, probe=probe)
    except Exception as error:  # noqa: BLE001 - a store or ledger failure: reported, no traceback
        ok, message = False, f"node {name}: release failed ({type(error).__name__}: {error})"
    say(f"[yeto] {message}" if ok else f"[yeto] node {name} stays quarantined: {message}")
    return 0 if ok else 1


# -- the resume point -------------------------------------------------------------------
def resume_keys(args: Any = None, island: int | None = None, num_islands: int | None = None) -> tuple[str, str]:
    """Where island ``island`` (its index among the launch's islands) keeps its trainer's
    newest checkpoint in the run store: ``(round cut LATEST, release LATEST.json)``. A
    synced island with round cuts writes them under ``island-cuts/island<learner id>/``
    (``--rl-island-cut-store``; the learner id is ``sample_roles.island_learner``'s, e.g.
    ``--rl-fleet-learner-id`` of a per-island launch, not the index); a trainer whose
    samplers follow it releases to its ``trainer<k>/policy-releases/``
    (``sample_roles.island_substore``). ``island`` None: the store's top (one trainer)."""
    from yeto.rl.engine.resume import LATEST  # noqa: PLC0415
    from yeto.rl.quant.schemes import RELEASE_DIR  # noqa: PLC0415

    cut, release = LATEST, f"{RELEASE_DIR}/LATEST.json"
    if args is None or island is None:
        return cut, release
    from yeto.rl.engine import sample_roles  # noqa: PLC0415
    from yeto.rl.engine.cut_interval import island_cut_store_for  # noqa: PLC0415

    from .rl_ports import island_cuts_requested  # noqa: PLC0415

    islands = int(num_islands or int(island) + 1)
    if island_cuts_requested(args):
        try:
            learners = sample_roles.syncer_learner_count(args, islands)
            learner = sample_roles.island_learner(args, int(island), learners, islands)[0]
        except Exception:  # noqa: BLE001 - a launch without a learner layout: its index
            learner = int(island)
        cut = f"{island_cut_store_for('island-cuts', int(learner))}/{LATEST}"
    try:
        substore = sample_roles.island_substore(args, int(island), islands)
    except Exception:  # noqa: BLE001 - a launch without that layout: the store's top
        substore = None
    if substore:
        release = f"{substore}/{release}"
    return cut, release


def latest_checkpoint_step(objects: Any, keys: tuple[str, str] | None = None) -> dict[str, Any] | None:
    """The newest checkpoint an island's trainer resumes from, as its store holds it at
    ``keys`` (:func:`resume_keys`): its round cut (``LATEST`` of :mod:`yeto.rl.engine.resume`:
    the cut's rollout) or, without round cuts, its newest BF16 policy release
    (``LATEST.json``: its version). None: no checkpoint, or the store does not read."""
    from yeto.rl.engine.resume import _cut_rollout  # noqa: PLC0415

    if objects is None:
        return None
    cut_key, release_key = keys or resume_keys()
    try:
        raw = objects.read(cut_key)
        if raw is not None:
            doc = json.loads(raw)
            step = _cut_rollout(str(doc.get("cut_id") or ""))
            if step is None and doc.get("next_rollout_id") is not None:
                step = int(doc["next_rollout_id"]) - 1
            if step is not None:
                return {"source": "round_cut", "step": int(step), "ref": doc.get("cut_id"), "key": cut_key}
        raw = objects.read(release_key)
        if raw is not None:
            doc = json.loads(raw)
            if doc.get("version") is not None:
                return {"source": "release", "step": int(doc["version"]), "ref": doc.get("path"), "key": release_key}
    except Exception:  # noqa: BLE001 - unknown, not a reason to stop the replacement
        return None
    return None


# -- one island's state ---------------------------------------------------------------------
@dataclass
class IslandSpares:
    """What a resident ``ssh:`` island with spare nodes keeps (``SshIslandOps.add(...,
    spares=...)``). ``pool``: the inventory's island and spare nodes (the candidates are the
    ones not in the island); ``leases``: ``node_lease.NodeLeases`` of the inventory's
    ``lease_store`` (None: no cross-run lease); ``resume_probe``: the island's newest
    checkpoint (:func:`latest_checkpoint_step` of its store)."""

    pool: tuple[Node, ...]
    records: NodeRecords
    job_env: dict[str, str] = field(default_factory=dict)  # the island's job env (SshIslandOps.add sets it)
    leases: Any = None
    resume_probe: Callable[[], dict[str, Any] | None] | None = None
    wait_first_s: float = WAIT_FIRST_S
    wait_max_s: float = WAIT_MAX_S
    max_replacements: int = MAX_REPLACEMENTS
    window_s: float = REPLACEMENT_WINDOW_S
    max_wait_s: float = MAX_WAIT_S  # --spare-max-wait-s (wall clock: a launcher restart keeps it)
    report_every_s: float = WAIT_REPORT_S
    reclaim_mode: str = DEFAULT_RECLAIM_MODE
    drain_timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S
    reclaim_timeout_s: float = DEFAULT_RECLAIM_TIMEOUT_S
    reclaim_poll_s: float = DEFAULT_RECLAIM_POLL_S
    # runtime
    journal: Path | None = None
    lost: dict[int, str] = field(default_factory=dict)  # rank -> why it is lost
    stream_ended: set[int] = field(default_factory=set)  # ranks whose stream ended on its own
    unconfirmed: set[int] = field(default_factory=set)  # ranks whose stop the release did not confirm
    silent: dict[int, int] = field(default_factory=dict)  # rank -> failed SSH checks in a row
    # (lost node, incarnation) whose own stop was confirmed: that stop is owed no more
    stopped: set[tuple[str, int]] = field(default_factory=set)
    stop_threads: list[Any] = field(default_factory=list, repr=False)  # background stops of lost nodes
    # node -> the quarantine (island, reason, owed, lease_holder) the store refused: kept out of
    # this island's picks and owing its stops here until the record is written (each check tries)
    pending: dict[str, dict[str, Any]] = field(default_factory=dict)
    waiting: bool = False
    limited: bool = False  # the replacement limit was reported
    wait_s: float = 0.0
    next_check: float = 0.0
    wait_reason: str | None = None
    wait_since: float | None = None  # wall clock of the wait's start (kept in the journal)
    reported_at: float = 0.0  # wall clock of the last island_waiting_spare
    replacements: list[dict[str, Any]] = field(default_factory=list)
    nodes: dict[str, list[str]] = field(default_factory=dict)  # incarnation -> node names
    events: list[dict[str, Any]] = field(default_factory=list)
    # the events' own lock: the fleet controller drains them each poll while a relaunch (its
    # spare's preflight, a docker pull) may hold SshIslandOps' lock for minutes
    events_lock: Any = field(default_factory=threading.Lock, repr=False)
    # the owed stops' lock: the background stop of a lost node and the release that records
    # what it still owes agree on it (a confirmed stop owes nothing, never a row left open)
    owed_lock: Any = field(default_factory=threading.Lock, repr=False)

    def by_name(self) -> dict[str, Node]:
        return {n.name: n for n in self.pool}

    # -- the journal (next to the island's jobs journal)
    def load(self, path: Path) -> None:
        self.journal = Path(path)
        try:
            doc = json.loads(self.journal.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.nodes = {str(k): [str(n) for n in v] for k, v in dict(doc.get("nodes") or {}).items()}
        self.replacements = [dict(r) for r in doc.get("replacements") or () if isinstance(r, dict)]
        since = doc.get("waiting_since")
        self.wait_since = None if since is None else float(since)

    def save(self) -> None:
        if self.journal is None:
            return
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.journal.with_suffix(".tmp")
        doc = {"nodes": self.nodes, "replacements": self.replacements,
               **({"waiting_since": self.wait_since} if self.wait_since is not None else {})}
        tmp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self.journal)

    def nodes_of(self, incarnation: int | None) -> list[str] | None:
        """The node names incarnation ``incarnation`` runs on (None: the newest recorded)."""
        if not self.nodes:
            return None
        if incarnation is None:
            return self.nodes[max(self.nodes, key=int)]
        return self.nodes.get(str(int(incarnation)))

    def record_nodes(self, incarnation: int, names: Sequence[str]) -> None:
        self.nodes[str(int(incarnation))] = list(names)
        self.save()

    # -- limits and waiting
    def recent(self, now_wall: float) -> list[dict[str, Any]]:
        return [r for r in self.replacements if now_wall - float(r.get("at") or 0.0) < self.window_s]

    def limit_reached(self, now_wall: float) -> bool:
        return len(self.recent(now_wall)) >= int(self.max_replacements)

    def wait(self, now: float, reason: str, *, wall: float | None = None) -> bool:
        """Wait for a spare (the next check after the backoff); True when the wait is new or
        its reason changed (worth an event). ``wall``: the wall clock (the wait's start is
        kept in the journal, so a restarted launcher keeps its ``max_wait_s``)."""
        self.wait_s = self.wait_first_s if not self.waiting else min(self.wait_max_s, max(self.wait_s, 1.0) * 2)
        self.next_check = now + self.wait_s
        fresh = not self.waiting or reason != self.wait_reason
        self.waiting, self.wait_reason = True, reason
        if wall is not None and self.wait_since is None:
            self.wait_since = float(wall)
            self.save()
        if fresh and wall is not None:
            self.reported_at = float(wall)
        return fresh

    def waited_s(self, wall: float) -> float:
        return 0.0 if self.wait_since is None else max(0.0, float(wall) - self.wait_since)

    def report_due(self, wall: float) -> bool:
        """An hourly ``island_waiting_spare`` is due (True once per ``report_every_s``)."""
        if not self.waiting or wall - self.reported_at < self.report_every_s:
            return False
        self.reported_at = float(wall)
        return True

    def done_waiting(self) -> None:
        self.waiting, self.wait_s, self.next_check, self.wait_reason = False, 0.0, 0.0, None
        if self.wait_since is not None:
            self.wait_since = None
            self.save()

    def emit(self, kind: str, **fields: Any) -> dict[str, Any]:
        event = {"kind": kind, **fields}
        with self.events_lock:
            self.events.append(event)
        return event

    def take_events(self) -> list[dict[str, Any]]:
        with self.events_lock:
            out, self.events = self.events, []
        return out


@dataclass(frozen=True)
class Pick:
    node: Node | None
    group: str | None
    skipped: dict[str, str]
    unchecked: tuple[str, ...] = ()  # candidates left that were not health checked (check them, pick again)
    placement: str = ""  # why fabric_groups.pick_placement placed no spare (its PlacementError)
    preemptible: bool = False  # True when a Tier-2 same-run preemptible spare was selected & reclaimed
    lease_info: Any = None  # LeaseInfo of the preemptible lease when preemptible is True
    reclaim: dict[str, Any] | None = None  # atomic reclaim record created when preemptible is True

    def why_none(self) -> str:
        where = f"fabric group {self.group}" if self.group else "the inventory"
        detail = "; ".join(f"{name}: {why}" for name, why in sorted(self.skipped.items()))
        return (f"{where} has no free healthy spare node" + (f" ({detail})" if detail else "")
                + (f"; placement: {self.placement}" if self.placement else ""))


@dataclass(frozen=True)
class SpareCandidates:
    """Two-tier spare candidate view for a trainer island:

    * Tier 1 (``idle``): completely free same-fabric-group ``trainer-spare`` nodes
      (strictly preferred so rollout engines are never interrupted unnecessarily).
    * Tier 2 (``preemptible``): same-fabric-group ``trainer-spare`` nodes held by a
      same-run preemptible lease (``lease.preemptible is True`` and ``run_of(holder) == run``)
      with no competing active reclaim request. Cross-run leases and non-preemptible leases
      are placed in ``skipped`` and never appear in either tier."""

    candidates: list[Node]
    idle: list[Node]
    preemptible: dict[str, Any]  # node name -> LeaseInfo
    group: str | None
    skipped: dict[str, str]  # unavailable nodes (excludes Tier-2 preemptible nodes)
    multi: bool
    keep: list[Node]


def _spare_run_id(spares: IslandSpares) -> str | None:
    """Run name owning ``spares`` (used to verify same-run preemptibility)."""
    from .node_lease import run_of  # noqa: PLC0415

    holder = lease_holder_id(spares.leases) if spares.leases is not None else None
    return run_of(holder) or run_of(spares.records.run_id) or (spares.records.run_id or None)


def _preemptible_lease_info(spares: IslandSpares, node: Node, holder: str) -> Any | None:
    """Return active ``LeaseInfo`` if ``node``'s lease is a same-run preemptible spare
    lease, else None (cross-run or non-preemptible leases always return None)."""
    from .node_lease import is_same_run_preemptible  # noqa: PLC0415

    lease_meta = getattr(spares.leases, "lease_meta", None)
    if not callable(lease_meta):
        return None
    info = lease_meta(node)
    if info is None or info.holder != holder:
        return None
    target_run = _spare_run_id(spares)
    if not is_same_run_preemptible(info, target_run):
        return None
    return info


def tiered_spare_candidates(spares: IslandSpares, island: str, current: Sequence[Node], lost: Iterable[int], *,
                            chosen: Sequence[Node] = ()) -> SpareCandidates:
    """Classify spare candidates in the island's fabric group into Tier 1 (idle) and Tier 2
    (same-run ``preemptible_spare``). Cross-run leases and non-preemptible leases are always
    excluded in ``skipped`` and never eligible for preemption. No SSH."""
    lost = sorted(set(lost))
    keep = [n for r, n in enumerate(current) if r not in lost] + list(chosen)
    group = (next((fabric_group(n) for n in keep if fabric_group(n)), None)
             or next((fabric_group(current[r]) for r in lost if fabric_group(current[r])), None))
    grouped = any(fabric_group(n) for n in (*current, *spares.pool))
    multi = len(current) > 1
    taken = {n.name for n in keep}
    skipped: dict[str, str] = {}
    candidates: list[Node] = []
    idle: list[Node] = []
    preemptible: dict[str, Any] = {}
    for node in sorted(spares.pool, key=lambda n: n.name):
        if node.name in taken:
            continue
        if multi and _unavailable(node):
            skipped[node.name] = f"fabric group {UNAVAILABLE_GROUP} (never in a multi-node island)"
        elif multi and grouped and fabric_group(node) != group:
            skipped[node.name] = f"fabric group {fabric_group(node) or 'none'} (the island's is {group or 'none'})"
        else:
            candidates.append(node)
            if node.name in spares.pending:  # its record not written yet: this launcher keeps it out
                skipped[node.name] = (f"quarantined ({str(spares.pending[node.name].get('reason') or '')[:120]}; "
                                      "its record not written to the store yet)")
            elif (record := spares.records.own_quarantine(node.name)) is not None:
                skipped[node.name] = f"quarantined ({str(record.get('reason') or '')[:120]})"
            elif (record := spares.records.shared_quarantined(node.name)) is not None:  # another run's
                skipped[node.name] = (f"quarantined: {describe(node.name, record)}; once fixed, "
                                      f"{release_how(node.name)}")
            elif (held := spares.records.holder(node.name)) is not None and held != island:
                skipped[node.name] = f"held by island {held}"
            elif spares.leases is not None and (holder := spares.leases.holder(node)) is not None \
                    and holder != lease_holder_id(spares.leases):
                info = _preemptible_lease_info(spares, node, holder)
                if info is None:
                    skipped[node.name] = f"leased by run {holder}"
                else:
                    existing = spares.records.reclaim_record(node.name)
                    if existing is not None and existing.get("unreadable"):
                        skipped[node.name] = "reclaim record unreadable"
                    elif existing is not None and existing.get("state") == RECLAIM_REQUESTED \
                            and str(existing.get("requested_by") or "") != str(island):
                        skipped[node.name] = f"reclaim requested by island {existing.get('requested_by')}"
                    else:
                        preemptible[node.name] = info
            else:
                idle.append(node)
    return SpareCandidates(candidates=candidates, idle=idle, preemptible=preemptible,
                           group=group, skipped=skipped, multi=multi, keep=keep)


def spare_candidates(spares: IslandSpares, island: str, current: Sequence[Node], lost: Iterable[int], *,
                     chosen: Sequence[Node] = ()) -> tuple[list[Node], str | None, dict[str, str], bool, list[Node]]:
    """``(candidates, group, skipped, multi, keep)`` of a pick for the ``lost`` ranks of ``current``:
    the pool's nodes that are neither the island's other nodes nor ``chosen`` (spares picked
    for other lost ranks), in the island's fabric group (a multi-node island never takes a
    node of the reserved group ``unavailable``). ``skipped``: node name -> why it is out:
    another fabric group (not a candidate), or quarantined (in this run or, with a
    ``lease_store``, any run), held by another island of the run, leased by another run or
    currently serving as a Tier-2 preemptible spare (use :func:`tiered_spare_candidates` to
    inspect Tier 1 idle and Tier 2 preemptible spares separately). ``keep``: the island's
    nodes that stay (``required``). No SSH."""
    tiered = tiered_spare_candidates(spares, island, current, lost, chosen=chosen)
    skipped = dict(tiered.skipped)
    for name, info in tiered.preemptible.items():
        skipped[name] = f"leased by run {info.holder} (preemptible spare)"
    return tiered.candidates, tiered.group, skipped, tiered.multi, tiered.keep


def _place(spares: IslandSpares, candidates: Sequence[Node], keep: Sequence[Node],
           excluded: Mapping[str, str]) -> tuple[Node | None, str]:
    """The spare ``fabric_groups.pick_placement`` adds to the island's nodes that stay
    (``required``: the island is never moved to other nodes); ``excluded``: name -> why
    (quarantined, held, leased, unhealthy, checked before)."""
    names = {n.name for n in candidates}
    return _pick_placement(candidates, len(keep) + 1, required=keep, inventory=spares.pool,
                           excluded={k: v for k, v in excluded.items() if k in names})


def check_candidates(spares: IslandSpares, island: str, current: Sequence[Node], lost: Iterable[int], *,
                     ops: Any, need: int = 1, known: Iterable[str] = ()) -> dict[str, tuple[bool, str]]:
    """The health checks of a pick, run before it (outside ``SshIslandOps``' lock: each is
    an SSH call): Tier 1 (idle) candidates in ``fabric_groups.pick_placement`` order, except
    ``known`` (checked before), until ``need`` pass. Tier 2 (preemptible rollout spares) are
    checked only after reclaim handoff and GPU idle verification. Node name -> ``(ok, why)``
    (:func:`node_check`). A healthy candidate's open owed stops (:func:`close_owed_elsewhere`)
    run here too; one whose stop fails is not a candidate this round (``why`` says so)."""
    candidates, _group, skipped, multi, keep = spare_candidates(spares, island, current, lost)
    checked: dict[str, tuple[bool, str]] = {}
    out = {**skipped, **{k: "health checked before" for k in known}}
    passed = 0
    while passed < need:
        node, _why = _place(spares, candidates, keep, {**out, **{k: why for k, (_ok, why) in checked.items()}})
        if node is None:
            break
        ok, why = node_check(node, ops, multi=multi, env=spares.job_env)
        if ok:  # the stops it owes from a release elsewhere, before any island starts on it
            ok, owed_why = close_owed_elsewhere(spares, node, ops)
            why = why if ok else owed_why
        checked[node.name] = (ok, why)
        passed += bool(ok)
    return checked


def pick_spare(spares: IslandSpares, island: str, current: Sequence[Node], lost: Iterable[int], *,
               ops: Any = None, chosen: Sequence[Node] = (),
               health: Mapping[str, tuple[bool, str]] | None = None,
               exclude: Mapping[str, str] | None = None) -> Pick:
    """A spare for one of the ``lost`` ranks of ``current`` with two-tier priority:

    1. **Tier 1 (idle ``trainer-spare``)** in the same fabric group: health checked, claimed,
       and cross-run lease acquired before returning ``Pick(node, ..., preemptible=False)``.
       If any Tier-1 candidate still lacks a health verdict (``unchecked``), return early so
       the caller checks every idle spare before ever interrupting a Tier-2 rollout spare.
    2. **Tier 2 (same-run ``preemptible_spare``)** in the same fabric group: tried only after
       all Tier-1 spares are exhausted or unavailable. Atomically creates
       ``fleet/nodes/<name>/reclaim.json`` (``If-None-Match`` / exclusive store create) and
       takes the node's island claim, then returns ``Pick(node, ..., preemptible=True,
       lease_info=..., reclaim=...)`` for the caller to complete handoff, GPU idle check,
       lease takeover, and post-reclaim ``node_check`` outside the ops lock.

    Cross-run leases and non-preemptible leases are never eligible."""
    tiered = tiered_spare_candidates(spares, island, current, lost, chosen=chosen)
    candidates, group, multi, keep = tiered.candidates, tiered.group, tiered.multi, tiered.keep
    base_skipped = dict(tiered.skipped)
    for name, why in (exclude or {}).items():
        base_skipped.setdefault(str(name), str(why))

    # Tier 1: idle spares strictly first (Tier-2 nodes excluded during Tier-1 placement)
    tier1_excluded = dict(base_skipped)
    for name, info in tiered.preemptible.items():
        tier1_excluded.setdefault(name, f"leased by run {info.holder} (preemptible spare)")
    unchecked: list[str] = []
    tier1_placement = ""
    while True:
        node, why = _place(spares, candidates, keep, tier1_excluded)
        if node is None:
            tier1_placement = why
            break
        tier1_excluded[node.name] = "tried"
        verdict = node_check(node, ops, multi=multi, env=spares.job_env) if health is None else health.get(node.name)
        if verdict is None:
            unchecked.append(node.name)
            tier1_excluded[node.name] = "health not checked yet"
            continue
        healthy, why = verdict
        if not healthy:
            tier1_excluded[node.name] = why
            base_skipped[node.name] = why
            continue
        try:
            held = spares.records.claim(node.name, island)
        except SpareError as error:
            reason = f"not claimed: {error}"
            tier1_excluded[node.name] = reason
            base_skipped[node.name] = reason
            continue
        if held is not None:
            reason = f"held by island {held}"
            tier1_excluded[node.name] = reason
            base_skipped[node.name] = reason
            continue
        if spares.leases is not None:
            try:
                lease = spares.leases.acquire(node)
            except Exception as error:  # noqa: BLE001 - its claim given back, the next candidate tried
                spares.records.unclaim(node.name, island)
                reason = f"lease not taken ({type(error).__name__}: {error})"[:300]
                tier1_excluded[node.name] = reason
                base_skipped[node.name] = reason
                continue
            if not getattr(lease, "ok", False) or getattr(lease, "blocked", False):
                spares.records.unclaim(node.name, island)
                reason = (f"lease of run {getattr(lease, 'previous', None) or 'unknown'} not taken over "
                          "(its run may still run there)" if getattr(lease, "blocked", False)
                          else f"leased by run {getattr(lease, 'holder', None) or 'unknown'}")
                tier1_excluded[node.name] = reason
                base_skipped[node.name] = reason
                continue
        tier1_excluded.pop(node.name, None)
        with spares.owed_lock:  # picked again: a loss of its new incarnation owes its stop again
            spares.stopped -= {k for k in spares.stopped if k[0] == node.name}
        return Pick(node, group, tier1_excluded)

    # Unchecked Tier-1 spares must be health-checked before considering Tier-2 preemption
    if unchecked or not tiered.preemptible:
        return Pick(None, group, tier1_excluded, tuple(unchecked), placement=tier1_placement)

    # Tier 2: same-run preemptible spares (only after Tier 1 is completely exhausted)
    tier2_excluded = dict(base_skipped)
    for node in candidates:
        if node.name not in tiered.preemptible:
            tier2_excluded.setdefault(node.name, tier1_excluded.get(node.name, "not preemptible"))
    tier2_placement = ""
    while True:
        node, why = _place(spares, candidates, keep, tier2_excluded)
        if node is None:
            tier2_placement = why
            break
        info = tiered.preemptible[node.name]
        tier2_excluded[node.name] = "tried"
        try:
            won, reclaim_doc = spares.records.request_reclaim(
                node.name, island=island, engine_id=info.engine_id, lease_holder=info.holder,
                mode=spares.reclaim_mode, drain_timeout_s=spares.drain_timeout_s,
                reclaim_timeout_s=spares.reclaim_timeout_s,
            )
        except SpareError as error:
            tier2_excluded[node.name] = f"reclaim not requested: {error}"
            continue
        if not won:
            other = (reclaim_doc or {}).get("requested_by") or "another island"
            tier2_excluded[node.name] = f"reclaim requested by island {other}"
            continue
        try:
            held = spares.records.claim(node.name, island)
        except SpareError as error:
            spares.records.advance_reclaim(node.name, RECLAIM_CANCELLED, requested_by=island,
                                           by=island, reason=f"claim failed: {error}")
            spares.records.clear_reclaim(node.name, island=island)
            tier2_excluded[node.name] = f"not claimed: {error}"
            continue
        if held is not None:
            spares.records.advance_reclaim(node.name, RECLAIM_CANCELLED, requested_by=island,
                                           by=island, reason=f"held by island {held}")
            spares.records.clear_reclaim(node.name, island=island)
            tier2_excluded[node.name] = f"held by island {held}"
            continue
        tier2_excluded.pop(node.name, None)
        with spares.owed_lock:
            spares.stopped -= {k for k in spares.stopped if k[0] == node.name}
        return Pick(node, group, tier2_excluded, preemptible=True, lease_info=info, reclaim=reclaim_doc)

    return Pick(None, group, tier2_excluded, placement=tier2_placement or tier1_placement)


_OWED_LOCKS: dict[tuple[str, str], threading.Lock] = {}  # (run, node): one owed stop at a time
_OWED_LOCKS_GUARD = threading.Lock()


def _owed_lock(run_id: str, node: str) -> threading.Lock:
    with _OWED_LOCKS_GUARD:
        return _OWED_LOCKS.setdefault((str(run_id), str(node)), threading.Lock())


def close_owed_elsewhere(spares: IslandSpares, node: Node, ops: Any) -> tuple[bool, str]:
    """A candidate with no quarantine record (a release-node elsewhere, a ``--force`` over a
    broken record, or a run store kept in memory) and open owed ledger rows of this run: the
    stops they name run on it now (SSH; no ops lock), and each row closes (``released
    elsewhere``) only once its stop went through, so the node is billed once and nothing of
    the old incarnation runs when an island starts there. One stop per node at a time (two
    islands' checks of one candidate stop it once). ``(ok, why)``: ok when no row is left open."""
    from . import ssh_trainer_ledger  # noqa: PLC0415

    failed: list[str] = []

    def stopped(row: Any) -> bool:
        ok, action, _ = ssh_trainer_ledger.cleanup_release(row, ssh=ops)
        if not ok:
            failed.append(f"{row.id}: {action}")
            spares.records.log(f"[launcher] node {node.name}: {action}; its owed ledger row {row.id} stays open")
        return ok

    run_id = spares.records.run_id
    try:
        with _owed_lock(run_id, node.name):
            closed = ssh_trainer_ledger.release_owed_elsewhere(run_id=run_id, node=node.name, stop=stopped,
                                                               strict=True)
    except ssh_trainer_ledger.LedgerUnread as error:  # its owed rows not known: owed, not a candidate now
        return False, f"the ledger could not be read ({error})"[:300]
    except Exception as error:  # noqa: BLE001 - not known whether it still runs: not a candidate now
        return False, f"its owed stops not run ({type(error).__name__}: {error})"[:300]
    if closed:
        spares.records.log(f"[launcher] node {node.name} is picked again with no quarantine record: its owed "
                           f"stop(s) went through and ledger row(s) {closed} are closed (released elsewhere)")
    if failed:
        return False, ("an owed stop of an earlier incarnation failed there (" + "; ".join(failed) + ")")[:300]
    return True, "no owed stop left"


def unpick(spares: IslandSpares, island: str, node: Node) -> None:
    """Give a pick back (its start failed): its reclaim record (if requested by this island),
    its claim and its trainer lease."""
    try:
        spares.records.clear_reclaim(node.name, island=island)
    except Exception:  # noqa: BLE001 - best effort cleanup on rollback
        pass
    spares.records.unclaim(node.name, island)
    if spares.leases is not None:
        try:
            spares.leases.release(node)
        except Exception:  # noqa: BLE001 - the lease runs out on its own
            pass


def owed_stop(run_id: str, island: str, incarnation: int, rank: int, docker: bool) -> dict[str, Any]:
    """The stop a lost node still owes for incarnation ``incarnation`` (run by release_node)."""
    from .ssh_trainer_island import container_name  # noqa: PLC0415

    return {"run_id": run_id, "island": island, "incarnation": int(incarnation), "rank": int(rank),
            "container": container_name(run_id, island, incarnation, rank) if docker else None}

