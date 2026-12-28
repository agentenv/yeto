"""Task dispenser over a shared object store (no syncer, no TCP).

The syncer's dispenser (:mod:`.task_dispense`) needs one TCP endpoint every
sampler reaches. Sampler islands that share nothing but the run's object store
(e.g. NC A-card samplers on separate accounts writing one R2 bucket) take their
tasks from this ledger instead. :class:`StoreDispensedPrompts` is a drop-in for
``DispensedPrompts`` (``__call__``, ``written``, ``cursor``, ``close``).

Slots. The ledger hands out *slots* ``0 .. N-1`` of one global sequence, fixed
by the plan: slot ``i`` is dispenser position ``slot_position(i)`` and so row
``PositionMap.row(position)`` (pass 0 in data order, later passes reshuffled by
``seed``). With one stream a slot is its position. With ``--data-mix`` weights or
task-label streams (``mix`` / ``by_label``) the sequence interleaves the streams
by their weights with the syncer's earliest-deadline rule
(``syncer/src/dispense.rs`` ``pick_fresh``), so the mix holds over the whole run
whichever sampler takes a slot; a sampler with ``labels`` takes only the slots
of its labels (others take the rest).

The only atomic primitive is an exclusive create (S3 ``PutObject`` with
``If-None-Match: *``, measured on R2: 412 ``PreconditionFailed`` for every
loser, one winner per key under 32-way races; ``O_EXCL`` on a local directory).
A store without it (a FUSE bucket mount, an S3 endpoint answering
``NotImplemented``) is refused. Ledger keys under ``<namespace>/``::

    plan.json                  rows, fingerprint, seed, passes, streams, max_redo, lease_s (the first
                               sampler's, for reference), holdout sha
    claims/<i>/<a>             attempt a of slot i (one winner per attempt; holder, incarnation,
                               lease_s: the holder's lease of that slot)
    beats/<i>/<a>              the holder's lease renewal (rewritten; its time is the server's)
    fail/<i>/<a>.<kind>        why attempt a ended without a trained group (infra / expired / release)
    done/<i>.<kind>            the slot is settled (trained / exhausted / dropped)
    drain/<holder>             scale down (the NC pool): {"drain": true, "seq"}: that sampler
                               claims no new task; {"drain": false}: it claims again
    drained/<holder>           its answer: {"seq"} once it holds no claim under that request
    retired/<holder>/<inc>     the controller retired this sampler process (:func:`retire`)

Rules:

* a claim is alive while ``time(beat or claim) + lease > server now``; both
  times come from the store (object ``LastModified`` and the listing's ``Date``
  header), never from a host clock. The holder rewrites its beat every
  ``lease / 3`` from its own thread, so a trial running for hours stays alive (a
  row's ``metadata.dispense_lease_s`` overrides the lease for that task);
* the lease is a runtime setting, not part of the plan: each sampler uses the
  ``lease_s`` of its own spec (``plan.json`` keeps the first sampler's value for
  reference only; a sampler whose lease differs says so, ``rl_dispense_lease``),
  so a restart with a new ``lease_s`` takes effect. The lease does not limit how
  long a trial runs; it only sets how long a dead sampler's tasks wait before
  another sampler takes them. The holder records its lease of the slot in the
  claim body, and a scanner ends an attempt ``expired`` only when both its own
  lease and the holder's recorded one have run out: a live holder renewing every
  ``its lease / 3`` is never expired by a sampler with a shorter lease, and a
  scanner with a longer lease only waits longer. The body is read only for a
  claim past the scanner's own lease. A claim body without ``lease_s`` (older
  code), or one that does not read, is judged with the plan's lease (the lease
  older code renews by). Samplers of older code judge every claim by the plan's
  lease: while one still runs, raise ``lease_s`` above the plan's only on all
  samplers at once;
* an attempt ends ``infra`` (the group could not be written whole because its
  trials failed on infrastructure), ``expired`` (its holder stopped renewing:
  the sampler died) or ``release`` (fenced, restarted, closing, unwritten: not
  the task's fault; a group lost only to an unreachable sandbox gateway is a
  ``release`` too, reason ``gateway_unreachable``, and that sampler claims the slot
  again only after a backoff). ``infra`` and ``expired`` count toward ``max_redo``;
  past it the slot is settled ``exhausted``. A group the policy got wrong (reward 0) is a
  written group: ``trained``, never dispensed again;
* the next attempt is an exclusive create of ``claims/<i>/<a+1>``; the old holder
  sees it (:meth:`StoreDispensedPrompts.still_holds`) and neither renews nor
  writes the group;
* fencing (``yeto.rl.engine.incarnation_lease``; the NC pool's ``fence_shard``
  / ``fence_incarnation``): a sampler that lost its shard (another owner in the
  shard's ownership records, or in its incarnation lease) is fenced. It stops
  renewing and writes no group (its own ``fenced`` check). Its claims go back at
  once, without waiting for the lease to run out: the pool's fence retires it
  (next rule), and a restarted sampler (same id, new incarnation) first settles
  ``trained`` the slots its earlier incarnations wrote to the buffer, then
  releases the rest of their claims. A plan of version 2 (a run started by older
  code) keeps the older rule as well: any scanning sampler that sees a live
  claim whose holder's lease *record* names another incarnation releases it
  (``release``, reason ``fenced``). From plan version 3 on nothing in the ledger
  reads the lease record: it is written for observation only;
* retire (:func:`retire`, the controller's scale-down / evict): a marker
  ``retired/<holder>/<incarnation>`` plus an immediate ``release`` (reason
  ``retired``) of every open claim of that process. The marker is written
  before the claims are listed, and a claim pass that won checks the marker
  (``StoreLedger.retired_now``), so a claim taken while ``retire`` ran is
  released by one or the other. The retired process sees
  the marker in its next listing and takes nothing more (fenced); its
  in-flight groups are refused by :meth:`StoreDispensedPrompts.still_holds`;
  any scanning sampler releases a claim of a retired process it still finds;
* hold-out: every row's task id is checked against the hold-out ids before the
  first claim (a leak refuses the sampler), and the plan records the list's
  digest so every sampler runs with the same one;
* drain (a scale down that keeps the trials in flight): a sampler whose
  ``drain/<holder>`` request is on claims nothing more; its claims in flight
  finish and are written as usual, and once it holds none it writes
  ``drained/<holder>`` with the request's ``seq`` (the pool then fences and
  releases it, so nothing is lost and nothing is given out twice). The request
  key shows up in the scan's listing: no extra request while none is set;
* request budget: at most one scan per ``scan_s`` while nothing could be claimed
  (backing off to ``max_scan_s``). A settled slot never changes again, so a scan
  lists only the slots it has not seen settled (:meth:`StoreLedger.scan`): four
  short range listings (``done/``, ``beats/``, ``claims/``, ``fail/`` from the
  oldest unsettled slot on) plus ``retired/`` and one read of its drain request,
  whatever the size of the ledger; a process's first scan lists ``done/`` whole.
  A lease renewal is one write per held slot; whether another sampler took the
  slot over is read from the scans, and checked by the renewal itself only every
  :data:`SUPERSEDED_CHECK_EVERY`-th time (three existence checks). A beat on a
  superseded attempt changes nothing: only the latest attempt's beat counts, and
  the group write is gated by :meth:`StoreDispensedPrompts.still_holds`.
* a failed read is no verdict: a scan whose listing (or a read on its way)
  fails claims nothing and is repeated at the next scan time
  (``rl_dispense_scan_failed``), the claims in flight stay; a renewal that cannot
  read whether its attempt was superseded still writes its beat; the check
  before a group write that cannot be read answers "unknown"
  (:meth:`StoreDispensedPrompts.hold_verdict`: the group is neither written nor
  released, the sampler asks again). Only a failed write ends a round.

Shared ledger (a fleet of trainer islands). The ledger lives under ``namespace``
of the sampler's own store unless the spec names another one
(:func:`spec_dispense_store`: ``dispense_store``, or ``prompts.dispense.store``).
Pools whose samplers write different stores (each island's ``<store>/trainer<k>``)
and name one ``dispense_store`` (``<store>/fleet/dispense``,
:func:`fleet_dispense_store`) share one slot sequence: every slot is claimed by one
sampler of the whole fleet, so a prompt is given out once per pass whichever island
takes it. Nothing in the ledger is per pool: the holder is the sampler id (its
shard, unique across the fleet since every pool's ``shard_base`` is), and every
sampler checks the one ``plan.json`` (rows, fingerprint, seed, passes, streams,
hold-out), so the pools sharing a ledger need the same prompt file and dispense
settings (a sampler of another file is refused: ``DispenseMismatch``). Only the
ledger moves: the sampler's buffer shard, its releases, its incarnation lease and
the sandbox readiness manifest stay in its own store, so a restarted sampler
recovers from its own shard (:meth:`StoreDispensedPrompts.recover`) and a pool
retires a replaced sampler in the shared ledger (:func:`retire`): its unconfirmed
slots go to any sampler of the fleet, its trained ones stay settled. Pools
without ``dispense_store`` keep a ledger each in their own store (one per island).

This is the reference implementation of the WorkContract
(:mod:`yeto.rl.engine.work_contract`; conformance cases in
``tests/fixtures/work_contract_cases.json``).

Everything is in the store: a restarted sampler resumes from it, nothing is
given out twice and nothing is lost. ``python -m yeto.rl.engine.store_dispense
status`` prints the per-task table (``--json`` / ``--log`` for the dashboard).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yeto.exact_argparse import ExactArgumentParser
from .object_store import DirectoryObjectStore, ObjectStoreError, is_fatal_store_error
from .task_dispense import (
    DISPENSE_POSITION_KEY,
    DispenseEnded,
    DispenseError,
    DispenseFencedEnd,
    DispenseMismatch,
    PositionMap,
    StreamTable,
    file_fingerprint,
)

logger = logging.getLogger(__name__)

# 3: fenced claims are freed by the retire marker and the new incarnation's recover,
# not by reading the lease record; the samplers write shard ownership records
# (sample_buffer). A sampler of older code refuses a plan of version 3
# (DispenseMismatch at open); this code continues a plan of version 2 under its rules.
PLAN_VERSION = 3
LEGACY_PLAN_VERSIONS = (2,)
BACKEND = "store"
DEFAULT_NAMESPACE = "task-dispense"
DEFAULT_LEASE_S = 900.0
# A lease above this gets a warning (dry run, sampler start): it holds a dead sampler's
# tasks that long and buys nothing, a trial of any length is renewed every lease / 3.
LEASE_WARN_S = 1800.0
DEFAULT_MAX_REDO = 2
DEFAULT_SCAN_S = 30.0
DEFAULT_MAX_SCAN_S = 120.0
#: Every key :meth:`StoreDispensedPrompts.open` and the pool read of a store
#: dispenser config (``prompts.dispense`` with ``backend: store``).
STORE_CONFIG_KEYS = frozenset({
    "swe_additions",
    "backend", "namespace", "store", "seed", "passes", "lease_s", "max_redo", "holdout", "holdout_ids",
    "require_holdout", "mix", "by_label", "labels", "scan_s", "max_scan_s", "full_scan"})


#: Sampler spec key: the store the ledger lives in when it is not the sampler's own
#: (module doc, shared ledger). Only the ledger moves there.
DISPENSE_STORE_KEY = "dispense_store"
#: A fleet's shared ledger, relative to the run's store (:func:`fleet_dispense_store`).
FLEET_DISPENSE_DIR = "fleet/dispense"


def fleet_dispense_store(store: str) -> str:
    """The shared ledger store of a fleet whose run store is ``store``:
    ``<store>/fleet/dispense`` (a path or a ``scheme://`` URI)."""
    return f"{str(store).rstrip('/')}/{FLEET_DISPENSE_DIR}"


def _same_store(a: str, b: str) -> bool:
    def norm(uri: str) -> str:
        uri = str(uri).strip().rstrip("/")
        return "s3://" + uri[len("r2://"):] if uri.startswith("r2://") else uri

    return norm(a) == norm(b)


def spec_dispense_store(spec: Mapping[str, Any]) -> str | None:
    """The store of the ledger a sampler spec names when it is not the sampler's own:
    ``prompts.dispense.store``, else the spec's ``dispense_store``; None: the sampler's
    own store (``buffer_root`` / ``store``). Both set to different stores, or a
    ``dispense_store`` that is not a non-empty string, is refused (DispenseError)."""
    prompts = spec.get("prompts")
    dispense = prompts.get("dispense") if isinstance(prompts, Mapping) else None
    named = dispense.get("store") if isinstance(dispense, Mapping) else None
    shared = spec.get(DISPENSE_STORE_KEY)
    if shared is not None and (not isinstance(shared, str) or not shared.strip()):
        raise DispenseError(f"{DISPENSE_STORE_KEY} must be a store path or URI (got {shared!r})")
    if named and shared and not _same_store(str(named), shared):
        raise DispenseError(f"{DISPENSE_STORE_KEY} {shared!r} and prompts.dispense.store {named!r} name two "
                            "ledgers: set one")
    if named:
        return str(named)
    return shared.strip() if shared else None


def check_store_config(config: Any) -> None:
    """Refuse a store dispenser config that is not an object or has an unknown key
    (a misspelled ``holdout_ids`` would otherwise train on the hold-out, a
    misspelled ``namespace`` share the default ledger with another run)."""
    if not isinstance(config, Mapping):
        raise DispenseError(f"prompts.dispense must be an object, not {type(config).__name__}")
    unknown = set(config) - STORE_CONFIG_KEYS
    if "swe_additions" in config:
        path = config["swe_additions"]
        if not isinstance(path, str) or not os.path.isabs(path):
            raise DispenseError("swe_additions must be an absolute path to a shared SWE harness plan")
        if any(config.get(k) for k in ("mix", "by_label", "labels")):
            raise DispenseError("swe_additions requires a single unlabelled stream")
    if unknown:
        raise DispenseError(f"prompts.dispense (backend store): unknown keys {sorted(unknown)} "
                            f"(known: {sorted(STORE_CONFIG_KEYS)})")
    passes = config.get("passes")
    if passes is not None and (isinstance(passes, bool) or not isinstance(passes, int) or passes < 1):
        # open() read 0 as 1 pass and 2.5 as 2; -1 was refused only on the node
        raise DispenseError(f"prompts.dispense (backend store): passes must be a whole number >= 1 "
                            f"or null (got {passes!r})")
    lease = config.get("lease_s")
    if lease is not None and (isinstance(lease, bool) or not isinstance(lease, (int, float)) or not lease > 0):
        raise DispenseError(f"prompts.dispense (backend store): lease_s must be a number of seconds > 0 "
                            f"(got {lease!r})")


def lease_warning(lease_s: Any) -> str | None:
    """The warning for a store dispenser ``lease_s`` above :data:`LEASE_WARN_S`
    (None: no warning)."""
    try:
        lease = float(lease_s if lease_s is not None else DEFAULT_LEASE_S)
    except (TypeError, ValueError):
        return None
    if lease <= LEASE_WARN_S:
        return None
    return (f"prompts.dispense.lease_s is {lease:g} s: the lease does not limit how long a trial runs "
            f"(the holder renews it every lease/3 = {lease / 3:g} s); it only sets how long the tasks of a "
            f"sampler that died wait before another sampler takes them. Keep the default {DEFAULT_LEASE_S:g} s")


CLAIM_STAGGER_SLOTS = 64  # a contended claim spreads over this many next candidates
# A scan lists two unsettled slots in one range when at most this many settled slots
# lie between them: reading past them (about 3 keys a slot, 1000 keys a request) costs
# less than the four requests of a range of its own.
SCAN_MERGE_SLOTS = 1024
SCAN_DIRS = ("beats", "claims", "fail")  # listed per range after done/ (TaskState's other fields)
FULL_SCAN_ENV = "YETO_RL_DISPENSE_FULL_SCAN"  # 1: every scan lists the whole namespace (as before)
SUPERSEDED_CHECK_EVERY = 3  # lease renewals per superseded check of a held slot (about one per lease)
LEASE_KEY = "dispense_lease_s"  # row metadata: this task's lease
ATTEMPT_KEY = "dispense_attempt"  # item metadata: the attempt this sampler holds
COUNTED = ("infra", "expired")  # attempt endings that count toward max_redo
# the release reason of a group lost only to an unreachable sandbox gateway
# (agentic_round.GATEWAY_UNREACHABLE): not counted, held from this sampler's claims a while
UNREACHABLE_REASON = "gateway_unreachable"
UNREACHABLE_BACKOFF_S = 30.0  # doubled per release of the same slot in a row, at most the max
UNREACHABLE_BACKOFF_MAX_S = 300.0


def unreachable_backoff(streak: int) -> float:
    """Seconds this sampler holds a slot after its ``streak``-th release in a row for an
    unreachable gateway: 30, 60, 120, 240, then 300 s."""
    return min(UNREACHABLE_BACKOFF_MAX_S, UNREACHABLE_BACKOFF_S * 2 ** max(0, int(streak) - 1))
FAIL_KINDS = ("infra", "expired", "release")
DONE_KINDS = ("trained", "exhausted", "dropped")

# events on the sampler's tape (the dashboard reads them; docs in the report)
CLAIM_EVENT = "rl_dispense_claim"
SETTLE_EVENT = "rl_dispense_settle"
REQUEUE_EVENT = "rl_dispense_requeue"
EXPIRED_EVENT = "rl_dispense_expired"
LOST_EVENT = "rl_dispense_lost"
RELEASE_EVENT = "rl_dispense_release"
RECOVER_EVENT = "rl_dispense_recover"
SCAN_FAILED_EVENT = "rl_dispense_scan_failed"  # a scan the store did not answer (and the scan after: recovered)
DRAIN_EVENT = "rl_dispense_drain"
# the sandbox gate passes no task: why, by reason (sandbox.gate.GatewayView.pending_reason);
# once when it starts or its reasons change, again every NO_READY_REPEAT_S, and "cleared"
NO_READY_EVENT = "rl_dispense_no_ready_tasks"
NO_READY_REPEAT_S = 600.0
NO_READY_EXAMPLES = 3
LEASE_EVENT = "rl_dispense_lease"  # at start: this sampler's lease (and the plan's when it differs)
DRAIN_DIR, DRAINED_DIR = "drain", "drained"


def drain_key(namespace: str, holder: str) -> str:
    return f"{namespace.strip('/')}/{DRAIN_DIR}/{holder}"


def drained_key(namespace: str, holder: str) -> str:
    return f"{namespace.strip('/')}/{DRAINED_DIR}/{holder}"


def request_drain(objects: Any, namespace: str, holder: str, *, on: bool = True, seq: str | None = None) -> str:
    """Ask sampler ``holder`` to claim no new task (``on``) or to claim again; returns
    the request's ``seq`` (its ``drained`` answer names it)."""
    seq = str(seq if seq is not None else f"{time.time():.6f}")
    objects.write(drain_key(namespace, holder), json.dumps({"drain": bool(on), "seq": seq}).encode())
    return seq


def drain_answered(objects: Any, namespace: str, holder: str, seq: str) -> bool:
    """Sampler ``holder`` holds no claim under drain request ``seq``."""
    data = objects.read(drained_key(namespace, holder))
    try:
        return bool(data) and str(json.loads(data).get("seq")) == str(seq)
    except ValueError:
        return False


# ------------------------------------------------------------------ objects


# Kept for callers of the original local ledger API.
DirObjects = DirectoryObjectStore


def ledger_objects(store: Any) -> Any:
    """The object API of a store: its ``objects`` (an object store with an
    exclusive create), a bare object API, or a local directory. A bucket mount
    has no atomic exclusive create and is refused."""
    from yeto.cloud.weka_store import check_weka_mount, head_objects

    from .resume import BucketMountStore

    if isinstance(store, str) and store.startswith("weka://"):
        try:
            return head_objects(store)
        except ObjectStoreError as error:
            raise DispenseError(str(error)) from error
    objects = getattr(store, "objects", None)
    # S3Store subclasses BucketMountStore but supplies a separate native API.
    if isinstance(store, BucketMountStore) and (objects is None or type(store) is BucketMountStore):
        raise DispenseError("the store dispenser needs atomic exclusive create, unavailable on a bucket mount")
    backend = store if objects is None else objects
    if objects is None and not callable(getattr(store, "create", None)):
        root = store if isinstance(store, (str, os.PathLike)) else getattr(store, "root", None)
        if root is not None:
            backend = DirectoryObjectStore(root)
    if isinstance(backend, DirectoryObjectStore):
        try:
            check_weka_mount(backend.root, verify_mount=False)
        except ObjectStoreError as error:
            raise DispenseError(str(error)) from error
    if not callable(getattr(backend, "list_meta", None)) or not callable(getattr(backend, "create", None)):
        raise DispenseError(f"{type(backend).__name__} has no exclusive create / timed listing")
    return backend


# -------------------------------------------------------------------- slots


def interleave(counts: Sequence[int], weights: Sequence[int]) -> list[int]:
    """The stream of each slot: ``sum(counts)`` slots, stream ``s`` taking
    ``counts[s]`` of them in the order of the syncer's ``pick_fresh``
    (Tijdeman's earliest deadline over the weights; the stream furthest behind
    when none is due; exhausted streams skipped)."""
    n_streams = len(counts)
    if n_streams == 1:
        return [0] * int(counts[0])
    total = sum(int(w) for w in weights)
    m = 2 * (n_streams - 1)
    given = [0] * n_streams
    out: list[int] = []
    for n in range(1, sum(counts) + 1):
        due: tuple[int, int] | None = None
        behind: tuple[int, int] | None = None
        for s in range(n_streams):
            if given[s] >= counts[s]:
                continue
            deficit = weights[s] * n - given[s] * total
            if m * deficit >= total:
                a = m * (given[s] + 1) - 1
                if due is None or a * weights[due[0]] < due[1] * weights[s]:
                    due = (s, a)
            if behind is None or deficit > behind[1]:
                behind = (s, deficit)
        s = (due or behind)[0]  # type: ignore[index]
        given[s] += 1
        out.append(s)
    return out


class SlotMap:
    """Slot -> dispenser position -> row (module doc)."""

    def __init__(self, rows: int, *, seed: int, passes: int, table: StreamTable | None = None) -> None:
        from .task_dispense import position_of  # noqa: PLC0415

        self.passes = int(passes)
        self.table = table
        self.positions = PositionMap(rows, seed=seed) if table is None else PositionMap(seed=seed, table=table)
        self.extra_rows = 0
        if table is None:
            self._slots: list[int] | None = None
            self.size = int(rows) * self.passes
        else:
            counts = [len(s.rows) * self.passes for s in table.streams]
            order = interleave(counts, [s.weight for s in table.streams])
            seen = [0] * len(counts)
            self._slots = []
            for s in order:
                self._slots.append(position_of(s, seen[s]))
                seen[s] += 1
            self.size = len(self._slots)

    @property
    def rows(self) -> int:
        """The rows of the prompt file (``PositionMap.rows``: what a backend port that
        maps a slot to its row checks its own rows against)."""
        return int(self.positions.rows)

    def position(self, slot: int) -> int:
        return int(slot) if self._slots is None else self._slots[int(slot)]

    def row(self, slot: int) -> int:
        if self.size <= slot < self.size + self.extra_rows:
            return self.rows + slot - self.size
        return self.positions.row(self.position(slot))

    def stream(self, slot: int) -> int:
        return self.positions.stream(self.position(slot))

    def decl(self) -> list[list[Any]] | None:
        return None if self.table is None else [list(d) for d in self.table.decl()]


# -------------------------------------------------------------------- state


def _pkey(slot: int) -> str:
    return f"{int(slot):012d}"


def _akey(attempt: int) -> str:
    return f"{int(attempt):04d}"


@dataclass
class TaskState:
    """What the ledger says about one slot."""

    slot: int
    claims: dict[int, float] = field(default_factory=dict)  # attempt -> claim time (server)
    beats: dict[int, float] = field(default_factory=dict)  # attempt -> latest beat time (server)
    fails: dict[int, str] = field(default_factory=dict)  # attempt -> kind (from the key suffix)
    done: str | None = None  # kind

    @property
    def latest(self) -> int | None:
        return max(self.claims) if self.claims else None

    def counted(self) -> int:
        return sum(1 for kind in self.fails.values() if kind in COUNTED)

    def last_seen(self, attempt: int) -> float:
        return max(self.beats.get(attempt, 0.0), self.claims.get(attempt, 0.0))

    def open_attempt(self) -> int | None:
        """The latest attempt when it has not ended and the slot is not settled."""
        a = self.latest
        return None if a is None or self.done is not None or a in self.fails else a


def _member_part(text: str) -> str:
    from urllib.parse import quote  # noqa: PLC0415

    return quote(str(text), safe="")


def parse_retired(keys: Iterable[tuple[str, float]], namespace: str) -> set[tuple[str, str]]:
    """The ``(holder, incarnation)`` pairs of the ledger's retire markers."""
    from urllib.parse import unquote  # noqa: PLC0415

    head = namespace.strip("/") + "/retired/"
    out = set()
    for key, _stamp in keys:
        if key.startswith(head):
            parts = key[len(head):].split("/")
            if len(parts) == 2:
                out.add((unquote(parts[0]), unquote(parts[1])))
    return out


def parse_ledger(keys: Iterable[tuple[str, float]], namespace: str) -> dict[int, TaskState]:
    states: dict[int, TaskState] = {}
    head = namespace.strip("/") + "/"
    for key, stamp in keys:
        if not key.startswith(head):
            continue
        parts = key[len(head):].split("/")
        try:
            if parts[0] == "done" and len(parts) == 2:
                p, kind = parts[1].split(".", 1)
                state = states.setdefault(int(p), TaskState(int(p)))
                # two settlements (a late writer): "trained" wins, the rest are kept in order
                if state.done is None or kind == "trained":
                    state.done = kind
            elif parts[0] in ("claims", "beats") and len(parts) == 3:
                state = states.setdefault(int(parts[1]), TaskState(int(parts[1])))
                attempt = int(parts[2])
                target = state.claims if parts[0] == "claims" else state.beats
                target[attempt] = max(target.get(attempt, 0.0), float(stamp))
            elif parts[0] == "fail" and len(parts) == 3:
                a, kind = parts[2].split(".", 1)
                states.setdefault(int(parts[1]), TaskState(int(parts[1]))).fails[int(a)] = kind
        except ValueError:
            continue
    return states


def lists_ranges(objects: Any) -> bool:
    """``objects.list_meta`` takes ``start_after`` / ``end`` (a range of a prefix)."""
    import inspect  # noqa: PLC0415

    try:
        params = inspect.signature(objects.list_meta).parameters
    except (TypeError, ValueError):
        return False
    return "start_after" in params and "end" in params


def scan_ranges(open_slots: Sequence[int], top: int,
                merge: int | None = None) -> list[tuple[int, int | None]]:
    """The slot ranges ``[lo, hi)`` a scan lists: every slot of ``open_slots`` (the
    slots below ``top`` not seen settled, ascending) and every slot from ``top`` on
    (``hi`` None: no upper bound). Neighbours at most ``merge`` slots apart share a
    range (``merge``: :data:`SCAN_MERGE_SLOTS`)."""
    merge = SCAN_MERGE_SLOTS if merge is None else int(merge)
    out: list[tuple[int, int | None]] = []
    lo = last = None
    for p in open_slots:
        if lo is None:
            lo = last = p
        elif p - last <= merge:
            last = p
        else:
            out.append((lo, last + 1))
            lo = last = p
    if lo is not None and top - last <= merge:
        return [*out, (lo, None)]
    if lo is not None:
        out.append((lo, last + 1))
    return [*out, (int(top), None)]


def list_slots(objects: Any, namespace: str, directory: str,
               ranges: Sequence[tuple[int, int | None]]) -> tuple[list[tuple[str, float]], float]:
    """The keys of ``<namespace>/<directory>/`` of the slots in ``ranges`` and the
    newest server time of the listings. A slot's keys start with its zero-padded
    number (``_pkey``), so a slot range is a key range."""
    head = f"{namespace.strip('/')}/{directory}/"
    keys: list[tuple[str, float]] = []
    now = 0.0
    for lo, hi in ranges:
        got, stamp = objects.list_meta(head, start_after=head + _pkey(lo) if lo > 0 else "",
                                       end="" if hi is None else head + _pkey(hi))
        keys += got
        now = max(now, float(stamp))
    return keys, now


class SettledSlots:
    """The slots a reader has seen settled. A ``done/`` key is never deleted, so
    such a slot needs no further listing. ``floor``: every slot below it is
    settled (their kinds are dropped: memory stays with the unsettled window)."""

    def __init__(self, limit: int | None = None) -> None:
        self.limit = limit
        self.floor = 0
        self.above: dict[int, str] = {}  # settled slots >= floor -> kind
        self.top = -1  # the highest settled slot

    def __contains__(self, slot: object) -> bool:
        return isinstance(slot, int) and (0 <= slot < self.floor or slot in self.above)

    def __len__(self) -> int:
        return self.floor + len(self.above)

    def add(self, slot: int, kind: str) -> None:
        if slot < self.floor or (self.limit is not None and slot >= self.limit):
            return
        self.above[slot] = kind
        self.top = max(self.top, slot)
        while self.floor in self.above:
            del self.above[self.floor]
            self.floor += 1

    def open_below_top(self) -> list[int]:
        return [p for p in range(self.floor, self.top + 1) if p not in self.above]

    def ranges(self) -> list[tuple[int, int | None]]:
        return scan_ranges(self.open_below_top(), self.top + 1)


def scan_slots(objects: Any, namespace: str, settled: SettledSlots, *,
               dirs: Sequence[str] = SCAN_DIRS) -> tuple[list[tuple[str, float]], float]:
    """The ledger keys of every slot not in ``settled`` (and of settled ones that
    share a range with them), as range listings: ``done/`` first (new settlements
    go into ``settled`` and leave the ranges), then ``dirs``. Each slot's keys are
    listed in one fixed order, ``done/`` before ``fail/`` as in a listing of the
    whole namespace."""
    ns = namespace.strip("/")
    keys, now = list_slots(objects, ns, "done", settled.ranges())
    for slot, state in parse_ledger(keys, ns).items():
        if state.done is not None:
            settled.add(slot, state.done)
    for directory in dirs:
        got, stamp = list_slots(objects, ns, directory, settled.ranges())
        keys += got
        now = max(now, stamp)
    return keys, now


# -------------------------------------------------------------------- holdout


def row_task_id(row: Mapping[str, Any], task_key: str | None = "metadata") -> str | None:
    """The task id of a data row: ``task_id``, else ``instance_id`` (Miles' name), of the
    row's task mapping, then its ``metadata``, then the row itself -- the precedence of
    :meth:`yeto.rl.agentic.AgentTask.from_mapping`, so the readiness gate and the trial
    name the same task when a row carries both."""
    task = row.get(task_key) if task_key else None
    for source in (task, row.get("metadata"), row):
        if isinstance(source, Mapping):
            for name in ("task_id", "instance_id"):
                if source.get(name):
                    return str(source[name])
    return None


def load_holdout(path: str | os.PathLike[str]) -> tuple[set[str], str]:
    """Task ids of a hold-out file (the ``tb2-holdout.json`` schema, a JSON list,
    or one id per line) and the file's SHA-256."""
    raw = Path(path).expanduser().read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {line.strip() for line in text.splitlines() if line.strip()}, digest
    if isinstance(data, Mapping):
        from yeto.rl.harness.reward_env.benchmark import holdout_ids  # noqa: PLC0415

        return set(holdout_ids(dict(data))), digest
    return {str(x) for x in data}, digest


def holdout_digest(ids: Iterable[str]) -> str:
    """The digest of an inline hold-out id list (order-free)."""
    return hashlib.sha256("\n".join(sorted({str(i) for i in ids})).encode()).hexdigest()


def check_holdout(rows: Sequence[Mapping[str, Any]], holdout: set[str], task_key: str | None) -> None:
    leaked = sorted({tid for tid in (row_task_id(r, task_key) for r in rows) if tid in holdout})
    if leaked:
        raise DispenseMismatch(f"dispense refused: {len(leaked)} hold-out task(s) in the training rows: "
                               f"{leaked[:10]}")


# -------------------------------------------------------------------- ledger


class StoreLedger:
    """One sampler process's view of the ledger (module doc)."""

    def __init__(self, objects: Any, namespace: str, *, rows: int, fingerprint: bytes, holder: str,
                 incarnation: str, seed: int = 0, passes: int = 1, lease_s: float = DEFAULT_LEASE_S,
                 max_redo: int = DEFAULT_MAX_REDO, holdout_sha256: str | None = None,
                 leases: Sequence[float | None] | None = None, slots: SlotMap | None = None,
                 lease_of_holder: Callable[[str], str | None] | None = None,
                 full_scan: bool | None = None) -> None:
        if int(passes) < 1:
            raise ValueError("passes must be >= 1")
        self.objects = objects
        self.ns = namespace.strip("/")
        self.rows, self.fingerprint = int(rows), bytes(fingerprint)
        self.holder, self.incarnation = str(holder), str(incarnation)
        self.seed, self.passes = int(seed), int(passes)
        self.lease_s, self.max_redo = float(lease_s), int(max_redo)
        # the plan's lease_s (open): the lease older code renews by, used for a claim body
        # that records none; this process renews and judges with its own ``lease_s``
        self.plan_lease_s = self.lease_s
        self.holdout_sha256 = holdout_sha256
        self.slots = slots or SlotMap(self.rows, seed=self.seed, passes=self.passes)
        self.limit = self.slots.size
        self.plan_bytes: bytes | None = None  # plan.json as open() wrote or read it
        self._leases = list(leases) if leases is not None else None
        # sampler id -> the incarnation its incarnation lease names (None: no lease)
        self.lease_of_holder = lease_of_holder
        self.plan_version = PLAN_VERSION  # the store's plan (open): a legacy one keeps its rules
        self._bodies: dict[tuple[int, int], dict[str, Any]] = {}  # claim bodies (immutable)
        self.drain_seq: str | None = None  # an open drain request for this holder (last scan)
        self.retired: set[tuple[str, str]] = set()  # retire markers seen by the latest scan
        if full_scan is None:
            full_scan = os.environ.get(FULL_SCAN_ENV, "").strip().lower() in ("1", "true", "yes", "on")
        # range listings need an object API that takes them (a test double may not)
        self.incremental = not full_scan and lists_ranges(objects)
        self.settled = SettledSlots(self.limit)  # slots the scans of this process saw settled

    def key(self, *parts: str) -> str:
        return "/".join((self.ns, *parts))

    def _row_lease(self, slot: int) -> float | None:
        if self._leases:
            value = self._leases[self.slots.row(slot)]
            if value:
                return float(value)
        return None

    def lease_of(self, slot: int) -> float:
        """This process's lease of ``slot``: the row's ``dispense_lease_s``, else its
        own ``lease_s`` (the spec's, never the plan's: module doc)."""
        row = self._row_lease(slot)
        return self.lease_s if row is None else row

    def holder_lease(self, slot: int, attempt: int) -> float:
        """The lease the holder of ``attempt`` renews by: ``lease_s`` of its claim body.
        A body without it (older code), not JSON, or a read that failed: the row's
        lease, else the plan's (the rule before claim bodies recorded a lease: a
        claim whose body does not read still expires)."""
        body: dict[str, Any] = {}
        try:
            body = self.claim_body(slot, attempt)
        except Exception as error:  # noqa: BLE001 - judged by the plan's lease (docstring)
            if is_fatal_store_error(error):
                raise
            logger.warning("store dispenser: claim %d/%d not read for its lease: %r", slot, attempt, error)
        value = body.get("lease_s")
        if not isinstance(value, bool) and isinstance(value, (int, float)) and value > 0:
            return float(value)
        row = self._row_lease(slot)
        return self.plan_lease_s if row is None else row

    def plan(self) -> dict[str, Any]:
        return {"version": PLAN_VERSION, "rows": self.rows, "fingerprint": self.fingerprint.hex(),
                "seed": self.seed, "passes": self.passes, "slots": self.slots.size, "streams": self.slots.decl(),
                "max_redo": self.max_redo, "lease_s": self.lease_s, "holdout_sha256": self.holdout_sha256}

    def _create(self, key: str, body: bytes) -> bool:
        won = self.objects.create(key, body)
        if getattr(self.objects, "conditional_writes", True) is False:
            raise DispenseError("the object store answered NotImplemented to If-None-Match: the store "
                                "dispenser needs an atomic exclusive create")
        return bool(won)

    def open(self) -> dict[str, Any]:
        """Create or check the plan (every sampler of the run agrees on it)."""
        mine = self.plan()
        body = json.dumps(mine, sort_keys=True).encode()
        if self._create(self.key("plan.json"), body):
            self.lease_of_holder = None  # a plan of this version (module doc)
            self.plan_bytes = body
            return mine
        raw = self.objects.read(self.key("plan.json"))
        self.plan_bytes = raw  # the plan never changes: StoreDispensedPrompts.plan_id reads no more
        theirs = json.loads(raw or b"{}")
        if theirs.get("version") in LEGACY_PLAN_VERSIONS:  # a run started by older code: continue it
            mine["version"] = theirs["version"]
        for name in ("version", "rows", "fingerprint", "seed", "passes", "streams", "holdout_sha256"):
            if theirs.get(name) != mine[name]:
                raise DispenseMismatch(f"dispense mismatch: {name} is {mine[name]!r} here, "
                                       f"{theirs.get(name)!r} in {self.key('plan.json')}")
        self.max_redo = int(theirs.get("max_redo", self.max_redo))
        # lease_s is not adopted (module doc): this process keeps its own; the plan's is
        # the lease of claims whose body records none (older code)
        try:
            self.plan_lease_s = float(theirs.get("lease_s", self.lease_s))
        except (TypeError, ValueError):
            self.plan_lease_s = self.lease_s
        self.plan_version = int(theirs["version"])
        if self.plan_version not in LEGACY_PLAN_VERSIONS:
            self.lease_of_holder = None  # module doc: retire markers and recover free a fenced claim
        return theirs

    def scan(self) -> tuple[dict[int, TaskState], float]:
        """``({slot: state}, server now)``. A slot this process has seen settled is
        not listed again (module doc, request budget): it is in ``self.settled``
        and, unless it shares a range with an unsettled slot, not in the states.
        :meth:`is_settled` answers for both. With ``incremental`` off (or an object
        API without range listings) the whole namespace is listed, as before."""
        mine = drain_key(self.ns, self.holder)
        if self.incremental:
            keys, now = scan_slots(self.objects, self.ns, self.settled)
            retired, stamp = self.objects.list_meta(self.key("retired") + "/")
            keys += retired
            now = max(now, float(stamp))
            raw = self.objects.read(mine)
        else:
            keys, now = self.objects.list_meta(self.ns + "/")
            keys = list(keys)
            raw = self.objects.read(mine) if any(k == mine for k, _ in keys) else None
        self.drain_seq = None
        if raw:
            try:
                body = json.loads(raw)
            except ValueError:
                body = {}
            if isinstance(body, dict) and body.get("drain"):
                self.drain_seq = str(body.get("seq"))
        self.retired = parse_retired(keys, self.ns)
        states = parse_ledger(keys, self.ns)
        for slot, state in states.items():
            if state.done is not None:
                self.settled.add(slot, state.done)
            elif slot in self.settled:  # in a listed range, settled by an earlier scan
                state.done = self.settled.above.get(slot, "trained")
        return states, now

    def is_settled(self, slot: int, states: Mapping[int, TaskState]) -> bool:
        """``slot`` is settled, by the states of a scan or by an earlier scan."""
        state = states.get(slot)
        return (state is not None and state.done is not None) or int(slot) in self.settled

    def is_retired(self) -> bool:
        """This process was retired (as of the latest scan)."""
        return (self.holder, self.incarnation) in self.retired

    def retired_now(self) -> bool:
        """This process's retire marker is in the store now (one existence check).
        Asked after a claim pass that won: :func:`retire` writes the marker before
        it lists the claims, so a claim its listing missed was taken after the
        marker and this check sees it."""
        if self.is_retired():
            return True
        return bool(self.objects.exists(self.key("retired", _member_part(self.holder),
                                                 _member_part(str(self.incarnation)))))

    def answer_drain(self, seq: str) -> None:
        self.objects.write(drained_key(self.ns, self.holder), self._body(seq=seq))

    def _body(self, **fields: Any) -> bytes:
        return json.dumps({"holder": self.holder, "incarnation": self.incarnation, **fields},
                          sort_keys=True, default=str).encode()

    def fail(self, slot: int, attempt: int, kind: str, **detail: Any) -> bool:
        assert kind in FAIL_KINDS
        return self._create(self.key("fail", _pkey(slot), f"{_akey(attempt)}.{kind}"),
                            self._body(attempt=attempt, **detail))

    def settle(self, slot: int, kind: str, **detail: Any) -> bool:
        assert kind in DONE_KINDS
        return self._create(self.key("done", f"{_pkey(slot)}.{kind}"), self._body(**detail))

    def claim(self, slot: int, attempt: int, **detail: Any) -> bool:
        lease = self.lease_of(slot)  # the other samplers judge this attempt's expiry by it (module doc)
        won = self._create(self.key("claims", _pkey(slot), _akey(attempt)),
                           self._body(attempt=attempt, lease_s=lease, **detail))
        if won:
            self._bodies[(int(slot), int(attempt))] = {"holder": self.holder, "incarnation": self.incarnation,
                                                       "lease_s": lease}
        return won

    def beat(self, slot: int, attempt: int) -> None:
        self.objects.write(self.key("beats", _pkey(slot), _akey(attempt)), self._body())

    def superseded(self, slot: int, attempt: int) -> bool:
        """A later attempt was claimed, or this attempt was ended by someone else."""
        if self.objects.exists(self.key("claims", _pkey(slot), _akey(attempt + 1))):
            return True
        return any(self.objects.exists(self.key("fail", _pkey(slot), f"{_akey(attempt)}.{kind}"))
                   for kind in ("expired", "release"))

    def claim_body(self, slot: int, attempt: int) -> dict[str, Any]:
        cached = self._bodies.get((int(slot), int(attempt)))
        if cached is not None:
            return cached
        # a body that is not a JSON object reads as {} (as status() and retire() read it):
        # no holder, so no fence verdict; the claim keeps its own slot until its lease runs out
        body = _json(self.objects, self.key("claims", _pkey(slot), _akey(attempt)))
        if body:
            self._bodies[(int(slot), int(attempt))] = body
        return body

    # -- the claim pass -----------------------------------------------------
    def _fenced_claim(self, slot: int, attempt: int, leases: dict[str, str | None]) -> str | None:
        """The incarnation now holding the claim holder's incarnation lease, when
        it is not the claim's (the holder was fenced or restarted); ``"retired"``
        when the controller retired the claim's process."""
        if self.lease_of_holder is None and not self.retired:
            return None
        try:
            body = self.claim_body(slot, attempt)
        except Exception as error:  # noqa: BLE001 - unknown this scan: its expiry still frees it
            logger.warning("store dispenser: claim %d/%d not read: %r", slot, attempt, error)
            return None
        holder, inc = body.get("holder"), body.get("incarnation")
        if not holder or inc is None:
            return None
        if (str(holder), str(inc)) in self.retired:
            return "retired"
        if self.lease_of_holder is None:
            return None
        if holder not in leases:
            try:
                leases[holder] = self.lease_of_holder(str(holder))
            except Exception as error:  # noqa: BLE001 - expiry still frees it
                logger.warning("store dispenser: lease read of %s failed: %r", holder, error)
                leases[holder] = None
        current = leases[holder]
        return current if current is not None and current != str(inc) else None

    def candidates(self, states: Mapping[int, TaskState], now: float,
                   accept: Callable[[int], bool] | None = None,
                   on_end: Callable[..., None] | None = None) -> tuple[list[tuple[int, int]], bool]:
        """``([(slot, next attempt)], ended)``: redo-able slots first (ascending),
        then never-claimed ones; on the way ends expired attempts (``expired``) and
        the claims of fenced holders (``release``), and settles slots past
        ``max_redo``. ``ended``: every slot is settled."""
        redo: list[tuple[int, int]] = []
        leases: dict[str, str | None] = {}
        settled = len(self.settled)  # seen settled by a scan; the states add the rest
        for p in sorted(states):
            state = states[p]
            if p >= self.limit:
                continue
            if p in self.settled:
                continue
            if state.done is not None:
                settled += 1
                continue
            a = state.latest
            if a is None:
                continue
            if a not in state.fails:
                lease = self.lease_of(p)
                alive = state.last_seen(a) + lease > now
                if not alive:
                    # past this process's lease: the holder may renew by a longer one (another
                    # spec, or a sampler restarted with a new lease_s). Expired only when its
                    # recorded lease ran out too (module doc); one read per such claim
                    lease = max(lease, self.holder_lease(p, a))
                    alive = state.last_seen(a) + lease > now
                by = self._fenced_claim(p, a, leases) if alive else None
                if alive and by is None:
                    continue
                kind = "expired" if not alive else "release"
                detail = ({"seen": state.last_seen(a), "now": now, "lease_s": lease} if not alive
                          else {"reason": "retired"} if by == "retired"
                          else {"reason": "fenced", "superseded_by": by})
                if self.fail(p, a, kind, **detail):
                    logger.warning("store dispenser: slot %d attempt %d %s", p, a,
                                   f"expired (lease {lease:.0f} s)" if not alive else f"fenced by {by}")
                    if on_end is not None:
                        on_end(EXPIRED_EVENT if not alive else RELEASE_EVENT, slot=p, attempt=a, **detail)
                state.fails[a] = kind
            if state.counted() > self.max_redo:
                if self.settle(p, "exhausted", attempts=a + 1, fails=dict(sorted(state.fails.items()))):
                    logger.warning("store dispenser: slot %d exhausted after %d attempts", p, a + 1)
                    if on_end is not None:
                        on_end(SETTLE_EVENT, slot=p, state="exhausted", attempts=a + 1)
                state.done = "exhausted"
                settled += 1
                continue
            if accept is None or accept(p):
                redo.append((p, a + 1))
        # never claimed: gaps below the frontier first (a claim that raised), then the frontier on.
        # The frontier is past every claimed and every settled slot: a slot settled without a
        # claim (``dropped`` by a sandbox gate) is never given out, wherever it lies.
        frontier = max(max((p for p, s in states.items() if s.claims or s.done is not None), default=-1),
                       self.settled.top) + 1
        fresh = [(p, 0) for p in range(self.settled.floor, min(frontier, self.limit))
                 if (p not in states or not states[p].claims) and not self.is_settled(p, states)
                 and (accept is None or accept(p))]
        fresh_iter = ((p, 0) for p in range(frontier, self.limit) if accept is None or accept(p))
        ended = settled >= self.limit
        return redo + fresh + list(_take(fresh_iter, 4096)), ended


def _take(iterable: Iterable[Any], n: int) -> Iterable[Any]:
    for i, item in enumerate(iterable):
        if i >= n:
            return
        yield item


# ------------------------------------------------------------------ prompts


@dataclass
class _Held:
    attempt: int
    row: int
    started: float  # local monotonic
    lost: bool = False


class StoreDispensedPrompts:
    """The engine sampler's prompts from the store ledger (``DispensedPrompts``'s
    interface, module doc). ``fenced()``: this incarnation's lease is gone (no
    renewal, no group write); ``emit(event, **fields)``: the sampler's tape."""

    def __init__(self, path: str | os.PathLike[str], ledger: StoreLedger, *, input_key: str,
                 label_key: str | None, groups_per_round: int, render: Callable[[Any], str] = str,
                 task_key: str | None = None, rows: Sequence[Mapping[str, Any]] | None = None,
                 accept_streams: Sequence[int] | None = None,
                 scan_s: float = DEFAULT_SCAN_S, max_scan_s: float = DEFAULT_MAX_SCAN_S,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 renew: bool = True, fenced: Callable[[], bool] | None = None,
                 emit: Callable[..., None] | None = None, gate: Any = None) -> None:
        if rows is None:
            with open(os.path.expanduser(str(path)), encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
        self.rows = list(rows)
        if len(self.rows) != ledger.rows:
            raise DispenseMismatch(f"dispense mismatch: the prompt file has {len(self.rows)} rows, "
                                   f"the ledger {ledger.rows}")
        self.ledger = ledger
        self.slots = ledger.slots
        accept = None if accept_streams is None else frozenset(int(s) for s in accept_streams)
        self.accept = None if accept is None else (lambda slot: self.slots.stream(slot) in accept)
        self.input_key, self.label_key, self.task_key = input_key, label_key, task_key
        self.groups_per_round = int(groups_per_round)
        self.render = render
        self.scan_s, self.max_scan_s = float(scan_s), float(max_scan_s)
        self._sleep, self._clock = sleep, clock
        self.fenced = fenced
        self.emit = emit
        # sandbox gate (yeto.sandbox.gate.SandboxGate): readiness filter and free capacity.
        # A runtime filter only: the plan (and so every sampler's slot sequence) is unchanged.
        self.gate = gate
        # True: claim no new task, the claims in flight go on (the agentic round's
        # infra streak, breaker sampler.infra_streak with action pause)
        self.paused: Callable[[], bool] | None = None
        self._gate_dropped: set[int] = set()
        # slot -> (releases in a row for an unreachable gateway, claim again after): _cool_down
        self._unreachable: dict[int, tuple[int, float]] = {}
        self._no_ready: tuple[Any, float] | None = None  # (reasons alerted, when): _check_ready
        self._task_slots: dict[str, list[int]] | None = None
        self._swe_additions = None
        self._waiting_capacity = False
        self._drain_seen: str | None = None  # the drain request already reported / answered
        self._drain_answered: str | None = None
        self._held: dict[int, _Held] = {}
        # claims whose create raised (a timeout): the store may hold them for this process
        self._unsure: dict[int, int] = {}
        holder = getattr(ledger, "holder", "")
        self._stagger = int.from_bytes(hashlib.sha256(str(holder).encode()).digest()[:4], "big")
        self._retired = False  # the controller retired this process (a marker in the ledger)
        self.superseded_check_every = SUPERSEDED_CHECK_EVERY
        self._renewals = 0
        self._lock = threading.RLock()
        self._next_scan = 0.0
        self._idle = self.scan_s
        self.drawn = 0
        # the latest scan that read the ledger found no slot this process may claim: every
        # slot is settled or held, alive, by some sampler (nothing fresh is left; a failed
        # scan, a drain or a pause leaves it False). StoreTaskSource reads it.
        self.starved = False
        self.stats = {"scans": 0, "claimed": 0, "claim_lost": 0, "trained": 0, "requeued": 0, "released": 0,
                      "dropped": 0, "lost": 0, "recovered": 0, "not_ready": 0, "capacity_waits": 0,
                      "scans_failed": 0, "hold_checks_failed": 0, "renew_checks_failed": 0,
                      "deferred_busy_task": 0}
        self._scan_failing = 0  # failed scans in a row
        self._stop = threading.Event()
        self._renewer: threading.Thread | None = None
        if renew:
            self._renewer = threading.Thread(target=self._renew_loop, name="yeto-store-dispense", daemon=True)
            self._renewer.start()

    def _emit(self, event: str, **fields: Any) -> None:
        if self.emit is not None:
            try:
                self.emit(event, backend=BACKEND, namespace=self.ledger.ns, **fields)
            except Exception as error:  # noqa: BLE001 - the tape is advisory here
                logger.warning("store dispenser: emit %s failed: %r", event, error)

    def _ledger_end(self, event: str, **fields: Any) -> None:
        """An attempt or a slot the scan ended (:meth:`StoreLedger.candidates`): its event,
        and ``rl_breaker`` of the lease (``expired``) or the redo limit (``exhausted``)."""
        from .sampler_breakers import trip  # noqa: PLC0415

        self._emit(event, **fields)
        slot = fields.get("slot")
        if event == EXPIRED_EVENT:
            trip(self._emit, "sampler.dispense_lease", round(float(fields["now"]) - float(fields["seen"]), 1),
                 fields.get("lease_s"), legacy_event=event, scope={"slot": slot},
                 detail=f"slot {slot} attempt {fields.get('attempt')}: no renewal, dispensed again")
        elif event == SETTLE_EVENT and fields.get("state") == "exhausted":
            trip(self._emit, "sampler.dispense_redo", self.ledger.max_redo + 1, self.ledger.max_redo,
                 legacy_event=event, scope={"slot": slot},
                 detail=f"slot {slot} exhausted after {fields.get('attempts')} attempts")

    def _is_fenced(self) -> bool:
        if self._retired:
            return True
        try:
            return bool(self.fenced is not None and self.fenced())
        except Exception:  # noqa: BLE001 - an unreadable lease is not a fence
            return False

    # -- open ---------------------------------------------------------------
    @classmethod
    def open(cls, path: str | os.PathLike[str], config: Mapping[str, Any], *, store: Any, holder: str,
             incarnation: str, input_key: str, label_key: str | None, groups_per_round: int,
             render: Callable[[Any], str] = str, task_key: str | None = None,
             lease_of_holder: Callable[[str], str | None] | None = None,
             gate: Any = None, limits: tuple[float, int] | None = None,
             **kwargs: Any) -> "StoreDispensedPrompts":
        """``config`` (``prompts.dispense`` of the spec): ``backend: "store"``,
        ``namespace``, ``seed``, ``passes``, ``lease_s``, ``max_redo``, ``holdout``
        (a path on the sampler) or ``holdout_ids`` (inline), ``require_holdout``,
        ``mix`` / ``by_label`` / ``labels`` (streams), ``scan_s`` / ``max_scan_s``,
        ``full_scan`` (true: every scan lists the whole namespace; default: only the
        unsettled slots, :data:`FULL_SCAN_ENV` overrides the default). ``limits``:
        ``(lease_s, max_redo)`` as the breaker registry resolved them from the whole
        spec (``sampler.dispense_lease`` / ``sampler.dispense_redo``); default: from
        ``config``."""
        from .sampler_breakers import config_dispense_limits  # noqa: PLC0415

        check_store_config(config)
        lease_s, max_redo = config_dispense_limits(config) if limits is None else limits
        with open(os.path.expanduser(str(path)), encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        count, digest = file_fingerprint(path)
        holdout_sha = None
        if config.get("holdout"):
            ids, holdout_sha = load_holdout(config["holdout"])
            check_holdout(rows, ids, task_key)
        elif config.get("holdout_ids") is not None:
            ids = {str(i) for i in config["holdout_ids"]}
            holdout_sha = holdout_digest(ids)
            check_holdout(rows, ids, task_key)
        elif config.get("require_holdout"):
            raise DispenseMismatch("dispense refused: prompts.dispense.require_holdout is set without a holdout")
        leases = []
        for r in rows:
            meta = (r.get(task_key) if task_key else None) or r.get("metadata") or {}
            leases.append(meta.get(LEASE_KEY) if isinstance(meta, Mapping) else None)
        mix, labels = config.get("mix"), config.get("labels")
        by_label = bool(config.get("by_label")) or bool(labels)
        seed, passes = int(config.get("seed", 0) or 0), int(config.get("passes", 1) or 1)
        table, accept = None, None
        if mix or by_label:
            table = StreamTable.from_prompts(path, mix=list(mix) if mix else None, by_label=by_label)
            accept = table.accept(list(labels)) if labels else None
            if table.single and accept is None:
                table = None
        slots = SlotMap(count, seed=seed, passes=passes, table=table)
        ledger = StoreLedger(ledger_objects(store), str(config.get("namespace") or DEFAULT_NAMESPACE),
                             rows=count, fingerprint=digest, holder=holder, incarnation=incarnation,
                             seed=seed, passes=passes, lease_s=lease_s, max_redo=max_redo,
                             holdout_sha256=holdout_sha, leases=leases, slots=slots,
                             lease_of_holder=lease_of_holder,
                             full_scan=None if config.get("full_scan") is None else bool(config["full_scan"]))
        ledger.open()
        prompts = cls(path, ledger, input_key=input_key, label_key=label_key, groups_per_round=groups_per_round,
                      render=render, task_key=task_key, rows=rows, accept_streams=accept,
                      scan_s=float(config.get("scan_s", DEFAULT_SCAN_S)),
                      max_scan_s=float(config.get("max_scan_s", DEFAULT_MAX_SCAN_S)), gate=gate, **kwargs)
        if config.get("swe_additions"):
            from .swe_additions import Additions  # noqa: PLC0415

            try:
                prompts._swe_additions = Additions(
                    Path(config["swe_additions"]), prompts, ids if holdout_sha is not None else set())
                prompts._swe_additions.refresh()
            except Exception:
                prompts.close()
                raise
        prompts._announce_lease()
        return prompts

    def _announce_lease(self) -> None:
        """One ``rl_dispense_lease`` event at start: the lease this sampler renews and
        judges by (its spec's), the plan's when it differs, and the warning of a lease
        above :data:`LEASE_WARN_S`."""
        ledger = self.ledger
        fields: dict[str, Any] = {"lease_s": ledger.lease_s, "renew_s": round(ledger.lease_s / 3.0, 3)}
        if ledger.plan_lease_s != ledger.lease_s:
            fields["plan_lease_s"] = ledger.plan_lease_s
            print(f"[store-dispense] lease_s {ledger.lease_s:g} s from the spec is used; "
                  f"{ledger.key('plan.json')} was created with {ledger.plan_lease_s:g} s (the plan's value is "
                  "kept for reference only)", flush=True)
        warning = lease_warning(ledger.lease_s)
        if warning is not None:
            fields["warning"] = warning
            print(f"[store-dispense] WARNING: {warning}", flush=True)
        self._emit(LEASE_EVENT, **fields)

    @property
    def plan_id(self) -> str:
        """The identity of this dispenser: ``<namespace>:<sha256 of the plan.json bytes,
        16 hex digits>``. Slot numbers mean something only next to it: a dispenser under
        another namespace (any other plan needs one) numbers its slots from 0 again.
        The engine sampler writes it into each group's round record
        (``dispense_plan``); the trainer's reader trains one group per (plan, slot).
        A minimal implementation, to be aligned with the one of branch
        k31/written-group-not-redispensed (same name, same value)."""
        cached = getattr(self, "_plan_id", None)
        if cached is None:
            raw = getattr(self.ledger, "plan_bytes", None) or self.ledger.objects.read(self.ledger.key("plan.json"))
            if raw is None:
                raise DispenseError(f"{self.ledger.key('plan.json')} is missing: the dispenser has no plan")
            cached = self._plan_id = f"{self.ledger.ns}:{hashlib.sha256(raw).hexdigest()[:16]}"
        return cached

    def end_detail(self) -> dict[str, Any] | None:
        """What the sampler's shard end record says when every slot is settled
        (``FileSampleBuffer.mark_data_end(dispense=...)``): the plan its groups name
        (``dispense_plan``), so the trainer's merger ends the shards no group of it
        can reach any more. None when the plan does not read (a plain end record)."""
        try:
            plan = self.plan_id
        except Exception as error:  # noqa: BLE001 - a plain end: the trainer waits for every shard's end
            logger.warning("store dispenser: plan id not read for the end record: %r", error)
            return None
        return {"backend": BACKEND, "namespace": self.ledger.ns, "plan": plan, "slots": int(self.ledger.limit)}

    def active_claims(
        self,
        positions: Collection[int] | None = None,
        *,
        same_incarnation: bool = True,
    ) -> dict[int, int]:
        """Scan the ledger and return ``{slot: attempt}`` for open, non-expired claims
        owned by this holder (and this incarnation when ``same_incarnation`` is true).
        Returns ``{}`` when this process is retired."""
        states, now = self.ledger.scan()
        if self.ledger.is_retired() or self.ledger.retired_now():
            return {}
        wanted = None if positions is None else frozenset(int(p) for p in positions)
        out: dict[int, int] = {}
        for p, state in states.items():
            if p >= self.ledger.limit or self.ledger.is_settled(p, states):
                continue
            if wanted is not None and p not in wanted:
                continue
            a = state.open_attempt()
            if a is None:
                continue
            body = self.ledger.claim_body(p, a)
            if body.get("holder") != self.ledger.holder:
                continue
            if same_incarnation and str(body.get("incarnation")) != str(self.ledger.incarnation):
                continue
            lease = max(self.ledger.lease_of(p), self.ledger.holder_lease(p, a))
            if state.last_seen(a) + lease <= now:
                continue
            out[int(p)] = int(a)
        return out

    def recover(
        self,
        entries: Iterable[Any] = (),
        *,
        keep_positions: Collection[int] = (),
        release_unheld: bool = False,
        sweep_orphans: bool | None = None,
    ) -> dict[str, int]:
        """Restart: settle ``trained`` the slots this sampler's buffer ``entries``
        hold (written by an earlier incarnation, not yet settled), keep and adopt
        open claims listed in ``keep_positions`` (durable host recovery), then
        release the remaining open claims of earlier incarnations (and unkept
        claims of the same incarnation when ``keep_positions`` is non-empty or
        ``release_unheld`` is true). With ``keep_positions`` empty and default
        flags, behavior is identical to the non-durable path."""
        written = set()
        for entry in entries:
            record = getattr(entry, "sampler_round", None) or {}
            if record.get("sampler") == self.ledger.holder and record.get("dispense_position") is not None:
                written.add(int(record["dispense_position"]))
        keep = frozenset(int(p) for p in keep_positions)
        states, _now = self.ledger.scan()
        recovered = released = kept = 0
        for p in sorted(written):
            if p < self.ledger.limit and not self.ledger.is_settled(p, states):
                if self.ledger.settle(p, "trained", reason="recovered_from_buffer"):
                    recovered += 1
                    states.setdefault(p, TaskState(p)).done = "trained"
        for p, state in states.items():
            a = state.open_attempt()
            if a is None:
                continue
            body = self.ledger.claim_body(p, a)
            if body.get("holder") != self.ledger.holder:
                continue
            if p in keep and 0 <= p < self.ledger.limit and not self.ledger.is_retired():
                with self._lock:
                    if p not in self._held:
                        self._held[p] = _Held(a, self.slots.row(p), self._clock())
                kept += 1
                continue
            if body.get("incarnation") != self.ledger.incarnation:
                if self.ledger.fail(p, a, "release", reason="superseded_incarnation"):
                    released += 1
            elif keep or release_unheld:
                with self._lock:
                    already_held = p in self._held
                if not already_held and self.ledger.fail(p, a, "release", reason="unrecovered_claim"):
                    released += 1
        self.stats["recovered"] += recovered
        do_sweep = (not keep) if sweep_orphans is None else bool(sweep_orphans)
        if do_sweep:
            sweep = getattr(self.gate, "sweep_stale", None)
            if callable(sweep):  # trial containers a killed earlier incarnation left on the sandbox host
                swept = sweep()
                if swept:
                    self._emit("rl_sandbox_orphans_removed", removed=swept)
        if recovered or released or kept:
            logger.info("store dispenser: recovered %d written slots, released %d earlier claims%s",
                        recovered, released, f", kept {kept} active claims" if kept else "")
        if keep:
            self._emit(RECOVER_EVENT, recovered=recovered, released=released, kept=kept)
            return {"recovered": recovered, "released": released, "kept": kept}
        self._emit(RECOVER_EVENT, recovered=recovered, released=released)
        return {"recovered": recovered, "released": released}

    release_earlier = recover  # the WIP name

    # -- draw ---------------------------------------------------------------
    def holding(self) -> int:
        with self._lock:
            return len(self._held)

    def _slots_of_tasks(self) -> dict[str, list[int]]:
        if self._task_slots is None:
            ids = [row_task_id(r, self.task_key) for r in self.rows]
            out: dict[str, list[int]] = {}
            for slot in range(self.ledger.limit):
                tid = ids[self.slots.row(slot)]
                if tid is not None:
                    out.setdefault(tid, []).append(slot)
            self._task_slots = out
        return self._task_slots

    def _drop_failed(self, view: Any, states: Mapping[int, TaskState]) -> None:
        """Settle ``dropped`` the slots of tasks whose sandbox validation failed."""
        for tid, slots in self._slots_of_tasks().items():
            state, reason, _own = view.classify(tid)
            if state != "failed":
                continue
            for p in slots:
                st = states.get(p)
                if (p in self._gate_dropped or self.ledger.is_settled(p, states)
                        or (st is not None and st.open_attempt() is not None)):
                    continue
                if self.accept is not None and not self.accept(p):
                    continue
                self._gate_dropped.add(p)
                if self.ledger.settle(p, "dropped", reason=reason, task_id=tid):
                    self.stats["dropped"] += 1
                    self._emit(SETTLE_EVENT, slot=p, state="dropped", task_id=tid, reason=reason)
                states.setdefault(p, TaskState(p)).done = "dropped"  # type: ignore[union-attr]

    def _check_ready(self, view: Any) -> None:
        """The sandbox gate passes none of the plan's tasks: a ``rl_dispense_no_ready_tasks``
        event (and a warning) with the reasons (``GatewayView.pending_reason``: no
        ``.yeto-warmup.json`` marker on the staged copy, a marker or manifest of another
        gateway name, another digest, not validated, ...), the counts, a few task ids and
        the hosts the manifest knows. Without it the sampler only waited, claiming nothing
        (``stats["not_ready"]``), until run up's first-group timeout. Again when the reasons
        change or every :data:`NO_READY_REPEAT_S`; ``state`` ``cleared`` once a task is ready."""
        tasks = list(self._slots_of_tasks())
        if not tasks:
            return
        if any(view.classify(tid)[0] == "ready" for tid in tasks):
            if self._no_ready is not None:
                self._no_ready = None
                self._emit(NO_READY_EVENT, state="cleared", host=getattr(view, "host", None))
            return
        reasons: Counter[str] = Counter()
        examples: dict[str, list[str]] = {}
        explain = getattr(view, "pending_reason", None)
        for tid in tasks:
            state, why, _own = view.classify(tid)
            code = ("validate_failed" if state == "failed" else
                    (explain(tid) if callable(explain) else "not_ready"))
            code = str(code).split(":", 1)[0]
            reasons[code] += 1
            if len(examples.setdefault(code, [])) < NO_READY_EXAMPLES:
                examples[code].append(tid)
        key = tuple(sorted(reasons.items()))
        now = self._clock()
        if self._no_ready is not None and self._no_ready[0] == key and now - self._no_ready[1] < NO_READY_REPEAT_S:
            return
        self._no_ready = (key, now)
        known = getattr(view, "manifest_hosts", None)
        fields = {"state": "none_ready", "host": getattr(view, "host", None), "tasks": len(tasks),
                  "reasons": dict(sorted(reasons.items())), "examples": examples,
                  "manifest_hosts": known() if callable(known) else None}
        logger.warning("store dispenser: 0 of %d task(s) ready for dispatch on %s: %s (examples %s; hosts "
                       "in the manifest: %s)", len(tasks), fields["host"], fields["reasons"], examples,
                       fields["manifest_hosts"])
        self._emit(NO_READY_EVENT, **fields)

    def _scan_failed(self, error: BaseException) -> None:
        """A scan the store did not answer: nothing claimed, nothing judged, the
        claims in flight stay; the next scan (``take``'s backoff) reads again.
        Refused credentials or no such bucket are no outage: raised as they are."""
        if is_fatal_store_error(error):
            raise error
        self.stats["scans_failed"] += 1
        self._scan_failing += 1
        logger.warning("store dispenser: scan failed (%d in a row), scanning again later: %r",
                       self._scan_failing, error)
        if self._scan_failing == 1:  # one event per outage, one at its end
            self._emit(SCAN_FAILED_EVENT, state="failed", holding=self.holding(),
                       error=f"{type(error).__name__}: {error}"[:300])

    def _claim(self, want: int) -> tuple[list[int], bool]:
        self.starved = False
        try:
            states, now = self.ledger.scan()
            if self._swe_additions is not None:
                self._swe_additions.refresh()
        except DispenseError:
            raise
        except Exception as error:  # noqa: BLE001 - a failed listing costs this scan, not the sampler
            self._scan_failed(error)
            return [], False
        if self._scan_failing:
            self._emit(SCAN_FAILED_EVENT, state="recovered", failed_scans=self._scan_failing)
            self._scan_failing = 0
        self.stats["scans"] += 1
        self._lost_by_scan(states)
        self._settle_unsure(states)
        if self.ledger.is_retired():
            self._retired = True
            with self._lock:
                held = [(p, h) for p, h in self._held.items() if not h.lost]
            for p, h in held:
                self._mark_lost(p, h, "retired")
            return [], False
        seq = self.ledger.drain_seq
        if seq is not None:  # scale down: no new task; the claims in flight finish
            if self._drain_seen != seq:
                self._drain_seen = seq
                self._emit(DRAIN_EVENT, state="draining", seq=seq, holding=self.holding())
            self._answer_drain()
            return [], False
        if self._drain_seen is not None:
            self._emit(DRAIN_EVENT, state="resumed", seq=self._drain_seen)
            self._drain_seen = self._drain_answered = None
        if self.paused is not None and self.paused():  # like a drain, for this process only
            return [], False
        accept = self.accept
        if self._unreachable:  # slots released for an unreachable gateway wait out their backoff here
            first = self.accept

            def accept(slot: int) -> bool:
                return not self._cooling(slot) and (first is None or first(slot))
        view = None
        if self.gate is not None:
            view = self.gate.view()
            self._drop_failed(view, states)
            self._check_ready(view)
            base = accept

            def accept(slot: int) -> bool:
                if base is not None and not base(slot):
                    return False
                tid = row_task_id(self.rows[self.slots.row(slot)], self.task_key)
                if view.classify(tid)[0] == "ready":
                    return True
                self.stats["not_ready"] += 1
                return False

        try:
            candidates, ended = self.ledger.candidates(states, now, accept=accept, on_end=self._ledger_end)
        except DispenseError:
            raise
        except Exception as error:  # noqa: BLE001 - an attempt it could not end: the next scan ends it
            self._scan_failed(error)
            return [], False
        self.starved = not candidates
        if self._swe_additions is not None:
            # Preserve retries first. A new SWE row gets a single slot beyond
            # the immutable original passes and precedes unseen base work.
            base = self._swe_additions.base_slots
            candidates.sort(key=lambda pair: 0 if pair[1] else 1 if pair[0] >= base else 2)
        if view is not None and view.host is not None:  # affinity: tasks ready on this sampler's host first
            candidates.sort(key=lambda c: not view.classify(
                row_task_id(self.rows[self.slots.row(c[0])], self.task_key))[2])
        candidates, spread = self._spread_tasks(candidates, states)  # then: tasks not in flight first
        got: list[int] = []
        queue, staggered, i = candidates, False, 0
        while i < len(queue):
            p, attempt = queue[i]
            i += 1
            if len(got) >= want:
                break
            with self._lock:
                mine = p in self._held
            if mine:  # a group of an earlier attempt is still in flight here (lost): it settles first
                continue
            row = self.slots.row(p)
            task_id = row_task_id(self.rows[row], self.task_key)
            try:
                won = self.ledger.claim(p, attempt, row=row, task_id=task_id)
            except DispenseError:
                raise
            except Exception as error:  # noqa: BLE001 - the slot stays a gap; the next scan retries it
                logger.warning("store dispenser: claim of slot %d failed: %r", p, error)
                with self._lock:  # the create may have been applied, its answer lost
                    self._unsure[p] = attempt
                break
            if won:
                with self._lock:
                    self._held[p] = _Held(attempt, row, self._clock())
                self.stats["claimed"] += 1
                got.append(p)
                self._emit(CLAIM_EVENT, slot=p, attempt=attempt, row=row, task_id=task_id,
                           stream=self.slots.stream(p))
                if view is not None and view.host is not None and not view.classify(task_id)[2]:
                    # affinity "prefer": prepared on another host only; its image may be pulled at trial start
                    self._emit("rl_dispense_task_off_host", slot=p, task_id=task_id, host=view.host)
            else:
                self.stats["claim_lost"] += 1
                if not staggered:
                    # Contention: every holder scanned the same order and races for the same
                    # next slots, losing ~one claim (one conditional PUT) per rival. Go on from a
                    # holder-specific offset within the next CLAIM_STAGGER_SLOTS candidates
                    # instead; an uncontended holder keeps the plan order exactly.
                    staggered = True
                    # (within the slots of tasks not in flight: those of tasks in flight stay last)
                    rest = queue[i:]
                    head = rest[:max(0, spread - i)] or rest
                    if head:
                        k = self._stagger % min(len(head), CLAIM_STAGGER_SLOTS)
                        queue, i = head[k:] + head[:k] + rest[len(head):], 0
        retired = False
        if got:
            try:
                retired = self.ledger.retired_now()
            except DispenseError:
                raise
            except Exception as error:  # noqa: BLE001 - no verdict: the next scan reads the marker
                if is_fatal_store_error(error):  # refused credentials / no such bucket: no outage
                    raise
                logger.warning("store dispenser: retire marker not read after a claim pass: %r", error)
        if retired:
            # retired while this pass claimed: :func:`retire` listed the ledger before these
            # claims and did not release them; give them back at once, write nothing
            self._retired = True
            with self._lock:
                held = [(p, h) for p, h in self._held.items() if not h.lost]
            for p, h in held:
                self._mark_lost(p, h, "retired")
            for p in got:
                h = self._held[p]
                if self.ledger.fail(p, h.attempt, "release", reason="retired"):
                    self._emit(RELEASE_EVENT, slot=p, attempt=h.attempt, reason="retired")
            return [], False
        return got, ended

    def _task_of(self, slot: int) -> Any:
        """The task of ``slot``: its row's task id, else the row."""
        tasks = getattr(self, "_row_tasks", None)
        if tasks is None:
            tasks = self._row_tasks = [row_task_id(r, self.task_key) for r in self.rows]
        row = self.slots.row(slot)
        return ("row", row) if tasks[row] is None else tasks[row]

    def _spread_tasks(self, candidates: list[tuple[int, int]],
                      states: Mapping[int, TaskState]) -> tuple[list[tuple[int, int]], int]:
        """``(candidates, n)``: ``candidates`` with the slots of a task that already has an attempt in
        flight (any sampler's open claim, or an earlier candidate of this list) moved
        behind the others, each part in its order. Passes of one task meet at a pass
        boundary (later passes are reshuffled) and a redo can meet a later pass: run
        together they compete for the same sandbox image and, for a task with state,
        may disturb each other. Only the claim order changes (the plan, its
        fingerprint and the slot sequence stay): a deferred slot is claimed as soon as
        nothing else is left to claim or its task's attempt in flight ends, so no slot
        starves and the last slots of a run may still run together. ``n``: the slots
        not deferred (the head of the list)."""
        busy = {self._task_of(p) for p, st in states.items()
                if 0 <= p < self.ledger.limit and st.open_attempt() is not None}
        with self._lock:
            busy.update(self._task_of(p) for p in self._held)
        front: list[tuple[int, int]] = []
        back: list[tuple[int, int]] = []
        for c in candidates:
            task = self._task_of(c[0])
            if task in busy:
                back.append(c)
            else:
                busy.add(task)
                front.append(c)
        if back and front:
            self.stats["deferred_busy_task"] += len(back)
        return front + back, len(front)

    def _settle_unsure(self, states: Mapping[int, TaskState]) -> None:
        """Read back the claims whose create raised: one this process wrote is
        released at once (no trial runs for it), one that is missing or another's
        is forgotten. An unreadable one stays unsure (a drain is not answered).
        An attempt the scan shows ended (``expired`` past the lease: counted toward
        ``max_redo``), superseded or settled is forgotten unread: a ``release`` of it
        would only undo that count."""
        with self._lock:
            unsure = sorted(self._unsure.items())
        for p, attempt in unsure:
            state = states.get(p)
            if self.ledger.is_settled(p, states) or (state is not None and (
                    attempt in state.fails or (state.latest is not None and state.latest > attempt))):
                with self._lock:
                    self._unsure.pop(p, None)
                continue
            try:
                raw = self.ledger.objects.read(self.ledger.key("claims", _pkey(p), _akey(attempt)))
                try:
                    body = json.loads(raw) if raw else {}
                except ValueError:  # not a claim body of this process
                    body = {}
                if (isinstance(body, dict) and body.get("holder") == self.ledger.holder
                        and str(body.get("incarnation")) == str(self.ledger.incarnation)):
                    if self.ledger.fail(p, attempt, "release", reason="claim_answer_lost"):
                        self.stats["released"] += 1
                        self._emit(RELEASE_EVENT, slot=p, attempt=attempt, reason="claim_answer_lost")
            except DispenseError:  # the store cannot dispense at all: as in the claim pass
                raise
            except Exception as error:  # noqa: BLE001 - asked again at the next scan
                logger.warning("store dispenser: claim %d/%d not read back: %r", p, attempt, error)
                continue
            with self._lock:
                self._unsure.pop(p, None)

    def _lost_by_scan(self, states: Mapping[int, TaskState]) -> None:
        """Mark the held slots the scan shows superseded (a later claim, or the
        attempt ended ``expired`` / ``release`` by someone else): what
        ``StoreLedger.superseded`` asks the store, from keys already listed. Those
        keys are never deleted, so a scan's view cannot report a loss that is not."""
        with self._lock:
            held = [(p, h) for p, h in self._held.items() if not h.lost]
        for p, h in held:
            state = states.get(p)
            if state is not None and ((state.latest or 0) > h.attempt
                                      or state.fails.get(h.attempt) in ("expired", "release")):
                self._mark_lost(p, h, "superseded")

    def _answer_drain(self) -> None:
        seq = self.ledger.drain_seq
        if seq is None or self.holding() or self._unsure or self._drain_answered == seq:
            return
        try:
            self.ledger.answer_drain(seq)
        except Exception as error:  # noqa: BLE001 - the pool's drain timeout bounds it
            logger.warning("store dispenser: drain answer failed: %r", error)
            return
        self._drain_answered = seq
        self._emit(DRAIN_EVENT, state="drained", seq=seq)

    def draining(self) -> bool:
        return self.ledger.drain_seq is not None

    def poll(self, want: int) -> tuple[str, list[int]]:
        """One claim attempt, never waiting, without the scan rate limit:
        ``("items", slots)``, ``("wait", [])``, ``("end", [])`` (every slot
        settled, none held here) or ``("fenced", [])`` (the WorkContract's
        ``claim``)."""
        if self._is_fenced():
            return "fenced", []
        got, ended = self._claim(want)
        if self._retired:
            return "fenced", []
        if got:
            return "items", got
        return ("end" if ended and not self.holding() else "wait"), []

    def take(self, want: int) -> list[int]:
        """Up to ``want`` slots. Holding groups in flight: one scan at most
        (rate-limited), possibly nothing. Holding nothing: wait for a task;
        :class:`DispenseEnded` when every slot is settled."""
        asked = want
        while True:
            if self._is_fenced():
                if self.holding():
                    return []
                raise DispenseFencedEnd("fenced: this incarnation takes no more tasks")
            want = asked
            if self.gate is not None:
                free = self.gate.free_groups()
                if free is not None and free < want:
                    want = max(0, int(free))
                if want == 0:  # no sandbox room: claim nothing (a claim would hold a lease while queued)
                    if not self._waiting_capacity:
                        self._waiting_capacity = True
                        self.stats["capacity_waits"] += 1
                        self._emit("rl_dispense_wait_capacity", free_groups=free, holding=self.holding(),
                                   **dict(getattr(self.gate, "last_probe", None) or {}))
                else:
                    self._waiting_capacity = False
            now = self._clock()
            if now >= self._next_scan:
                got, ended = self._claim(want)
                if got and self.gate is not None and hasattr(self.gate, "claimed"):
                    self.gate.claimed(len(got))
                if got:
                    self._idle = self.scan_s
                    self._next_scan = 0.0 if len(got) == asked else now + self.scan_s
                    return got
                if ended and not self.holding():
                    error = DispenseEnded("every task of the store dispenser is settled")
                    error.dispense = self.end_detail()  # type: ignore[attr-defined]
                    raise error
                self._next_scan = now + self._idle
                # waiting for sandbox room is not an empty ledger: keep scanning at scan_s
                self._idle = self.scan_s if want == 0 else min(self._idle * 2, self.max_scan_s)
            if self.holding():
                return []
            self._sleep(max(0.05, self._next_scan - self._clock()))

    def __call__(self, rollout_id: int) -> list[Any]:
        from .engine_sampler import PromptItem  # noqa: PLC0415 - engine_sampler imports task_dispense

        del rollout_id
        items: list[Any] = []
        for slot in self.take(self.groups_per_round):
            index = self.slots.row(slot)
            row = self.rows[index]
            task = row.get(self.task_key) if self.task_key is not None else None
            if self.input_key not in row or (self.task_key is not None and not isinstance(task, Mapping)):
                self._end(slot, done="dropped", reason="malformed_row")
                continue
            metadata: dict[str, Any] = {"row": index, DISPENSE_POSITION_KEY: int(slot),
                                        ATTEMPT_KEY: self._held[slot].attempt}
            if task is not None:
                metadata["agent_task"] = dict(task)
            items.append(PromptItem(prompt_id=f"row{index}", prompt=self.render(row[self.input_key]),
                                    label=row.get(self.label_key) if self.label_key else None,
                                    metadata=metadata))
            self.drawn += 1
        return items

    def cursor(self, rollout_id: int) -> dict[str, int]:
        del rollout_id
        return {"dispensed": int(self.drawn)}

    # -- reports ------------------------------------------------------------
    def _mark_lost(self, slot: int, held: _Held, why: str) -> None:
        if not held.lost:
            held.lost = True
            self.stats["lost"] += 1
            logger.warning("store dispenser: slot %d attempt %d lost (%s)", slot, held.attempt, why)
            self._emit(LOST_EVENT, slot=slot, attempt=held.attempt, reason=why)

    def hold_verdict(self, slot: int) -> bool | None:
        """Whether this process still holds ``slot`` (not fenced, no later attempt,
        the attempt not ended by another sampler): True, the group may be written;
        False, it may not; None, the store did not answer (unknown: the group is
        neither written nor released now, the caller asks again)."""
        with self._lock:
            held = self._held.get(int(slot))
        if held is None or held.lost:
            return False
        if self._is_fenced():
            self._mark_lost(int(slot), held, "fenced")
            return False
        try:
            superseded = self.ledger.superseded(int(slot), held.attempt)
        except DispenseError:
            raise
        except Exception as error:  # noqa: BLE001 - unknown, not "lost": never a reason to end the sampler
            if is_fatal_store_error(error):  # ... but a refused credential or a missing bucket is
                raise
            self.stats["hold_checks_failed"] += 1
            logger.warning("store dispenser: slot %d attempt %d: hold check not answered: %r",
                           slot, held.attempt, error)
            return None
        if superseded:
            self._mark_lost(int(slot), held, "superseded")
            return False
        return True

    def still_holds(self, slot: int) -> bool:
        """The WorkContract's ``still_holds``: :meth:`hold_verdict` with "unknown"
        read as "do not write" (the claim itself stays as it is)."""
        return bool(self.hold_verdict(slot))

    def held(self) -> set[int]:
        """The slots this process holds (claimed, not ended yet; a lost one included
        until it is reported)."""
        with self._lock:
            return set(self._held)

    def report(self, *, trained: Iterable[int] = (), dropped: Iterable[int] = (),
               requeue: Iterable[int] = (), release: Iterable[int] = (),
               reason: str = "released") -> dict[str, int]:
        """End held slots one by one (a port that reports per slot, :class:`StoreTaskSource`):
        ``trained`` and ``dropped`` settle the slot, ``requeue`` ends the attempt ``infra``
        (counted toward ``max_redo``), ``release`` ends it ``release`` (``reason``). A slot
        this process does not hold is counted ``unheld`` and changes nothing; a lost one
        (superseded, fenced) ends here without touching the ledger (its new holder settles it)."""
        counts = {"trained": 0, "dropped": 0, "requeue": 0, "release": 0, "unheld": 0}
        for kind, slots, how in (("trained", trained, {"done": "trained"}),
                                 ("dropped", dropped, {"done": "dropped", "reason": "dropped"}),
                                 ("requeue", requeue, {"fail": "infra"}),
                                 ("release", release, {"fail": "release", "reason": reason})):
            for slot in slots:
                if self._end(int(slot), **how) is None:
                    counts["unheld"] += 1
                    continue
                counts[kind] += 1
                if kind == "requeue":
                    self.stats["requeued"] += 1
                elif kind == "release":
                    self.stats["released"] += 1
        return counts

    def attempt_of(self, slot: int) -> int | None:
        """The attempt this process holds of ``slot`` (:data:`ATTEMPT_KEY`); None: not held."""
        with self._lock:
            held = self._held.get(int(slot))
        return None if held is None else held.attempt

    def _end(self, slot: int, *, done: str | None = None, fail: str | None = None,
             **detail: Any) -> dict[str, Any] | None:
        with self._lock:
            held = self._held.pop(int(slot), None)
        if held is None:
            return None
        elapsed = round(self._clock() - held.started, 3)
        record = {"slot": int(slot), "position": int(self.slots.position(slot)), "row": held.row,
                  "attempt": held.attempt, "elapsed_s": elapsed,
                  "task_id": row_task_id(self.rows[held.row], self.task_key), **detail}
        if held.lost:  # superseded or fenced: the new holder settles it (the gate drops a fenced write)
            record["state"] = "lost"
            return record
        if fail is not None:
            self.ledger.fail(slot, held.attempt, fail, elapsed_s=elapsed, **detail)
            record["state"] = fail
        if done is not None:
            won = self.ledger.settle(slot, done, attempt=held.attempt, elapsed_s=elapsed, **detail)
            record["state"] = done
            if not won:
                record["duplicate"] = True  # another attempt settled it first
            self.stats["trained" if done == "trained" else "dropped"] += 1
        self._emit(SETTLE_EVENT if done else (REQUEUE_EVENT if fail == "infra" else RELEASE_EVENT),
                   **record)
        return record

    def written(self, rollout_id: int, positions: Iterable[int], *, unwritten: str = "release",
                keep: Iterable[int] = (), requeue: Iterable[int] = (),
                outcome: Mapping[int, Mapping[str, Any]] | None = None, dropped: Iterable[int] = (),
                unreachable: Iterable[int] = (), **_: Any) -> dict[str, Any]:
        """The groups of ``positions`` (slots) are in the buffer (settled
        ``trained``, whatever their reward); ``dropped``: groups not written whose
        task is settled ``dropped`` (a task definition the sandbox cannot run, one
        reward on every trial; the reason is the outcome's); ``unreachable``: groups
        lost only to an unreachable sandbox gateway (attempt ends ``release``, reason
        ``gateway_unreachable``: not counted toward ``max_redo``, and this sampler
        waits :func:`unreachable_backoff` before it claims the slot again);
        ``requeue``: groups not written because their trials failed on
        infrastructure (attempt ends ``infra``, counted toward ``max_redo``); every
        other held slot not in ``keep`` is released (``unwritten``)."""
        outcome = outcome or {}
        done = {int(p) for p in positions}
        settle = {int(p) for p in dropped} - done
        no_gateway = {int(p) for p in unreachable} - done - settle
        again = {int(p) for p in requeue} - done - settle - no_gateway
        tasks = []
        for p in sorted(done | settle):
            with self._lock:
                self._unreachable.pop(p, None)
        for p in sorted(done):
            if (r := self._end(p, done="trained", **dict(outcome.get(p, {})))) is not None:
                tasks.append(r)
        for p in sorted(settle):
            detail = {"reason": "dropped", **dict(outcome.get(p, {}))}
            if (r := self._end(p, done="dropped", **detail)) is not None:
                tasks.append(r)
        for p in sorted(no_gateway):
            group = dict(outcome.get(p, {}))
            detail = {**group, "reason": UNREACHABLE_REASON, "group_reason": group.get("reason")}
            if (r := self._end(p, fail="release", **detail)) is not None:
                tasks.append(r)
                self.stats["released"] += 1
                self._cool_down(p)
        for p in sorted(again):
            if (r := self._end(p, fail="infra", **dict(outcome.get(p, {})))) is not None:
                tasks.append(r)
                self.stats["requeued"] += 1
        released = 0
        if unwritten == "release":
            with self._lock:
                rest = set(self._held) - done - again - settle - no_gateway - {int(p) for p in keep}
            for p in sorted(rest):
                detail = {"reason": "unwritten", **dict(outcome.get(p, {}))}
                if (r := self._end(p, fail="release", **detail)) is not None:
                    tasks.append(r)
                    released += 1
            self.stats["released"] += released
        out = {"rollout_id": int(rollout_id), "trained": sum(1 for t in tasks if t.get("state") == "trained"),
               "requeued": sum(1 for t in tasks if t.get("state") == "infra"), "released": released,
               "acked": True, "backend": BACKEND, "tasks": tasks}
        if settle:
            out["dropped"] = sum(1 for t in tasks if t.get("state") == "dropped")
        if no_gateway:
            out["unreachable"] = sum(1 for t in tasks if t.get("reason") == UNREACHABLE_REASON
                                     and t.get("state") == "release")
        return out

    def _cool_down(self, slot: int) -> None:
        """Hold ``slot`` from this sampler's claims for :func:`unreachable_backoff` (its
        attempt was released because the gateway did not answer)."""
        with self._lock:
            streak = self._unreachable.get(slot, (0, 0.0))[0] + 1
            self._unreachable[slot] = (streak, self._clock() + unreachable_backoff(streak))

    def _cooling(self, slot: int) -> bool:
        """``slot`` waits out an unreachable gateway here (:meth:`_cool_down`)."""
        with self._lock:
            entry = self._unreachable.get(slot)
            return entry is not None and self._clock() < entry[1]

    # -- lease renewal ------------------------------------------------------
    def renew(self) -> int:
        """Rewrite the beat of every held slot (``lease / 3`` cadence); a fenced
        incarnation renews nothing (its claims run out or are released)."""
        with self._lock:
            held = [(p, h) for p, h in self._held.items() if not h.lost]
        if self._is_fenced():
            for p, h in held:
                self._mark_lost(p, h, "fenced")
            return 0
        # A beat on a superseded attempt changes nothing (module doc, request budget), so
        # the three existence checks run every SUPERSEDED_CHECK_EVERY-th renewal only.
        self._renewals += 1
        check = self._renewals % max(1, int(self.superseded_check_every)) == 0
        renewed = 0
        failed: BaseException | None = None
        for p, h in held:
            superseded = False
            if check:
                try:
                    superseded = self.ledger.superseded(p, h.attempt)
                except Exception as error:  # noqa: BLE001 - unknown: renew (a beat of an ended attempt counts for nothing)
                    if is_fatal_store_error(error):
                        raise
                    self.stats["renew_checks_failed"] += 1
            if superseded:
                self._mark_lost(p, h, "superseded")
                continue
            try:
                self.ledger.beat(p, h.attempt)
            except Exception as error:  # noqa: BLE001 - the other claims are still renewed
                failed = failed or error
                continue
            renewed += 1
        if failed is not None:  # the renew loop reports it and renews again a period later
            raise failed
        return renewed

    def renew_period(self) -> float:
        with self._lock:
            leases = [self.ledger.lease_of(p) for p in self._held] or [self.ledger.lease_s]
        return max(1.0, min(leases) / 3.0)

    def _renew_loop(self) -> None:
        while not self._stop.wait(self.renew_period()):
            try:
                self.renew()
            except Exception as error:  # noqa: BLE001 - retried at the next period
                logger.warning("store dispenser: lease renewal failed: %r", error)

    def close(self) -> dict[str, Any]:
        self._stop.set()
        with self._lock:
            held = sorted(self._held)
        for p in held:
            try:
                self._end(p, fail="release", reason="closing")
            except Exception as error:  # noqa: BLE001 - expiry gives it out anyway
                logger.warning("store dispenser: release at close failed: %r", error)
        return {"released": len(held), "backend": BACKEND, **self.stats}


# ------------------------------------------------------- the TaskSource port


class StoreTaskSource:
    """The store ledger behind the interface of the syncer's
    :class:`~yeto.rl.engine.task_dispense.TaskSource`, so a backend port written for
    the syncer's dispenser (:class:`~yeto.rl.engine.task_dispense.DispensedRows`: the
    Miles data source, ``adapters.miles.task_dispense``) takes its rows from a store
    ledger unchanged. A position is a slot of ``prompts`` (map it to its row with
    ``prompts.slots``, a :class:`SlotMap`); the claim, lease, settle and retire rules
    are the ledger's (module doc), so a Miles sampler island and the engine samplers of
    external pools share one ledger (a fleet's ``<store>/fleet/dispense``).

    Differences from the syncer's source: nothing is prefetched (:meth:`take` claims
    what it hands out, one scan per attempt, at most one scan per ``scan_s`` while
    nothing could be claimed); a report is written at once (:meth:`flush` has nothing
    to wait for); the data ends when every slot is settled (:class:`DispenseEnded`
    carries ``dispense``: :meth:`StoreDispensedPrompts.end_detail`), and a fenced or
    retired process ends with :class:`DispenseFencedEnd`."""

    def __init__(self, prompts: StoreDispensedPrompts, *, sleep: Callable[[float], None] | None = None,
                 clock: Callable[[], float] | None = None) -> None:
        self.prompts = prompts
        self.incarnation = prompts.ledger.incarnation
        self._sleep = sleep or prompts._sleep
        self._clock = clock or prompts._clock
        self._closing = False
        self._closed = False
        # every slot settled (the end :meth:`take` raised): the end detail, for the shard's end record
        self.ended: dict[str, Any] | None = None
        self.stats = {"claims": 0, "granted": 0, "waits": 0, "fenced": 0, "lost_reports": 0,
                      "trained": 0, "dropped": 0, "requeue": 0, "release": 0}

    def start(self) -> "StoreTaskSource":
        return self

    def _ended(self) -> DispenseEnded:
        error = DispenseEnded("every task of the store dispenser is settled")
        self.ended = error.dispense = self.prompts.end_detail()  # type: ignore[attr-defined]
        return error

    def take(self, count: int, *, timeout_s: float | None = None, drained_ok: bool = False) -> list[int]:
        """Up to ``count`` slots, as ``TaskSource.take``: a short list when nothing fresh
        is left (every unsettled slot is held by a live sampler) and this process already
        took some, or holds rows (``drained_ok``); otherwise it waits for slots to come
        back. :class:`DispenseEnded` when every slot is settled and none is held here."""
        count = int(count)
        out: list[int] = []
        idle = self.prompts.scan_s
        deadline = None if timeout_s is None else self._clock() + float(timeout_s)
        while len(out) < count:
            if self._closing:
                if out:
                    break
                raise DispenseEnded("the store task source is closed")
            state, got = self.prompts.poll(count - len(out))
            self.stats["claims"] += 1
            if state == "items":
                out.extend(int(p) for p in got)
                self.stats["granted"] += len(got)
                idle = self.prompts.scan_s
                continue
            if state == "fenced":
                self.stats["fenced"] += 1
                raise DispenseFencedEnd("fenced: this incarnation takes no more tasks from the store ledger")
            if state == "end":
                raise self._ended()
            if self.prompts.starved and (out or drained_ok):
                break  # nothing fresh is left: hand back what there is (the caller decides)
            self.stats["waits"] += 1
            if deadline is not None and self._clock() >= deadline:
                raise TimeoutError(f"no dispensed rows within {timeout_s} s ({len(out)} of {count} taken)")
            self._sleep(idle)
            idle = min(idle * 2, self.prompts.max_scan_s)
        return out

    def report(self, *, trained: Iterable[int] = (), dropped: Iterable[int] = (),
               requeue: Iterable[int] = (), release: Iterable[int] = ()) -> None:
        counts = self.prompts.report(trained=trained, dropped=dropped, requeue=requeue, release=release)
        self.stats["lost_reports"] += counts.pop("unheld")
        for kind, n in counts.items():
            self.stats[kind] += n

    def still_holds(self, position: int, *, timeout_s: float = 10.0) -> bool:
        del timeout_s
        return self.prompts.still_holds(int(position))

    def taken(self) -> set[int]:
        return self.prompts.held()

    def ready_count(self) -> int:
        return 0  # nothing is prefetched

    def release_ready(self, *, stop_claims: bool = False) -> int:
        if stop_claims:
            self._closing = True
        return 0

    def flush(self, timeout_s: float = 30.0) -> bool:
        del timeout_s
        return True  # every report is written when it is made

    def close(self, *, release: bool = True, timeout_s: float = 10.0) -> None:
        """Stop the lease renewal; every held slot goes back (``release``, reason
        ``closing``) whatever ``release`` says: an unreleased claim would wait out its lease."""
        del release, timeout_s
        self._closing = True
        if not self._closed:
            self._closed = True
            self.prompts.close()


# ------------------------------------------------------------------- retire


def retire(objects: Any, namespace: str, holder: str, incarnation: str | None = None, *,
           reason: str = "scale_down") -> dict[str, Any]:
    """Retire sampler ``holder`` now (the WorkContract's ``retire``; the
    controller's scale-down / evict): write its retire marker and release every
    open claim of it at once (``release``, reason ``retired``; not counted
    toward ``max_redo``), so the next claim of any sampler takes them.
    ``incarnation=None`` retires every incarnation of ``holder`` that holds an
    open claim. Idempotent: a second call releases nothing. It lists ``done/``
    and the claims and failures of the unsettled slots only."""
    ns = namespace.strip("/")
    body = json.dumps({"holder": "controller", "reason": str(reason)}, sort_keys=True).encode()

    def mark(incs: Iterable[str]) -> None:
        for inc in sorted(incs):
            objects.create(f"{ns}/retired/{_member_part(holder)}/{_member_part(inc)}", body)

    def open_claims_of(incs: set[str] | None) -> list[tuple[int, int, str]]:
        if lists_ranges(objects):
            keys, _now = scan_slots(objects, ns, SettledSlots(), dirs=("claims", "fail"))
        else:
            keys, _now = objects.list_meta(ns + "/")
        out = []
        for p, state in sorted(parse_ledger(keys, ns).items()):
            a = state.open_attempt()
            if a is None:
                continue
            claim = _json(objects, f"{ns}/claims/{_pkey(p)}/{_akey(a)}")
            if claim.get("holder") == holder and (incs is None or str(claim.get("incarnation")) in incs):
                out.append((p, a, str(claim.get("incarnation"))))
        return out

    # The marker goes first, the listing after it: a claim the listing misses was taken
    # after the marker, and its claimant sees the marker (``StoreLedger.retired_now``).
    if incarnation is not None:
        incarnations = {str(incarnation)}
        mark(incarnations)
        open_claims = open_claims_of(incarnations)
    else:
        incarnations = {inc for _p, _a, inc in open_claims_of(None)}
        mark(incarnations)
        open_claims = open_claims_of(incarnations) if incarnations else []
    released = []
    for p, a, inc in open_claims:
        detail = json.dumps({"holder": "controller", "attempt": a, "reason": "retired", "retire_reason": str(reason),
                             "retired_holder": holder, "retired_incarnation": inc}, sort_keys=True).encode()
        if objects.create(f"{ns}/fail/{_pkey(p)}/{_akey(a)}.release", detail):
            released.append(p)
    if released:
        logger.info("store dispenser: retired %s (%s): released slots %s", holder, reason, released)
    return {"holder": holder, "incarnations": sorted(incarnations), "released": len(released), "slots": released}


# ------------------------------------------------------------------- status


def _json(objects: Any, key: str) -> dict[str, Any]:
    raw = objects.read(key)
    try:
        doc = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return doc if isinstance(doc, dict) else {}


def status(objects: Any, namespace: str = DEFAULT_NAMESPACE, *, details: bool = True,
           settled: bool = True, swe_additions: str | Path | None = None) -> dict[str, Any]:
    """The ledger as a per-task table plus totals. Every task's latest claim body is
    read (task id, row, holder, incarnation: the table's columns); ``details`` also
    reads the failure and settlement bodies (elapsed time, failure reasons).

    ``settled=False``: the table holds the unsettled tasks only (running, stale,
    queued); the totals still count every task. The cost is then one listing of
    ``done/`` plus the keys and claim bodies of the unsettled tasks, instead of
    every key of the ledger and one read or more per task."""
    ns = namespace.strip("/")
    seen = SettledSlots()
    if not settled and lists_ranges(objects):
        keys, now = scan_slots(objects, ns, seen)
    else:
        keys, now = objects.list_meta(ns + "/")
    plan = _json(objects, f"{ns}/plan.json")
    states = parse_ledger(keys, ns)
    lease = float(plan.get("lease_s", DEFAULT_LEASE_S))
    totals = {k: 0 for k in ("trained", "exhausted", "dropped", "running", "stale", "queued")}
    tasks = []
    for p in sorted(states):
        s = states[p]
        a = s.latest
        claim: dict[str, Any] | None = None
        if s.done is not None:
            state = s.done
        elif a is None or a in s.fails:
            state = "queued"
        else:
            # the holder's own lease (its claim body; module doc), else the plan's
            claim = _json(objects, f"{ns}/claims/{_pkey(p)}/{_akey(a)}")
            held = claim.get("lease_s")
            held = float(held) if isinstance(held, (int, float)) and not isinstance(held, bool) and held > 0 \
                else lease
            state = "running" if s.last_seen(a) + held > now else "stale"
        totals[state] = totals.get(state, 0) + 1
        if s.done is not None and not settled:
            continue
        row: dict[str, Any] = {"slot": p, "state": state, "attempts": 0 if a is None else a + 1,
                               "counted_failures": s.counted(),
                               "fails": {str(k): v for k, v in sorted(s.fails.items())},
                               "age_s": None if a is None else round(now - s.claims[a], 1),
                               "beat_age_s": None if a is None else round(now - s.last_seen(a), 1)}
        if claim is None:
            claim = _json(objects, f"{ns}/claims/{_pkey(p)}/{_akey(a)}") if a is not None else {}
        row.update(task_id=claim.get("task_id"), row=claim.get("row"), holder=claim.get("holder"),
                   incarnation=claim.get("incarnation"), lease_s=claim.get("lease_s"))
        if details:
            done = _json(objects, f"{ns}/done/{_pkey(p)}.{s.done}") if s.done else {}
            reasons = []
            for k, kind in sorted(s.fails.items()):
                body = _json(objects, f"{ns}/fail/{_pkey(p)}/{_akey(k)}.{kind}")
                reasons.append(f"{k}:{kind}:{body.get('reason') or ''}".rstrip(":"))
            row.update(elapsed_s=done.get("elapsed_s"), reason=done.get("reason"), failure_reasons=reasons)
        tasks.append(row)
    limit = int(plan.get("slots") or int(plan.get("rows", 0)) * int(plan.get("passes", 1)))
    # Preserve the immutable base plan (and hence its ID). Read the published
    # assignment map after the ledger scan, including before workers refresh.
    raw = None
    if plan and swe_additions is not None:
        raw = Path(swe_additions).read_bytes()
    elif plan and ns == DEFAULT_NAMESPACE and isinstance(objects, DirectoryObjectStore):
        raw = objects.read("harness-switch/plan.json")
    if raw is not None:
        from .swe_additions import effective_slots  # noqa: PLC0415

        limit = effective_slots(raw, plan, limit)
    touched = sum(1 for s in states.values() if s.claims or s.done is not None)
    totals["unclaimed"] = max(0, limit - touched)
    totals["slots"] = limit
    totals["ended"] = (sum(totals[k] for k in DONE_KINDS) == limit > 0
                       and all(0 <= slot < limit for slot in states))
    return {"namespace": ns, "plan": plan, "server_time": now, "totals": totals, "tasks": tasks}


def format_table(report: Mapping[str, Any]) -> str:
    cols = ("slot", "state", "attempts", "task_id", "holder", "elapsed_s", "beat_age_s", "failure_reasons")
    lines = [json.dumps({"namespace": report["namespace"], "totals": report["totals"]}, sort_keys=True),
             "  ".join(f"{c:<12}" for c in cols)]
    for t in report["tasks"]:
        vals = [t.get(c) for c in cols]
        vals[-1] = ",".join(vals[-1] or []) or "-"
        lines.append("  ".join(f"{'-' if v is None else str(v):<12}" for v in vals))
    return "\n".join(lines)


def _objects_for(store: str) -> Any:
    if store.startswith(("s3://", "r2://")):
        from yeto.cloud.s3_store import head_objects  # noqa: PLC0415

        return head_objects(store.replace("r2://", "s3://", 1))
    return ledger_objects(store)


def main(argv: Sequence[str] | None = None) -> int:
    parser = ExactArgumentParser(prog="python -m yeto.rl.engine.store_dispense")
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status", help="per-task table of a store dispenser")
    st.add_argument("--store", required=True, help="store directory or s3:// URI (the samplers' store)")
    st.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    st.add_argument("--log", help="write one JSON line per task here (the dashboard's dispense log)")
    st.add_argument("--json", action="store_true")
    st.add_argument("--open", action="store_true", dest="open_only",
                    help="list the unsettled tasks only (running, stale, queued); the totals still count "
                    "every task. Far fewer requests on a large ledger: no read per settled task")
    st.add_argument("--brief", action="store_true", help="one listing plus each task's latest claim (task id, holder); no settlement or "
                    "failure reads (elapsed_s and failure_reasons are not shown)")
    rt = sub.add_parser("retire", help="retire one sampler process now: release its claims, fence it")
    rt.add_argument("--store", required=True, help="store directory or s3:// URI (the samplers' store)")
    rt.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    rt.add_argument("--holder", required=True, help="the sampler id")
    rt.add_argument("--incarnation", help="only this incarnation (default: every one holding a claim)")
    rt.add_argument("--reason", default="operator")
    from yeto.cloud.s3_store import add_store_client_arguments, apply_store_client_arguments, describe_store_error

    add_store_client_arguments(st)
    add_store_client_arguments(rt)
    args = parser.parse_args(argv)
    apply_store_client_arguments(args)
    if args.command == "retire":
        print(json.dumps(retire(_objects_for(args.store), args.namespace, args.holder, args.incarnation,
                                reason=args.reason), sort_keys=True))
        return 0
    try:
        report = status(_objects_for(args.store), args.namespace, details=not args.brief,
                        settled=not args.open_only)
    except Exception as error:  # noqa: BLE001 - a store credential / endpoint error gets its hint
        message = describe_store_error(error, args.store) if args.store.startswith(("s3://", "r2://")) else None
        if message is None:
            raise
        print(f"[store_dispense] {message}", file=sys.stderr)
        return 2
    if args.log:
        with open(args.log, "w", encoding="utf-8") as handle:
            for task in report["tasks"]:
                handle.write(json.dumps({"event": "rl_dispense_task", **task}, sort_keys=True) + "\n")
    if args.json:
        json.dump(report, sys.stdout, indent=1, sort_keys=True)
        print()
    else:
        print(format_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
