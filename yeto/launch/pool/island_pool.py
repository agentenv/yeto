"""Provider-neutral, eviction-tolerant rollout island pool.

:class:`IslandPool` keeps ``target`` samplers ("islands") writing one buffer, on
machines a provider (:mod:`yeto.launch.pool.provider`) supplies. It was written as
the National Compute lease pool and keeps every behaviour of it:

* lease-bounded providers (National Compute): a member whose lease ends within
  ``replace_lead_s`` gets a replacement ordered on a free slot (make before
  break); the replacement writes a new shard (``<base>-<n>``) of the same buffer
  and continues the prompts of the shard it replaces (``continues_shard``); the
  old member is drained once the replacement is ready, and anyway
  ``end_margin_s`` before its lease end. A provider without leases reports no
  ``lease_until`` and none of this applies;
* every tick reads each member's status and, once its sampler is started, probes
  its node; :func:`~.status.classify` tells an eviction, a preemption notice, an
  expiry, an overdue lease, a lost node, a network blip, a crashed or stalled
  sampler and a failed status call apart;
* a gone member is retired: its shard is fenced (the work contract releases its
  claims at once), its machine is released and confirmed ended, and its data
  slot and shard go to a pending handoff that the next order continues. The
  fence comes first: while it fails the member stays ``fencing`` (the fence is
  tried again every tick; its machine is kept, nothing is handed on, no
  replacement is ordered). A machine that is gone anyway (its ticket ended, its
  lease is over, the pool stops) is released without the fence, but no sampler
  that continues the shard starts before the fence succeeded;
* a crashed sampler on a reachable node is restarted in place; a stalled engine
  is fenced (incarnation only) and restarted in place;
* orders are gated by a circuit breaker, a budget (run spend, billed nodes,
  orders) and an optional external gate (the controller's run budget);
* the patrol adopts any open machine of this run no live member owns;
* ``scale_path`` (a control file: target, retire list, seq, run id) changes the
  target of a running pool; a lowered target fences and drains the chosen
  members.

The pool is pure policy over :class:`PoolOps` (provision, start, probe, fence,
drain, balance) and a clock; :class:`ProviderPoolOps` builds the ops from an
:class:`~.provider.IslandProvider`, a :class:`~.provider.NodeRoute` and a
:class:`~.provider.Fencer`. A member's ``account`` is its provider slot (an int
for one provider; ``"<provider>:<slot>"`` for a :class:`~.provider.MultiProvider`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from yeto.breakers import events as breaker_events

from . import broker_plan as plans
from . import money
from . import status as el
from .migrate import PoolMoves

LEASE_HOURS = 4  # the default lease of a lease-bounded provider (National Compute)

METRICS_MISS_ALERT = 3  # probes in a row without engine /metrics before an event
METRICS_OFF_WHY = "metrics disabled: prometheus_client missing"  # the engine said so on its tape (probe tok=off)
PROGRESS_SLACK_S = 5.0  # tape age jitter (probe latency, whole seconds) that is not growth
PROVISIONING, STARTING, READY, DRAINING, GONE = "provisioning", "starting", "ready", "draining", "gone"
# a member the pool is retiring whose shard fence has not succeeded yet: its node is kept
# (not watched, not restarted), nothing of it is handed on, no replacement is ordered
FENCING = "fencing"
# What a provider's guard raises, told by class name (the pool imports no provider):
# a refusal sent nothing to the provider and is no provisioning failure; a halted slot
# (National Compute: the account, until an operator's ``clear-halt``) is skipped
REFUSED_ERRORS = ("NcRefused", "NodeLeased")  # NodeLeased: a node another run holds (node_lease)
HALTED_ERRORS = ("NcHalted",)
DEFERRED_ERRORS = ("NcReleaseDeferred",)  # the ticket ends on its own shortly: no delete now
OWNERSHIP_ERRORS = ("NcForeignTicketReleased", "NcDeleteUnconfirmed")  # a delete hit, or may have hit, a foreign ticket
# a provider refused to send a request (it would carry the wrong credentials): nothing is
# known of the machine, it is kept; the error's ``action`` is what an operator runs instead
BLOCKED_ERRORS = ("ProviderRequestRefused",)
# a blocked release keeps a billed machine: its critical alert is repeated this often
BLOCKED_REALERT_S = 3600.0
# a blocked member's ``drain_error``: this prefix, then the action (the billing banner prints it)
RELEASE_BY_HAND = "release refused in this environment; release it by hand: "


def release_by_hand(member: Any) -> str | None:
    """The by-hand release command of a member (or its state dict) whose release the
    provider refused to send, else None."""
    error = member.get("drain_error") if isinstance(member, dict) else getattr(member, "drain_error", None)
    return error[len(RELEASE_BY_HAND):] if isinstance(error, str) and error.startswith(RELEASE_BY_HAND) else None
SLOT_RETRY_S = 600.0  # a slot whose guard refused is tried again after this long
# the ops calls that change something (a machine, a sampler, the work contract): on the store
# control plane each runs only after the pool's store lock was confirmed (``GuardedOps``)
MUTATING_OPS = frozenset({"order", "start", "restart", "drain", "fence", "fence_incarnation", "request_drain",
                          "cancel_drain", "reassert_drain", "clear_stale_handoff", "pool_ended", "stop",
                          "stop_sampler", "load_release", "take_foreign", "write_leave"})
# a member of a pool the fleet's desired state removed is released once its sampler wrote its
# leave (it sees its fence), at the latest after this long; the pool then writes the leave
REMOVAL_LEAVE_WAIT_S = 90.0
POOL_REMOVED_LEAVE = "POOL_REMOVED"  # the leave reason the pool writes then


class GuardedOps:
    """The pool's ops on the store control plane: every call in :data:`MUTATING_OPS` first
    runs ``guard()`` (``StoreLock.guard``: raises ``LockLost`` / ``LockUnconfirmed``, both
    ``BaseException``, so no provider error handler counts them as a failed call). Reads
    (status, probe, balance, ...) pass through; a missing attribute stays missing."""

    def __init__(self, ops: Any, guard: Callable[[], None]) -> None:
        self.__dict__["_ops"], self.__dict__["_guard"] = ops, guard

    def __getattr__(self, name: str) -> Any:
        value = getattr(self.__dict__["_ops"], name)
        if name in MUTATING_OPS and callable(value):
            guard = self.__dict__["_guard"]

            def guarded(*args: Any, **kw: Any) -> Any:
                guard()
                return value(*args, **kw)

            return guarded
        return value


def error_is(error: BaseException, names: tuple[str, ...]) -> bool:
    return any(c.__name__ in names for c in type(error).__mro__)


FENCE_FAILED_EVERY = 10  # a fence that keeps failing: the first failure and every Nth send an event


@dataclass
class Member:
    account: Any  # the provider slot (National Compute: the account number)
    ticket: str
    shard: str
    state: str = PROVISIONING
    lease_until: float | None = None
    replaces: str | None = None  # ticket of the member this one replaces
    replaced_by: str | None = None
    created: float = 0.0
    data_slot: str | None = None  # "I/N": a replacement keeps the slot of the member it replaces
    replaces_shard: str | None = None  # its sampler continues that shard's prompts (continues_shard)
    # -- elastic bookkeeping
    granted: float | None = None  # first tick the ticket read active
    charged_to: float | None = None  # spend counted up to here
    hourly_ucr: int | None = None
    started: float | None = None  # sampler start (or the last in-place restart)
    joined: bool = False
    restarts: int = 0  # in-place restarts counted toward elastic.max_sampler_restarts
    ready_since: float | None = None  # this incarnation's sampler joined at
    ever_ready: bool = False  # a sampler on this node joined once (restarts before that are setup)
    unreachable_since: float | None = None
    # the last tick the unreachable grace was looked at (a failed probe, or a tick without a
    # probe): the grace counts only time that ends in a failed probe (None: not known, e.g.
    # after a pool restart; the next failed probe starts the grace anew)
    unreachable_seen: float | None = None
    status_fail_since: float | None = None
    alerted: list[str] = field(default_factory=list)  # one-shot events already sent
    predecessor_lost: bool = False  # the shard it continues has no live sampler to wait for
    predecessor_retired: bool = False  # at its start the pool had already retired that shard's sampler
    handed_off: bool = False  # a successor that continues this shard started (its sampler stops)
    # a fence of its shard that has not succeeded yet (why it was asked for): tried again every
    # tick, also after its node was released; no sampler that continues it starts before
    fence_pending: str | None = None
    fence_then: str | None = None  # what the fence holds back: "retire" / "scale" (None: nothing)
    fence_lost: bool = False  # the retire it holds back takes the shard's sampler for lost
    fence_failures: int = 0
    fence_since: float | None = None  # the first failure
    continues_from: str | None = None  # ticket of the member whose slot / shard this one took over
    fence_wait_since: float | None = None  # granted, its start held back by an owed fence since then
    end_reason: str | None = None
    drain_error: str | None = None
    config_error: str | None = None  # its sampler refused the config: kept as is until pool-retry
    tokens_seen: float | None = None  # the engine's generation-token counter at the last probe
    tokens_moved_at: float | None = None  # last probe it moved, or the engine was idle
    stall_failures: int = 0  # stall restarts in a row with no token progress between them
    # the pool fenced (or tried to fence) this sampler's incarnation for an in-place restart
    # (a stalled engine): an exit 0 that follows is the fenced sampler leaving, not the end
    # of the data. Only read when the ops cannot say why a sampler ended (no
    # ``exit_evidence``: the run store's lease and member records decide otherwise). Set
    # before the fence call and saved at once; cleared when a restart replaced the sampler,
    # at a pool-retry, and when the engine's token counter reads below ``fence_tokens`` (a
    # new engine process counts from zero: a restart whose call failed did replace the
    # sampler). Left set when in doubt: the cost is one more restart at the end of the data.
    fenced_for_restart: bool = False
    fence_tokens: float | None = None  # the engine's token counter when that fence was asked for
    metrics_misses: int = 0  # probes in a row of a running sampler whose engine /metrics did not read
    # scale down in "drain" mode: since when its sampler claims no new task (None: not retiring)
    retiring_since: float | None = None
    drain_seq: str | None = None  # the drain request its sampler answers (set by ops.request_drain)
    paused: bool = False  # pool-pause: no automatic action on it until pool-resume (manual)
    # pool-resume: the next sampler exit (e.g. a container a person stopped during the
    # pause) is restarted without counting toward max_sampler_restarts
    resumed: bool = False
    # sampler progress, from the probe (the tape grew: a group or a heartbeat; the engine
    # generated tokens): when it last moved (None: no signal read yet, e.g. a Modal call),
    # how many probes saw it move, and whether its newest tape line is a trainer wait
    progress_at: float | None = None
    progress_ticks: int = 0
    trainer_wait: bool = False
    # a start that failed for a transient reason (an ssh exit 255, a relay timeout) runs
    # again on the same node: retries spent, and not before this time
    start_retries: int = 0
    start_retry_at: float | None = None
    vram_alerts_seen: int = 0  # the sampler's high-VRAM alerts already reported (probe)
    absent_seen: bool = False  # the last probe of its ready sampler found no container


class PoolOps(Protocol):
    def order(self, account: Any) -> str: ...  # ticket id
    def poll(self, member: Member) -> Any: ...  # el.LeaseStatus, or ("active"/"waiting"/"ended", lease_until)
    def start(self, member: Member, shards: list[str]) -> None: ...  # bootstrap + sampler
    def ready(self, member: Member) -> bool: ...  # used when ops has no ``probe``
    def drain(self, member: Member) -> None: ...  # stop sampler, release node, delete own ticket, confirm ended
    def balance(self) -> int | None: ...
    def account_free(self, account: Any) -> bool: ...
    # optional (``getattr``): probe(member) -> el.Probe; restart(member, shards); fence(member);
    # fence_incarnation(member) (lease only, no handoff: a stalled engine restarted in place);
    # run_tickets() -> [(account, ticket)] open tickets of this run in the ledger;
    # slot_halt(account) -> why the slot takes no order / release now (None: it does);
    # exit_evidence(member) -> what the run's store says about a sampler that ended with
    # exit 0 (R2DataPath.exit_evidence; None: this data path keeps no such record);
    # shard_ended(shard) -> None, or who ended that shard's data in the run's store (a new
    # member never gets such a shard name: R2DataPath.shard_ended);
    # clear_stale_handoff(member, keep) -> the stop request set aside before a start, or None;
    # scale down in "drain" mode: request_drain(member) (its sampler claims no new task),
    # drained(member) -> bool (it holds no task claim any more), cancel_drain(member);
    # pool_ended(why) -> the pool is stopped (nothing is started or replaced any more):
    # free what outlives its members (a Modal pool's deployed app); called after the
    # stop's drains, again by drain_all until it succeeds; it must be idempotent
    # run_ended() -> None, or why the run this pool serves is over (an engine pool:
    # yeto.launch.nc.engine_role.RunEndWatch); read every tick, the pool then stops
    # ops_state() -> a JSON object the pool saves with its state (``ops_state``), handed back
    # to restore_ops_state(doc) when the state is loaded (an engine pool's port slots)


@dataclass
class PoolConfig:
    target: int
    accounts: list[Any]  # the provider slots (one machine per slot at a time)
    shard_base: str
    lease_s: float = LEASE_HOURS * 3600
    replace_lead_s: float = 60 * 60
    # replace_lead_s "auto": the lead is the member's offer's measured p90 order-to-ready time
    # plus a margin (IslandPool.offer_ledger); replace_lead_s is the prior until it has enough
    replace_lead_auto: bool = False
    end_margin_s: float = 10 * 60
    stop_below_ucr: int = 20_000_000
    min_balance_to_order_ucr: int | None = None  # default: one hour of a node + the stop line
    shard_limit: int | None = None  # shard indexes 0..N-1 only (buffer shards, tunnel ports)
    # with the store shard allocator (``IslandPool.control``): shard indexes below N only (one
    # tunnel port per index); ``shard_limit`` (a lifelong order cap) does not apply there
    index_limit: int | None = None
    data_slots: int | None = None  # N: members split the prompts "I/N" (None: every member reads all)
    elastic: el.ElasticConfig = field(default_factory=el.ElasticConfig)
    # an open ticket of this run that no member owns is adopted; True deletes it instead
    release_orphans: bool = False
    # one node hour in the provider's cost unit, when the provider reports no rate
    # (budget gate, order floor); the National Compute config uses the MI355X rate
    hourly_cost: float = 0
    # what logs, events and status call a slot: "account" (National Compute: the slot is an
    # NC account) or "slot" (Modal / Daytona / sky: a plain index, not an account)
    slot_name: str = "account"
    # Explicit store-backed allocation needs a trainer-visible member table before a sampler may start.
    dynamic_shards: bool = False

    def hourly(self) -> float:
        return self.hourly_cost

    def order_floor(self) -> float:
        if self.min_balance_to_order_ucr is not None:
            return self.min_balance_to_order_ucr
        return self.stop_below_ucr + self.hourly()


def is_config_error(error: BaseException) -> bool:
    """A start failure that fails the same way on any node: the agentic setup
    (``SetupError``: image pull, keys, Harbor), or an error that says so
    (``config_error = True``). The node is kept for ``pool-retry``."""
    return type(error).__name__ == "SetupError" or bool(getattr(error, "config_error", False))


def is_transient_start_error(error: BaseException) -> bool:
    """A start failure worth running the (idempotent) start again on the same node:
    anything but a configuration error or a refusal of the spec / arguments
    (``ValueError`` / ``TypeError`` / ``LookupError``: the same on every attempt). An
    ssh exit 255 or a relay read timeout raises ``CalledProcessError`` /
    ``TimeoutExpired`` / ``OSError`` or a provider ``RuntimeError``."""
    if is_config_error(error):
        return False
    return not isinstance(error, (ValueError, TypeError, LookupError))


# a sampler that ends before it joined with one of these in its reason failed its own start
# checks (``yeto.rl.engine.sampler_checks.SamplerLoadFatal``: e.g. the engine is not in the
# image, the model does not load): deterministic, it fails the same way on the next node. An
# eviction, a lost node or a Modal queue says nothing like it and stays an infra failure.
FATAL_START_MARKERS = ("SamplerLoadFatal",)


def is_fatal_start(detail: Any) -> bool:
    """``detail`` (an end reason, a start error) names a deterministic sampler start failure."""
    return bool(detail) and any(marker in str(detail) for marker in FATAL_START_MARKERS)


# a sampler that refused its own spec says so in its stderr (``engine_sampler_entry.
# SPEC_REJECTED_MARKER``, exit 2; the verl sampler's own line): the spec is the same on every
# node, so the pool fails at the first one instead of ordering again (no ticket is reordered)
SPEC_REJECTED_MARKERS = ("[engine-sampler] spec rejected:", "[yeto-verl] sampler spec rejected:")


def is_spec_rejected(detail: Any) -> bool:
    """``detail`` (an end reason with the sampler's stderr tail) says the sampler refused its spec."""
    return bool(detail) and any(marker in str(detail) for marker in SPEC_REJECTED_MARKERS)


def reclaimable_numbers(base: str, next_shard: int, members: list[dict[str, Any]], *, pending: Any = (),
                        retired: Any = (), free: Any = ()) -> list[int]:
    """:meth:`IslandPool.reclaimable_shards` over a state document's fields (``members`` as
    saved): the numbers below ``next_shard`` whose every member ended before its sampler was
    ever ready, that no live member holds and that nothing continues or retired."""
    held = {m.get("shard") for m in members if m.get("state") != GONE}
    held |= {m.get("replaces_shard") for m in members if m.get("replaces_shard")}
    held |= {str(p.get("shard")) for p in pending or () if isinstance(p, dict) and p.get("shard")}
    held |= set(retired or ())
    out = []
    for n in range(int(next_shard)):
        shard = f"{base}-{n}"
        mine = [m for m in members if m.get("shard") == shard]
        if n in set(free or ()) or shard in held or not mine:
            continue  # given back already / still used / no record of who had it: not reused
        if all(m.get("state") == GONE and not m.get("joined") and not m.get("ever_ready") for m in mine):
            out.append(n)
    return out


# failures that fail a pool at the first one (``_fatal_start(at_once=...)``): what happened, the way out
AT_ONCE_FAILURES = {
    "sampler_spec_rejected": ("the sampler refused its spec",
                              "fix the sampler spec (yeto run up --dry-run checks it), then start the run again"),
    "provider_app_gone": ("the provider's app is gone and could not be deployed again",
                          "check the provider account (an app stopped or deleted from outside the pool), "
                          "then start the run again"),
}


def shard_room_refusal(pool: Any) -> str | None:
    """Why a restarted pool with no live member could never order (``yeto run up``'s
    preflight), or None: on the local numbering, no number is left under ``shard_limit``,
    none was given back and no earlier member's shard can be (:meth:`IslandPool.reclaimable_shards`:
    every sampler there ended before it was ever ready; the pool asks the run's store
    before it reuses one). The way out: a new ``run_prefix`` or a reset state file."""
    limit = pool.config.shard_limit
    if getattr(pool, "control", None) is not None or limit is None or pool.live():
        return None
    room = max(0, limit - pool.next_shard) + len(pool.free_shards) + len(pool.reclaimable_shards())
    if room:
        return None
    where = f" ({pool.state_path})" if getattr(pool, "state_path", None) else ""
    return (f"every shard number under shard_limit {limit} ({pool.config.shard_base}-0.."
            f"{pool.config.shard_base}-{limit - 1}) was used by an earlier run up and none can be given back "
            f"(a sampler joined there, or another holder keeps it), so the pool would refuse every order: start "
            f"the run with a new run_prefix (fresh shards), or, once nothing of this run is live, reset the pool's "
            f"state file{where}; or raise shard_limit together with the trainer's buffer shards")


@dataclass(frozen=True)
class RestartCheck:
    """:func:`restart_refusal`: why ``yeto run up`` refuses to drive the pool again
    (None: it may), and the pool budget with the orders an earlier run up lost before
    ready forgiven (a copy; ``forgiven``: their tickets)."""

    refusal: str | None = None
    budget: Any = None
    forgiven: tuple[str, ...] = ()


def restart_refusal(pool: Any, name: str, *, drive: bool = True) -> RestartCheck:
    """The one check of a pool restored from its state that ``yeto run up`` refuses on
    (:meth:`yeto.rl.up.Run._restart_stopped_pool`) and ``nc pool --dry-run`` reports, so
    a dry run says what the run up would refuse. Read only: nothing in ``pool`` changes.

    A pool that finished its run: nothing. Any other: no shard number left
    (:func:`shard_room_refusal`). A stopped pool the run up drives again (``drive``; False:
    a pool it leaves stopped, a fleet island an earlier trip stopped): a member still live
    (the stop has not finished), and the pool budget over the whole run (``max_orders``,
    the run spend caps) refusing its first order."""
    if getattr(pool, "finished", None):
        return RestartCheck()
    exhausted = shard_room_refusal(pool) if hasattr(pool, "reclaimable_shards") else None
    if exhausted:
        return RestartCheck(f"pool {name}: {exhausted}")
    if not pool.stopped or not drive:
        return RestartCheck()
    released = getattr(pool, "manual_released", None) or {}
    # a member released by hand (`nc down` / `delete-ticket` with no loop running) is no
    # unfinished stop: the first tick reads its ticket ended and drops it
    live = [m.ticket for m in pool.live() if m.ticket not in released]
    if live:
        return RestartCheck(
            f"pool {name} is stopped ({pool.stopped}) but still holds live member(s) {live}: an earlier "
            "stop has not finished releasing them, and a stopped pool orders nothing, so the trainer would "
            "wait for samples that never come. Run `yeto run down --config <run.json>` first (it waits "
            "for the release), then `yeto run up` again")
    budget = getattr(pool, "budget", None)
    forgiven: list[str] = []
    if budget is not None and hasattr(budget, "forgive_failed_orders"):  # on a copy: a refusal changes nothing
        import copy  # noqa: PLC0415

        budget = copy.deepcopy(budget)
        forgiven = budget.forgive_failed_orders(pool.members)
    refused = None if budget is None else budget.refusal(pool.ecfg, billed_nodes=0, target=pool.config.target,
                                                        hourly_ucr=pool.config.hourly())
    if refused:
        refused = (f"pool {name} would refuse every order: {refused}. elastic.max_orders and "
                   "elastic.max_run_spend_ucr / max_run_spend_usd count over the WHOLE run (every earlier run up "
                   "included, but for max_orders the orders lost before their sampler was ever ready), so a "
                   "restarted run starts at the totals it already reached. Raise the limit in the "
                   "pool config (or start a new run name), then `yeto run up` again")
    return RestartCheck(refused, budget, tuple(forgiven))


def forgiven_note(name: str, forgiven: Sequence[str]) -> str:
    return (f"pool {name}: {len(forgiven)} order(s) of an earlier run up lost their node before the sampler "
            f"was ever ready ({', '.join(forgiven)}): not counted against elastic.max_orders any more")


START_RETRIES = 3  # transient start failures retried in place before the node is retired
START_RETRY_S = 30.0  # first retry delay; doubled for every further retry

SLOW_TICK_S = 60.0  # a tick longer than this is logged
CONTROL_POLL_S = 1.0  # the loop's wait between ticks checks the control file this often


@dataclass
class IslandPool(PoolMoves):
    config: PoolConfig
    ops: PoolOps
    clock: Callable[[], float] = time.time
    log: Callable[[str], None] = print
    events: el.EventLog | None = None
    members: list[Member] = field(default_factory=list)
    next_shard: int = 0
    # shard numbers below ``next_shard`` given back (:meth:`_reclaim_shards`; the local
    # state's numbering only): ordered again, lowest first, before ``next_shard``
    free_shards: list[int] = field(default_factory=list)
    _reclaim_seen: Any = None  # the members a reclaim last looked at (no store listing per tick)
    stopped: str | None = None
    finished: str | None = None  # a sampler ended normally (data ended): nothing is ordered again
    halted: str | None = None  # a configuration error: no order, restart or fence until retry()
    # members in a row whose sampler failed its start checks before it joined (is_fatal_start);
    # a joined sampler resets it. At elastic.breaker_failures the pool fails (``failed``)
    fatal_starts: int = 0
    failed: str | None = None  # deterministic start failures: halted for good, run up stops its island
    pending: list[dict[str, Any]] = field(default_factory=list)  # handoffs the next orders continue
    breaker: el.Breaker = field(default_factory=el.Breaker)
    budget: el.Budget = field(default_factory=el.Budget)
    _refused: str | None = None
    _refused_by_breaker: bool = False  # the last refusal was the order breaker's (failed orders: the market)
    _capped: el.Refusal | None = None  # the cap behind the last gate refusal (node / order / spend)
    _slot_hold: dict[Any, float] = field(default_factory=dict)  # slot -> its guard refused: not before
    # slot -> when an order on it last failed: tried after the slots that did not fail, so one
    # broken slot cannot be first in line every tick and trip the breaker while others idle
    _order_failed: dict[Any, float] = field(default_factory=dict)
    _slot_halts: dict[Any, dict[str, Any]] = field(default_factory=dict)  # halted slots already reported
    _drain_hold: dict[str, float] = field(default_factory=dict)  # ticket -> no drain retry before
    _drain_on_halt: set[str] = field(default_factory=set)  # held tickets whose slot is halted: retried on lift
    _blocked_at: dict[str, tuple[float, float]] = field(default_factory=dict)  # ticket -> (first, last alert)
    _unsaved_fences: set[str] = field(default_factory=set)  # fenced, success not saved: nothing continues them
    _save_failures: int = 0  # consecutive failed saves (state_save_failing once per streak)
    _short: Any = None  # the halted slots of the last ``slots_below_target`` alert
    _starts: dict[str, Any] = field(default_factory=dict)  # ticket -> Future of a background start
    _give_back: set[str] = field(default_factory=set)  # lost before a grant: its number goes on once released
    _skipped_shards: list[str] = field(default_factory=list)  # shards passed over: their data had ended
    _shard_check_failed: bool = False  # a shard check failed (reported once)
    _executor: Any = None
    state_path: Path | None = None  # saved right after every order
    _recheck: set[str] = field(default_factory=set)  # restored STARTING members: probe before a new start
    _loaded_ops_state: Any = None  # the state's ops_state as loaded (kept by ops without the hooks)
    # member_unscheduled reports sent per ticket (not in the state file: a restored pool
    # rebuilds the count from the time the member has waited, see _unscheduled)
    _unscheduled_reports: dict[str, int] = field(default_factory=dict)
    # ``pool-scale``: the control file the running loop reads every tick (target, retire tickets)
    scale_path: Path | None = None
    scale_run: str | None = None  # the run id the scale file must carry (None: not checked)
    scale_seq: int = 0  # the last scale request whose ``retire`` list was applied
    shrink: int = 0  # members a lowered target still has to release
    _retire_req: list[str] = field(default_factory=list)
    scale_mode: str | None = None  # the last scale request's scale-down mode (None: elastic.scale_down)
    # the capacity broker's offer mix and refill offer from the scale file (None: no broker plan,
    # the pool orders as always; broker_plan)
    broker_plan: plans.Plan | None = None
    _plan_orders: dict[str, int] = field(default_factory=dict)  # orders per offer since broker_plan was read
    _no_account: str | None = None  # the last "no free account" refusal reported
    # the control file's manual entries: tickets a person released (``nc down``) and whether
    # the target was lowered for them already; paused tickets and those holding no tasks
    manual_released: dict[str, Any] = field(default_factory=dict)
    paused_req: set[str] = field(default_factory=set)
    # the run this state belongs to (``{"run", "run_prefix"}``, :func:`yeto.launch.nc.pool_run.state_owner`):
    # a pool of another run sharing the state dir and shard_base never takes it over. None: not recorded
    owner: dict[str, Any] | None = None
    hold_req: set[str] = field(default_factory=set)
    _warned: set[str] = field(default_factory=set)
    # () -> why no order may be placed now (None: allowed): the controller's run budget
    gate: Callable[[], str | None] | None = None
    # members whose ticket read and node probe run at once at the start of a tick (one
    # round trip each: 16 serial ssh probes of 2-30 s made one tick minutes long); 1: serial
    watch_parallel: int = 16
    _polled: dict[str, Any] = field(default_factory=dict)  # this tick's prefetched results by ticket
    _probed: dict[str, Any] = field(default_factory=dict)
    _watch_pool: Any = None
    last_tick_s: float | None = None  # wall time of the last tick (status, dashboard)
    start_retries: int = START_RETRIES
    start_retry_s: float = START_RETRY_S
    _scale_stamp: Any = None  # (mtime_ns, size) of the control file at its last read
    _ended_done: bool = False  # ops.pool_ended succeeded for the current stop
    # the store control plane (``store_state.PoolControl``: the pool's store lock, state
    # document and shard allocator). None (the default): the local state file and the
    # pool's own ``next_shard`` / ``shard_limit``, as before
    control: Any = None
    # why this pool stopped driving without a drain (its store lock went to another
    # controller, or a detach): its machines are someone else's to drive now
    detached: str | None = None
    _reserved_shard: int | None = None  # a number the allocator issued that no order took yet
    # releases run in the background (the fleet control plane's pool worker: a tick only
    # decides; a release that hangs in a provider call never holds the tick). False (the
    # default): ``ops.drain`` runs in the tick, as before. A stop always releases in line.
    async_release: bool = False
    _releases: dict[str, Any] = field(default_factory=dict)  # ticket -> Future of a background release
    _release_pool: Any = None
    release_wait_s: float = 60.0  # the stop's wait for a background release still running
    retired_shards: list[str] = field(default_factory=list)  # shards ended for good (a removed pool's)
    # the offer ledger as this pool feeds and reads it (offer_ledger.PoolLedger; None: not kept)
    offer_ledger: Any = None
    # machines moving to / from another pool (capacity broker phase 2, ``migrate``): saved under
    # ``moves`` only while there is one; ``move_box``: the hand-over box (None: ``migrate.box_of``)
    moves: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    move_box: Any = None
    # a pool the fleet's desired state removed (``yeto fleet apply``): a member it fences is
    # released only once its sampler wrote its leave, or after ``removal_leave_wait_s`` (the
    # pool then writes it, reason POOL_REMOVED), so the run's store says why each one left
    removing: bool = False
    removal_leave_wait_s: float = REMOVAL_LEAVE_WAIT_S
    _leave_wait: dict[str, float] = field(default_factory=dict)  # ticket -> released at the latest
    # a rolling replacement (``yeto fleet apply`` changed the pool's config): members still on
    # the old config, replaced one at a time (``_roll``)
    roll_tickets: list[str] = field(default_factory=list)

    def _control_stamp(self) -> Any:
        if self.scale_path is None:
            return None
        try:
            st = self.scale_path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def control_changed(self) -> bool:
        """The control file (pause / resume / scale) changed since it was last read."""
        return self._control_stamp() != self._scale_stamp

    def wait(self, event: Any, interval: float, *, poll_s: float = CONTROL_POLL_S) -> bool:
        """Wait up to ``interval`` for the next tick: ``event`` set (True) or a control
        file change (False) ends the wait at once, so a pause, resume or scale takes
        effect within ``poll_s`` instead of a whole tick interval."""
        left = float(interval)
        while left > 0:  # counted in slices, not by the clock (an injected event's wait may not block)
            step = min(poll_s, left)
            if event.wait(step):
                return True
            if self.control_changed():
                return False
            left -= step
        return bool(event.is_set())

    def _paused_now(self, m: Member) -> bool:
        """Read the control file again (when it changed) right before an automatic action
        on ``m``: a pause written while this tick ran holds already."""
        if self.control_changed():
            self.apply_scale()
        return m.paused

    def __post_init__(self) -> None:
        if self.events is None:
            self.events = el.EventLog(log=self.log, clock=self.clock)
        if self.control is not None and not isinstance(self.ops, GuardedOps):
            self.ops = GuardedOps(self.ops, self._guard_store)

    def _guard_store(self) -> None:
        """:class:`GuardedOps`' check: a detached pool changes nothing any more (a tick that
        resumes after the controller gave up on it, a background release), then the store lock."""
        if self.detached is not None:
            from .store_lock import LockReleased  # noqa: PLC0415

            raise LockReleased(self.control.lock.prefix, self.control.lock.token, f"the pool is detached ({self.detached})")
        self.control.lock.guard()

    @property
    def ecfg(self) -> el.ElasticConfig:
        return self.config.elastic

    def _event(self, name: str, **detail: Any) -> None:
        assert self.events is not None
        if "account" in detail:  # ``account`` kept for old readers; ``slot`` + ``slot_name`` name it
            detail = dict(detail, slot=detail["account"], slot_name=self.config.slot_name)
        self.events(name, **detail)

    # -- helpers -------------------------------------------------------------
    def live(self) -> list[Member]:
        return [m for m in self.members if m.state != GONE]

    def shards(self) -> list[str]:
        return [m.shard for m in self.members if m.state != GONE]

    def _free_slot(self) -> str | None:
        """The lowest data slot no live member holds (None without ``data_slots``)."""
        count = self.config.data_slots
        if not count:
            return None
        held = {m.data_slot for m in self.live() if m.replaced_by is None}
        held |= {p.get("data_slot") for p in self.pending}
        for index in range(int(count)):
            if f"{index}/{count}" not in held:
                return f"{index}/{count}"
        raise RuntimeError(f"pool: every one of the {count} data slots is held; target exceeds data_slots")

    def _slot_halt(self, account: Any) -> dict[str, Any] | None:
        """Why the provider takes no order or release on the slot (``ops.slot_halt``), None
        when it does or when the ops cannot tell. A failed read is no evidence the halt was
        lifted: the slot keeps the halt it is known to have (None if none is known)."""
        read = getattr(self.ops, "slot_halt", None)
        if read is None:
            return None
        try:
            halt = read(account)
        except Exception as error:  # noqa: BLE001 - an order on it is refused by the guard anyway
            self.log(f"pool: halt state of {self.config.slot_name} {account} unreadable: {error!r}"[:300])
            return self._slot_halts.get(account)
        return dict(halt) if halt else None

    def _note_halt(self, account: Any, halt: dict[str, Any]) -> None:
        """A halted slot: one alert, and the slot is left out until the halt is lifted."""
        if account in self._slot_halts:
            return
        self._slot_halts[account] = halt
        name = self.config.slot_name
        self.log(f"pool: WARNING: {name} {account} is HALTED ({halt.get('halt')}): the pool orders and releases "
                 f"nothing on it until an operator lifts the halt"[:400])
        self._event("slot_halted", level="alert", account=account, reason=str(halt.get("halt"))[:300],
                    expected_ticket=halt.get("expected_ticket"), released_ticket=halt.get("released_ticket"),
                    members=[m.ticket for m in self.live() if m.account == account],
                    action=f"check the {name} (which ticket was released, whose it is), then lift the halt: "
                           f"python -m yeto.launch.nc clear-halt --account {account} --yes")

    def _halt_lifted(self, account: Any) -> None:
        if self._slot_halts.pop(account, None) is not None:
            self._slot_hold.pop(account, None)
            self._event("slot_halt_cleared", account=account)

    def _free_account(self) -> int | None:
        now = self.clock()
        busy = {m.account for m in self.live()}
        if self.moves:  # a slot held for a machine moving in
            busy |= {r["account"] for r in self.moves.get("in", {}).values()}
        can_tell = getattr(self.ops, "slot_halt", None) is not None
        failed = self._order_failed
        for account in sorted(self.config.accounts, key=lambda a: failed.get(a, float("-inf"))):
            halt = self._slot_halt(account)
            if halt is not None:
                self._note_halt(account, halt)
                continue
            if can_tell:
                self._halt_lifted(account)
            if account in busy or self._slot_hold.get(account, 0.0) > now:
                continue
            if self.ops.account_free(account):
                return account
        return None

    def _guard_refused(self, account: Any, error: BaseException, now: float) -> None:
        """The provider's guard refused an order on the slot (nothing was sent): no
        provisioning failure. The slot is left out for ``SLOT_RETRY_S``."""
        self._slot_hold[account] = now + SLOT_RETRY_S
        if error_is(error, HALTED_ERRORS):
            self._note_halt(account, {"halt": str(error)[:300]})
        else:
            self._event("order_refused_by_guard", account=account, error=repr(error)[:300], retry_in_s=SLOT_RETRY_S)

    def _slots_short(self) -> None:
        """Halted slots leave fewer usable slots than the target: a higher alert (a
        replacement has no free slot, so a lease end leaves a gap)."""
        halted = sorted(self._slot_halts, key=str)
        usable = len(self.config.accounts) - len(halted)
        key = tuple(halted) if halted and usable < self.config.target else None
        if key is not None and key != self._short:
            name = self.config.slot_name
            self.log(f"pool: CRITICAL: {usable} usable {name}(s) for target {self.config.target} "
                     f"({name}s {halted} halted): the pool runs short")
            self._event("slots_below_target", level="critical", usable=usable, target=self.config.target,
                        halted=halted, slot_name=name,
                        detail=(f"{usable} usable {name}(s) for target {self.config.target}: the pool cannot hold "
                                f"its target, and a node at its lease end has no free {name} for its replacement "
                                "(a gap in sampling)"),
                        action="lift the halt(s) once checked (clear-halt), add slots, or lower the target")
        self._short = key

    def _gate(self, now: float) -> str | None:
        """Why no order may be placed now (breaker, budget), None when one may."""
        if self.breaker.tripped:
            return "breaker tripped"
        if not self.breaker.allows(now):
            return f"breaker open for {self.breaker.open_until - now:.0f}s"
        billed = len(self.live())
        if self.ecfg.max_nodes is None:  # the default cap (2 x target) leaves out nodes a scale down drains
            billed -= len(self.retiring())
        self._capped = self.budget.check(self.ecfg, billed_nodes=billed, target=self.config.target,
                                         hourly_ucr=self.config.hourly())
        refused = None if self._capped is None else self._capped.why
        if refused is None and self.gate is not None:
            try:
                refused = self.gate()
            except Exception as error:  # noqa: BLE001 - an unreadable budget refuses, never crashes the pool
                refused = f"run budget unreadable: {error!r}"[:300]
        return refused

    def order_block(self) -> str | None:
        """Why the pool's last order attempt was refused for a reason of its own, not the
        market's: the balance under the order floor, a budget or run budget refusal, no free
        slot, a shard or handoff wait (the capacity broker counts no spot gap for such a pool,
        ``broker_plan.blocked_pools``). None: the last attempt ordered, or only the order
        breaker (failed orders: the market) held it back."""
        if self._refused is not None:
            return None if self._refused_by_breaker else self._refused
        return self._no_account

    def _order(self, replaces: Member | None = None) -> Member | None:
        if self.config.dynamic_shards and getattr(self.control, "members", None) is None:
            raise RuntimeError("dynamic_shards cannot order without the store allocator and member table")
        now = self.clock()
        balance = self.ops.balance()
        if balance is not None and balance < self.config.order_floor():
            refused = f"balance below the order floor {self.config.order_floor()}"
            if refused != self._refused:  # once per change, not every tick (the balance moves)
                self.log(f"pool: balance {balance} < order floor {self.config.order_floor()}: not ordering")
                self._event("order_refused", why=refused, balance=balance,
                            replaces=replaces.ticket if replaces else None)
            self._refused, self._refused_by_breaker = refused, False
            return None
        refused = self._gate(now)
        # by what refused, not by its text: a budget gate's reason may say "breaker" too
        self._refused_by_breaker = bool(refused) and (self.breaker.tripped or not self.breaker.allows(now))
        if refused:
            if refused != self._refused and not refused.startswith("breaker open"):
                self.log(f"pool: {refused}: not ordering")
                self._event("order_refused", why=refused)
                capped = self._capped
                if capped is not None and capped.why == refused:
                    self._trip(capped.breaker, capped.value, capped.limit, "pause", detail=refused,
                               unit=capped.unit, legacy_event="order_refused")
            self._refused = refused
            return None
        self._refused = None
        account = self._free_account()
        if account is None:
            refused = (f"no free slot: {len(self.live())} of {len(self.config.accounts)} slots (the pool's "
                       f"'{self.config.slot_name}s') hold a machine of this pool (one per slot), target {self.config.target}")
            if self._slot_halts:
                refused += f"; halted (clear-halt needed): {sorted(self._slot_halts, key=str)}"
            if refused != self._no_account:  # once per change, not every tick
                self._event("order_refused", why=refused)
            self._no_account = refused
            return None
        self._no_account = None
        handoff = None
        if replaces is None and self.pending:
            # a handoff whose origin's fence is still owed is not ordered for (its node would
            # sit granted, billed and unstarted), except in the first fence_order_ahead_s
            handoff = next((p for p in self.pending if not self._handoff_waits_for_fence(p, now)), None)
            if handoff is None:
                refused = (f"{len(self.pending)} handoff(s) wait for a shard fence that keeps failing or whose "
                           "success cannot be saved: nothing is ordered to continue an unfenced shard")
                if refused != self._refused:
                    self._event("order_refused", why=refused)
                self._refused = refused
                return None
        if self.control is not None:
            number = self._store_shard()
            if isinstance(number, str):
                if number != self._refused:
                    self.log(f"pool: {number}: not ordering")
                    self._event("order_refused", why=number)
                self._refused = number
                return None
            self.next_shard = number
        else:
            self._skip_ended_shards()
            if self._past_shard_limit():
                self._reclaim_shards()
        number = self._own_shard_number()
        if self.control is None and self._past_shard_limit():
            refused = (f"shard {self.config.shard_base}-{number} is past shard_limit "
                       f"{self.config.shard_limit} (the trainer's buffer shards / the tunnel ports)")
            if self._skipped_shards:
                refused += (f"; skipped because their data already ended in the run's store: "
                            f"{', '.join(self._skipped_shards)} (a new run_prefix gives fresh shards)")
            if refused != self._refused:
                self._shards_exhausted(refused)
            self._refused = refused
            return None
        shard = f"{self.config.shard_base}-{number}"
        self._prefer_offer(replaces)
        ticket = None
        while ticket is None:
            try:
                ticket = self.ops.order(account)
            except Exception as error:  # noqa: BLE001 - an order failure is counted, never fatal
                if error_is(error, REFUSED_ERRORS):  # a guard: nothing was sent; the next slot is tried
                    self._guard_refused(account, error, now)
                    account = self._free_account()
                    if account is None:
                        return None
                    continue
                offer = getattr(getattr(self.ops, "provider", None), "last_offer_key", None)  # sky: the offer tried
                self._event("order_failed", account=account, error=repr(error)[:300],
                            **({"offer": offer} if isinstance(offer, str) else {}))
                self._order_failed[account] = now
                fallback = getattr(self.ops, "has_fallback_offer", None)
                if fallback is not None and fallback():  # an (slot, offer) failure: that offer cools down
                    self._event("offer_failed", account=account)
                    return None
                self._fail(now, f"order on {self.config.slot_name} {account}")
                return None
        self._order_failed.pop(account, None)
        offer_of = self._offer_of()
        if offer_of is not None:  # counted against the broker plan's added nodes
            key = offer_of(ticket)
            if key is not None:
                self._plan_orders[key] = self._plan_orders.get(key, 0) + 1
        if account in self._slot_halts and getattr(self.ops, "slot_halt", None) is None:
            self._halt_lifted(account)  # ops that cannot tell: an order went through again
        self._own_shard_taken(number)
        self._reserved_shard = None
        self.budget.orders += 1
        if handoff is not None:
            self.pending.remove(handoff)
        if replaces is not None:
            slot, continues, lost = replaces.data_slot, replaces.shard, False
        elif handoff is not None:
            slot, continues, lost = handoff.get("data_slot"), handoff.get("shard"), bool(handoff.get("lost"))
        else:
            slot, continues, lost = self._free_slot(), None, False
        origin = replaces.ticket if replaces else None if handoff is None else handoff.get("from")
        member = Member(account, ticket, shard, created=now, replaces=replaces.ticket if replaces else None,
                        data_slot=slot, replaces_shard=continues, predecessor_lost=lost, continues_from=origin)
        if replaces:
            replaces.replaced_by = ticket
        self.members.append(member)
        self._save_now()
        self.log(f"pool: ordered {ticket} on {self.config.slot_name} {account} shard {shard}"
                 + (f" (replaces {replaces.ticket})" if replaces else "")
                 + (f" (continues {continues})" if continues and not replaces else ""))
        self._event("ordered", ticket=ticket, account=account, shard=shard, data_slot=slot,
                    continues_shard=continues, replaces=replaces.ticket if replaces else None)
        return member

    def _store_shard(self) -> int | str:
        """The shard number of the next member from the store allocator (``control``): the
        number held back in this process, else a fresh one (at least ``next_shard``),
        skipping numbers whose data already ended in the run's store. A number is held back
        when the order that took it raised (no ticket), or when its order returned a ticket
        that was lost before any grant with no sampler started and no record in its shard
        (:meth:`_shard_never_used`, ``shard_given_back``). A number a member was granted on,
        started on or wrote to stays that member's: what replaces it gets a fresh number (or
        continues the shard through a handoff). After a restart or a takeover, numbers no
        member holds are ended for good instead (:meth:`end_unused_shards`).
        A string: why there is none (the store did not answer, or the number is past
        ``config.index_limit``, the tunnel ports). The allocator never issues a number twice,
        so there is no lifelong ``shard_limit`` here."""
        check = getattr(self.ops, "shard_ended", None)
        for _ in range(64):
            if self._reserved_shard is None:
                try:
                    self._reserved_shard = self.control.allocator.allocate(
                        floor=self.next_shard, token=self.control.lock.token, base=self.config.shard_base)
                except Exception as error:  # noqa: BLE001 - nothing is ordered without a number
                    return f"the store shard allocator did not answer ({error!r})"[:300]
            number = self._reserved_shard
            limit = getattr(self.config, "index_limit", None)
            if limit is not None and number >= limit:
                self._shard_budget_exhausted(number, limit)
                return (f"shard {self.config.shard_base}-{number} is past the pool's index limit {limit} "
                        "(one tunnel port per shard index)")
            shard = f"{self.config.shard_base}-{number}"
            try:
                ended = check(shard) if check is not None else None
            except Exception:  # noqa: BLE001 - a sampler on an ended shard reports it itself
                ended = None
            if not ended:
                return number
            self._event("shard_skipped", shard=shard, why="data ended in the store")
            self._skipped_shards.append(shard)
            self._reserved_shard = None
            self.next_shard = number + 1
        return "64 shard numbers in a row had ended data"

    def _shard_budget_exhausted(self, number: int, limit: int) -> None:
        """Every shard index below ``limit`` was issued: ``pool_shard_budget_exhausted`` once
        (ended, used and the limit), never a silent stall."""
        if "shard_budget" in self._warned:
            return
        self._warned.add("shard_budget")
        try:
            ended = len(self.control.allocator.ended_shards())
        except Exception:  # noqa: BLE001 - the counts are information
            ended = None
        used = len({m.shard for m in self.members if m.shard})
        self.log(f"pool: CRITICAL: no shard index left below the index limit {limit} ({used} used by members, "
                 f"{ended} ended unused): nothing more is ordered; widen the tunnel port range or start a new run")
        self._event("pool_shard_budget_exhausted", level="critical", ended=ended, used=used, limit=limit,
                    next=number)

    def end_unused_shards(self) -> list[str]:
        """On a takeover (store control plane): the shard numbers the allocator issued to this
        pool that no member holds (an order that never went through: a controller that died or
        detached between the number and the order) are ended for good. Each gets the
        allocator's end record and, when its store shard holds no record, a data end record
        in the shard (the trainer's fixed shard list then never waits for it). A number whose
        shard holds records is left alone (``shard_orphaned``: a sampler wrote there). They are
        never issued again; the index they took is not given back (one tunnel port per index).
        Returns the shards ended."""
        if self.control is None:
            return []
        self._guard_store()  # raises when another controller holds the pool (or it is detached): nothing is ended
        used = {m.shard for m in self.members if m.shard}
        if self._reserved_shard is not None:
            used.add(f"{self.config.shard_base}-{self._reserved_shard}")
        out = []
        allocator = self.control.allocator
        for doc in allocator.issued():
            shard = str(doc.get("shard") or f"{self.config.shard_base}-{doc.get('n')}")
            if shard in used or allocator.ended(shard) is not None:
                continue
            written = self._shard_has_records(shard)
            if written:
                self._event("shard_orphaned", shard=shard, why="issued without a member, but its shard holds records")
                continue
            try:
                end = getattr(getattr(self.ops, "data_path", lambda: None)(), "end_unused_shard", None)
                if end is not None:
                    end(shard, why="shard number issued, never ordered")
                allocator.mark_ended(shard, why="never ordered", token=self.control.lock.token)
            except Exception as error:  # noqa: BLE001 - tried again at the next takeover
                self.log(f"pool: unused shard {shard} not ended ({error!r})")
                continue
            out.append(shard)
        if out:
            self._event("unused_shards_ended", shards=out)
        return out

    def _shard_never_used(self, m: Member) -> bool:
        """Store control plane: ``m``'s shard number may go to the next order in this process.
        ``m`` was ordered but lost before any grant: no sampler started (none was asked to),
        nothing fenced, and its store shard holds no record (checked; unknown: not reused)."""
        if self.control is None or m.started is not None or m.joined or m.ticket in self._starts:
            return False
        if self._reserved_shard is not None:
            return False  # one number is held back at a time
        base, _, tail = m.shard.rpartition("-")
        if base != self.config.shard_base or not tail.isdigit():
            return False
        check = getattr(getattr(self.ops, "data_path", lambda: None)(), "shard_written", None)
        if check is None:
            return False
        try:
            return not check(m.shard)
        except Exception:  # noqa: BLE001 - unknown: the number stays the lost member's
            return False

    def _give_back_shard(self, m: Member) -> None:
        """After ``m``'s release is confirmed (a provider whose machine could start a sampler on
        its own has none left that could write the shard)."""
        if self._reserved_shard is not None:
            return
        number = int(m.shard.rpartition("-")[2])
        self._reserved_shard = number
        self._event("shard_given_back", ticket=m.ticket, shard=m.shard,
                    why="lost before a grant; no sampler started, its shard holds no record")

    def _shard_has_records(self, shard: str) -> bool:
        check = getattr(getattr(self.ops, "data_path", lambda: None)(), "shard_written", None)
        try:
            return bool(check(shard)) if check is not None else False
        except Exception:  # noqa: BLE001 - unknown: treated as written (never ended blindly)
            return True

    def _own_shard_number(self) -> int:
        """The shard number of the next order: the lowest given back one
        (:meth:`_reclaim_shards`), else ``next_shard``. Store control plane: ``next_shard``
        (its allocator's number)."""
        if self.control is None and self.free_shards:
            return self.free_shards[0]
        return self.next_shard

    def _own_shard_taken(self, number: int) -> None:
        if self.control is None and number in self.free_shards:
            self.free_shards.remove(number)
        else:
            self.next_shard += 1

    def _past_shard_limit(self) -> bool:
        """No shard number is left under ``shard_limit`` (local numbering; none given back)."""
        return (self.config.shard_limit is not None and not self.free_shards
                and self.next_shard >= self.config.shard_limit)

    def reclaimable_shards(self) -> list[int]:
        """The shard numbers below ``next_shard`` whose every member, in the state, ended
        before its sampler was ever ready (never joined), that no live member holds, that
        no handoff or replacement continues and that no removed pool retired: candidates for
        :meth:`_reclaim_shards`, which also asks the run's store. Read only (``yeto run up``
        counts them in its preflight)."""
        if self.control is not None:
            return []
        return reclaimable_numbers(self.config.shard_base, self.next_shard, [asdict(m) for m in self.members],
                                   pending=self.pending, retired=[*self.retired_shards, *self._skipped_shards],
                                   free=self.free_shards)

    def _reclaim_shards(self) -> list[int]:
        """Give back the numbers of :meth:`reclaimable_shards` whose shard holds no record
        and whose data did not end in the run's store (``data_path().shard_written``,
        ``shard_ended``; unknown: kept): no sampler ever wrote a group there, so a new member
        may sample it. The top ones move ``next_shard`` back, the others go to
        ``free_shards``. Without this a pool whose starts all failed (a spec its samplers
        refused) used up ``shard_limit`` for good, and the next ``yeto run up`` ordered nothing.
        The store is asked again only when the members changed."""
        seen = tuple((m.ticket, m.state) for m in self.members)
        if seen == self._reclaim_seen:
            return []
        self._reclaim_seen = seen
        candidates = self.reclaimable_shards()
        if not candidates:
            return []
        written = getattr(getattr(self.ops, "data_path", lambda: None)(), "shard_written", None)
        ended = getattr(self.ops, "shard_ended", None)
        if written is None:
            return []  # no way to tell a shard holds no group: never reused blindly
        back = []
        for n in candidates:
            shard = f"{self.config.shard_base}-{n}"
            try:
                if written(shard) or (ended is not None and ended(shard)):
                    continue
            except Exception:  # noqa: BLE001 - unknown: the number stays used
                continue
            back.append(n)
        if not back:
            return []
        free = set(self.free_shards) | set(back)
        while self.next_shard - 1 in free:
            self.next_shard -= 1
            free.discard(self.next_shard)
        self.free_shards = sorted(free)
        shards = [f"{self.config.shard_base}-{n}" for n in back]
        self.log(f"pool: shard(s) {', '.join(shards)} given back: their samplers ended before they were ever "
                 f"ready and no group was written there (next shard {self.config.shard_base}-"
                 f"{self._own_shard_number()})")
        self._event("shards_reclaimed", shards=shards, next_shard=self.next_shard, free_shards=list(self.free_shards),
                    why="never ready, no group written")
        self._save_now()
        return back

    def _shards_exhausted(self, refused: str) -> None:
        """An order refused for want of a shard number (``shard_limit``), after
        :meth:`_reclaim_shards`: never silent. With no live member the pool cannot sample
        again at all: it fails (``failed``, halted, CRITICAL, ``pool_failed``, a
        ``pool.provision_breaker`` halt trip; ``yeto run up`` stops the island whose pools
        all failed). With live members: a WARNING line and a warn trip (the pool runs
        below its target)."""
        remedy = (f"start the run with a new run_prefix (fresh shards), or reset this pool's state file"
                  f"{f' {self.state_path}' if self.state_path else ''} once nothing of this run is live, "
                  f"or raise shard_limit with the trainer's buffer shards")
        if self.live():
            self.log(f"pool: WARNING: {refused}: not ordering; the pool runs {len(self.live())} member(s) below its "
                     f"target {self.config.target}: {remedy}")
            self._event("order_refused", why=refused, level="warning")
            self._trip("pool.provision_breaker", self.next_shard, self.config.shard_limit, "warn", state="warn",
                       detail=f"no shard number left: {refused}")
            return
        self._event("order_refused", why=refused, level="critical")
        if self.failed is None:
            self.failed = f"no shard number left and no member live: {refused}"
            self.halted = self.halted or f"pool failed: {self.failed}"
            self.log(f"pool: CRITICAL: pool failed: {self.failed}; no further order ({remedy})")
            self._event("pool_failed", level="critical", reason="shard_limit_exhausted", detail=refused[-500:])
            self._trip("pool.provision_breaker", self.next_shard, self.config.shard_limit, "halt",
                       detail=f"pool failed: no shard number left: {refused}")

    def _skip_ended_shards(self) -> None:
        """Move ``next_shard`` past every shard whose data already ended in the run's
        store (``ops.shard_ended``: an end record in the shard; ops without it: no
        check). A pool that starts without its state (the file was moved away) numbers
        its shards from 0 again, and an end record is final for the trainer (it never
        reads a shard again once it ended), so a sampler there would not run. Such a
        shard is skipped (``shard_skipped``) rather than reopened; a stop request a
        fence left on a shard that did not end is set aside before the start instead
        (:meth:`_clear_stale_handoff`). A store that does not answer orders the shard
        anyway (``shard_check_failed`` once): a sampler on an ended shard does not run
        and says so (``sampler_not_run``)."""
        check = getattr(self.ops, "shard_ended", None)
        if check is None:
            return
        while self.config.shard_limit is None or self.next_shard < self.config.shard_limit:
            shard = f"{self.config.shard_base}-{self.next_shard}"
            try:
                ended = check(shard)
            except Exception as error:  # noqa: BLE001 - unknown: the sampler reports an ended shard itself
                if not self._shard_check_failed:  # once per pool process
                    self.log(f"pool: the run's store did not say whether shard {shard} already ended ({error!r}); "
                             "ordering it anyway (a sampler on an ended shard exits as not run)")
                    self._event("shard_check_failed", shard=shard, error=repr(error)[:300])
                self._shard_check_failed = True
                return
            if not ended:
                return
            detail = ended if isinstance(ended, dict) else {}
            self.log(f"pool: shard {shard} skipped: its data already ended in the run's store "
                     f"(ended by {detail.get('ended_by')}, why {detail.get('end_why')}); a sampler there "
                     "would not run")
            self._event("shard_skipped", shard=shard, why="data ended in the store",
                        ended_by=detail.get("ended_by"), end_why=detail.get("end_why"))
            self._skipped_shards.append(shard)
            self.next_shard += 1

    def _save_now(self) -> bool:
        """Persist the state now (after an order): a crash before the tick's save must
        not leave a billed ticket that no state file knows. False: the save failed (logged);
        a caller whose next step relies on the saved state does not take it."""
        if self.control is not None:
            if not self._save_store():
                return False
            if self.state_path is not None:  # the local file: a mirror for local readers (status, run up)
                try:
                    self.save(self.state_path)
                except Exception as error:  # noqa: BLE001 - the store holds the state
                    self.log(f"pool: local state mirror {self.state_path} not written: {error!r}")
            return True
        if self.state_path is None:
            return True
        try:
            self.save(self.state_path)
        except Exception as error:  # noqa: BLE001 - the patrol adopts the ticket anyway
            self.log(f"pool: could not save {self.state_path}: {error!r}")
            self._save_failures += 1
            if self._save_failures == 1:  # once per streak: fenced successors and stall restarts wait
                self.log(f"pool: WARNING: the state file {self.state_path} cannot be saved ({error!r}); "
                         "successors of fenced shards and in-place engine restarts wait until a save holds")
                if self.events is not None:
                    self._event("state_save_failing", path=str(self.state_path), error=repr(error)[:300])
            return False
        if self._save_failures:
            if self.events is not None:
                self._event("state_save_recovered", path=str(self.state_path), failures=self._save_failures)
            self._save_failures = 0
        return True

    def _save_store(self) -> bool:
        """The state document to the store (``control``). A lost lock detaches the pool (no
        drain: the controller that took the lock drives the machines now)."""
        from .store_lock import LockLost  # noqa: PLC0415

        try:
            self.control.state.save(self.snapshot())
        except LockLost as error:
            self.detach(f"store lock lost: {error}")
            return False
        except Exception as error:  # noqa: BLE001 - kept like a failed local save
            self.log(f"pool: could not save the store state: {error!r}")
            self._save_failures += 1
            if self._save_failures == 1:
                self._event("state_save_failing", path=self.control.state.key, error=repr(error)[:300])
            return False
        if self._save_failures:
            self._event("state_save_recovered", path=self.control.state.key, failures=self._save_failures)
            self._save_failures = 0
        published = self._publish_members()
        return published or not self.config.dynamic_shards

    def member_shards(self) -> list[str]:
        """Every shard this pool assigned (a gone member's too: its groups may not be merged yet)."""
        return [m.shard for m in self.members if m.shard]

    def _publish_members(self) -> bool:
        """The pool's member table (``control.members``) when its shards changed; a store that
        does not answer is tried again at the next save. True: the table is current (or the
        pool has none)."""
        writer = getattr(self.control, "members", None)
        if writer is None:
            return True
        try:
            if writer.publish(self.member_shards(), self.retired_shards):
                self._event("member_table", epoch=writer.epoch, shards=len(self.member_shards()),
                            retired=len(self.retired_shards))
        except Exception as error:  # noqa: BLE001 - the trainer keeps the shards it has
            self.log(f"pool: member table not written ({error!r}); tried again at the next save")
            return False
        return True

    def detach(self, why: str) -> None:
        """Stop driving this pool without draining it (module doc of ``controller``): its
        members keep running and writing their shards; a controller that adopts the pool
        later continues them under the same shards."""
        if self.detached is None:
            self.detached = why
            self.log(f"pool: detached: {why}")
            self._event("pool_detached", why=why, members=[m.ticket for m in self.live()])

    def _fail(self, now: float, what: str) -> None:
        outcome = self.breaker.failure(now, self.ecfg)
        if outcome == "open":
            self._event("breaker_open", after=what, trips=self.breaker.trips,
                        cooldown_s=round(self.breaker.open_until - now))
            self._trip("pool.provision_breaker", self.breaker.trips, self.ecfg.breaker_max_trips, "halt",
                       state="warn", detail=f"open for {self.breaker.open_until - now:.0f}s after {what}",
                       legacy_event="breaker_open")
        elif outcome == "tripped":
            self._event("breaker_tripped", after=what, trips=self.breaker.trips)
            self._trip("pool.provision_breaker", self.breaker.trips, self.ecfg.breaker_max_trips, "halt",
                       detail=f"tripped after {what}: no more orders", legacy_event="breaker_tripped")

    def _trip(self, name: str, value: float | None, limit: float | None, action: str, *,
              slot: Any = None, **fields: Any) -> None:
        """One ``rl_breaker`` event on the pool's tape next to the legacy one (a stop action
        carries ``stop_reason``). It never changes what the pool does, and never raises into it."""
        assert self.events is not None
        legacy = fields.pop("legacy_event", None)
        try:
            breaker_events.trip(name, value, limit, action, emit=self.events.record, run=self.events.run,
                                scope={"pool": self.config.shard_base, "slot": slot}, now=self.clock(),
                                legacy_event=f"{self.events.prefix}{legacy}" if legacy else None, **fields)
        except Exception as error:  # noqa: BLE001 - a report never stops the pool
            self.log(f"pool: rl_breaker {name} not written: {error!r}"[:300])

    def _usd_per_h(self, m: Member) -> float | None:
        """One machine hour of ``m`` in USD from its provider's ``hourly_cost`` (the
        dashboard prices the node with it; None: the provider states no rate)."""
        rate = getattr(self.ops, "hourly_cost", None)
        try:
            value = rate(m) if rate is not None else None
            return None if value is None else round(money.to_usd(float(value), money.currency_of(self.ops, m)), 6)
        except Exception:  # noqa: BLE001 - the dashboard falls back to its price table
            return None

    def _grant_late(self, m: Member, now: float, source: str) -> None:
        """``m`` runs (``source``) but its provider never read it billing (a Modal call whose
        call graph reads pending for its whole life): it bills from now, never a ready member
        at $0. A WARNING line and ``member_granted_late`` say what showed it; the ops' own
        record learns it too (``note_running``: the Modal call's resource-ledger row)."""
        m.granted = now
        self.log(f"pool: WARNING: {m.ticket} runs ({source}) but its provider never read it billing: billed from now")
        self._event("member_granted_late", ticket=m.ticket, account=m.account, shard=m.shard, source=source,
                    waited_s=round(now - m.created))
        if "unscheduled" in m.alerted:
            self._event("member_scheduled", ticket=m.ticket, account=m.account, shard=m.shard,
                        unscheduled_s=round(now - m.created), source=source)
        note = getattr(self.ops, "note_running", None)
        if callable(note):
            try:
                note(m, source=source)
            except Exception as error:  # noqa: BLE001 - the pool's own charge below holds
                self.log(f"pool: {m.ticket}: the provider's record of its run not written ({error!r})"[:300])
        self._charge(m, now)

    def _charge(self, m: Member, now: float) -> None:
        if m.granted is None:
            return
        start = m.charged_to if m.charged_to is not None else m.granted
        if m.hourly_ucr is None and getattr(self.ops, "hourly_cost", None) is not None:
            try:  # the provider's own rate (in its currency, converted to ucr-equivalents), once
                rate = self.ops.hourly_cost(m)
                if rate is not None:
                    m.hourly_ucr = int(round(money.to_ucr(float(rate), money.currency_of(self.ops, m))))
            except Exception:  # noqa: BLE001 - fall back to the config's node hour
                pass
        self.budget.charge(now - start, m.hourly_ucr or self.config.hourly())
        m.charged_to = now

    def _drain(self, member: Member, why: str) -> bool:
        """Stop, release, delete; True once the ticket is confirmed gone. A failure
        keeps the member DRAINING (the next tick tries again: a ticket left open
        keeps billing)."""
        if member.state == GONE:
            return True
        if member.state != DRAINING:
            self.log(f"pool: draining {member.ticket} ({why})")
            member.state = DRAINING
        now = self.clock()
        if self.removing and member.ticket not in self._leave_wait and member.end_reason == "scaled down" \
                and member.shard and getattr(self.ops, "write_leave", None) is not None:
            self._leave_wait[member.ticket] = self._leave_deadline(member, now)  # after a restart / adopt
        if member.ticket in self._leave_wait and not self._sampler_left(member, now):
            return False  # kept DRAINING: its sampler writes its leave first (a removed pool)
        if member.ticket in self._drain_hold:
            # its release was refused: a halted slot is asked again when the ops say the halt
            # is lifted (ops that cannot tell: after SLOT_RETRY_S); any other guard refusal
            # (an unconfirmed delete, ...) after SLOT_RETRY_S, not every tick
            on_lift = member.ticket in self._drain_on_halt and getattr(self.ops, "slot_halt", None) is not None
            held = self._slot_halt(member.account) is not None or (
                not on_lift and self._drain_hold[member.ticket] > now)
            if held and self._ticket_ended(member):  # it ended meanwhile: nothing left to release
                self._released(member, why, ended_already=True)
                return True
            if held:
                return False
        self._drain_hold.pop(member.ticket, None)
        self._drain_on_halt.discard(member.ticket)
        if self.async_release and not self.stopped:  # a stopping pool (the teardown) releases in line
            return self._drain_in_background(member, why, now)
        future = self._releases.pop(member.ticket, None)
        if future is not None:  # a background release still running: the stop waits for it first
            from concurrent.futures import TimeoutError as FutureTimeout  # noqa: PLC0415

            try:
                future.result(timeout=self.release_wait_s)
                self._released(member, why)
                return True
            except FutureTimeout:  # a hung provider call: kept DRAINING (left, billed); never a second release
                self._releases[member.ticket] = future
                self._once(member, "release_hung", "release_hung", why=why, wait_s=self.release_wait_s)
                return False
            except Exception:  # noqa: BLE001 - released again in line below (idempotent)
                pass
        try:
            self.ops.drain(member)
        except Exception as error:  # noqa: BLE001
            return self._drain_failed(member, why, error, now)
        self._released(member, why)
        return True

    def _drain_in_background(self, member: Member, why: str, now: float) -> bool:
        """:meth:`_drain` with ``async_release``: the release runs on a worker thread; each
        tick looks at it once (False while it runs or after it failed, like a failed drain)."""
        future = self._releases.get(member.ticket)
        if future is None:
            if self._release_pool is None:
                from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

                self._release_pool = ThreadPoolExecutor(max_workers=max(2, len(self.config.accounts)),
                                                        thread_name_prefix="pool-release")
            self._releases[member.ticket] = self._release_pool.submit(self.ops.drain, member)
            self._event("release_started", ticket=member.ticket, account=member.account, why=why)
            return False
        if not future.done():
            return False
        del self._releases[member.ticket]
        error = future.exception()
        if error is not None and not isinstance(error, Exception):
            raise error  # the store lock lost / not confirmed before the release: the tick ends
        if error is not None:
            return self._drain_failed(member, why, error, now)
        self._released(member, why)
        return True

    def _drain_failed(self, member: Member, why: str, error: BaseException, now: float) -> bool:
        """A release that raised (in line or in the background): kept DRAINING, False."""
        member.drain_error = repr(error)[:300]
        if error_is(error, DEFERRED_ERRORS + REFUSED_ERRORS) and self._ticket_ended(member):
            # nothing to delete: the ticket ended on its own (evicted, expired, released
            # in the console). The guard's refusal does not keep the member.
            self._released(member, why, ended_already=True)
            return True
        if error_is(error, DEFERRED_ERRORS):  # it ends on its own shortly: asked again, not a failure
            self._once(member, "release_deferred", "release_deferred", why=why, detail=str(error)[:300])
            return False
        if error_is(error, BLOCKED_ERRORS):  # the provider would not send the release: held, critical
            self._drain_hold[member.ticket] = now + SLOT_RETRY_S
            action = getattr(error, "action", "")
            if action:
                member.drain_error = RELEASE_BY_HAND + action
            self._release_blocked(member.ticket, member.account, now, why=why, shard=member.shard,
                                  error=str(error)[:300], action=action)
            return False
        if error_is(error, OWNERSHIP_ERRORS + REFUSED_ERRORS):
            self._drain_hold[member.ticket] = now + SLOT_RETRY_S
            action = (f"check the {self.config.slot_name}, then: python -m yeto.launch.nc clear-halt "
                      f"--account {member.account} --yes; the pool then releases {member.ticket}")
            if error_is(error, OWNERSHIP_ERRORS):
                self.log(f"pool: CRITICAL: releasing {member.ticket}: {error}"[:400])
                self._once(member, "release_ownership", "release_hit_foreign_ticket", level="critical", why=why,
                           kind=type(error).__name__, error=str(error)[:300], action=action)
                self._note_halt(member.account, {"halt": str(error)[:300], "expected_ticket": member.ticket})
                self._drain_on_halt.add(member.ticket)
            else:
                if error_is(error, HALTED_ERRORS):
                    self._note_halt(member.account, {"halt": str(error)[:300]})
                    self._drain_on_halt.add(member.ticket)
                self._once(member, "release_blocked", "release_blocked", level="alert", why=why,
                           error=str(error)[:300], retry_in_s=SLOT_RETRY_S, action=action,
                           detail="the member is kept as it is (still billed) until the release is allowed")
            return False
        self._event("drain_failed", ticket=member.ticket, account=member.account, why=why,
                    error=member.drain_error)
        return False

    def _release_blocked(self, ticket: str, account: Any, now: float, **detail: Any) -> None:
        """A release the provider refused to send: the machine stays billed (it is charged
        every tick). One critical alert with the by-hand action now and every
        :data:`BLOCKED_REALERT_S` while it lasts; a pool-stop or run down from the same
        environment is refused the same way, so the action is what releases it."""
        first, last = self._blocked_at.get(ticket, (now, None))
        if last is not None and now - last < BLOCKED_REALERT_S:
            return
        self._blocked_at[ticket] = (first, now)
        self.log(f"pool: CRITICAL: the release of {ticket} is refused here and it is STILL BILLED; "
                 f"by hand: {detail.get('action') or '(no action)'}"[:500])
        self._event("release_blocked", level="critical", ticket=ticket, account=account,
                    blocked_for_s=round(now - first), retry_in_s=SLOT_RETRY_S,
                    spent_ucr=round(self.budget.spent_ucr),
                    detail="still billed; a pool-stop or run down from this environment is refused the same "
                           "way: release it with the action", **detail)

    def _ticket_ended(self, member: Member) -> bool:
        """The provider reports the member's ticket ended (a failed read: not known, False)."""
        try:
            return el.LeaseStatus.of(self.ops.poll(member)).state == "ended"
        except Exception:  # noqa: BLE001
            return False

    def _released(self, member: Member, why: str, *, ended_already: bool = False) -> None:
        self._charge(member, self.clock())
        member.state = GONE
        if member.ticket in self._give_back:  # its machine is confirmed ended: the number may go on
            self._give_back.discard(member.ticket)
            self._give_back_shard(member)
        member.drain_error = None
        # a gone member is never watched again: nothing reads its background start
        start = self._starts.pop(member.ticket, None)
        if start is not None:
            start.cancel()  # not begun yet: never runs (a running one finishes on its own)
        self._drain_hold.pop(member.ticket, None)
        self._drain_on_halt.discard(member.ticket)
        self._blocked_at.pop(member.ticket, None)
        if ended_already:  # no delete was sent and none is: the patrol does not ask for one either
            self._drain_hold[member.ticket] = float("inf")
        for key in ("release_deferred", "release_blocked", "release_ownership"):
            if key in member.alerted:
                member.alerted.remove(key)
        detail = {"ended_already": True} if ended_already else {}
        self._event("released", ticket=member.ticket, account=member.account, why=why,
                    spent_ucr=round(self.budget.spent_ucr), **detail)
        for m in self.members:  # a replacement that lost its predecessor is a plain member now
            if m.replaces == member.ticket:
                m.replaces = None

    def calls_in_flight(self) -> list[str]:
        """Tickets whose background start or release (submitted in an earlier tick, through
        the ops of then) still runs; a reconfigure swaps the ops only once there is none."""
        return [t for t, f in [*self._starts.items(), *self._releases.items()] if not f.done()]

    def _leave_deadline(self, m: Member, now: float) -> float:
        """The end of the leave wait of a member of a removed pool fenced before this pool
        object (a controller restarted or adopted the pool mid-removal): its fence's time in
        the run's store (``exit_evidence`` ``fenced_at``) plus ``removal_leave_wait_s``; not
        known: from now."""
        read = getattr(self.ops, "exit_evidence", None)
        try:
            evidence = read(m) if read is not None else None
        except Exception:  # noqa: BLE001 - unreadable: the wait starts now
            evidence = None
        fenced_at = evidence.get("fenced_at") if isinstance(evidence, dict) else None
        return (float(fenced_at) if fenced_at else now) + self.removal_leave_wait_s

    def _sampler_left(self, m: Member, now: float) -> bool:
        """A fenced member of a removed pool (``removing``): True once its sampler wrote its
        leave in the run's store, or once ``removal_leave_wait_s`` is over or the pool stops
        (the pool then writes the leave for it: reason POOL_REMOVED); False: wait."""
        deadline = self._leave_wait[m.ticket]
        read = getattr(self.ops, "exit_evidence", None)
        try:
            evidence = read(m) if read is not None else None
        except Exception as error:  # noqa: BLE001 - unreadable: waits until the deadline
            evidence = None
            self._once(m, "leave_unreadable", "leave_unreadable", error=repr(error)[:300])
        if isinstance(evidence, dict) and evidence.get("leave") is not None:
            self._leave_wait.pop(m.ticket, None)
            return True
        if now < deadline and not self.stopped:
            return False
        self._leave_wait.pop(m.ticket, None)
        waited = max(0, round(now - (deadline - self.removal_leave_wait_s)))
        try:
            written = self.ops.write_leave(m, POOL_REMOVED_LEAVE, waited_s=waited, ticket=m.ticket)
        except Exception as error:  # noqa: BLE001 - the release goes on; the dashboard reads the member table
            self._event("leave_not_written", ticket=m.ticket, shard=m.shard, error=repr(error)[:300])
            return True
        if written is not None:
            self.log(f"pool: the sampler of {m.ticket} (shard {m.shard}) wrote no leave within {waited} s: "
                     f"written for it ({POOL_REMOVED_LEAVE})")
            self._event("leave_written", ticket=m.ticket, shard=m.shard, reason=POOL_REMOVED_LEAVE,
                        incarnation=written.get("incarnation"), waited_s=waited)
        return True

    def _fence(self, m: Member, why: str) -> bool:
        """Fence the shard of ``m`` (every step of the fence is idempotent). False: it failed;
        the member keeps ``fence_pending`` and the fence is tried again every tick
        (:meth:`_retry_fences`), with ``fence_stuck`` once it failed ``fence_alert_failures``
        times or for ``fence_alert_s``. True: fenced, or nothing to fence (never started)."""
        fence = getattr(self.ops, "fence", None)
        if fence is None or m.started is None:
            return True
        try:
            lease = fence(m)
        except Exception as error:  # noqa: BLE001 - a fence is a safety step: owed until it succeeds
            now = self.clock()
            m.fence_pending = m.fence_pending or why
            m.fence_failures += 1
            m.fence_since = now if m.fence_since is None else m.fence_since
            if m.fence_failures == 1 or m.fence_failures % FENCE_FAILED_EVERY == 0:
                self._event("fence_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300],
                            failures=m.fence_failures)
            if m.fence_failures >= self.ecfg.fence_alert_failures or now - m.fence_since >= self.ecfg.fence_alert_s:
                if "fence_stuck" not in m.alerted:
                    self.log(f"pool: WARNING: shard {m.shard} of {m.ticket} is NOT fenced after {m.fence_failures} "
                             f"attempt(s) in {now - m.fence_since:.0f} s ({error!r}); nothing continues it until "
                             "the fence succeeds (tried again every tick)"[:400])
                self._once(m, "fence_stuck", "fence_stuck", why=m.fence_pending, failures=m.fence_failures,
                           for_s=round(now - m.fence_since), state=m.state, error=repr(error)[:300])
            return False
        detail = {"after_failures": m.fence_failures} if m.fence_failures else {}
        self._event("shard_fenced", ticket=m.ticket, shard=m.shard, why=why, **detail)
        owed = m.fence_pending is not None
        m.fence_pending, m.fence_failures, m.fence_since = None, 0, None
        if "fence_stuck" in m.alerted:
            m.alerted.remove("fence_stuck")
        if owed and not self._save_now():
            # saved before anything continues the shard: the syncer fence retires the
            # shard's member id (its current incarnation), so a pool killed later in this
            # tick must not restore the fence as owed and send it after the successor joined.
            # Unsaved: nothing continues the shard until a save holds (_fence_blocker)
            if m.ticket not in self._unsaved_fences:
                self._event("fence_unsaved", ticket=m.ticket, shard=m.shard)
            self._unsaved_fences.add(m.ticket)
        self._owner_event(m, lease)
        return True

    def _owner_event(self, m: Member, lease: Any) -> None:
        """``rl_shard_owner`` when the fence appended the pool's ownership record to the
        shard (r2 data path, ``sample_buffer`` module doc): shard, epoch, incarnation, by."""
        owner = lease.get("owner") if isinstance(lease, dict) else None
        if owner and owner.get("created"):
            self._event("rl_shard_owner", ticket=m.ticket, shard=m.shard, incarnation=lease.get("incarnation"),
                        by=owner.get("by"), epoch=owner.get("epoch"), pos=owner.get("pos"))

    def _fence_blocker(self, m: Member) -> Member | None:
        """The member whose slot / shard ``m`` took over and whose fence is still owed."""
        origins = {t for t in (m.continues_from, m.replaces) if t}
        if self._unsaved_fences & origins and self._save_now():
            self._unsaved_fences.clear()
        return next((p for p in self.members if p is not m and (p.fence_pending is not None
                     or p.ticket in self._unsaved_fences) and p.ticket in origins), None)

    def _handoff_waits_for_fence(self, handoff: dict[str, Any], now: float) -> bool:
        """The member ``handoff`` comes from still owes its fence, for longer than
        ``fence_order_ahead_s`` (a fence about to succeed does not cost the cold start), or
        whose fence success is not saved yet: its successor would wait in
        :meth:`_fence_blocker`, be released after ``fence_blocked_hold_s`` and be ordered
        again, a billed node per hold while the save keeps failing."""
        if handoff.get("from") in self._unsaved_fences:
            if not self._save_now():
                return True
            self._unsaved_fences.clear()
        origin = next((p for p in self.members if p.fence_pending is not None
                       and p.ticket == handoff.get("from")), None)
        if origin is None:
            return False
        return origin.fence_since is None or now - origin.fence_since >= float(self.ecfg.fence_order_ahead_s)

    def _retry_fences(self, now: float) -> None:
        """Every fence still owed is tried again. A ``fencing`` member (its node kept) goes on
        with what the fence held back once it succeeds; when its ticket ended or its lease
        is over meanwhile, or the fence has failed for ``fence_max_hold_s`` (a provider
        without leases would bill the node for good: ``fence_abandoned_node_released``), its
        node is released without the fence and the fence stays owed."""
        for m in [m for m in self.members if m.fence_pending is not None]:
            if m.state != FENCING:  # its node is released (or being drained): only the fence is owed
                self._fence(m, m.fence_pending)
                continue
            status = self._status(m, now)
            if status.state in ("active", "ended"):
                self._charge(m, now)
            if status.state == "active" and el.effective_end(status) is not None:
                m.lease_until = el.effective_end(status)
            if status.state == "ended":
                m.end_reason = status.end_reason
            over = status.state == "ended" or (m.lease_until is not None
                                              and now >= m.lease_until - self.config.end_margin_s)
            hold = self.ecfg.fence_max_hold_s
            if not over and hold is not None and m.fence_since is not None and now - m.fence_since >= float(hold):
                over = True
                self.log(f"pool: WARNING: shard {m.shard} of {m.ticket} is NOT fenced after "
                         f"{now - m.fence_since:.0f} s (fence_max_hold_s {float(hold):.0f}): releasing its node; "
                         "the fence is still tried every tick and nothing continues the shard before it")
                self._once(m, "fence_abandoned", "fence_abandoned_node_released", why=m.fence_pending,
                           failures=m.fence_failures, held_s=round(now - m.fence_since))
            if m.fence_then == "move":
                self._move_fence_retried(m, now, over=over)
            elif m.fence_then == "scale":
                if self._fence(m, m.fence_pending) or over:
                    m.fence_then = None
                    self._drain(m, "scale down")
            else:
                self._retire(m, m.fence_pending, lost=m.fence_lost, must_release=over)

    def _retire(self, m: Member, why: str, *, lost: bool, must_release: bool = False) -> None:
        """A member that will not sample again: fence, release, hand its slot on. The fence
        comes first: while it fails the member stays ``fencing`` and nothing else happens.
        ``must_release``: its node is gone or must not stay billed (its ticket ended, its
        lease is over): released even when the fence failed; the fence stays owed and
        whatever continues the shard starts only after it (:meth:`_fence_blocker`)."""
        if self.moving_out(m):  # lost, evicted, ...: it goes as a scale-down victim, no move
            self._cancel_move_out(m.ticket, why=why)
        if m.retiring_since is not None:  # a scale-down victim: nothing is handed on
            self._finish_retire(m, self.clock(), outcome=why, must_release=must_release)
            return
        if m.state != FENCING:
            lost = lost or m.state != READY
        if not self._fence(m, why) and not must_release:
            if m.state != FENCING:
                self.log(f"pool: {m.ticket} (shard {m.shard}) stays until its shard is fenced ({why})")
            m.state, m.fence_then, m.fence_lost = FENCING, "retire", lost
            return
        m.fence_then = None
        successor = next((s for s in self.members if s.state != GONE and s.replaces == m.ticket), None)
        if successor is not None:  # its replacement is on the way: it continues m's shard
            successor.predecessor_lost = successor.predecessor_lost or lost
            successor.continues_from = m.ticket
        else:
            if m.joined:
                continues = m.shard
            else:  # wrote nothing: continue what it was meant to continue
                continues = m.replaces_shard
            # a member that never started hands on the origin of what it took over (a fence owed there)
            origin = m.ticket if m.started is not None else (m.continues_from or m.ticket)
            handoff = {"data_slot": m.data_slot, "shard": continues, "lost": True, "from": origin}
            if m.replaces:  # its predecessor is still live: re-plan that member's replacement
                for p in self.members:
                    if p.ticket == m.replaces and p.state != GONE:
                        p.replaced_by = None
                        handoff = None
            if handoff is not None and (handoff["data_slot"] is not None or handoff["shard"] is not None):
                self.pending.append(handoff)
        self._drain(m, why)

    def _once(self, m: Member, key: str, name: str, **detail: Any) -> None:
        if key not in m.alerted:
            m.alerted.append(key)
            self._event(name, ticket=m.ticket, account=m.account, shard=m.shard, **detail)

    # -- scale (pool-scale) ----------------------------------------------------
    def apply_scale(self) -> None:
        """Read the ``pool-scale`` control file: its target replaces the config's (it
        persists across restarts); its ``retire`` tickets are applied once (by ``seq``)."""
        if self.scale_path is None or not self.scale_path.exists():
            self._scale_stamp = None
            self.broker_plan = None
            return
        self._scale_stamp = self._control_stamp()
        try:
            doc = json.loads(self.scale_path.read_text())
            target = int(doc["target"])
            seq = int(doc.get("seq", 0))
            mode = doc.get("mode")
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.log(f"pool: unreadable scale file {self.scale_path}: {error!r}; target unchanged")
            return
        if self.scale_run is not None and doc.get("run") != self.scale_run:
            if "scale_run" not in self._warned:
                self.log(f"pool: scale file {self.scale_path} is for run {doc.get('run')!r}, not "
                         f"{self.scale_run!r}: ignored")
                self._warned.add("scale_run")
            return
        if target < 0:
            return
        plan = plans.read_plan(doc)
        if plan != self.broker_plan:
            self._plan_orders = {}
        self.broker_plan = plan
        source = str(doc.get("source") or "manual")
        if "scale_vs_config" not in self._warned:  # first read: say which target wins
            self._warned.add("scale_vs_config")
            if target != self.config.target:
                self._event("config_target_overridden", config=self.config.target, scale=target, source=source)
                self.log(f"pool: the pool config says target {self.config.target}, the scale file "
                         f"{self.scale_path} says {target} ({source}): the scale file wins (a scale outlives "
                         f"restarts); change it with `yeto run scale --samplers N`, not by editing the config")
        if target != self.config.target:
            if target < self.config.target:
                self.shrink = max(self.shrink, len(self.counted()) - target)
            self._event("target_changed", old=self.config.target, new=target, seq=seq, source=source)
            if source == "manual":
                self._event("manual_scale", old=self.config.target, new=target, seq=seq,
                            retire=list(doc.get("retire") or ()))
            self.log(f"pool: target {self.config.target} -> {target} (pool-scale, {source})")
            self.config.target = target
        if seq > self.scale_seq:
            self.scale_seq = seq
            self._retire_req = [str(t) for t in doc.get("retire") or ()]
            self.scale_mode = str(mode) if mode in el.SCALE_DOWN_MODES else None
        self.manual_released = dict(doc.get("manual_released") or {})
        self._apply_pause({str(t) for t in doc.get("paused") or ()}, {str(t) for t in doc.get("hold_tasks") or ()})

    def _apply_pause(self, paused: set[str], hold: set[str]) -> None:
        """``pool-pause`` / ``pool-resume``: a paused member gets no automatic action (no
        probe verdict, restart, retire, lease-end drain, replacement or scale-down pick)
        and keeps counting toward the target; ``hold`` ones also claim no new task."""
        self.paused_req, self.hold_req = paused, hold
        for m in self.live():
            if m.ticket in paused and not m.paused:
                m.paused = True
                self._event("manual_pause", ticket=m.ticket, account=m.account, shard=m.shard,
                            hold_tasks=m.ticket in hold)
                if m.ticket in hold and getattr(self.ops, "request_drain", None) is not None:
                    try:
                        self.ops.request_drain(m)
                    except Exception as error:  # noqa: BLE001 - the pause holds anyway
                        self.log(f"pool: task hold of {m.ticket} failed: {error!r}"[:300])
            elif m.paused and m.ticket not in paused:
                m.paused = False
                m.unreachable_since = m.unreachable_seen = m.status_fail_since = None
                m.tokens_moved_at = None  # no stall verdict from the paused time
                m.resumed = True  # its sampler may have been stopped by hand: not a crash
                self._event("manual_resume", ticket=m.ticket, account=m.account, shard=m.shard)
                if m.drain_seq is not None and m.retiring_since is None \
                        and getattr(self.ops, "cancel_drain", None) is not None:
                    try:
                        self.ops.cancel_drain(m)
                    except Exception as error:  # noqa: BLE001
                        self.log(f"pool: task hold release of {m.ticket} failed: {error!r}"[:300])

    def record_target(self, target: int, *, source: str, **extra: Any) -> None:
        """The pool lowers its own target (a manual release it detected): written to the
        control file under the scale lock, so the target outlives a restart and a later
        ``pool-scale`` starts from it.

        The file is read again under the lock and changed relative to what it holds then:
        a request written since this tick read it (``pool-scale --remove T``: a lower
        target, a retire list) keeps its target change and its tickets, and stays unapplied
        (``scale_seq`` is not moved past it), so the next read of the file applies it. The
        time of the last manual change (``manual_at``: the hold against automatic scaling)
        is kept too."""
        if self.scale_path is None:
            return
        import fcntl  # noqa: PLC0415

        self.scale_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.scale_path.with_suffix(".lock"), "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                old = json.loads(self.scale_path.read_text()) if self.scale_path.exists() else {}
            except (OSError, ValueError):
                old = {}
            if self.scale_run is not None and old.get("run") not in (None, self.scale_run):
                old = {}
            try:
                unapplied = int(old.get("seq", 0)) > self.scale_seq and int(old["target"]) >= 0
            except (KeyError, TypeError, ValueError):
                unapplied = False
            seq = max(int(old.get("seq", 0)), self.scale_seq) + 1
            wanted = int(target)
            if unapplied:  # the same step down from the target that request asked for
                wanted = max(0, int(old["target"]) + int(target) - self.config.target)
            new = {**{k: v for k, v in old.items() if k in ("paused", "hold_tasks", "manual_released", "manual_at")},
                   "run": self.scale_run if self.scale_run is not None else old.get("run"), "target": wanted,
                   "seq": seq, "retire": list(old.get("retire") or ()) if unapplied else [],
                   "mode": old.get("mode") if unapplied else None, "source": source, "requested": self.clock(),
                   "previous": self.config.target, **extra}
            tmp = self.scale_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(new, indent=1))
            tmp.replace(self.scale_path)
        if not unapplied:
            self.scale_seq = seq
        self.config.target = int(target)

    def counted(self) -> list[Member]:
        """The members that count against the target, as the fill step counts them (a
        member whose replacement is ready does not; one draining does not)."""
        return [m for m in self.live() if m.state not in (DRAINING, FENCING) and m.retiring_since is None
                and not (m.replaced_by and m.state == READY)]

    def retiring(self) -> list[Member]:
        """Scale-down victims still finishing their trials in flight ("drain" mode)."""
        return [m for m in self.live() if m.retiring_since is not None and m.state != DRAINING]

    def _offer_of(self) -> Callable[[str], str | None] | None:
        """The provider's ``offer_of(ticket)`` when the pool runs a broker plan and the provider
        can tell (sky), else None."""
        if self.broker_plan is None:
            return None
        offer_of = getattr(getattr(self.ops, "provider", None), "offer_of", None)
        if offer_of is None:
            return None

        def safe(ticket: str) -> str | None:
            try:
                return offer_of(ticket)
            except Exception:  # noqa: BLE001 - unknown offer: counted nowhere
                return None
        return safe

    def _prefer_offer(self, replaces: Member | None) -> None:
        """Tell a provider that can take it (sky: ``prefer_offer``) which offer the broker plan
        wants for this order: the offer furthest below its count, else the refill offer.
        Without a plan nothing is called (the pool orders as before)."""
        provider = getattr(self.ops, "provider", None)
        prefer = getattr(provider, "prefer_offer", None)
        if prefer is None:
            return
        offer_of = self._offer_of()
        if offer_of is None:
            if getattr(provider, "preferred_offer", None) is not None:
                prefer(None)  # the plan is gone: back to the provider's own cursor
            return
        held = [offer_of(m.ticket) for m in self.counted() if m is not replaces]
        try:
            cooling = list(getattr(provider, "cooling_offers", lambda: [])())
        except Exception:  # noqa: BLE001
            cooling = []
        known = [getattr(o, "key", None) for o in getattr(provider, "offers", None) or ()] or None
        plan = plans.canonical(self.broker_plan, getattr(provider, "canonical_offer", None))
        key = plans.next_offer(plan, held, ordered=self._plan_orders, cooling=cooling, known=known)
        prefer(key)
        if key is not None:
            self._event("broker_offer", offer=key, refill=self.broker_plan.refill,
                        replaces=replaces.ticket if replaces else None)

    def _scale_victims(self, excess: int) -> list[Member]:
        counted = self.counted()
        chosen = [m for t in self._retire_req for m in counted if m.ticket == t][:excess]
        for m in chosen:  # a person named it: the pause ends with it
            m.paused = False
        # a broker plan: among the not ready, then among the ready, members on an offer over
        # its count go first (a ready member is never retired for the mix before a starting one)
        offer_of = self._offer_of()
        held = [offer_of(m.ticket) for m in counted] if offer_of else []
        plan = plans.canonical(self.broker_plan, getattr(getattr(self.ops, "provider", None), "canonical_offer", None))
        rest = sorted((m for m in counted if m not in chosen and not m.paused),
                      key=lambda m: (m.state == READY,
                                     plans.victim_rank(plan, offer_of(m.ticket) if offer_of else None,
                                                       held),
                                     -(m.created or 0.0), m.hourly_ucr or self.config.hourly(),
                                     m.lease_until if m.lease_until is not None else float("inf")))
        return chosen + rest[:excess - len(chosen)]

    def _linked(self, m: Member) -> list[Member]:
        """``m`` with its live predecessor / replacement (one sampler slot together)."""
        out = [m]
        for x in self.live():
            if x is not m and x.state != DRAINING and (x.ticket in (m.replaces, m.replaced_by)
                                                       or m.ticket in (x.replaces, x.replaced_by)):
                out.append(x)
        return out

    def _scale_down(self, now: float) -> None:
        """Above target: choose the victims. "drain" mode (``elastic.scale_down``, or the
        request's ``--fence`` / ``--drain``): a ready victim's sampler is asked to claim no
        new task; it stays billed until its trials in flight are written (``drained``) or
        ``scale_drain_timeout_s`` passes, then goes as in "fence" mode. "fence" mode: fence
        at once (its dispense claims go back at once), drain (sampler stop, release, delete,
        ended). No replacement is ordered for a victim, nothing is handed on (with static
        ``data_slots`` its slot waits in ``pending`` for the next scale up)."""
        self._revive()
        excess = min(self.shrink, len(self.counted()) - self.config.target)
        if excess <= 0:
            self.shrink = 0
            if self._retire_req:
                self._event("retire_ignored", tickets=self._retire_req, why="not above target")
            self._retire_req = []
        else:
            victims = self._scale_victims(excess)
            self._retire_req = []
            self.shrink -= len(victims)
            mode = self.scale_mode or self.ecfg.scale_down
            for m in victims:
                if m.state in (GONE, DRAINING, FENCING):
                    continue
                if mode == "drain" and m.state != READY:
                    # a replacement not ready yet: it goes now, the ready node it replaces drains
                    ready = [x for x in self._linked(m)[1:] if x.state == READY]
                    if ready and self._request_drain(ready[0], now):
                        if m.state not in (GONE, DRAINING):
                            self._finish_retire(m, now, outcome="linked to a draining node", alone=True)
                        continue
                if mode == "drain" and self._request_drain(m, now):
                    continue
                self._finish_retire(m, now, outcome="fenced" if mode == "fence" else "fenced (not draining)")
        for m in self.retiring():
            if m.state == GONE or m.retiring_since is None:
                continue
            if now - m.retiring_since >= float(self.ecfg.scale_drain_timeout_s):
                self._finish_retire(m, now, outcome="drain timeout")
            elif self._drained(m):
                self._finish_retire(m, now, outcome="drained")

    def _request_drain(self, m: Member, now: float) -> bool:
        """Start the "drain" scale down of ``m``: False when it cannot drain (not ready:
        nothing in flight; static data slots; no ``request_drain``; the request failed)."""
        request = getattr(self.ops, "request_drain", None)
        if m.state != READY or request is None or self.config.data_slots is not None:
            return False
        try:
            request(m)
        except Exception as error:  # noqa: BLE001 - fall back to a fence
            self._event("scale_drain_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300])
            return False
        partners = self._linked(m)[1:]
        m.retiring_since = now
        m.replaced_by = None
        for x in partners:  # its make-before-break partner goes with it
            x.replaced_by = None
            if x.state != READY:  # nothing in flight yet: it goes now, alone
                self._finish_retire(x, now, outcome="linked to a draining node", alone=True)
                continue
            x.retiring_since = now
            try:
                request(x)
            except Exception:  # noqa: BLE001 - it times out and is fenced then
                pass
        self._event("scale_draining", ticket=m.ticket, account=m.account, shard=m.shard,
                    timeout_s=float(self.ecfg.scale_drain_timeout_s), target=self.config.target,
                    with_linked=[x.ticket for x in partners])
        return True

    def _reassert_drains(self) -> None:
        """Re-send every drain the pool still wants (a retiring member, a task hold)
        to an ops whose data path forgets drains on a restart (the syncer keeps its
        drain set in memory): idempotent, one call per member per tick."""
        again = getattr(self.ops, "reassert_drain", None)
        if again is None:
            return
        for m in self.live():
            if m.drain_seq is None or m.state != READY:
                continue
            if m.retiring_since is None and not (m.paused and m.ticket in self.hold_req):
                continue
            try:
                again(m)
            except Exception as error:  # noqa: BLE001 - sent again next tick
                self.log(f"pool: drain re-send of {m.ticket} failed: {error!r}"[:300])

    def _drained(self, m: Member) -> bool:
        if m.state != READY:  # restarting / starting: nothing of it is in flight
            return True
        drained = getattr(self.ops, "drained", None)
        if drained is None:
            return False
        try:
            return bool(drained(m))
        except Exception as error:  # noqa: BLE001 - read again next tick; the timeout bounds it
            self.log(f"pool: drain check of {m.ticket} failed: {error!r}"[:300])
            return False

    def _revive(self) -> None:
        """A raised target while victims still drain: keep them instead of ordering."""
        cancel = getattr(self.ops, "cancel_drain", None)
        if cancel is None:
            return
        for m in sorted(self.retiring(), key=lambda x: -(x.retiring_since or 0.0)):
            if len(self.counted()) >= self.config.target:
                return
            if m.state != READY:
                continue
            try:
                cancel(m)
            except Exception as error:  # noqa: BLE001 - it finishes its drain; a new node is ordered
                self.log(f"pool: cancel drain of {m.ticket} failed: {error!r}"[:300])
                continue
            m.retiring_since = None
            self._event("scale_drain_cancelled", ticket=m.ticket, shard=m.shard, target=self.config.target)

    def _finish_retire(self, m: Member, now: float, *, outcome: str, alone: bool = False,
                       must_release: bool = False) -> None:
        """Fence and drain (release, delete, ended) ``m`` and its linked members that are not
        draining on their own (``alone``: ``m`` only); event ``scaled_down``. A member whose
        fence failed stays ``fencing`` and is drained once it succeeds (``must_release``: its
        ticket ended or its lease is over; it is drained now and the fence stays owed)."""
        if self.moving_out(m):  # moving to another pool: fenced and handed over, not released
            self._finish_move(m, now, outcome=outcome, must_release=must_release)
            return
        waited = None if m.retiring_since is None else round(now - m.retiring_since)
        group = [m] if alone else [m] + [x for x in self._linked(m)[1:] if x.retiring_since is None]
        if self.config.data_slots is not None and (m.data_slot is not None or m.joined):
            # static slots: no dispenser takes the slot's prompts; it waits for the next scale up
            self.pending.append({"data_slot": m.data_slot, "shard": m.shard if m.joined else m.replaces_shard,
                                 "lost": False, "from": m.ticket, "paused": True})
            self._event("slot_paused", ticket=m.ticket, shard=m.shard, data_slot=m.data_slot)
        for x in group:
            x.retiring_since = None
            x.replaced_by = None
            x.end_reason = "scaled down"
            if not self._fence(x, "scale down") and not must_release:
                x.state, x.fence_then, x.fence_lost = FENCING, "scale", False
                continue
            x.fence_then = None
            if self.removing and not must_release and x.shard and getattr(self.ops, "write_leave", None):
                self._leave_wait.setdefault(x.ticket, now + self.removal_leave_wait_s)
            self._drain(x, "scale down")
        ended = None
        if m.state == GONE:
            try:
                status = self.ops.poll(m)
                ended = (status.state if hasattr(status, "state") else status[0]) == "ended"
            except Exception:  # noqa: BLE001 - the drain already confirmed the delete
                ended = None
        self._event("scaled_down", ticket=m.ticket, account=m.account, shard=m.shard,
                    target=self.config.target, released=m.state == GONE, ended=ended, outcome=outcome,
                    waited_s=waited, with_linked=[x.ticket for x in group[1:]])

    # -- one control step ----------------------------------------------------
    def tick(self) -> None:
        from .store_lock import LockLost, LockUnconfirmed  # noqa: PLC0415

        began = time.monotonic()
        try:
            self._tick()
        except LockLost as error:  # another controller took the pool: stop acting at once, no drain
            self.detach(f"store lock lost mid-tick: {error}")
        except LockUnconfirmed as error:  # the store did not confirm the lock: this tick acts no further
            self.log(f"pool: {error}: this tick stops here")
            self._event("lock_unconfirmed", error=str(error)[:300])
        finally:
            self._polled.clear()
            self._probed.clear()
            self.last_tick_s = round(time.monotonic() - began, 3)
            if self.last_tick_s > SLOW_TICK_S:
                self.log(f"pool: tick took {self.last_tick_s:.0f} s ({len(self.live())} members); decisions "
                         "wait for the slowest ticket read or probe")

    def _renew_lock(self) -> bool:
        """Renew the pool's store lock (``control``); a lost lock detaches the pool. A store
        that does not answer skips this tick's actions (the lease outlives a few ticks)."""
        from .store_lock import LockLost  # noqa: PLC0415

        try:
            self.control.lock.renew()
        except LockLost as error:
            self.detach(f"store lock lost: {error}")
            return False
        except Exception as error:  # noqa: BLE001 - no state-changing action without the lock
            self.log(f"pool: store lock not renewed ({error!r}): this tick changes nothing")
            self._event("lock_renew_failed", error=repr(error)[:300])
            return False
        return True

    def _prefetch(self) -> None:
        """Read the tickets and probe the nodes of the watched members at once (the
        ``_watch`` pass then decides on the results member by member, in order). A
        member is probed only when its ticket reads active, as ``_watch`` would."""
        if self.watch_parallel <= 1:
            return
        probe = getattr(self.ops, "probe", None)
        watched = [m for m in self.live() if m.state in (PROVISIONING, STARTING, READY) or m.paused
                   or m.config_error is not None]
        if len(watched) < 2:
            return

        def one(m: Member) -> None:
            try:
                status: Any = el.LeaseStatus.of(self.ops.poll(m))
            except Exception as error:  # noqa: BLE001 - replayed by _status on the loop thread
                self._polled[m.ticket] = error
                return
            self._polled[m.ticket] = status
            if (probe is not None and status.state == "active" and m.state in (STARTING, READY)
                    and not m.paused and m.config_error is None and not self._starting(m)
                    and m.ticket not in self._recheck):
                try:
                    self._probed[m.ticket] = probe(m)
                except Exception as error:  # noqa: BLE001 - replayed by _probe
                    self._probed[m.ticket] = error

        if self._watch_pool is None:
            from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

            self._watch_pool = ThreadPoolExecutor(max_workers=self.watch_parallel, thread_name_prefix="pool-watch")
        for future in [self._watch_pool.submit(one, m) for m in watched]:
            future.result()

    def _tick(self) -> None:
        now = self.clock()
        if self.stopped or self.detached:
            return
        if self.control is not None and not self._renew_lock():
            return
        self.apply_scale()
        balance = self.ops.balance()
        if balance is not None and balance < self.config.stop_below_ucr:
            self.stop(f"balance {balance} < {self.config.stop_below_ucr}")
            return
        ended = getattr(self.ops, "run_ended", None)
        if ended is not None:
            try:
                why = ended()
            except Exception as error:  # noqa: BLE001 - not known to be over: the pool goes on
                why = None
                self._event("run_end_unread", error=repr(error)[:300])
            if why:
                self.stop(f"run ended: {why}")
                return

        for m in [m for m in self.members if m.state == DRAINING]:
            self._charge(m, now)  # a machine not confirmed released is billed: counted until it is
            self._drain(m, "retry")
        self._retry_fences(now)
        self._reassert_drains()

        self._prefetch()
        for m in self.live():
            if m.paused and self._watch_paused(m, now):
                continue
            if m.config_error is not None:  # kept for pool-retry: only its ticket is read
                self._watch_kept(m, now)
            elif m.state in (PROVISIONING, STARTING, READY):
                self._watch(m, now)
                if self.stopped:
                    return

        # the predecessor of a ready replacement goes; anything at its lease end goes
        by_ticket = {m.ticket: m for m in self.members}
        for m in self.live():
            if m.state == READY and m.replaces and by_ticket.get(m.replaces) \
                    and by_ticket[m.replaces].state not in (GONE, DRAINING, FENCING):
                self._drain(by_ticket[m.replaces], f"replacement {m.ticket} ready")
                m.replaces = None
        for m in self.live():
            if m.state != DRAINING and not m.paused and m.lease_until is not None \
                    and now >= m.lease_until - self.config.end_margin_s:
                if m.retiring_since is not None:
                    self._finish_retire(m, now, outcome="lease end", must_release=True)
                    continue
                successor = by_ticket.get(m.replaced_by) if m.replaced_by else None
                if successor is None or successor.state != READY:
                    # make-before-break did not make it: the slot samples nothing until a
                    # successor is up, and no sampler of the shard answers a handoff, so
                    # the shard is fenced (its claims go back at once; a successor not
                    # started yet waits for the fence, as after an eviction)
                    self._once(m, "lease_end_gap", "lease_end_without_ready_replacement", level="alert",
                               lease_until=m.lease_until, replacement=successor.ticket if successor else None,
                               replacement_state=successor.state if successor else None,
                               refused=self._refused or self._no_account)
                    # only a successor whose sampler is starting asks for the handoff; one that
                    # failed meanwhile (fencing, draining, gone) answers nothing: fence then too
                    if successor is None or successor.state != STARTING or successor.started is None:
                        self._fence(m, "lease end")
                    self._handoff_slot(m)
                self._drain(m, "lease end")

        self._scale_down(now)
        if self.moves:
            self._settle_moves(now)
        if self.halted:  # a configuration error: nothing new until pool-retry (lease ends still apply)
            self._patrol(now)
            return
        if self.finished:  # the data ended: members finish or go at their lease end, none is added
            self._patrol(now)
            if not self.live():
                self.stop(self.finished)
            return

        # adopt this run's unowned tickets before ordering (a restarted pool must not order
        # a second node for a target its adopted node already fills)
        self._patrol(now)
        for account in self.config.accounts:  # halted slots are seen (and alerted) without an order
            halt = self._slot_halt(account)
            if halt is not None:
                self._note_halt(account, halt)
            elif getattr(self.ops, "slot_halt", None) is not None:
                self._halt_lifted(account)  # lifted while no order was due: a later halt alerts again

        # replacements for members close to their lease end
        for m in self.live():
            if (m.state == READY and not m.replaced_by and m.retiring_since is None and not m.paused
                    and m.lease_until is not None and now >= m.lease_until - self._replace_lead(m)):
                self._order(replaces=m)
        if self.roll_tickets:
            self._roll()

        # fill up to target (members waiting for a replacement count until they go)
        # (a member whose release its halted slot refuses may stay for hours: it fills no place)
        while len([m for m in self.live() if m.retiring_since is None
                   and not (m.replaced_by and m.state == READY)
                   and not (m.state == DRAINING and m.ticket in self._drain_hold)]) \
                + self.moves_expected() < self.config.target:
            if self._order() is None:
                break
        self._slots_short()
        if self.breaker.tripped and not self.live():
            self.stop("breaker tripped and no member left")

    def _replace_lead(self, m: Member) -> float:
        """How long before ``m``'s known end (lease end, hard end) its replacement is ordered:
        ``replace_lead_s``, or with ``replace_lead_auto`` its offer's measured lead."""
        if not self.config.replace_lead_auto or self.offer_ledger is None:
            return self.config.replace_lead_s
        lead = float(self.offer_ledger.lead_s(m.ticket, self.config.replace_lead_s))
        born = m.granted if m.granted is not None else m.created
        if m.lease_until is not None and born:  # never more than half its life: no successor of a successor
            lead = min(lead, max(0.0, (m.lease_until - born) / 2))
        return lead

    def set_target(self, target: int, *, retire: Any = (), mode: str | None = None, source: str = "desired",
                   **extra: Any) -> None:
        """A new target from the fleet's desired state, for a pool without a scale control
        file (a pool with one gets it through ``pool-scale``, so the file and the pool agree)."""
        target = int(target)
        if target < self.config.target:
            self.shrink = max(self.shrink, len(self.counted()) - target)
        if target != self.config.target:
            self._event("target_changed", old=self.config.target, new=target, source=source, **extra)
            self.config.target = target
        if retire:
            self._retire_req = [str(t) for t in retire]
            self.scale_mode = str(mode) if mode in el.SCALE_DOWN_MODES else None

    def start_roll(self, why: str) -> list[str]:
        """Replace every live member one at a time (the pool's config changed: new members
        start with the new one). The tickets to replace."""
        self.roll_tickets = [m.ticket for m in self.live() if m.state not in (DRAINING, FENCING)]
        self._event("roll_started", why=why, tickets=list(self.roll_tickets))
        self._save_now()
        return list(self.roll_tickets)

    def _roll(self) -> None:
        """One step of a rolling replacement (``start_roll``). Only when every counted member
        is ready and no replacement is in flight: with a free slot, a replacement is ordered
        for the next old member (make before break: the old one goes once its successor is
        ready, as at a lease end); without one, the old member is fenced, its shard and data
        slot handed on and it is released, and the fill-up orders its successor. Either way
        at most one member is short at any time."""
        live = {m.ticket: m for m in self.live()}
        self.roll_tickets = [t for t in self.roll_tickets
                             if t in live and live[t].state not in (DRAINING, FENCING)]
        if not self.roll_tickets:
            self._event("roll_done")
            return
        counted = [m for m in self.live() if m.retiring_since is None and m.state != DRAINING]
        if any(m.state != READY for m in counted) or len(counted) < self.config.target:
            return  # a member is still coming up (or a successor of the last step)
        if any(m.replaced_by for m in counted):
            return
        # a member already going (retiring, or moving to another pool) is not replaced: it leaves anyway
        m = next((live[t] for t in self.roll_tickets if live[t].state == READY and not live[t].paused
                  and live[t].retiring_since is None and not (self.moves and self.moving_out(live[t]))), None)
        if m is None:
            return
        if self._free_account() is not None:
            if self._order(replaces=m) is not None:
                self._event("roll_step", ticket=m.ticket, shard=m.shard, how="make_before_break")
            return
        self._event("roll_step", ticket=m.ticket, shard=m.shard, how="break_before_make")
        if self._fence(m, "config rolled"):
            self._handoff_slot(m)
            self._drain(m, "config rolled")

    def _watch_paused(self, m: Member, now: float) -> bool:
        """A paused member: only its ticket is read (spend, lease end). True: nothing else
        is done this tick; False: its ticket ended, so the pause is over and the member is
        watched as usual (an eviction is replaced, a release by a person is respected)."""
        status = self._status(m, now)
        if status.state == "active":
            if m.granted is None and status.billing:  # nothing runs (or bills) before the provider schedules it
                m.granted = now
            self._charge(m, now)
            end = el.effective_end(status)
            if end is not None:
                m.lease_until = end
            if m.lease_until is not None and now >= m.lease_until - self.config.end_margin_s:
                self._once(m, "paused_lease_end", "manual_paused_past_lease_end", lease_until=m.lease_until)
            return True
        if status.state == "ended":
            m.paused = False
            self._event("manual_pause_ended", ticket=m.ticket, shard=m.shard, end_reason=status.end_reason)
            return False
        return True

    def _manual_release(self, m: Member, now: float, *, by_console: bool) -> None:
        """A person released ``m`` (``nc down`` or the NC console): lower the target by one
        (unless ``nc down`` did already, or a replacement in flight takes its place), order
        no replacement, hand nothing on."""
        entry = self.manual_released.get(m.ticket) or {}
        successor = next((s for s in self.members if s.state != GONE and s.replaces == m.ticket), None)
        old = self.config.target
        new = old
        if successor is None and not entry.get("target_lowered"):
            new = max(0, old - 1)
        self._event("manual_release_detected", ticket=m.ticket, account=m.account, shard=m.shard,
                    old=old, new=new, by="console" if by_console else "nc down",
                    detail=("a person released this node: the pool lowers its target and orders no replacement "
                            "(elastic.external_release replace: order one as before)"))
        if new != old:
            self.record_target(new, source="manual_release",
                               manual_released={**self.manual_released, m.ticket: {"target_lowered": True}})
            self.manual_released[m.ticket] = {"target_lowered": True}
        if m.replaces:  # it was a replacement: its predecessor is not replaced again by it
            for p in self.members:
                if p.ticket == m.replaces and p.state != GONE:
                    p.replaced_by = None
        m.retiring_since = m.retiring_since or now
        self._finish_retire(m, now, outcome="released by a person", alone=True, must_release=True)

    def _watch_kept(self, m: Member, now: float) -> None:
        """A member kept after a configuration error: its lease end and its ticket's
        end still count (an ended or overdue ticket is released); the node is not probed."""
        status = self._status(m, now)
        if status.state == "active":
            self._charge(m, now)
            end = el.effective_end(status)
            if end is not None:
                m.lease_until = end
        elif status.state == "ended":
            m.end_reason = status.end_reason
            self._charge(m, now)
            self._drain(m, "ended while halted")
        if status.state == "active" and m.lease_until is not None \
                and now > m.lease_until + self.ecfg.overdue_grace_s:
            self._drain(m, "overdue while halted")

    def _handoff_slot(self, m: Member) -> None:
        """A member drained at its lease end with no ready replacement: its slot and
        shard go to the replacement in flight, else to the next order."""
        successor = next((s for s in self.members if s.state != GONE and s.replaces == m.ticket), None)
        if successor is not None:
            return
        if m.joined or m.replaces_shard is not None or m.data_slot is not None:
            self.pending.append({"data_slot": m.data_slot, "shard": m.shard if m.joined else m.replaces_shard,
                                 "lost": False, "from": m.ticket})

    def _status(self, m: Member, now: float) -> el.LeaseStatus:
        try:
            got = self._polled.pop(m.ticket, None)
            if isinstance(got, BaseException):
                raise got
            status = got if got is not None else el.LeaseStatus.of(self.ops.poll(m))
        except Exception as error:  # noqa: BLE001 - the control plane blinked; nothing is decided on it
            if m.status_fail_since is None:
                m.status_fail_since = now
            if error_is(error, BLOCKED_ERRORS):  # once, with the action: retried every tick, never "ended"
                if "request_refused" not in m.alerted:
                    self.log(f"pool: status of {m.ticket} refused: {error}"[:400])
                self._once(m, "request_refused", "provider_request_refused", level="alert", call="status",
                           error=str(error)[:300], action=getattr(error, "action", ""),
                           detail="the member is kept as it is (maybe still billed); nothing is decided on it")
                return el.LeaseStatus("unknown")
            self.log(f"pool: status of {m.ticket} failed: {error!r}"[:300])
            return el.LeaseStatus("unknown")
        if m.status_fail_since is not None:
            m.status_fail_since = None
            if "control_plane" in m.alerted:
                m.alerted.remove("control_plane")
                self._event("control_plane_recovered", ticket=m.ticket)
        return status

    def _probe(self, m: Member) -> el.Probe | None:
        probe = getattr(self.ops, "probe", None)
        if probe is None or m.state not in (STARTING, READY) or self._starting(m):
            return None
        try:
            got = self._probed.pop(m.ticket, None)
            if isinstance(got, BaseException):
                raise got
            return got if got is not None else probe(m)
        except Exception as error:  # noqa: BLE001 - a probe that cannot run is an unreachable node
            self.log(f"pool: probe of {m.ticket} failed: {error!r}"[:300])
            return el.Probe(node=el.PROBE_UNREACHABLE)

    def _rerun_start(self, m: Member, now: float) -> None:
        """A start a pool restart cut off, with no sampler on the node: run it again (every
        start step is idempotent). Its start timeout counts from the rerun, as for an
        in-place restart, and like those it counts against ``max_sampler_restarts``: past
        that the timeout keeps counting from the earlier start, so a node whose start keeps
        taking the pool loop down is still timed out and retired, not kept forever."""
        m.state = PROVISIONING
        if m.restarts < self.ecfg.max_sampler_restarts:
            m.restarts += 1
            m.created = now
        else:
            self._event("start_rerun_window_spent", ticket=m.ticket, shard=m.shard, restarts=m.restarts)

    def _watch(self, m: Member, now: float) -> None:
        cfg = self.ecfg
        if self._paused_now(m):  # paused while this tick ran: no action on it
            return
        if m.ticket in self._recheck:  # restored mid-start: keep it when its sampler runs
            self._recheck.discard(m.ticket)
            probe = self._probe(m)
            if probe is not None and probe.node != el.PROBE_UNREACHABLE and probe.sampler == "running":
                self._event("start_resumed", ticket=m.ticket, shard=m.shard, joined=bool(probe.joined))
            else:
                self._rerun_start(m, now)
        future = self._starts.get(m.ticket)
        status = None
        if future is not None and future.done():  # a background start finished
            self._starts.pop(m.ticket)
            error = future.exception()
            if error is not None and not isinstance(error, Exception):
                raise error  # the store lock lost / not confirmed before the start: not a start failure
            if future.exception() is not None:
                status = self._status(m, now)
                if status.state != "ended":
                    self._start_failed(m, now, future.exception())
                    return
                # the start failed because its ticket ended (evicted mid-start): the end is
                # handled below like any eviction, not counted as a start failure too
                self._event("start_failed", ticket=m.ticket, shard=m.shard, error=repr(future.exception())[:300],
                            ticket_ended=True)
        if status is None:
            status = self._status(m, now)
        if status.state == "active":
            if m.granted is None and not status.billing and status.detail:
                # started, but the provider has not placed it yet (no Modal GPU worker free):
                # not granted, not billed; reported again at doubling intervals, escalated,
                # and ended by unscheduled_timeout_s (when set) or start_timeout_s
                if self._unscheduled(m, now, status.detail):
                    return
            if m.granted is None and status.billing:  # nothing runs (or bills) before the provider schedules it
                since = status.billing_since
                m.granted = now if since is None else max(min(float(since), now), m.created)
                if "unscheduled" in m.alerted:
                    self._event("member_scheduled", ticket=m.ticket, account=m.account, shard=m.shard,
                                unscheduled_s=round(now - m.created))
                if status.gpus and status.rate_ucr_per_gpu_hour:
                    m.hourly_ucr = int(status.gpus) * int(status.rate_ucr_per_gpu_hour)
            self._charge(m, now)
            end = el.effective_end(status)
            if end is not None:
                m.lease_until = end
        probe = self._probe(m) if status.state == "active" else None
        if m.granted is None and probe is not None and probe.joined:
            self._grant_late(m, now, "its sampler joined (probe)")
        if probe is not None and probe.node != el.PROBE_UNREACHABLE and probe.sampler == "running":
            self._note_progress(m, probe, now)
            m.absent_seen = False
            if m.state == READY:
                m.resumed = False  # its sampler outlived the pause: a later exit is a crash
        if probe is not None:
            if probe.node == el.PROBE_UNREACHABLE:
                if m.unreachable_since is None or m.unreachable_seen is None:
                    m.unreachable_since = now
                m.unreachable_seen = now
            else:
                if m.unreachable_since is not None:
                    self._event("node_reachable_again", ticket=m.ticket, after_s=round(now - m.unreachable_since))
                    if "blip" in m.alerted:
                        m.alerted.remove("blip")
                m.unreachable_since = m.unreachable_seen = None
            if probe.joined and not m.joined:
                m.joined = True
                self.fatal_starts = 0  # a sampler of this config started: the earlier failures were not the config
            self._metrics_seen(m, probe)
            self._vram_seen(m, probe)
            self._health_seen(m, probe, now)
        elif m.unreachable_since is not None and m.unreachable_seen is not None:
            # not probed this tick (the status call failed, a start runs): the time since the
            # last look says nothing about the node, so the grace does not run through it.
            # Else two lone probe failures around such a gap read as one long outage and a
            # healthy node is fenced and deleted.
            m.unreachable_since += now - m.unreachable_seen
            m.unreachable_seen = now
        verdict = el.classify(status, probe, now=now, unreachable_since=m.unreachable_since, cfg=cfg,
                              joined=m.joined if probe is None else (m.joined or probe.joined))
        kind = verdict.kind

        if kind == el.CONTROL_BLIP:
            if m.status_fail_since is not None and now - m.status_fail_since >= cfg.control_plane_alert_s:
                self._once(m, "control_plane", "control_plane_unreachable",
                           for_s=round(now - m.status_fail_since))
            return
        if kind in (el.EVICTED, el.EXPIRED, el.RELEASED, el.BALANCE):
            m.end_reason = status.end_reason
            self._charge(m, now)
            ours = kind == el.RELEASED and bool(getattr(self.ops, "released_by_us", lambda t: False)(m.ticket))
            if kind == el.RELEASED and (not ours or m.ticket in self.manual_released) \
                    and self.ecfg.external_release == "respect":
                self._manual_release(m, now, by_console=not ours)
                return
            self._event({el.EVICTED: "evicted", el.EXPIRED: "expired",
                         el.RELEASED: "released_by_earlier_pool" if ours else "released_externally",
                         el.BALANCE: "ended_for_balance"}[kind], ticket=m.ticket, account=m.account,
                        shard=m.shard, end_reason=status.end_reason, state_was=m.state,
                        **({"detail": status.detail} if getattr(status, "detail", None) else {}))
            if not m.joined and is_spec_rejected(getattr(status, "detail", None)):
                self._fatal_start(m, now, str(status.detail), at_once="sampler_spec_rejected")
            elif not m.joined and is_fatal_start(getattr(status, "detail", None)):
                self._fatal_start(m, now, str(status.detail))
            fallback = getattr(self.ops, "has_fallback_offer", None)
            # never granted (e.g. lost in provisioning). A granted member back in PROVISIONING
            # (a start retry, a start rerun after a pool restart) was evicted after its grant:
            # the provider took a running node, which is not a failure of this pool
            never_granted = m.state == PROVISIONING and m.granted is None
            if never_granted and fallback is not None and fallback():
                self._event("offer_failed", ticket=m.ticket, account=m.account)  # that offer cools down
            elif never_granted:
                self._fail(now, f"ticket {m.ticket} ended before a grant")
            if never_granted and self._shard_never_used(m):
                self._give_back.add(m.ticket)  # once its release is confirmed (_released)
            self._retire(m, kind, lost=True, must_release=True)  # its ticket ended: nothing to keep
            if kind == el.BALANCE:
                self.stop("a ticket ended for the balance")
            return
        if kind == el.OVERDUE:
            self._event("lease_overdue", ticket=m.ticket, account=m.account, shard=m.shard, detail=verdict.detail)
            self._retire(m, "overdue", lost=False, must_release=True)  # billed past its lease
            return
        if kind == el.LOST:
            sick = el.health_lost(probe, now=now)
            if sick is not None:  # its health check read lost (yeto.hw.node_health): the cause first
                self._event("node_health", ticket=m.ticket, account=m.account, shard=m.shard, verdict="lost",
                            reasons=sick)
            self._event("node_lost", ticket=m.ticket, account=m.account, shard=m.shard, detail=verdict.detail)
            if not m.joined:
                self._fail(now, f"node of {m.ticket} lost before its sampler joined")
            self._retire(m, "node lost", lost=True)
            return
        if kind == el.NETWORK_BLIP:
            self._once(m, "blip", "network_blip", detail=verdict.detail)
            return
        if kind == el.PREEMPT_NOTICE:
            self._once(m, "preempt", "preempt_notice", detail=verdict.detail, preempt_at=status.preempt_at)
        if kind == el.FINISHED and m.handed_off:  # it stopped for its successor (sampler_resume handoff)
            if not any(s.state != GONE and s.replaces == m.ticket for s in self.members):
                self._once(m, "handed_off", "sampler_handed_off")
                self._retire(m, "handed off", lost=False)
            return
        if kind == el.FINISHED:
            # once the data ended (another sampler finished) nothing is restarted any more
            if not self.finished and self._exit_zero_not_data_end(m, now):
                return
            self._event("sampler_finished", ticket=m.ticket, shard=m.shard)
            # a normal end (the data ended): no restart, no replacement node, no new order
            self.finished = self.finished or f"sampler {m.shard} finished (exit 0)"
            self.pending.clear()
            self._drain(m, "sampler finished")
            if self.ecfg.stop_on_finish:
                self.stop(f"sampler {m.shard} finished (exit 0)")
            return
        if kind == el.NOT_RUN:
            self._not_run(m, now, verdict.detail)
            return
        if kind == el.CRASHED:
            if m.state == READY and probe is not None and probe.sampler == "absent" and not m.absent_seen:
                # a restart removes the container first: one reading that it is not there
                # (a ready sampler's container does not go by itself) waits for a second one
                m.absent_seen = True
                return
            m.absent_seen = False
            self._crashed(m, now, verdict.detail)
            return
        if kind == el.CONFIG_ERROR:
            self._config_error(m, verdict.detail)
            return
        if kind == el.HEALTHY and m.state == READY and probe is not None and self._engine_stalled(m, probe, now):
            return

        if m.state == PROVISIONING:
            if status.state == "active" and m.start_retry_at is not None and now < m.start_retry_at:
                return  # a transient start failure: the retry waits out its backoff
            blocker = self._fence_blocker(m) if status.state == "active" else None
            if blocker is not None:
                # the shard it continues is not fenced yet: its old sampler may still write
                # and hold its claims. The start waits for the fence.
                self._once(m, "fence_wait", "start_waits_for_fence", predecessor=blocker.ticket,
                           predecessor_shard=blocker.shard)
                m.fence_wait_since = now if m.fence_wait_since is None else m.fence_wait_since
                if now - m.fence_wait_since >= float(self.ecfg.fence_blocked_hold_s):
                    # granted and billed for nothing: released; what it was to continue goes
                    # back to pending and is ordered again once the fence succeeded. Not a
                    # provisioning failure (the breaker does not count it).
                    self._event("fence_blocked_node_released", ticket=m.ticket, account=m.account, shard=m.shard,
                                predecessor=blocker.ticket, predecessor_shard=blocker.shard,
                                waited_s=round(now - m.fence_wait_since))
                    self._retire(m, "start blocked by an owed fence", lost=False)
                return
            m.fence_wait_since = None
            if status.state == "active" and "fence_wait" in m.alerted:
                m.alerted.remove("fence_wait")
                m.created = now  # the start timeout counts from here, not from the wait
            if status.state == "active":  # a provider without leases (sky) has no lease_until
                # A failed member-table write cannot leave a new sampler producing
                # unconsumed groups. Retry the durable publication on the next tick.
                if self.config.dynamic_shards and not self._save_now():
                    return
                m.start_retry_at = None
                self._clear_stale_handoff(m)
                m.state = STARTING
                m.started = now
                live = False
                for p in self.members:  # its sampler asks the one of that shard to stop
                    if m.replaces_shard and p.shard == m.replaces_shard and p.state != GONE:
                        p.handed_off = live = True
                # the spec's predecessor_retired: the pool already fenced / retired it
                m.predecessor_retired = bool(m.replaces_shard) and not live
                if getattr(self.ops, "start_in_background", False):
                    # node setup + model pull take tens of minutes: the other members
                    # stay watched meanwhile
                    if self._executor is None:
                        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

                        self._executor = ThreadPoolExecutor(max_workers=max(2, len(self.config.accounts)),
                                                            thread_name_prefix="nc-start")
                    self._starts[m.ticket] = self._executor.submit(self.ops.start, m, self.shards())
                    return
                try:
                    self.ops.start(m, self.shards())
                except Exception as error:  # noqa: BLE001
                    self._start_failed(m, now, error)
                    return
            elif now - m.created > cfg.start_timeout_s:
                self._event("grant_timeout", ticket=m.ticket, account=m.account, state=status.state,
                            waited_s=round(now - m.created))
                self._fail(now, f"ticket {m.ticket} not granted")
                self._retire(m, "not granted", lost=False)
                return
        elif m.state == STARTING:
            ready = (m.joined if getattr(self.ops, "probe", None) is not None else self.ops.ready(m))
            if ready:
                if m.granted is None:
                    self._grant_late(m, now, "its sampler is ready")
                m.state, m.joined = READY, True
                if not m.ever_ready:  # restarts while the node was still being set up are not a crash loop
                    m.ever_ready, m.restarts = True, 0
                m.ready_since = now
                self.breaker.success()
                self.log(f"pool: {m.ticket} ready (shard {m.shard})")
                self._event("member_ready", ticket=m.ticket, account=m.account, shard=m.shard,
                            order_to_ready_s=round(now - m.created),
                            grant_to_ready_s=None if m.granted is None else round(now - m.granted),
                            restarts=m.restarts, continues_shard=m.replaces_shard,
                            usd_per_h=self._usd_per_h(m))
            elif m.started is not None and now - m.created > cfg.start_timeout_s:
                self._event("start_timeout", ticket=m.ticket, shard=m.shard, waited_s=round(now - m.created))
                self._fail(now, f"sampler on {m.ticket} not up")
                self._retire(m, "start timeout", lost=False)

    def _not_run(self, m: Member, now: float, detail: str) -> None:
        """The sampler exited with the "did not run" code (``el.NOT_RUN``): a stop request
        on its shard it obeyed at its join, or a shard whose data had already ended. Not
        the end of the data, never a normal finish: ``sampler_not_run`` (with the reason
        and successor the run's store records, ``ops.exit_evidence``) and a WARNING line.
        A live member of this pool that continues the shard: the designed handoff. Else
        the member is retired (its shard fenced, a new order continues its prompts on
        the next shard; the provisioning breaker counts it, so a loop stops ordering)."""
        if m.retiring_since is not None:  # scaled down: nothing is handed on
            self._finish_retire(m, now, outcome="sampler did not run")
            return
        seen: dict[str, Any] = {}
        read = getattr(self.ops, "exit_evidence", None)
        if read is not None:
            try:
                seen = dict(read(m) or {})
            except Exception as error:  # noqa: BLE001 - the verdict stands without the detail
                seen = {"evidence_error": repr(error)[:300]}
        reason = seen.get("not_run")
        successor = seen.get("not_run_successor") or seen.get("handoff")
        if "not_run" not in m.alerted:
            self.log(f"pool: WARNING: the sampler on {m.ticket} (shard {m.shard}) did not run: "
                     f"{reason or 'its shard was handed off or had ended'}"
                     + (f" (stop request for {successor})" if successor else "")
                     + "; this is not the end of the data")
        self._once(m, "not_run", "sampler_not_run", reason=reason, successor=successor, detail=detail,
                   why=seen.get("not_run_why"), ended_by=seen.get("not_run_ended_by"),
                   evidence_error=seen.get("evidence_error"))
        live = successor is not None and any(s is not m and s.state != GONE and s.shard == successor
                                             for s in self.members)
        if live:  # it stopped for its successor in this pool (sampler_resume handoff)
            m.handed_off = True
            if not any(s.state != GONE and s.replaces == m.ticket for s in self.members):
                self._once(m, "handed_off", "sampler_handed_off")
                self._retire(m, "handed off", lost=False)
            return
        self._fail(now, f"sampler on {m.ticket} did not run")
        self._retire(m, f"sampler did not run ({reason or 'handed off or ended'})", lost=False)

    def _config_error(self, m: Member, detail: str) -> None:
        """A deterministic refusal (the same config fails on every node): keep the node
        and its shard (no fence, no drain, no restart, no replacement), halt the pool
        until :meth:`retry`. Lease ends, evictions and the patrol still apply."""
        if m.config_error is None:
            m.config_error = detail
            self.halted = f"configuration error on {m.ticket} (shard {m.shard}): {detail}"
            self.log(f"pool: CONFIGURATION ERROR: {self.halted}; fix the config and run pool-retry")
            self._event("sampler_config_error", ticket=m.ticket, account=m.account, shard=m.shard, detail=detail)

    def retry(self, check: Callable[[], None] | None = None) -> list[str]:
        """Restart the sampler in place on every member halted by a configuration
        error (``check()`` raises when the fixed config is still wrong); returns
        their tickets."""
        if check is not None:
            check()
        restart = getattr(self.ops, "restart", None)
        done = []
        for m in self.live():
            if m.config_error is None:
                continue
            if restart is None:
                raise RuntimeError("these pool ops cannot restart a sampler in place")
            self._clear_stale_handoff(m)
            restart(m, self.shards())
            now = self.clock()
            m.config_error = None
            m.fenced_for_restart = False  # a new sampler replaced the fenced one
            m.restarts = 0  # restarts before a configuration fix are not a crash loop
            m.state, m.started, m.joined, m.created = STARTING, now, False, now
            self._event("sampler_retry", ticket=m.ticket, shard=m.shard)
            done.append(m.ticket)
        self.halted = None
        self.failed, self.fatal_starts = None, 0
        return done

    def _unscheduled(self, m: Member, now: float, detail: Any) -> bool:
        """``m`` waits for the provider to place it. ``member_unscheduled`` at once, then after
        ``unscheduled_alert_s`` and at doubling intervals (``waited_s``, ``level`` info / warning /
        critical by ``unscheduled_warn_s`` / ``unscheduled_critical_s``); a warning or critical
        report also logs a line and writes a ``pool.unscheduled_alert`` warn. Past
        ``unscheduled_timeout_s`` (when set): ``member_unscheduled_timeout``, the member is
        released and the pool fails like :meth:`_fatal_start` (``failed``: run up stops the
        island instead of billing its trainer while the pool queues). True: ``m`` was retired."""
        cfg, waited = self.ecfg, now - m.created
        first = float(cfg.unscheduled_alert_s)
        sent = self._unscheduled_reports.get(m.ticket)
        if "unscheduled" not in m.alerted:
            m.alerted.append("unscheduled")
            sent = 0
        elif sent is None:  # reported before a pool restart: the reports already due count as sent
            sent = 1
            while waited >= first * 2 ** (sent - 1):
                sent += 1
        due = 0.0 if sent == 0 else first * 2 ** (sent - 1)
        if waited >= due:
            sent += 1
            level = ("critical" if waited >= cfg.unscheduled_critical_s else
                     "warning" if waited >= cfg.unscheduled_warn_s else "info")
            self._event("member_unscheduled", ticket=m.ticket, account=m.account, shard=m.shard, detail=detail,
                        waited_s=round(waited), level=level, report=sent)
            if level != "info":
                self.log(f"pool: {level.upper()}: {m.ticket} still waits to be scheduled after {waited:.0f} s"
                         f" ({detail})"[:300])
                limit = cfg.unscheduled_critical_s if level == "critical" else cfg.unscheduled_warn_s
                self._trip("pool.unscheduled_alert", round(waited), limit, "warn", state="warn",
                           detail=f"{m.ticket} unscheduled for {waited:.0f} s ({level})")
        self._unscheduled_reports[m.ticket] = sent
        timeout = cfg.unscheduled_timeout_s
        if timeout is None or waited <= timeout:
            return False
        why = f"{m.ticket} not scheduled by its provider within {timeout:.0f} s"
        self._event("member_unscheduled_timeout", level="critical", ticket=m.ticket, account=m.account,
                    shard=m.shard, waited_s=round(waited), limit_s=timeout, detail=detail)
        self._trip("pool.unscheduled_timeout", round(waited), timeout, "halt", detail=why)
        if self.failed is None:
            self.failed = f"{why}: {detail}"[:500]
            self.halted = self.halted or f"pool failed: {self.failed}"
            self.log(f"pool: CRITICAL: pool failed: {self.failed}; no further order (the provider has no "
                     "capacity: run up stops this pool's island)")
            self._event("pool_failed", level="critical", reason="unscheduled_timeout", detail=self.failed)
        self._retire(m, "unscheduled timeout", lost=False, must_release=True)
        return True

    def _fatal_start(self, m: Member, now: float, detail: str, *, at_once: str | None = None) -> None:
        """``m``'s sampler failed its start checks before it joined (:func:`is_fatal_start`):
        ``sampler_start_fatal``. ``elastic.breaker_failures`` of them in a row (no sampler
        joined in between) fail the pool: ``failed`` (halted, no further order; in the state
        document, where ``yeto run up`` stops the island whose pools all failed), a CRITICAL
        line, ``pool_failed`` and a ``pool.provision_breaker`` halt trip. Infra ends (an
        eviction, a lost node, a queue) never count here. ``at_once`` (a key of
        :data:`AT_ONCE_FAILURES`): a failure no other node can change (the sampler refused its
        spec, :func:`is_spec_rejected`; the provider's app is gone for good): the first one
        fails the pool, with that reason."""
        self.fatal_starts += 1
        limit = 1 if at_once else self.ecfg.breaker_failures
        reason = at_once or "sampler_start_fatal"
        self._event("sampler_start_fatal", ticket=m.ticket, account=m.account, shard=m.shard, state_was=m.state,
                    count=self.fatal_starts, of=limit, detail=detail[-500:], reason=reason)
        if self.failed is not None or self.fatal_starts < limit:
            return
        if at_once:
            what, remedy = AT_ONCE_FAILURES[at_once]
            self.failed = f"{what} on {m.ticket} (shard {m.shard}), the same on every node: {detail[-300:]}"
            trip = f"pool failed: {what} on {m.ticket}"
        else:
            self.failed = (f"{self.fatal_starts} sampler(s) in a row failed their start checks before joining "
                           f"(last {m.ticket}): {detail[-300:]}")
            remedy = "a deterministic start failure: fix the sampler config / image, then start the run again"
            trip = f"pool failed: {self.fatal_starts} deterministic sampler start failures in a row"
        self.halted = self.halted or f"pool failed: {self.failed}"
        self.log(f"pool: CRITICAL: pool failed: {self.failed}; no further order ({remedy})")
        self._event("pool_failed", level="critical", reason=reason, count=self.fatal_starts,
                    of=limit, detail=detail[-500:])
        self._trip("pool.provision_breaker", self.fatal_starts, limit, "halt", detail=trip)

    def _start_failed(self, m: Member, now: float, error: BaseException) -> None:
        if getattr(error, "pool_fatal", None) in AT_ONCE_FAILURES:  # e.g. the provider's app is gone for good
            self._fatal_start(m, now, repr(error)[:1500], at_once=error.pool_fatal)
        elif not m.joined and is_spec_rejected(repr(error)):
            self._fatal_start(m, now, repr(error)[:1500], at_once="sampler_spec_rejected")
        elif not m.joined and is_fatal_start(repr(error)):
            self._fatal_start(m, now, repr(error)[:1500])
        if is_config_error(error):  # deterministic (setup, image, spec): keep the node, halt until pool-retry
            self._event("start_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300], kept=True)
            self._config_error(m, repr(error)[:300])
            return
        if is_transient_start_error(error) and m.start_retries < self.start_retries:
            # every start step is idempotent: one ssh exit 255 / relay timeout does not cost the node
            m.start_retries += 1
            delay = self.start_retry_s * 2 ** (m.start_retries - 1)
            m.start_retry_at = now + delay
            m.state = PROVISIONING
            self._event("start_retry", ticket=m.ticket, shard=m.shard, error=repr(error)[:300],
                        attempt=m.start_retries, of=self.start_retries, retry_in_s=delay)
            return
        self._event("start_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300],
                    retries=m.start_retries)
        self._fail(now, f"start on {m.ticket}")
        self._retire(m, "start failed", lost=False)

    def _clear_stale_handoff(self, m: Member) -> None:
        """Before a sampler starts on ``m.shard``: a stop request (handoff record) for
        that shard that no member of this pool wrote is left from an earlier run
        attempt that used the same shard name (a fenced shard of a failed pool); it
        would stop the new sampler at once. Such a record is set aside by the ops
        (``clear_stale_handoff``, the run's store only). The only request that stays is
        one of a live member this pool started to continue ``m.shard`` (its sampler
        wrote it). A record that names another shard this pool holds (the earlier
        attempt numbered its shards the same way) or a pool fence (a member this pool
        fenced is drained, never started again; a fence of the same ticket is left
        from the pool that held it before it was adopted) is stale."""
        clear = getattr(self.ops, "clear_stale_handoff", None)
        if clear is None or not m.shard:
            return
        keep = {s.shard for s in self.members if s is not m and s.state != GONE and s.shard
                and s.started is not None and s.replaces_shard == m.shard}
        try:
            record = clear(m, keep)
        except Exception as error:  # noqa: BLE001 - the sampler then reports the handoff itself
            self._event("stale_handoff_check_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300])
            return
        if record:
            self._event("stale_handoff_set_aside", ticket=m.ticket, shard=m.shard,
                        successor=record.get("successor"), requested_at=record.get("requested_at"))

    def _starting(self, m: Member) -> bool:
        """A background start of ``m`` still runs (its node is not probed for a sampler yet)."""
        future = self._starts.get(m.ticket)
        return future is not None and not future.done()

    def _crashed(self, m: Member, now: float, detail: str) -> None:
        if m.retiring_since is not None:  # scaled down: not restarted
            self._finish_retire(m, now, outcome="sampler exited")
            return
        if self._paused_now(m):  # a pause holds: never restarted
            return
        restart = getattr(self.ops, "restart", None)
        if restart is not None and m.resumed:  # stopped during a pause: not a crash
            m.resumed = False
            m.ready_since = None
            self._event("sampler_restart", ticket=m.ticket, shard=m.shard, attempt=m.restarts, detail=detail,
                        after_resume=True)
            try:
                restart(m, self.shards())
                m.fenced_for_restart = False  # a new sampler replaced the fenced one
            except Exception as error:  # noqa: BLE001
                self._event("start_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300])
                if is_config_error(error):
                    self._config_error(m, repr(error)[:300])
                    return
            m.state, m.started, m.joined = STARTING, now, False
            m.created = now
            return
        reset = self.ecfg.sampler_restart_reset_s
        if m.restarts and m.ready_since is not None and reset is not None and now - m.ready_since >= reset:
            m.restarts = 0  # healthy long enough since the last restart: a new crash, not a loop
        m.ready_since = None
        if restart is not None and m.restarts < self.ecfg.max_sampler_restarts:
            m.restarts += 1
            self._event("sampler_restart", ticket=m.ticket, shard=m.shard, attempt=m.restarts, detail=detail)
            try:
                restart(m, self.shards())
                m.fenced_for_restart = False  # a new sampler replaced the fenced one
            except Exception as error:  # noqa: BLE001
                self._event("start_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300])
                if is_config_error(error):
                    self._config_error(m, repr(error)[:300])
                    return
            m.state, m.started, m.joined = STARTING, now, False
            m.created = now  # the start timeout counts from the restart
            return
        self._event("sampler_crash_loop", ticket=m.ticket, shard=m.shard, restarts=m.restarts, detail=detail)
        halt = not m.ever_ready and self.ecfg.crash_loop_before_ready == "halt"
        self._trip("pool.crash_loop", m.restarts, self.ecfg.max_sampler_restarts, "halt" if halt else "replace",
                   slot=m.account, detail=f"{m.ticket} shard {m.shard}: {detail}"[:300],
                   legacy_event="sampler_crash_loop")
        if halt:
            # never joined: a replacement would run the same image / model / spec and fail alike
            self._config_error(m, f"crash loop before the first join: {detail}")
            return
        self._fail(now, f"sampler on {m.ticket} crash loop")
        self._retire(m, "sampler crash loop", lost=False)

    def _exit_zero_not_data_end(self, m: Member, now: float) -> bool:
        """A sampler ended with exit 0: before that is read as the end of the data, ask the
        run's store why it ended (``ops.exit_evidence``; ops without it: False, as before).
        A sampler that obeys a stop request (handoff record) or leaves FENCED (its lease
        taken by a pool fence, its dispenser member retired by an operator) ends cleanly
        too, and this pool may not know it asked: its fence is written to the store before
        its state is saved. True: handled here, the data has not ended.

        * a stop request naming a live member's shard: that member continues the shard;
        * any other stop request (a pool fence): the node is retired as fenced and the
          next order continues its shard;
        * no stop request, the lease held by a pool fence or the newest incarnation left
          FENCED: the sampler is restarted in place like a crashed one (counted toward
          ``max_sampler_restarts``; past it the node is replaced);
        * the store did not read: nothing is decided this tick.

        The store's records decide whenever the ops can read them; ``fenced_for_restart``
        (this pool's memory of a stall fence) is the fallback for ops that cannot, because
        the note can be wrong both ways: lost with a killed pool, or left set after a
        restart whose call failed although the new sampler runs."""
        read = getattr(self.ops, "exit_evidence", None)
        if read is None:
            if m.fenced_for_restart:
                # no store to ask: this pool's own note that it fenced the incarnation for a
                # restart that did not replace it (e.g. its start failed on one ssh error)
                self._restart_fenced(m, now)
                return True
            return False
        try:
            seen = read(m)
        except Exception as error:  # noqa: BLE001 - never end the pool on a store that did not read
            self._once(m, "exit_evidence", "exit_evidence_unreadable", error=repr(error)[:300])
            return True
        if "exit_evidence" in m.alerted:
            m.alerted.remove("exit_evidence")
        if not seen:
            return False
        successor = seen.get("handoff")
        # a pool fence on the lease that did not supersede the newest incarnation (it never
        # held the lease: a sampler without a lease, or an old fence left on the shard) says
        # nothing about that incarnation: its FINISHED leave is the end of the data
        untouched = seen.get("leave") == "FINISHED" and seen.get("superseded") is False
        fenced = (bool(seen.get("pool_fenced")) and not untouched) or seen.get("leave") == "FENCED"
        if successor is None and not fenced:
            return False
        self._event("sampler_exit_not_data_end", ticket=m.ticket, account=m.account, shard=m.shard,
                    handoff=successor, lease=seen.get("lease"), leave=seen.get("leave"))
        if successor is not None:
            if any(s is not m and s.state != GONE and s.shard == successor for s in self.members):
                m.handed_off = True  # the next tick takes it as handed off
            else:
                self._retire(m, "fenced", lost=False)
            return True
        self._crashed(m, now, f"sampler left fenced (exit 0): lease {seen.get('lease')}, leave {seen.get('leave')}")
        return True

    def _vram_seen(self, m: Member, probe: el.Probe) -> None:
        """A new high-VRAM alert on the sampler's tape (``rl_sampler_vram_high``)
        becomes the pool event ``sampler_vram_high`` (once per alert)."""
        alerts = getattr(probe, "vram_alerts", None)
        if alerts is None:
            return
        if alerts < m.vram_alerts_seen:  # a new incarnation writes a new tape
            m.vram_alerts_seen = 0
        if alerts > m.vram_alerts_seen:
            m.vram_alerts_seen = alerts
            self._event("sampler_vram_high", ticket=m.ticket, account=m.account, shard=m.shard,
                        max_frac=getattr(probe, "vram_max_frac", None), alerts=alerts)

    def _health_seen(self, m: Member, probe: el.Probe, now: float) -> None:
        """A node health check that could not read (``yeto.hw.node_health``; a check older
        than three periods is one): one ``node_health_read_failed`` event until a check
        reads again. What the check cannot judge on the node (``degraded``): one
        ``node_health_degraded`` event. A check whose fabric manager restarted
        (``fm_restarted``): one ``node_health_fm_restarted`` event per check (by its ``at``;
        a check between two probes is seen in the next one's streak). A check that reads
        ``lost`` makes the verdict ``LOST`` (:func:`yeto.launch.pool.status.classify`)."""
        from ...hw import node_health  # noqa: PLC0415

        health = node_health.fresh(getattr(probe, "health", None), now)
        if not isinstance(health, Mapping):
            return
        if health.get("degraded"):
            self._once(m, "health_degraded", node_health.EVENT_DEGRADED, reasons=list(health["degraded"])[:5])
        restarted = health.get("fm_restarted")
        if isinstance(restarted, Mapping) and not health.get("stale"):
            key = f"health_fm_restarted@{health.get('at')}"
            if key not in m.alerted:
                m.alerted[:] = [k for k in m.alerted if not str(k).startswith("health_fm_restarted@")]
                self._once(m, key, node_health.EVENT_FM_RESTARTED, **dict(restarted))
        if health.get("verdict") == "read_failed":
            self._once(m, "health_read", "node_health_read_failed", reasons=list(health.get("reasons") or [])[:5])
        elif "health_read" in m.alerted:
            m.alerted.remove("health_read")

    def _metrics_seen(self, m: Member, probe: el.Probe) -> None:
        """Count probes in a row of a running sampler with no engine ``/metrics`` (wrong port,
        engine down): the stall detection is blind then; an event at the third."""
        if not getattr(self.ops, "reads_metrics", False) or probe.node == el.PROBE_UNREACHABLE \
                or probe.sampler != "running" or m.state != READY:
            return
        if probe.gen_tokens is not None:
            if m.metrics_misses >= METRICS_MISS_ALERT:
                self._event("engine_metrics_recovered", ticket=m.ticket, shard=m.shard, after=m.metrics_misses)
            m.metrics_misses = 0
            return
        m.metrics_misses += 1
        if m.metrics_misses == METRICS_MISS_ALERT:
            why = {"why": METRICS_OFF_WHY} if getattr(probe, "metrics_off", False) else {}
            self._event("engine_metrics_unreadable", ticket=m.ticket, account=m.account, shard=m.shard,
                        misses=m.metrics_misses, port=getattr(self.ops, "metrics_port", None), **why)

    def _note_progress(self, m: Member, probe: el.Probe, now: float) -> None:
        """The sampler's progress for the controller's rollout stall view: its tape grew
        since the last probe (a group or a trainer-wait heartbeat) or its engine's token
        counter moved. Read only: no verdict here."""
        m.trainer_wait = bool(probe.trainer_wait)
        grew_at = None if probe.progress_age_s is None else now - float(probe.progress_age_s)
        if m.progress_at is None:  # the first read: the clock starts, nothing moved yet
            m.progress_at = grew_at if grew_at is not None else (now if probe.gen_tokens is not None else None)
            return
        tokens = probe.gen_tokens is not None and m.tokens_seen is not None and probe.gen_tokens > m.tokens_seen
        tape = grew_at is not None and grew_at > m.progress_at + PROGRESS_SLACK_S
        if tokens or tape:
            m.progress_at = now if tokens else float(grew_at)
            m.progress_ticks += 1

    def _engine_stalled(self, m: Member, probe: el.Probe, now: float) -> bool:
        """Track the engine's token counter; True when the member was handled as stalled
        (requests running / queued, no generated token for ``engine_stall_s``)."""
        limit = self.ecfg.engine_stall_s
        if limit is None or probe.gen_tokens is None or probe.sampler != "running":
            return False
        if m.fenced_for_restart and m.fence_tokens is not None and probe.gen_tokens < m.fence_tokens:
            # the counter started over: a new engine process runs, so a restart whose call
            # failed (the ssh dropped after ``docker run``) did replace the fenced sampler. A
            # counter that only grew proves nothing (the stalled engine may have recovered,
            # and its sampler still leaves fenced): the note stays.
            m.fenced_for_restart, m.fence_tokens = False, None
        busy = (probe.running or 0) + (probe.queued or 0) > 0
        if m.tokens_seen is None or probe.gen_tokens != m.tokens_seen:
            if m.tokens_seen is not None and probe.gen_tokens > m.tokens_seen and m.stall_failures:
                self._event("engine_progress_resumed", ticket=m.ticket, shard=m.shard,
                            after_restarts=m.stall_failures)
                m.stall_failures = 0
            m.tokens_seen, m.tokens_moved_at = probe.gen_tokens, now
            return False
        if not busy or m.tokens_moved_at is None:  # idle (waiting for the trainer): not a stall
            m.tokens_moved_at = now
            return False
        if now - m.tokens_moved_at < limit:
            return False
        detail = (f"{probe.running} running, {probe.queued} queued, generation tokens flat at "
                  f"{probe.gen_tokens:.0f} for {now - m.tokens_moved_at:.0f}s")
        self._event("engine_stalled", ticket=m.ticket, shard=m.shard, detail=detail,
                    trainer_wait=probe.trainer_wait, failures=m.stall_failures)
        if m.stall_failures >= self.ecfg.max_stall_restart_failures:
            self._event("engine_stall_loop", ticket=m.ticket, shard=m.shard, restarts=m.stall_failures)
            self._fail(now, f"engine on {m.ticket} stalls after {m.stall_failures} restarts")
            self._retire(m, "engine stall loop", lost=False)
            return True
        restart = getattr(self.ops, "restart", None)
        if restart is None or self._paused_now(m):
            return False
        fence = getattr(self.ops, "fence_incarnation", None)  # lease only: the shard keeps sampling
        if fence is not None:  # the stuck incarnation's claims go back at once
            # noted before the call (a fence can take effect and still raise: a lost answer)
            # and saved before the restart (a pool killed during its ssh must not forget it)
            before = m.fenced_for_restart, m.fence_tokens
            m.fenced_for_restart, m.fence_tokens = True, probe.gen_tokens
            if not self._save_now():  # fail closed: neither fenced nor restarted; tried again next tick
                m.fenced_for_restart, m.fence_tokens = before
                return False
            try:
                self._owner_event(m, fence(m))
                self._event("incarnation_fenced", ticket=m.ticket, shard=m.shard, why="engine stalled")
            except Exception as error:  # noqa: BLE001
                # not owed like a shard fence: the restart below supersedes the incarnation at
                # its join, and when that fails too the stall is seen again after
                # engine_stall_s and both are tried again (max_stall_restart_failures, then
                # the node is retired with the shard fence, which is retried until it holds)
                self._event("fence_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300],
                            kind="incarnation")
        m.stall_failures += 1
        self._event("sampler_restart", ticket=m.ticket, shard=m.shard, attempt=m.stall_failures,
                    detail=f"engine stalled: {detail}")
        try:
            restart(m, self.shards())
            m.fenced_for_restart = False  # the new sampler replaced the fenced one
        except Exception as error:  # noqa: BLE001 - counts as a failed restart; probed again next tick
            self._event("start_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300])
            if is_config_error(error):
                self._config_error(m, repr(error)[:300])
                return True
        m.state, m.started, m.joined, m.created = STARTING, now, False, now
        m.tokens_seen = m.tokens_moved_at = None
        return True

    def _restart_fenced(self, m: Member, now: float) -> None:
        """The sampler this pool fenced for an in-place restart ended with exit 0 and no
        restart has replaced it yet: start the shard's sampler again on the node, counted
        toward ``max_sampler_restarts`` (past it the node is retired and replaced)."""
        if m.retiring_since is not None:  # scaled down: not restarted
            m.fenced_for_restart = False
            self._finish_retire(m, now, outcome="sampler exited")
            return
        self._once(m, "left_fenced", "sampler_left_fenced")
        restart = getattr(self.ops, "restart", None)
        if restart is None or self._paused_now(m):
            return
        reset = self.ecfg.sampler_restart_reset_s
        if m.restarts and m.ready_since is not None and reset is not None and now - m.ready_since >= reset:
            m.restarts = 0  # healthy long enough since the last restart
        m.ready_since = None  # counted from here: a restart that keeps failing reaches the limit
        if m.restarts >= self.ecfg.max_sampler_restarts:
            m.fenced_for_restart = False
            self._fail(now, f"sampler on {m.ticket} not restarted after its fence")
            self._retire(m, "fenced restart failed", lost=False)
            return
        m.restarts += 1
        self._event("sampler_restart", ticket=m.ticket, shard=m.shard, attempt=m.restarts,
                    detail="left fenced by this pool's restart (exit 0)")
        try:
            restart(m, self.shards())
        except Exception as error:  # noqa: BLE001 - tried again at the next tick
            self._event("start_failed", ticket=m.ticket, shard=m.shard, error=repr(error)[:300])
            if is_config_error(error):
                self._config_error(m, repr(error)[:300])
            return
        m.fenced_for_restart = False
        if "left_fenced" in m.alerted:
            m.alerted.remove("left_fenced")
        m.state, m.started, m.joined, m.created = STARTING, now, False, now
        m.tokens_seen = m.tokens_moved_at = None

    def _patrol(self, now: float) -> None:
        """Open tickets of this run (ledger, by id) that no live member owns are adopted
        as members (module doc); a stopping pool or ``release_orphans`` deletes them."""
        run_tickets = getattr(self.ops, "run_tickets", None)
        if run_tickets is None:
            return
        owned = {m.ticket for m in self.members if m.state != GONE}
        released = {m.ticket for m in self.members if m.state == GONE}  # drained and confirmed by us
        try:
            rows = list(run_tickets())
        except Exception as error:  # noqa: BLE001
            self.log(f"pool: patrol could not read the ledger: {error!r}")
            return
        if self.moves:  # a finished move out whose machine is gone is forgotten
            self.forget_moves(str(t) for _a, t in rows)
            unknown = self.moves_unknown()
            if unknown:  # which tickets are moving is not known: none is adopted or released
                if self.patrol_pause_due(now):
                    self._event("patrol_paused", level="critical",
                                why=f"the saved moves {' / '.join(unknown)} do not read",
                                unowned=[str(t) for _a, t in rows if str(t) not in {m.ticket for m in self.members}])
                return
        moving = self.moved_away() | set(self.moves.get("in", {})) if self.moves else set()
        for account, ticket in rows:
            account = _slot(account)
            if ticket in owned or ticket in moving:  # a machine moving to / from another pool is not an orphan
                continue
            if not self.stopped and not self.config.release_orphans and ticket not in released:
                self._adopt(account, str(ticket), now)
                owned.add(str(ticket))
                continue
            stray = Member(account, str(ticket), shard="", state=DRAINING, created=now)
            if str(ticket) in self._drain_hold:
                # a release its slot's guard refused: not asked for every tick. Nothing to
                # release once the ticket ended (the ledger row is the provider's to close).
                if self._drain_hold[str(ticket)] == float("inf") or self._drain_hold[str(ticket)] > now \
                        or self._slot_halt(account) is not None:
                    continue
            self._event("orphan_lease", ticket=ticket, account=account)
            try:
                self.ops.drain(stray)
                self._drain_hold.pop(str(ticket), None)
                self._blocked_at.pop(str(ticket), None)
                self._event("released", ticket=ticket, account=account, why="orphan")
            except Exception as error:  # noqa: BLE001
                if error_is(error, BLOCKED_ERRORS):  # nothing was sent: held, critical, with the action
                    self._drain_hold[str(ticket)] = now + SLOT_RETRY_S
                    self._release_blocked(str(ticket), account, now, why="orphan", error=str(error)[:300],
                                          action=getattr(error, "action", ""))
                    continue
                if error_is(error, DEFERRED_ERRORS + REFUSED_ERRORS + OWNERSHIP_ERRORS):
                    ended = self._ticket_ended(stray)
                    self._drain_hold[str(ticket)] = float("inf") if ended else now + SLOT_RETRY_S
                    self._event("orphan_release_refused", ticket=ticket, account=account, ended=ended,
                                error=str(error)[:300], retry_in_s=None if ended else SLOT_RETRY_S)
                    continue
                self._event("drain_failed", ticket=ticket, account=account, why="orphan", error=repr(error)[:300])

    def _adopt(self, account: Any, ticket: str, now: float) -> Member:
        """A ticket of this run no member owns becomes a member (PROVISIONING: the next
        ticks read it, start its sampler once it is active, watch it like any other).

        A ticket the pool has no room for is drained instead (released, never started): its
        shard would pass ``shard_limit`` (no buffer shard / tunnel port for it), every data
        slot is held (it would read every prompt), or the pool already counts ``target``
        members (an extra node billed for nothing)."""
        why = None
        slot = None
        if self.control is not None:
            number = self._store_shard()
            if isinstance(number, str):
                why = number
            else:
                self.next_shard = number
        else:
            self._skip_ended_shards()
            if self._past_shard_limit():
                self._reclaim_shards()
        if why is not None:
            pass
        elif self.control is None and self._past_shard_limit():
            why = (f"shard {self.config.shard_base}-{self._own_shard_number()} is past shard_limit "
                   f"{self.config.shard_limit}")
        elif len(self.counted()) >= self.config.target:
            why = f"the pool already has {len(self.counted())} member(s) for target {self.config.target}"
        else:
            try:
                slot = self._free_slot()
            except RuntimeError:
                why = f"every one of the {self.config.data_slots} data slots is held"
        if why is not None:
            self.log(f"pool: WARNING: open ticket {ticket} of this run on {self.config.slot_name} {account} not adopted: "
                     f"{why}; draining it")
            self._event("adopt_refused", ticket=ticket, account=account, why=why)
            extra = Member(account, ticket, shard="", state=DRAINING, created=now, end_reason=why)
            self.members.append(extra)  # a failed drain is retried every tick like any other
            self._drain(extra, f"not adopted: {why}")
            self._save_now()
            return extra
        number = self._own_shard_number()
        shard = f"{self.config.shard_base}-{number}"
        self._own_shard_taken(number)
        self._reserved_shard = None
        member = Member(account, ticket, shard, created=now, data_slot=slot)
        self.members.append(member)
        self.log(f"pool: adopted {ticket} on {self.config.slot_name} {account} as shard {shard} (a ticket of this run "
                 "no member owned; it is never deleted as an orphan)")
        self._event("adopted", ticket=ticket, account=account, shard=shard, data_slot=slot)
        self._save_now()
        return member

    def stop(self, why: str, *, unconfirmed_retries: int = 3, retry_s: float = 5.0,
             sleep: Callable[[float], None] | None = None) -> None:
        """Stop the pool: fence and drain every member. On the store control plane a lost
        lock detaches (another controller drives the machines); a store that does not confirm
        the lock is waited out (``unconfirmed_retries`` times ``retry_s``, doubled), never a
        detach: the members are drained once it answers, or left for ``drain_all`` to report."""
        from .store_lock import LockLost, LockUnconfirmed  # noqa: PLC0415

        sleep = sleep or time.sleep
        for attempt in range(unconfirmed_retries + 1):
            try:
                self._stop(why)
                return
            except LockLost as error:  # another controller drives the machines now
                self.detach(f"store lock lost during the stop: {error}")
                return
            except LockUnconfirmed as error:
                self.log(f"pool: stop: {error}; retrying" if attempt < unconfirmed_retries
                         else f"pool: CRITICAL: stop: {error}; members left undrained")
                self._event("lock_unconfirmed", error=str(error)[:300], during="stop", attempt=attempt + 1)
                if attempt < unconfirmed_retries:
                    sleep(retry_s * (2 ** attempt))

    def _stop(self, why: str) -> None:
        self.stopped = why
        self.log(f"pool: stopping: {why}")
        self._event("pool_stopped", why=why)
        if self.moves:  # a take it claimed becomes a member first; a hand-over nobody took is released
            self._stop_moves()
        for m in self.live():
            # Retire the member in the work contract first (syncer member
            # table / store dispenser): its open claims go back at once
            # instead of waiting out their lease. Best effort, as for an eviction.
            if m.state != DRAINING:
                self._fence(m, "stop")
            self._drain(m, "stop")
        if self._release_pool is not None:  # a stopping pool releases in line from here on
            self._release_pool.shutdown(wait=False)
            self._release_pool = None
        self._pool_ended(why)

    def _pool_ended(self, why: str) -> None:
        """``ops.pool_ended`` once the pool is stopped (best effort: a failure is an event,
        tried again by the next ``drain_all`` / ``pool-stop``)."""
        hook = getattr(self.ops, "pool_ended", None)
        if hook is None or self._ended_done or not self.stopped:
            return
        try:
            result = hook(why)
        except Exception as error:  # noqa: BLE001 - the members are released; pool-stop retries this
            self.log(f"pool: WARNING: the pool's end hook failed ({error!r}); pool-stop retries it")
            self._event("pool_end_failed", why=why, error=repr(error)[:300])
            return
        self._ended_done = True
        if result is not None:
            detail = dict(result) if isinstance(result, dict) else {"result": result}
            self._event("pool_ended", **{**detail, "why": why})

    def drain_all(self, why: str, *, attempts: int = 3, wait_s: float = 10.0,
                  sleep: Callable[[float], None] | None = None) -> list[Member]:
        """Stop the pool (drain every member) and retry failed drains ``attempts - 1``
        more times; the patrol then releases this run's machines no member owns.
        Returns the members left (still billed: the caller prints the banner), with the
        machines of moves to / from another pool that are not settled (``moves_left``)."""
        from .store_lock import LockLost, LockUnconfirmed  # noqa: PLC0415

        sleep = sleep or time.sleep
        self.stop(why, sleep=sleep)
        if self.detached:
            return self.live() + (self.moves_left() if self.moves else [])
        try:
            self._drain_retries(why, attempts, wait_s, sleep)
        except LockLost as error:
            self.detach(f"store lock lost during the drain: {error}")
        except LockUnconfirmed as error:
            self.log(f"pool: CRITICAL: drain: {error}; members left undrained")
            self._event("lock_unconfirmed", error=str(error)[:300], during="drain")
        return self.live() + (self.moves_left() if self.moves else [])

    def _drain_retries(self, why: str, attempts: int, wait_s: float, sleep: Callable[[float], None]) -> None:
        """:meth:`drain_all` after the stop: failed drains and owed fences again, then the patrol."""
        for _ in range(attempts - 1):
            left = self.live()
            owed = [m for m in self.members if m.fence_pending is not None]
            if not left and not owed:
                break
            sleep(wait_s)
            for m in left:
                self._drain(m, "stop retry")
            for m in owed:  # the nodes go anyway; the fences are tried again
                self._fence(m, m.fence_pending)
        for m in self.members:
            if m.fence_pending is not None:
                self.log(f"pool: WARNING: shard {m.shard} of {m.ticket} was NOT fenced ({m.fence_failures} "
                         "attempts); its node is released")
                self._once(m, "fence_stuck", "fence_stuck", why=m.fence_pending, failures=m.fence_failures,
                           for_s=None if m.fence_since is None else round(self.clock() - m.fence_since),
                           state=m.state)
        self._patrol(self.clock())
        self._pool_ended(why)  # retried here when the stop's call failed

    def snapshot(self) -> dict:
        return {"format": STATE_FORMAT, "stopped": self.stopped, "finished": self.finished, "halted": self.halted,
                **({"failed": self.failed} if self.failed else {}),
                **({"fatal_starts": self.fatal_starts} if self.fatal_starts else {}), "next_shard": self.next_shard,
                "target": self.config.target, "scale_seq": self.scale_seq, "shrink": self.shrink,
                "members": [asdict(m) for m in self.members], "pending": list(self.pending),
                "breaker": asdict(self.breaker), "budget": asdict(self.budget),
                **({"retired_shards": list(self.retired_shards)} if self.retired_shards else {}),
                **({"free_shards": list(self.free_shards)} if self.free_shards else {}),
                **({"removing": True} if self.removing else {}),
                **({"roll_tickets": list(self.roll_tickets)} if self.roll_tickets else {}),
                **({"owner": dict(self.owner)} if self.owner is not None else {}), **self.moves_doc(),
                **({"ops_state": state} if (state := self._ops_state()) else {})}

    def _ops_state(self) -> dict[str, Any] | None:
        """``ops.ops_state()``: what the ops keep in the pool's state (an engine pool's port
        slots, its run start). Ops without the hook (none, a read-only view: ``yeto run up``
        restarting a stopped pool's state) keep the ``ops_state`` the state was loaded with
        as it was; None when there was none (every other pool: its state file is unchanged)."""
        try:
            hook = getattr(self.ops, "ops_state", None)
        except Exception:  # noqa: BLE001 - a read-only view's ops answer nothing
            hook = None
        return hook() if callable(hook) else self._loaded_ops_state

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.snapshot(), indent=1))
        tmp.replace(path)

    @classmethod
    def restore(cls, path: Path, config: PoolConfig, ops: PoolOps, **kw) -> IslandPool:
        pool = cls(config, ops, **kw)
        pool.state_path = path
        if path.exists():
            pool._load(json.loads(path.read_text()), path)
        return pool

    @classmethod
    def from_doc(cls, doc: dict[str, Any] | None, config: PoolConfig, ops: PoolOps, *, control: Any = None,
                 where: Any = None, **kw) -> IslandPool:
        """A pool from a state document (the store's, ``store_state``; None: a new pool)."""
        pool = cls(config, ops, control=control, **kw)
        if doc is not None:
            pool._load(doc, where)
        return pool

    def _load(self, doc: dict[str, Any], path: Any) -> None:
        pool, ops = self, self.ops
        check_state_format(doc, path)
        pool.members = [Member(**m) for m in doc.get("members", [])]
        for m in pool.members:  # a state file from before ever_ready: a joined sampler was ready once
            m.ever_ready = m.ever_ready or m.joined
            m.unreachable_seen = None  # the pool was down: that time is not part of a grace
        pool.next_shard = doc.get("next_shard", 0)
        pool.stopped = doc.get("stopped")
        pool.finished = doc.get("finished")
        pool.halted = doc.get("halted")
        pool.failed = doc.get("failed")
        pool.fatal_starts = int(doc.get("fatal_starts") or 0)
        pool.pending = list(doc.get("pending", []))
        pool.breaker = el.Breaker(**doc.get("breaker", {}))
        pool.budget = el.Budget(**doc.get("budget", {}))
        pool.scale_seq = int(doc.get("scale_seq", 0))
        pool.shrink = int(doc.get("shrink", 0))
        pool.retired_shards = list(doc.get("retired_shards") or [])
        pool.free_shards = sorted({int(n) for n in doc.get("free_shards") or []})
        pool.removing = bool(doc.get("removing"))  # a restart mid-removal still waits for the leaves
        pool.roll_tickets = list(doc.get("roll_tickets") or [])
        if pool.owner is None and isinstance(doc.get("owner"), dict):
            pool.owner = dict(doc["owner"])
        pool.load_moves(doc)
        self._loaded_ops_state = doc.get("ops_state")  # kept as it is by ops without the hooks
        if doc.get("ops_state") is not None:  # the ops' own part of the state (``_ops_state``)
            try:
                restore = getattr(ops, "restore_ops_state", None)
            except Exception:  # noqa: BLE001 - a read-only view's ops answer nothing
                restore = None
            if callable(restore):
                restore(doc["ops_state"])
        for m in pool.members:  # a start cut off by the restart: probed first (``_watch``)
            if m.state == STARTING and not m.joined:
                if getattr(ops, "probe", None) is not None:
                    pool._recheck.add(m.ticket)
                else:  # no probe: run the start again (every step is idempotent)
                    pool._rerun_start(m, pool.clock())


# -- state file format ---------------------------------------------------------
# 1: no ``format`` key (the files before the fence retry). 2: ``format``, the member state
# ``fencing`` and the member fields below. A pool reads any format up to its own; the code
# before format 2 fails on a format 2 file (unknown member fields), also in pool-stop:
# ``pool-state-downgrade`` (:func:`downgrade_state`) writes the file back as format 1.
STATE_FORMAT = 2
FORMAT_1_MEMBER_FIELDS = (
    "account", "ticket", "shard", "state", "lease_until", "replaces",
    "replaced_by", "created", "data_slot", "replaces_shard", "granted", "charged_to",
    "hourly_ucr", "started", "joined", "restarts", "ready_since", "ever_ready",
    "unreachable_since", "status_fail_since", "alerted", "predecessor_lost", "predecessor_retired", "handed_off",
    "end_reason", "drain_error", "config_error", "tokens_seen", "tokens_moved_at", "stall_failures",
    "metrics_misses", "retiring_since", "drain_seq", "paused", "resumed", "progress_at",
    "progress_ticks", "trainer_wait", "start_retries", "start_retry_at", "vram_alerts_seen",
)


class PoolStateFormatError(RuntimeError):
    """The pool state file has a format this code does not read."""


def check_state_format(doc: dict[str, Any], path: Any = None) -> None:
    """Refuse a state file written by a newer pool (its fields would be dropped or misread)."""
    try:
        found = int(doc.get("format", 1))
    except (TypeError, ValueError):
        found = None
    if found is None or found > STATE_FORMAT:
        raise PoolStateFormatError(
            f"pool state {path or ''} has format {doc.get('format')!r}; this code reads up to format "
            f"{STATE_FORMAT}. It was written by a newer yeto: run the pool commands with that version, or "
            "write the file back for this one with its `python -m yeto.launch.nc pool-state-downgrade "
            "--config <pool.json>`")


def downgrade_state(doc: dict[str, Any], *, drop_owed_fences: bool = False) -> tuple[dict[str, Any] | None, list[str]]:
    """``doc`` as a format 1 state document, and why not (then None): a member in a state
    format 1 does not know (``fencing``), or a shard fence still owed (format 1 would forget
    it; ``drop_owed_fences`` gives it up, the notes then name each shard left unfenced).
    The format 2 member fields are dropped: grace and restart bookkeeping only."""
    notes: list[str] = []
    refused = False
    for m in doc.get("members", []):
        if m.get("state") == FENCING:
            refused = True
            notes.append(f"member {m.get('ticket')} (shard {m.get('shard')}) is `fencing`: its node is kept until "
                         "its shard fence succeeds; the older code does not know this state. Let the pool finish "
                         "the fence, or run pool-stop (it releases the node) first")
        elif m.get("fence_pending") is not None:
            if drop_owed_fences:
                notes.append(f"shard {m.get('shard')} of {m.get('ticket')} is NOT fenced and the older code will "
                             "not retry it")
            else:
                refused = True
                notes.append(f"the fence of shard {m.get('shard')} (member {m.get('ticket')}) is still owed; the "
                             "older code would forget it. Let the pool finish it, or pass --drop-owed-fences")
    if refused:
        return None, notes
    out = {k: v for k, v in doc.items() if k != "format"}
    out["members"] = [{k: v for k, v in m.items() if k in FORMAT_1_MEMBER_FIELDS} for m in doc.get("members", [])]
    return out, notes


def _slot(account: Any) -> Any:
    """A slot as a provider listed it: an int when it reads as one (National Compute
    accounts, Daytona / sky slots), else as given (``"<provider>:<slot>"``)."""
    if isinstance(account, int):
        return account
    try:
        return int(account)
    except (TypeError, ValueError):
        return account
