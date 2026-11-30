"""Provider-neutral member status of an island pool: what a provider reports for
one island (:class:`LeaseStatus`), what one look at its node shows (:class:`Probe`),
the verdict of the two (:func:`classify`), the eviction knobs (:class:`ElasticConfig`),
the provisioning circuit breaker (:class:`Breaker`), the run budget (:class:`Budget`)
and the event log (:class:`EventLog`). Their limits are registered as ``pool.*`` entries
of the breaker registry (:mod:`yeto.breakers.layers.pool`).

Nothing here talks to a cloud. The National Compute pool (``yeto.launch.nc``) is
where these were first written.
A lease-bounded provider (National Compute) sets ``lease_until``; a provider
without leases (Daytona, sky, Modal) leaves it None and its islands are never
drained for a lease end. Money is counted in the provider's cost unit (``ucr`` for
National Compute; the field names keep that suffix for the state file).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

# -- ticket status ------------------------------------------------------------

EVICTION_REASONS = frozenset({"preempted", "lost", "admin"})


@dataclass(frozen=True)
class LeaseStatus:
    """One ticket as the order tool reports it. ``state``: ``active``, ``waiting``
    (held/queued/provisioning), ``ended``, or ``unknown`` (the status call failed:
    a control-plane blip, never acted on alone)."""

    state: str
    lease_until: float | None = None
    end_reason: str | None = None
    preempt_at: float | None = None
    gpus: int | None = None
    rate_ucr_per_gpu_hour: int | None = None
    # the machine's hard end when it is not a lease (a Modal call's function timeout): the
    # pool replaces it before, as before a lease end, and its end there is an expiry
    hard_end: float | None = None
    # why the island ended, when the provider knows more than ``end_reason`` (a Modal
    # call: its sampler's exit code and the tail of its stderr); the pool's ended event
    # carries it. Not part of the status's identity.
    detail: str | None = field(default=None, compare=False)
    # an active ticket that bills: False while nothing runs on the provider yet (a Modal
    # island reserved but not spawned, or a call still waiting for a GPU worker). The pool
    # grants (and bills) a member from its first billing tick. Not part of the identity.
    billing: bool = field(default=True, compare=False)
    # when a billing ticket started to bill, as the provider knows it (a Modal call: the
    # first evidence it runs, e.g. its container's started marker); the pool grants a
    # member from then (never later than the tick that reads it). None: from that tick.
    billing_since: float | None = field(default=None, compare=False)

    @classmethod
    def of(cls, value: Any) -> LeaseStatus:
        """A :class:`LeaseStatus`, or the legacy ``(state, lease_until)`` pair."""
        if isinstance(value, LeaseStatus):
            return value
        state, until = value
        return cls(state=state, lease_until=until)


# -- node probe ---------------------------------------------------------------

PROBE_OK, PROBE_UNREACHABLE, PROBE_CRASHED, PROBE_STARTING = "ok", "unreachable", "crashed", "starting"


@dataclass(frozen=True)
class Probe:
    """One look at the node (one ssh round trip). ``node``: ``ok`` / ``unreachable`` (it
    did not answer, or its container state did not read: ``status=unknown``);
    ``sampler``: ``running`` / ``exited`` / ``absent``; ``exit_code`` of an exited
    container; ``joined``: the sampler wrote its JOIN (engine up, first round on its
    way); ``progress_age_s``: seconds since its event tape last grew (None: unknown).
    From the engine's ``/metrics`` (None: not answered): ``gen_tokens`` (the
    generation-token counter), ``running`` / ``queued`` (requests in the engine);
    ``trainer_wait``: the newest tape line is an ``rl_sampler_waiting`` heartbeat.
    ``health``: the node runtime's newest health check (``yeto.hw.node_health``: its
    ``verdict``, ``reasons``; None: not checked, e.g. a family without a checker)."""

    node: str
    sampler: str = "absent"
    exit_code: int | None = None
    joined: bool = False
    progress_age_s: float | None = None
    gen_tokens: float | None = None
    running: int | None = None
    queued: int | None = None
    trainer_wait: bool = False
    vram_alerts: int | None = None  # rl_sampler_vram_high lines on the newest tape (vram_guard)
    vram_max_frac: float | None = None  # the last alert's fullest card
    metrics_off: bool = False  # no /metrics, and the engine's tape says it serves none (``tok=off``)
    health: Any = None  # the node's health check (a mapping), or None

    @classmethod
    def parse(cls, text: str, returncode: int) -> Probe:
        """The output of :func:`probe_script` (``returncode`` 255 / a timeout: no node)."""
        if returncode == 255 or "YETO_NC_PROBE" not in text:
            return cls(node="unreachable")
        doc: dict[str, str] = {}
        for line in text.splitlines():
            if line.startswith("YETO_NC_PROBE "):
                for part in line.split()[1:]:
                    key, _, value = part.partition("=")
                    doc[key] = value
        status = doc.get("status", "absent")
        if status == "unknown":  # the state command failed (sudo, dockerd): no reading of the sampler
            return cls(node="unreachable")
        sampler = "running" if status == "running" else ("absent" if status == "absent" else "exited")
        code = doc.get("exit")
        age = doc.get("age")

        def num(key: str) -> float | None:
            try:
                return float(doc[key])
            except (KeyError, ValueError):
                return None

        running, queued, alerts = num("run"), num("wq"), num("vh")
        return cls(node="ok", sampler=sampler, exit_code=int(code) if code not in (None, "", "-") else None,
                   joined=doc.get("joined") == "1",
                   progress_age_s=float(age) if age not in (None, "", "-") else None,
                   gen_tokens=num("tok"), running=None if running is None else int(running),
                   queued=None if queued is None else int(queued), trainer_wait=doc.get("tw") == "1",
                   vram_alerts=None if alerts is None else int(alerts), vram_max_frac=num("vm"),
                   metrics_off=doc.get("tok") == "off")


def resolve_metrics_port(value: int | str | None, spec: Mapping[str, Any] | None) -> int | None:
    """The port whose ``/metrics`` the probe reads: an explicit port, else (``"spec"``) the
    sampler spec's ``engine.server.port``; None when neither gives one."""
    if value is None:
        return None
    if value != "spec":
        return int(value)
    port = (((spec or {}).get("engine") or {}).get("server") or {}).get("port")
    return int(port) if port is not None else None


# -- config -------------------------------------------------------------------

SCALE_DOWN_MODES = ("drain", "fence")
EXTERNAL_RELEASE_MODES = ("respect", "replace")
CRASH_LOOP_BEFORE_READY_MODES = ("replace", "halt")


@dataclass
class ElasticConfig:
    """The eviction-handling knobs (customer guide: ``nc-elastic`` section).

    Detection: ``unreachable_grace_s`` of failed node probes in a row before a
    node counts as lost (shorter failures are network blips and change nothing);
    ``control_plane_alert_s`` of failed status calls before an alert (the pool
    never acts on a failed status call); ``stall_s`` without event-tape progress
    of a joined sampler before it counts as crashed (None: off; set it above the
    longest round); ``engine_stall_s``: a ready sampler whose engine has requests
    running or queued (vLLM ``/metrics``) but whose generation-token counter has not
    moved for that long is stalled (a hung collective, e.g. an NCCL/RCCL kernel out
    of memory, leaves the container up and the engine silent); an idle engine
    (no requests: the sampler waits for the trainer, ``rl_sampler_waiting``) never
    is (None: off). A stalled engine is fenced and restarted in place; after
    ``max_stall_restart_failures`` restarts in a row with no token progress
    between them the node is retired. Recovery: ``max_sampler_restarts`` in-place restarts of a
    crashed sampler on a reachable node before the node is replaced (the count restarts at the
    node's first join, at a ``pool-retry``, and after ``sampler_restart_reset_s`` healthy);
    ``start_timeout_s`` from the order to a joined sampler (model pull + engine
    start); ``overdue_grace_s`` past ``lease_until`` before the patrol deletes a
    ticket still ``active``; ``lost_handoff_wait_s``: how long a replacement of a
    lost node waits for its predecessor's LEAVE (it never comes);
    ``stop_on_finish``: a sampler exiting 0 stops the pool. Limits: see
    :class:`Budget` and :class:`Breaker`."""

    unreachable_grace_s: float = 300.0
    control_plane_alert_s: float = 600.0
    # a shard fence that fails is tried again every tick; after this many failures or this
    # long without success the pool sends ``fence_stuck`` (once) and keeps trying
    fence_alert_failures: int = 5
    fence_alert_s: float = 600.0
    # a node kept because its shard fence fails is released after this long anyway (a
    # provider without leases would bill it for good); the fence is still tried and nothing
    # continues the shard before it succeeds (None: kept until the fence succeeds)
    fence_max_hold_s: float | None = 7200.0
    # a node to continue a shard whose fence is owed is ordered only while the fence has
    # failed for less than this (it may succeed before the node is up); one already granted
    # whose start the fence holds back is released after fence_blocked_hold_s and ordered
    # again once the fence succeeded
    fence_order_ahead_s: float = 300.0
    fence_blocked_hold_s: float = 1800.0
    stall_s: float | None = None
    engine_stall_s: float | None = 600.0
    # the engine server's port on the node (its /metrics): "spec" reads the sampler spec's
    # engine.server.port; an int overrides it; None: not read
    metrics_port: int | str | None = "spec"
    max_stall_restart_failures: int = 3
    max_sampler_restarts: int = 2
    # a sampler that ran this long since it joined starts a fresh restart count when it
    # crashes (None: the count never resets); restarts before the node's first join and
    # before a pool-retry never count
    sampler_restart_reset_s: float | None = 1800.0
    start_timeout_s: float = 3600.0
    # a started member the provider has not placed yet (a Modal call waiting for a GPU worker):
    # member_unscheduled again after unscheduled_alert_s, then at doubling intervals, with the
    # time it has waited; from unscheduled_warn_s on at level warning, from
    # unscheduled_critical_s on critical (with a pool.unscheduled_alert rl_breaker warn).
    # unscheduled_timeout_s (None: off, start_timeout_s still bounds the wait): past it the
    # member is released and the pool fails (``failed``), so run up stops its island at once
    unscheduled_alert_s: float = 300.0
    unscheduled_warn_s: float = 1800.0
    unscheduled_critical_s: float = 3600.0
    unscheduled_timeout_s: float | None = None
    overdue_grace_s: float = 0.0
    lost_handoff_wait_s: float = 60.0
    breaker_failures: int = 3
    breaker_cooldown_s: float = 600.0
    breaker_max_cooldown_s: float = 3600.0
    breaker_max_trips: int = 3
    max_run_spend_ucr: int | None = None
    # the same cap in USD (every provider's rate converted: yeto.launch.pool.money); both may be set
    max_run_spend_usd: float | None = None
    max_nodes: int | None = None  # billed nodes at once (default: 2 x target)
    max_orders: int | None = None  # orders over the run
    stop_on_finish: bool = True  # a sampler that exits 0 ends the pool (the run is over)
    # scale down (pool-scale / yeto run scale): "drain" asks the chosen node's sampler to claim
    # no new task and waits up to scale_drain_timeout_s for its trials in flight to finish
    # (their groups are written and trained on); "fence" fences it at once (its task claims go
    # back to the dispenser for the other nodes, its trials in flight are lost)
    scale_down: str = "drain"
    scale_drain_timeout_s: float = 1800.0
    # a ticket ended "released" that this tool did not delete (a person in the NC console):
    # "respect" takes it as a manual removal (target - 1, no replacement, manual_release_detected);
    # "replace" orders a replacement as for an eviction (the behaviour before manual priority)
    external_release: str = "respect"
    # a crash loop of a sampler that never joined on its node (the image, the model or the spec
    # is broken: a replacement node fails the same way): "replace" retires the node and orders
    # a replacement (the behaviour before this setting); "halt" keeps the node and its logs and
    # halts the pool like a configuration error, nothing is ordered until pool-retry or pool-stop
    crash_loop_before_ready: str = "replace"
    # an automatic scale request (source "auto") is refused this long after a manual one
    manual_hold_s: float = 3600.0

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any] | None) -> ElasticConfig:
        doc = dict(doc or {})
        known = {f.name for f in fields(cls)}
        unknown = set(doc) - known
        if unknown:
            raise ValueError(f"elastic config: unknown keys {sorted(unknown)} (known: {sorted(known)})")
        cfg = cls(**doc)
        _check_numbers(cfg)
        for name in ("unreachable_grace_s", "control_plane_alert_s", "start_timeout_s", "overdue_grace_s",
                     "lost_handoff_wait_s", "breaker_cooldown_s", "breaker_max_cooldown_s"):
            if float(getattr(cfg, name)) < 0:
                raise ValueError(f"elastic config: {name} must be >= 0")
        if float(cfg.unscheduled_alert_s) <= 0:
            raise ValueError("elastic config: unscheduled_alert_s must be > 0")
        if not 0 <= float(cfg.unscheduled_warn_s) <= float(cfg.unscheduled_critical_s):
            raise ValueError("elastic config: unscheduled_warn_s must be >= 0 and <= unscheduled_critical_s")
        if cfg.unscheduled_timeout_s is not None and float(cfg.unscheduled_timeout_s) <= 0:
            raise ValueError("elastic config: unscheduled_timeout_s must be > 0 (or null: off)")
        if cfg.sampler_restart_reset_s is not None and float(cfg.sampler_restart_reset_s) < 0:
            raise ValueError("elastic config: sampler_restart_reset_s must be >= 0 (or null: never reset)")
        if cfg.engine_stall_s is not None and float(cfg.engine_stall_s) <= 0:
            raise ValueError("elastic config: engine_stall_s must be > 0 (or null: off)")
        if isinstance(cfg.metrics_port, str) and cfg.metrics_port != "spec":
            raise ValueError('elastic config: metrics_port must be a port, "spec" or null')
        if cfg.max_stall_restart_failures < 1:
            raise ValueError("elastic config: max_stall_restart_failures must be >= 1")
        if cfg.scale_down not in SCALE_DOWN_MODES:
            raise ValueError(f"elastic config: scale_down must be one of {list(SCALE_DOWN_MODES)}")
        if cfg.external_release not in EXTERNAL_RELEASE_MODES:
            raise ValueError(f"elastic config: external_release must be one of {list(EXTERNAL_RELEASE_MODES)}")
        if cfg.crash_loop_before_ready not in CRASH_LOOP_BEFORE_READY_MODES:
            raise ValueError("elastic config: crash_loop_before_ready must be one of "
                             f"{list(CRASH_LOOP_BEFORE_READY_MODES)}")
        if float(cfg.manual_hold_s) < 0:
            raise ValueError("elastic config: manual_hold_s must be >= 0")
        if float(cfg.scale_drain_timeout_s) < 0:
            raise ValueError("elastic config: scale_drain_timeout_s must be >= 0")
        if int(cfg.fence_alert_failures) < 1 or float(cfg.fence_alert_s) < 0:
            raise ValueError("elastic config: fence_alert_failures must be >= 1 and fence_alert_s >= 0")
        if float(cfg.fence_order_ahead_s) < 0 or float(cfg.fence_blocked_hold_s) < 0:
            raise ValueError("elastic config: fence_order_ahead_s and fence_blocked_hold_s must be >= 0")
        if cfg.fence_max_hold_s is not None and float(cfg.fence_max_hold_s) < 0:
            raise ValueError("elastic config: fence_max_hold_s must be >= 0 (or null: no limit)")
        if cfg.breaker_failures < 1 or cfg.breaker_max_trips < 1:
            raise ValueError("elastic config: breaker_failures and breaker_max_trips must be >= 1")
        return cfg


# -- verdicts -----------------------------------------------------------------

HEALTHY = "healthy"
WAITING = "waiting"  # not granted yet / sampler still starting
CONTROL_BLIP = "control_plane_blip"  # the status call failed
NETWORK_BLIP = "network_blip"  # node probe failed, inside the grace
LOST = "lost"  # active ticket, node unreachable past the grace
CRASHED = "sampler_crashed"  # node reachable, sampler exited / gone / stalled
FINISHED = "sampler_finished"  # the sampler exited 0 (its run is over)
CONFIG_ERROR = "sampler_config_error"  # the sampler refused its spec (exit 2): the same on any node
# exit codes of a deterministic refusal (engine_sampler: spec rejected / bad arguments)
CONFIG_EXIT_CODES = frozenset({2})
# the sampler did not run at all: a stop request (handoff record) on its shard that it
# obeyed at its join, or a shard whose data already ended (engine_sampler_entry
# NOT_RUN_EXIT_CODE). Not the end of the data: the shard cannot be sampled again
NOT_RUN = "sampler_not_run"
NOT_RUN_EXIT_CODES = frozenset({3})
EVICTED = "evicted"  # ended: preempted / lost / admin
PREEMPT_NOTICE = "preempt_notice"  # active with preempt_at set
EXPIRED = "expired"  # ended at / after its lease end
OVERDUE = "overdue"  # active past lease_until (still billed)
BALANCE = "balance"  # ended for the balance
RELEASED = "released"  # ended released (by us, or a person in the console)


# an elastic value a cap or timer compares: a real number (not a bool, a string, nan or inf)
_INT_FIELDS = ("max_stall_restart_failures", "max_sampler_restarts", "breaker_failures", "breaker_max_trips",
               "fence_alert_failures")
_INT_CAPS = ("max_run_spend_ucr", "max_nodes", "max_orders")  # None: no cap


_NOT_NUMBERS = frozenset({"metrics_port", "stop_on_finish", "scale_down", "external_release",
                          "crash_loop_before_ready"})


def _check_numbers(cfg: ElasticConfig) -> None:
    """Refuses a number field of the wrong type or a non-finite value: a string (``"30"``)
    breaks the comparisons, a bool reads as 0/1, and ``x > nan`` is always False (a NaN
    cap never refuses an order). Limits must be >= 0 (0 refuses every order); ``max_nodes`` >= 1."""
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if f.name in _NOT_NUMBERS or value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"elastic config: {f.name} must be a finite number, not {value!r}")
        if (f.name in _INT_FIELDS or f.name in _INT_CAPS) and value != int(value):
            raise ValueError(f"elastic config: {f.name} must be a whole number, not {value!r}")
    for name in ("max_run_spend_ucr", "max_run_spend_usd", "max_orders", "max_sampler_restarts"):
        if getattr(cfg, name) is not None and getattr(cfg, name) < 0:
            raise ValueError(f"elastic config: {name} must be >= 0")
    if cfg.max_nodes is not None and cfg.max_nodes < 1:
        raise ValueError("elastic config: max_nodes must be >= 1 (or null: 2 x target)")


@dataclass(frozen=True)
class Verdict:
    kind: str
    detail: str = ""


# -- lifetime ------------------------------------------------------------------
#
# A machine's life is three numbers: ``hard_end``, a known end
# (a National Compute lease_until, a Modal function timeout; None: none), ``preempt_at``,
# set once a reclaim notice arrived, and ``hazard_per_h`` (lambda), the offer's measured
# reclaims per ready hour, for planning only. A known end is met by a replacement ordered
# a lead before it (make before break); a notice by a refill and a drain at once; a loss
# without notice by a fence, then a refill.

# a call that ends this close to its hard end ended at it (the platform's kill is not to the second)
HARD_END_SLACK_S = 120.0


@dataclass(frozen=True)
class Lifetime:
    hard_end: float | None = None
    preempt_at: float | None = None
    hazard_per_h: float | None = None

    @property
    def end(self) -> float | None:
        """The first known end (None: the machine may live on until it is reclaimed)."""
        ends = [t for t in (self.hard_end, self.preempt_at) if t is not None]
        return min(ends) if ends else None


def lifetime(status: LeaseStatus, hazard_per_h: float | None = None) -> Lifetime:
    """The lifetime of a machine from its status (its lease end or its hard end, the
    earlier) and its offer's measured hazard."""
    hard = [t for t in (status.lease_until, status.hard_end) if t is not None]
    return Lifetime(hard_end=min(hard) if hard else None, preempt_at=status.preempt_at, hazard_per_h=hazard_per_h)


def effective_end(status: LeaseStatus) -> float | None:
    """When the machine ends at the latest as far as is known: its lease end, its hard end
    or its reclaim time, the earliest."""
    return lifetime(status).end


def ended_at_hard_end(status: LeaseStatus, now: float) -> bool:
    """An ended machine that ended at its (non-lease) hard end: an expiry, not an eviction."""
    return (status.hard_end is not None and now >= status.hard_end - HARD_END_SLACK_S
            and status.end_reason in (None, "lost", "ended"))


def health_lost(probe: Probe | None, *, now: float | None = None) -> list[str] | None:
    """The reasons of a node whose health check reads ``lost`` (two bad checks in a row,
    ``yeto.hw.node_health``); None when it does not (or was not checked). ``now``: a check
    older than three periods reads as a read failure (``node_health.fresh``), not lost."""
    health = getattr(probe, "health", None)
    if now is not None:
        from ...hw.node_health import fresh  # noqa: PLC0415

        health = fresh(health, now)
    if not isinstance(health, Mapping) or health.get("verdict") != "lost":
        return None
    return [str(r) for r in (health.get("reasons") or [])]


def classify(status: LeaseStatus, probe: Probe | None, *, now: float, unreachable_since: float | None,
             cfg: ElasticConfig, joined: bool) -> Verdict:
    """The member's verdict this tick. ``probe`` None: not probed (not started yet);
    ``unreachable_since``: when node probes started failing (None: the last one was ok);
    ``joined``: the sampler joined before (a stall only counts then)."""
    if status.state == "unknown":
        return Verdict(CONTROL_BLIP)
    if status.state == "ended":
        reason = status.end_reason
        if ended_at_hard_end(status, now):
            return Verdict(EXPIRED, reason or "hard end")
        if reason in EVICTION_REASONS:
            return Verdict(EVICTED, reason)
        if reason == "balance":
            return Verdict(BALANCE, reason)
        if reason == "released":
            return Verdict(RELEASED, reason)
        if status.lease_until is not None and now >= status.lease_until:
            return Verdict(EXPIRED, reason or "")
        return Verdict(EVICTED, reason or "ended")
    if status.state != "active":
        return Verdict(WAITING, status.state)
    if status.lease_until is not None and now > status.lease_until + cfg.overdue_grace_s:
        return Verdict(OVERDUE, f"{now - status.lease_until:.0f}s past lease_until")
    if probe is not None and probe.node == PROBE_UNREACHABLE:
        since = now if unreachable_since is None else unreachable_since
        if now - since >= cfg.unreachable_grace_s:
            return Verdict(LOST, f"unreachable for {now - since:.0f}s")
        return Verdict(NETWORK_BLIP, f"unreachable for {now - since:.0f}s")
    sick = health_lost(probe, now=now)
    if sick is not None:  # the node answers, its GPUs or fabric do not: lost as a node that is gone
        return Verdict(LOST, "node health: " + ("; ".join(sick) or "lost"))
    if status.preempt_at is not None:
        return Verdict(PREEMPT_NOTICE, f"preempt_at in {status.preempt_at - now:.0f}s")
    if probe is not None and probe.sampler == "exited" and probe.exit_code == 0:
        return Verdict(FINISHED)
    if probe is not None and probe.sampler == "exited" and probe.exit_code in CONFIG_EXIT_CODES:
        return Verdict(CONFIG_ERROR, f"sampler exit={probe.exit_code} (spec or arguments refused)")
    if probe is not None and probe.sampler == "exited" and probe.exit_code in NOT_RUN_EXIT_CODES:
        return Verdict(NOT_RUN, f"sampler exit={probe.exit_code} (did not run: its shard was handed off or "
                                "had ended)")
    if probe is not None and joined:
        if probe.sampler != "running":
            return Verdict(CRASHED, f"sampler {probe.sampler} exit={probe.exit_code}")
        if cfg.stall_s is not None and probe.progress_age_s is not None and probe.progress_age_s > cfg.stall_s:
            return Verdict(CRASHED, f"no progress for {probe.progress_age_s:.0f}s")
    if probe is not None and not joined and probe.sampler not in ("running",) and probe.node == PROBE_OK:
        return Verdict(CRASHED, f"sampler {probe.sampler} exit={probe.exit_code} before join")
    return Verdict(HEALTHY if joined or probe is None else WAITING)


# -- breaker and budget -------------------------------------------------------

@dataclass
class Breaker:
    """Consecutive provisioning failures (an order that fails, a ticket lost before
    it is granted, a node that never gets a sampler up) open the breaker for a
    cooldown that doubles per trip; ``max_trips`` trips stop ordering for good."""

    failures: int = 0
    trips: int = 0
    open_until: float = 0.0
    tripped: bool = False

    def allows(self, now: float) -> bool:
        return not self.tripped and now >= self.open_until

    def success(self) -> None:
        self.failures = 0

    def failure(self, now: float, cfg: ElasticConfig) -> str | None:
        """Count one failure; returns ``"open"`` / ``"tripped"`` when that happened."""
        self.failures += 1
        if self.failures < cfg.breaker_failures:
            return None
        self.failures = 0
        self.trips += 1
        if self.trips >= cfg.breaker_max_trips:
            self.tripped = True
            return "tripped"
        cooldown = min(cfg.breaker_cooldown_s * 2 ** (self.trips - 1), cfg.breaker_max_cooldown_s)
        self.open_until = now + cooldown
        return "open"


@dataclass(frozen=True)
class Refusal:
    """An order refused by a cap: why, the registry entry (``pool.node_cap`` /
    ``pool.spend_cap``), the value it judged and its limit (``unit``: none for counts)."""

    why: str
    breaker: str
    value: float
    limit: float
    unit: str | None = None


@dataclass
class Budget:
    """Spend of the run in ucr: the active seconds of every member times its rate
    (an estimate from the ticket's rate; the organisation balance is shared, so the
    balance cannot tell the run's spend)."""

    spent_ucr: float = 0.0
    orders: int = 0
    # tickets of earlier run ups' orders whose node was lost before its sampler was ever
    # ready (:meth:`forgive_failed_orders`): not counted against max_orders any more
    forgiven: list = field(default_factory=list)

    @property
    def counted_orders(self) -> int:
        """The orders ``max_orders`` judges: every order but the :attr:`forgiven` ones."""
        return max(0, self.orders - len(self.forgiven))

    def forgive_failed_orders(self, members: Any) -> list[str]:
        """A ``yeto run up`` restarting the pool: the orders of the earlier run ups whose
        node ended (lost, evicted, start failed) before its sampler was ever ready got the
        run no node, so they no longer count against ``max_orders`` (two failed run ups do
        not refuse the third). Within one run up every order counts (a failure loop stays
        bounded), an order a stop or a scale down ended counts, and spend is never
        forgiven. Returns the tickets newly forgiven."""
        new = [m.ticket for m in members
               if getattr(m, "state", None) == "gone" and not getattr(m, "ever_ready", False)
               and getattr(m, "end_reason", None) and m.end_reason != "scaled down"
               and m.ticket not in self.forgiven]
        self.forgiven.extend(new)
        return new

    def charge(self, seconds: float, hourly_ucr: int) -> None:
        if seconds > 0:
            self.spent_ucr += seconds / 3600.0 * hourly_ucr

    def refusal(self, cfg: ElasticConfig, *, billed_nodes: int, target: int, hourly_ucr: int) -> str | None:
        """Why a new order is refused now (None: allowed)."""
        refused = self.check(cfg, billed_nodes=billed_nodes, target=target, hourly_ucr=hourly_ucr)
        return None if refused is None else refused.why

    def check(self, cfg: ElasticConfig, *, billed_nodes: int, target: int, hourly_ucr: int) -> Refusal | None:
        """:meth:`refusal` with the breaker that refused, its value and its limit."""
        cap_nodes = cfg.max_nodes if cfg.max_nodes is not None else 2 * target
        if billed_nodes >= cap_nodes:
            return Refusal(f"{billed_nodes} nodes billed, max_nodes {cap_nodes}", "pool.node_cap",
                           billed_nodes, cap_nodes)
        counted = self.counted_orders
        if cfg.max_orders is not None and counted >= cfg.max_orders:
            more = f" (+{len(self.forgiven)} forgiven: lost before ready in an earlier run up)" if self.forgiven else ""
            return Refusal(f"{counted} orders placed{more}, max_orders {cfg.max_orders}", "pool.node_cap",
                           counted, cfg.max_orders)
        if cfg.max_run_spend_ucr is not None and self.spent_ucr + hourly_ucr > cfg.max_run_spend_ucr:
            return Refusal(f"spend {self.spent_ucr:.0f} + one node hour {hourly_ucr} > "
                           f"max_run_spend_ucr {cfg.max_run_spend_ucr}", "pool.spend_cap",
                           self.spent_ucr + hourly_ucr, cfg.max_run_spend_ucr, "ucr")
        if cfg.max_run_spend_usd is not None:
            from .money import to_usd  # noqa: PLC0415

            spent, hour = to_usd(self.spent_ucr, "ucr"), to_usd(hourly_ucr, "ucr")
            if spent + hour > float(cfg.max_run_spend_usd):
                return Refusal(f"spend ${spent:.2f} + one node hour ${hour:.2f} > max_run_spend_usd "
                               f"${float(cfg.max_run_spend_usd):.2f}", "pool.spend_cap",
                               spent + hour, float(cfg.max_run_spend_usd), "usd")
        return None

    @property
    def spent_usd(self) -> float:
        """The spend in USD (every rate was converted to ucr-equivalents when charged)."""
        from .money import to_usd  # noqa: PLC0415

        return to_usd(self.spent_ucr, "ucr")


# -- events -------------------------------------------------------------------

LEGACY_PREFIX = "nc_elastic_"  # the pool events' old name prefix (the default: dashboards and alerts read it)
NEUTRAL_PREFIX = "rl_pool_"  # the provider-neutral name (``rl_pool_<event>``)
NEUTRAL_FIELD = "neutral_event"  # dual write: the neutral name next to the legacy ``event``


def neutral_name(event: str) -> str:
    """``nc_elastic_<x>`` or ``rl_pool_<x>`` -> ``rl_pool_<x>`` (any other name as it is)."""
    if event.startswith(LEGACY_PREFIX):
        return NEUTRAL_PREFIX + event[len(LEGACY_PREFIX):]
    return event


def legacy_name(event: str) -> str:
    """``rl_pool_<x>`` or ``nc_elastic_<x>`` -> ``nc_elastic_<x>``: what the readers of the old
    names match on (dashboards, alerts), whichever name a record carries."""
    if event.startswith(NEUTRAL_PREFIX):
        return LEGACY_PREFIX + event[len(NEUTRAL_PREFIX):]
    return event


@dataclass
class EventLog:
    """``nc_elastic_*`` events: one JSON line each in ``path`` (None: not written),
    the pool log, and ``hook`` (e.g. a pager command; its failure is logged, never raised)."""

    path: Path | None = None
    run: str | None = None
    log: Callable[[str], None] = print
    hook: Callable[[dict[str, Any]], None] | None = None
    clock: Callable[[], float] = time.time
    events: list[dict[str, Any]] = field(default_factory=list)
    prefix: str = LEGACY_PREFIX  # event name prefix (kept: dashboards and alerts read these names)
    # the compat period of the neutral names: every record also carries ``neutral_event``
    # (``rl_pool_<event>``). Off (the default): records as before; the store control plane turns it on
    dual_names: bool = False
    # extra sinks (RolloutController forwards events to the run's fleet.jsonl); never raise into the pool
    sinks: list[Callable[[dict[str, Any]], None]] = field(default_factory=list)

    def __call__(self, event: str, **detail: Any) -> dict[str, Any]:
        doc = {"t": self.clock(), "event": f"{self.prefix}{event}", **({"run": self.run} if self.run else {}),
               **detail}
        if self.dual_names:
            doc[NEUTRAL_FIELD] = neutral_name(doc["event"])
        return self._write(doc, detail)

    def record(self, doc: Mapping[str, Any]) -> dict[str, Any]:
        """Write an event built elsewhere under its own name (``rl_breaker``: no prefix)."""
        doc = {"t": self.clock(), **({"run": self.run} if self.run else {}), **doc}
        return self._write(doc, {k: doc[k] for k in ("name", "state", "action", "value", "limit", "stop_reason")
                                 if doc.get(k) is not None})

    def _write(self, doc: dict[str, Any], detail: dict[str, Any]) -> dict[str, Any]:
        self.events.append(doc)
        self.log(f"pool event {doc['event']} " + " ".join(f"{k}={v}" for k, v in _shown(detail).items()))
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(doc, sort_keys=True) + "\n")
        if self.hook is not None:
            try:
                self.hook(doc)
            except Exception as error:  # noqa: BLE001 - an alert path never stops the pool
                self.log(f"pool event hook failed: {error!r}")
        for sink in self.sinks:
            try:
                sink(doc)
            except Exception as error:  # noqa: BLE001
                self.log(f"pool event sink failed: {error!r}")
        return doc


def _shown(detail: dict[str, Any]) -> dict[str, Any]:
    """The event fields of the human log line: a member slot is named by its provider's
    ``slot_name`` (``account=`` only for National Compute accounts, ``slot=`` elsewhere)."""
    name = detail.get("slot_name")
    if not name or "slot" not in detail:
        return detail
    out: dict[str, Any] = {}
    for k, v in detail.items():
        if k == "account":
            out[str(name)] = detail["slot"]
        elif k not in ("slot", "slot_name"):
            out[k] = v
    return out


def command_hook(command: str, *, run: Callable[..., Any] | None = None) -> Callable[[dict[str, Any]], None]:
    """An event hook running ``command`` (shell) with the event JSON on stdin."""
    import subprocess  # noqa: PLC0415

    runner = run or subprocess.run

    def hook(doc: dict[str, Any]) -> None:
        runner(command, shell=True, input=json.dumps(doc), text=True, timeout=60, check=False,
               capture_output=True)

    return hook


def snapshot(obj: Any) -> dict[str, Any]:
    return asdict(obj)
