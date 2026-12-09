"""Several inference engines behind one :class:`~.sampler_engine.TokenSamplerEngine`
(the session host of an agentic sampler and its remote engines).

The records proxy sends every turn's whole token stream as the prompt, so a
generation can be served by any engine that serves the same weights. The pool
routes each call, takes engines out of the routing when they fail and sends the
same call again elsewhere:

* affinity: ``generate_tokens(..., affinity=<trajectory id>, group_key=<group key>)``
  uses two-tier routing: once a trajectory has been bound to an engine, its later
  turns stay on that engine (its prefix cache holds the trajectory; never evicted by
  watermarks). For a new trajectory with ``group_key`` (when ``group_affinity`` is
  enabled), the pool prefers that prompt group's primary engine while it is healthy
  and below the in-flight call / prompt-token overflow watermarks, spilling over to
  the least-loaded healthy engine without overwriting the group's primary binding.
  Without ``group_key`` (or with ``group_affinity=False``), a new trajectory goes to
  the engine with the fewest calls in flight. A call served by another engine than the
  one that last served its trajectory counts as a migration (an attempt that failed or
  was aborted served nothing: a trajectory never served before does not migrate, and
  sibling trials of a group served by different engines due to overflow do not count
  as migrations);
* a failed call: when a call gets no answer, a timeout or an HTTP 5xx
  (:class:`~.sampler_engine.EngineUnavailable`), the pool checks the engine's health
  at once. A healthy engine means the request failed, not the engine: nothing is
  taken out; only a Pre-Dispatch failure (``error.non_delivery`` is True: the
  request never reached the remote engine) goes to another engine up to
  ``request_retries`` times, while a Post-Dispatch failure (``non_delivery`` is
  False: read/write timeout, mid-stream reset, or an engine 5xx) is raised at
  once (counted in ``post_dispatch_failures``) so long prefills are never
  replayed across healthy engines. An engine that also fails the health check is
  at fault: without any answer it is taken out at once, after an HTTP 5xx it
  counts one failure, and the call is sent again elsewhere (up to
  ``max_resends`` times) regardless of ``non_delivery``. A request the engine
  refuses (4xx, a malformed answer: a plain
  :class:`~.sampler_engine.SamplerEngineError`) is raised as is;
* taking an engine out ("down"): see above, ``health_failures`` failed health
  checks in a row, a start / load on it failed, the engine says it no longer
  serves (an attached adapter that saw its server restart detaches), or
  :meth:`EnginePool.mark_down` (the node's lifecycle manager reports a reclaim /
  replacement). A call in flight on an engine taken out is dropped as a whole, never
  returned in part, and sent again elsewhere;
* health probes: a background thread (every ``probe_interval_s``, started by
  :meth:`EnginePool.start`) checks every engine up and brings back an engine that
  went down on its own once it answers again, attached to the release the pool
  serves (a load that comes meanwhile is applied before it is put back): through
  the engine's ``rejoin(release, version)`` when it has one (an attached adapter
  that never detached catches up without attaching again), else ``start``. An engine
  taken out by :meth:`mark_down` comes back only through :meth:`mark_up` or
  :meth:`add`;
* a load with no engine up (:meth:`EnginePool.load`) does not wait for one: the
  release becomes the target engines are brought back on and the load raises
  :class:`NoEngineToLoad` (the ``turn`` switch's gate opens again at once). With a
  ``fallback`` target the pool serves that one again instead, decided under its
  lock (an engine brought back during the load that attached the release keeps the
  load standing);
* no engine up: the call waits for one and raises :class:`NoHealthyEngine` after
  ``wait_limit_s`` (default 900 s: one node replacement, measured at 9-12 minutes)
  of waiting in that call; a call whose affinity key is forgotten (before it was
  sent or while it waits; :meth:`EnginePool.forget`: its trajectory ended) gives up
  with :class:`CallForgotten` instead of waiting (a call without a key waits as before;
  with an engine up a forgotten key is served and remembered again). Once
  ``stop_waiting()`` says so (the pool's owner stops: a session host stopped by a
  signal), a call that finds no engine up raises :class:`NoHealthyEngine` at once,
  as at the wait limit, instead of waiting it out (a call on an engine is untouched);
  ``served_version()`` is the version of the release the pool serves (the last
  start / load) even then: an engine is put back only once it
  serves that release, so it is the version of whatever a waiting call returns;
* one operation at a time per engine: a start, load or readmission holds the
  engine's operation lock, and the health probes skip an engine that holds it;
* :meth:`EnginePool.stop` ends the probes and the readmissions, takes every engine
  out (calls in flight or waiting end with :class:`PoolStopped`; an engine the
  lifecycle manager took out stays its), waits for the starts / loads in flight
  (``stop_wait_s``) and detaches them. A stopped pool starts again: an engine whose
  start then fails is taken out as a failed load (readmitted by the probes).

Each finished call says which engine served it (:class:`Route`: engine id, its
:class:`~.sampler_engine.EngineIdentity`, the policy version it served):
:meth:`EnginePool.generate_tokens_routed` returns it with the completions and
:meth:`EnginePool.last_route` keeps the last one per affinity key. Counters
(:meth:`EnginePool.stats`): affinity hits, migrations, resends, request failures,
post-dispatch failures (``post_dispatch_failures``),
waits and wait seconds, the longest wait of one call (``wait_max_s``), the calls
waiting for an engine now and the oldest one's wait (``held_calls``,
``held_max_s``), engines taken out / back. With ``on_event(event, **fields)``
set, the pool writes its membership: ``rl_engine_pool_down`` (engine id, ``by``,
reason, the calls in flight it voided and their affinity keys, the first
:data:`VOIDED_KEYS_SHOWN` of them and the total; a down a call found counts that call
among them and names its key, None without one, in ``call_affinity``: the call the
pool sends again on another engine), ``rl_engine_pool_up`` (engine id, how:
readmitted / marked_up / start / load, the version and release seq it serves, and the
calls it released: ``held_calls`` waiting for an engine when it came up and
``held_max_s``, the oldest one's wait, which is how long the outage held calls; a
start or an addition writes one for every engine it attached)
and every ``stats_interval_s`` of the probe loop ``rl_engine_pool_stats``
(:meth:`EnginePool.stats` and the engines' states); each with ``time_unix``.
Without it (the default) no event is written.

For the ``turn`` weight switch the pool says whether every engine reloads in place
(``reloads_in_place``) and fans ``abort_generations()`` out to its engines (None
when none can abort). Every call in flight or waiting for an engine when the pool
aborts ends with :class:`CallAborted`, whatever its engine answers: the caller that
aborted sends it again; the pool does not. The engines' aborts run against one
deadline (``abort_timeout_s``); an engine that does not finish its abort by then is
taken out (it does not answer). A request of a call begun before the abort may still
be on its way to its server when the server aborts: an engine that still has such
attempt threads running gets a second abort at once. A request that reaches its
server after that runs to its end (and a later ``/pause?mode=wait`` drains it); its
answer is dropped.

Optional rolling staggered reloads (:class:`RollingConfig`, passed to
:meth:`EnginePool.load` or driven by :class:`~.turn_switch.TurnSwitch`): instead of
gating the whole pool at once, healthy engines are partitioned in pool order into
batches of at most ``max_concurrent_reloads`` engines. Each batch transitions to
:data:`SWITCHING`, waits up to ``wait_s`` for its own in-flight calls (locally
aborting only that batch via each engine's ``switch_epoch`` without touching other
batches), loads the release, updates per-engine ``served_version``, returns to
:data:`UP`, and optionally waits ``inter_batch_delay_s`` before the next batch.
During a rolling window each call's :attr:`Route.version` records the actual
serving engine's ``served_version``; new trajectories skip :data:`SWITCHING`
engines without waiting, while calls with trajectory ``affinity`` bound to a
:data:`SWITCHING` engine may wait up to ``affinity_wait_s`` for their engine to
return before spilling over to another healthy engine.

Graceful engine draining (:meth:`EnginePool.drain_engine`, :data:`DRAINING`,
:class:`DrainReport`): a lifecycle controller reclaiming an engine (for example,
a preemptible spare node returning to a trainer island) transitions it to
:data:`DRAINING` so no new calls route to it (including later turns of bound
trajectories and prompt-group primary bindings, which rebind to a healthy peer)
and it is excluded from load targets. In ``"turn_cut"`` mode the drain waits up
to ``timeout_s`` for in-flight single-turn calls on that engine to finish; in
``"graceful_drain"`` mode it waits up to ``timeout_s`` for in-flight calls to
reach zero and degrades to ``"turn_cut"`` on timeout. On timeout, only the
draining engine is locally aborted (its ``switch_epoch`` and ``epoch`` advance
together under ``BY_EXTERNAL`` and ``abort_generations`` runs strictly against
that engine, never disturbing healthy peers) so interrupted calls fail over
losslessly to healthy peers. If the reclaimed engine was the last healthy engine
in the pool, ``last_engine_reclaimed=True`` is recorded in the
:class:`DrainReport` and emitted ``rl_engine_pool_drain`` /
``rl_engine_pool_down`` events and subsequent calls wait under ``wait_limit_s``
without crashing.

Only engines that declare ``pool_member = True`` are taken: an adapter whose
failures the pool can tell apart (:class:`EngineUnavailable` for no answer / 5xx)
and whose server the pool does not own (``vllm-remote``). Every engine must have
the same identity, ``max_model_len`` and capabilities (R3, top-K, fp32 head): the
samples of one pool are one source. Thread safe: the records proxy calls
``generate_tokens`` from many threads at once. Each attempt runs on its own daemon
thread so that a call on an engine taken out returns at once (the abandoned HTTP
request ends on the engine's own timeout and its answer is dropped).
"""

from __future__ import annotations

import contextlib
import inspect
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .sampler_engine import (
    RELOAD_IN_PLACE,
    RELOAD_RESTART,
    Completion,
    EngineIdentity,
    EngineUnavailable,
    LoadReport,
    SamplerEngineError,
    SamplingParams,
    StreamAbortedAfterEmit,
    returns_routed_experts,
    supports_streaming,
    top_logprobs_num,
    updates_during_generation,
)

DEFAULT_WAIT_LIMIT_S = 900.0
DEFAULT_POLL_S = 5.0
DEFAULT_PROBE_INTERVAL_S = 10.0
DEFAULT_HEALTH_FAILURES = 3
DEFAULT_MAX_RESENDS = 8
DEFAULT_REQUEST_RETRIES = 2
DEFAULT_AFFINITY_CAPACITY = 100_000
DEFAULT_GROUP_AFFINITY = True
DEFAULT_GROUP_OVERFLOW_SLACK = 8
DEFAULT_ABORT_TIMEOUT_S = 30.0
DEFAULT_ABORT_GRACE_S = 60.0
DEFAULT_DRAIN_TIMEOUT_S = 30.0
DEFAULT_ROLLING_INTER_BATCH_DELAY_S = 0.0
DEFAULT_ROLLING_AFFINITY_WAIT_S = 15.0
_ROLLING_POLL_S = 0.05  # wake-up cadence while waiting on batch drain / affinity / inter-batch delay
STOP_JOIN_S = 60.0
DEFAULT_STATS_INTERVAL_S = 60.0  # the probe loop's rl_engine_pool_stats cadence (with on_event)
VOIDED_KEYS_SHOWN = 20  # affinity keys listed in rl_engine_pool_down (the total is always given)
DOWN_EVENT = "rl_engine_pool_down"
UP_EVENT = "rl_engine_pool_up"
DRAIN_EVENT = "rl_engine_pool_drain"
STATS_EVENT = "rl_engine_pool_stats"
DEFAULT_STOP_WAIT_S = 300.0  # stop waits this long in all for the starts / loads in flight

UP = "up"
SWITCHING = "switching"
DRAINING = "draining"
DOWN = "down"
DRAIN_MODE_TURN_CUT = "turn_cut"
DRAIN_MODE_GRACEFUL = "graceful_drain"
DRAIN_MODES = (DRAIN_MODE_TURN_CUT, DRAIN_MODE_GRACEFUL)
# why an engine is down; all but "external" come back through the health probes
BY_CALL, BY_HEALTH, BY_LOAD, BY_EXTERNAL, BY_STOP = "call", "health", "load", "external", "stopped"
BY_STARTING = "starting"  # a stopped engine while the pool starts again (a failed start is BY_LOAD)
AUTO_READMIT = (BY_CALL, BY_HEALTH, BY_LOAD)


class NoHealthyEngine(SamplerEngineError):
    """No engine of the pool came up within the wait limit (an infra failure of
    the call, not of the request)."""


_NO_FALLBACK = object()  # EnginePool.load: no fallback target
_NO_CALL = object()  # EnginePool._down: no call found the engine down


class NoEngineToLoad(SamplerEngineError):
    """A load found no engine up (or every engine up failed it and none came back
    meanwhile): the release is the pool's target all the same, so an engine brought
    back attaches to it; the load does not wait for one. ``targets``: the engines the
    load was sent to (none: no engine was up)."""

    def __init__(self, message: str, *, targets: Sequence[str] = (),
                 rolling: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.targets = tuple(targets)
        self.rolling = None if rolling is None else dict(rolling)


class CallForgotten(SamplerEngineError):
    """The call's affinity key was forgotten (:meth:`EnginePool.forget`: its trajectory
    ended) while it waited for an engine: it gives up instead of holding its thread."""


class CallAborted(SamplerEngineError):
    """The pool's ``abort_generations`` ended the call while it ran or waited for
    an engine; nothing of it is returned and the pool does not send it again."""

    def __init__(self, message: str, *, rolling: bool = False) -> None:
        super().__init__(message)
        self.rolling = bool(rolling)


class PoolStopped(SamplerEngineError):
    """The pool was stopped while the call ran or waited for an engine."""


@dataclass(frozen=True)
class RollingConfig:
    """Staggered multi-batch reload configuration for :meth:`EnginePool.load`."""

    max_concurrent_reloads: int
    inter_batch_delay_s: float = DEFAULT_ROLLING_INTER_BATCH_DELAY_S
    affinity_wait_s: float = DEFAULT_ROLLING_AFFINITY_WAIT_S
    wait_s: float | None = None
    abort_grace_s: float = DEFAULT_ABORT_GRACE_S

    def __post_init__(self) -> None:
        if isinstance(self.max_concurrent_reloads, bool) or not isinstance(self.max_concurrent_reloads, int) \
                or self.max_concurrent_reloads < 1:
            raise ValueError(f"rolling: max_concurrent_reloads must be an integer >= 1, "
                             f"got {self.max_concurrent_reloads!r}")
        for name, value in (("inter_batch_delay_s", self.inter_batch_delay_s),
                            ("affinity_wait_s", self.affinity_wait_s),
                            ("abort_grace_s", self.abort_grace_s)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) < float("inf"):
                raise ValueError(f"rolling: {name} must be a finite number >= 0, got {value!r}")
        if self.wait_s is not None and (isinstance(self.wait_s, bool)
                                        or not isinstance(self.wait_s, (int, float))
                                        or not 0.0 <= float(self.wait_s) < float("inf")):
            raise ValueError(f"rolling: wait_s must be a finite number >= 0 or None, got {self.wait_s!r}")


@dataclass
class _RollingContext:
    """State shared between :class:`~.turn_switch.TurnSwitch` and :meth:`EnginePool.load`
    for one delegated rolling switch."""

    config: RollingConfig | None  # None: sync gate already closed (suppress rolling inside load)
    summary: dict[str, Any] | None = None


@dataclass(frozen=True)
class DrainReport:
    """Outcome of :meth:`EnginePool.drain_engine`."""

    engine_id: str
    mode: str
    drained_clean: bool
    aborted_calls: int
    waited_s: float
    last_engine_reclaimed: bool
    already_down: bool
    reason: str


@dataclass(frozen=True)
class Route:
    """Which engine served one call: ``engine_id``, its ``identity``, the policy
    ``version`` that engine served when the call was sent (in a rolling switch,
    engines in different batches may serve adjacent versions concurrently),
    ``attempts`` (1: no resend), whether the trajectory moved to another engine for this call (``migrated``) and
    the seconds the call waited for an engine (``waited_s``)."""

    engine_id: str
    identity: EngineIdentity
    version: int | None
    attempts: int = 1
    migrated: bool = False
    waited_s: float = 0.0


@dataclass(frozen=True)
class RoutedCompletions:
    completions: list[list[Completion]]
    route: Route


@dataclass
class _Entry:
    engine: Any
    order: int
    state: str = UP
    served_version: int | None = None
    down_by: str | None = None
    down_reason: str | None = None
    failures: int = 0  # consecutive failed health checks
    inflight: int = 0
    inflight_tokens: int = 0
    last_group_seq: int = 0  # monotonic sequence of the last prompt group bound here
    epoch: int = 0  # moves on every take-out: an attempt sent before it is void
    switch_epoch: int = 0  # moves on a local rolling batch abort: voids only calls on this engine
    readmitting: bool = False
    workers: int = 0  # attempt threads still running on the engine (abandoned ones included)
    keys: Counter = field(default_factory=Counter)  # affinity keys of the calls in flight on it
    # held while a start / load / readmission runs on the engine: one at a time, and the
    # health probes leave a busy engine alone (it does not serve a version while it attaches)
    op_lock: threading.Lock = field(default_factory=threading.Lock)

    def busy(self) -> bool:
        return self.op_lock.locked()


@dataclass
class _Attempt:
    done: bool = False
    value: Any = None
    error: BaseException | None = None


def reloads_in_place(engine: Any) -> bool:
    """Whether ``engine`` loads a release into the running server: attribute
    ``reloads_in_place``, else ``config.in_place_reload`` of a server engine, else
    ``in_place`` of the fake engine."""
    declared = getattr(engine, "reloads_in_place", None)
    if isinstance(declared, bool):
        return declared
    config = getattr(engine, "config", None)
    if isinstance(getattr(config, "in_place_reload", None), bool):
        return bool(config.in_place_reload)
    return getattr(engine, "in_place", False) is True


def pool_member(engine: Any) -> bool:
    """The engine declares ``pool_member = True`` (module doc)."""
    return getattr(engine, "pool_member", False) is True


def _capabilities(engine: Any) -> dict[str, Any]:
    return {"identity": engine.identity, "max_model_len": int(engine.max_model_len),
            "returns_routed_experts": returns_routed_experts(engine), "top_logprobs_num": top_logprobs_num(engine),
            "fp32_lm_head": getattr(engine, "fp32_lm_head", False) is True,
            "updates_during_generation": updates_during_generation(engine)}


class _HeldCall:
    """The token of one call while it waits for an engine (:attr:`EnginePool._held`)."""

    __slots__ = ("waiting", "waiter")

    def __init__(self) -> None:
        self.waiting = False
        self.waiter: _Waiter | None = None


@dataclass
class _Waiter:
    """One call waiting for an engine in :attr:`EnginePool._waiters`."""

    priority: int  # 0 for fast_lane, 1 for normal
    seq: int
    event: threading.Event
    key: str | None = None
    ready: bool = False


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Whether ``fn`` accepts ``name`` as a keyword argument (explicit or via ``**kwargs``)."""
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return params[name].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class EnginePool:
    """The pool (module doc). ``engines``: ``{engine_id: engine}`` (or pairs), at
    least one. ``sleep(seconds)`` / ``clock()`` drive the waits for an engine (tests
    inject both; default: a wait that ends early when an engine comes up, and
    ``time.monotonic``). ``probe_interval_s`` None: no background probe thread (call
    :meth:`probe` yourself). ``threaded=False`` runs each attempt on the calling
    thread (tests): an engine taken out while an attempt runs then does not cut it
    short."""

    # sampler_engine.routes_calls: callers pass ``affinity`` and read each call's Route
    routes_calls = True
    # TurnSwitch checks this before delegating a staggered rolling reload to the pool
    supports_rolling_load = True

    def __init__(self, engines: Mapping[str, Any] | Iterable[tuple[str, Any]], *,
                 wait_limit_s: float = DEFAULT_WAIT_LIMIT_S, poll_s: float = DEFAULT_POLL_S,
                 probe_interval_s: float | None = DEFAULT_PROBE_INTERVAL_S,
                 health_failures: int = DEFAULT_HEALTH_FAILURES, max_resends: int = DEFAULT_MAX_RESENDS,
                 request_retries: int = DEFAULT_REQUEST_RETRIES,
                 abort_timeout_s: float = DEFAULT_ABORT_TIMEOUT_S, stop_wait_s: float = DEFAULT_STOP_WAIT_S,
                 affinity_capacity: int = DEFAULT_AFFINITY_CAPACITY,
                 group_affinity: bool = DEFAULT_GROUP_AFFINITY,
                 group_overflow_inflight: int | None = None,
                 group_overflow_slack: int = DEFAULT_GROUP_OVERFLOW_SLACK,
                 group_overflow_tokens: int | None = None,
                 fast_lane_reserve_slots: int = 0,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] | None = None,
                 threaded: bool = True) -> None:
        pairs = list(engines.items() if isinstance(engines, Mapping) else engines)
        if not pairs:
            raise SamplerEngineError("engine pool: at least one engine")
        if (int(health_failures) < 1 or int(max_resends) < 0 or int(request_retries) < 0
                or float(wait_limit_s) < 0 or float(poll_s) <= 0
                or (probe_interval_s is not None and float(probe_interval_s) <= 0) or float(abort_timeout_s) <= 0
                or float(stop_wait_s) < 0
                or isinstance(group_overflow_slack, bool) or int(group_overflow_slack) < 1
                or (group_overflow_inflight is not None
                    and (isinstance(group_overflow_inflight, bool) or int(group_overflow_inflight) < 1))
                or (group_overflow_tokens is not None
                    and (isinstance(group_overflow_tokens, bool) or int(group_overflow_tokens) < 1))
                or isinstance(fast_lane_reserve_slots, bool) or int(fast_lane_reserve_slots) < 0):
            raise SamplerEngineError("engine pool: health_failures >= 1, max_resends >= 0, request_retries >= 0, "
                                     "wait_limit_s >= 0, poll_s > 0, abort_timeout_s > 0, stop_wait_s >= 0, "
                                     "group_overflow_slack >= 1, group_overflow_inflight >= 1 or None, "
                                     "group_overflow_tokens >= 1 or None, fast_lane_reserve_slots >= 0 "
                                     "and probe_interval_s > 0 or None")
        self.wait_limit_s = float(wait_limit_s)
        self.poll_s = float(poll_s)
        self.probe_interval_s = None if probe_interval_s is None else float(probe_interval_s)
        self.health_failures = int(health_failures)
        self.max_resends = int(max_resends)
        self.request_retries = int(request_retries)
        self.abort_timeout_s = float(abort_timeout_s)
        self.stop_wait_s = float(stop_wait_s)
        self.group_affinity = bool(group_affinity)
        self.group_overflow_inflight = None if group_overflow_inflight is None else int(group_overflow_inflight)
        self.group_overflow_slack = int(group_overflow_slack)
        self.group_overflow_tokens = None if group_overflow_tokens is None else int(group_overflow_tokens)
        self.fast_lane_reserve_slots = int(fast_lane_reserve_slots)
        self._clock = clock
        self._sleep = sleep
        self._threaded = threaded
        self._cond = threading.Condition(threading.Lock())
        self._entries: dict[str, _Entry] = {}
        self._order = 0
        self._caps: dict[str, Any] | None = None
        self._affinity: OrderedDict[str, str] = OrderedDict()
        self._group_affinity: OrderedDict[str, str] = OrderedDict()
        self._group_seq = 0
        self._affinity_capacity = max(1, int(affinity_capacity))
        self._last_route: OrderedDict[str, Route] = OrderedDict()
        # key -> forget() count (bounded like the affinities): a call compares it at its end
        self._forgotten: OrderedDict[str, int] = OrderedDict()
        # the release the pool serves, as start / load got it (opaque: a path or a release object)
        self._current: tuple[Any, int] | None = None
        self._generation = 0  # moves on every start / load: a start begun before it is stale
        self._abort_epoch = 0  # moves on every abort_generations
        self._rolling_affinity_wait_s = 0.0  # active rolling switch's affinity wait cap
        self._rolling_in_progress = False
        self._active_rolling: _RollingContext | None = None
        self._prober: threading.Thread | None = None
        self._readmitters: set[threading.Thread] = set()
        # on_event(event, **fields): the membership events and the periodic stats (module doc);
        # None (default): none is written
        self.on_event: Callable[..., None] | None = None
        self.stats_interval_s = DEFAULT_STATS_INTERVAL_S
        self._stopping = threading.Event()
        # stop_waiting(): the owner stops: a call with no engine up ends as at the wait limit (module doc).
        # Read without the lock on every wait poll: keep it cheap
        self.stop_waiting: Callable[[], bool] = lambda: False
        self._stats = {"calls": 0, "affinity_hits": 0, "group_affinity_hits": 0, "group_overflows": 0,
                       "rolling_affinity_waits": 0, "rolling_affinity_overflows": 0,
                       "fast_lane_calls": 0, "fast_lane_wait_wakeups": 0,
                       "migrations": 0, "resends": 0, "request_failures": 0, "post_dispatch_failures": 0,
                       "aborted": 0, "waits": 0, "wait_s": 0.0, "wait_max_s": 0.0, "marked_down": 0,
                       "drained": 0, "readmitted": 0}
        # the calls waiting for an engine now: their token -> when the wait began (clock())
        self._held: dict[_HeldCall, float] = {}
        # priority-ordered engine waiters (fast_lane priority 0 ahead of normal priority 1)
        self._waiters: list[_Waiter] = []
        self._waiter_seq = 0
        for engine_id, engine in pairs:
            self._check_member(str(engine_id), engine)
            with self._cond:
                self._insert(str(engine_id), engine)

    # ------------------------------------------------------------------ membership
    def _check_member(self, engine_id: str, engine: Any) -> None:
        if not pool_member(engine):
            raise SamplerEngineError(
                f"engine pool: {engine_id!r} ({type(engine).__name__}) does not declare pool_member: the pool "
                "routes around an engine only when the engine tells an engine failure (EngineUnavailable: no "
                "answer, a timeout, HTTP 5xx) from a refused request and does not own its server process; "
                "use an attached adapter such as vllm-remote")
        caps = _capabilities(engine)
        with self._cond:
            if self._caps is None:
                self._caps = caps
                return
            diff = {k: (self._caps[k], v) for k, v in caps.items() if self._caps[k] != v}
        if diff:
            raise SamplerEngineError(f"engine pool: {engine_id!r} differs from the pool's engines in "
                                     f"{sorted(diff)}: {diff}")

    def _insert(self, engine_id: str, engine: Any, *, served_version: int | None = None) -> None:
        """Under the lock: admit an engine up (a replacement voids the old one's attempts)."""
        old = self._entries.get(engine_id)
        if old is not None:
            old.epoch += 1
            old.state = DOWN
        self._order += 1
        self._entries[engine_id] = _Entry(engine=engine, order=self._order, served_version=served_version)
        self._cond.notify_all()
        self._wake_next_waiter_locked()

    def add(self, engine_id: str, engine: Any, *, start: bool = True) -> LoadReport | None:
        """Admit an engine (a replacement under an old id replaces it). ``start``:
        after the pool started, attach it to the release the pool serves first (again
        when a load came meanwhile); a failed start raises and admits nothing."""
        engine_id = str(engine_id)
        self._check_member(engine_id, engine)
        report = None
        while True:
            with self._cond:
                target, generation = self._current, self._generation
                if not start or target is None:
                    self._insert(engine_id, engine,
                                 served_version=None if target is None else int(target[1]))
                    return report
            report = engine.start(*target)
            with self._cond:
                inserted = self._generation == generation
                # a stopped pool writes nothing (a session host's pool takes the engine back out)
                announce = inserted and not self._stopping.is_set()
                if inserted:
                    self._insert(engine_id, engine, served_version=int(target[1]))
                    held = self._held_locked()
            if inserted:
                if announce:
                    self._up_event(engine_id, "start", target, held)
                return report

    def remove(self, engine_id: str) -> None:
        """Drop an engine from the pool (its calls in flight are sent again)."""
        with self._cond:
            entry = self._entries.pop(str(engine_id), None)
            if entry is not None:
                entry.epoch += 1
                entry.state = DOWN
                self._cond.notify_all()

    def mark_down(self, engine_id: str, reason: str) -> None:
        """Take an engine out on the lifecycle manager's word (node reclaimed /
        replaced). It stays out until :meth:`mark_up` or :meth:`add`."""
        self._down(str(engine_id), BY_EXTERNAL, reason)

    def mark_up(self, engine_id: str) -> None:
        """Put an engine back (its caller attached it to the current release)."""
        with self._cond:
            entry = self._entries.get(str(engine_id))
            if entry is None:
                raise SamplerEngineError(f"engine pool: no engine {engine_id!r}")
            came_up = entry.state != UP
            if came_up:
                entry.state, entry.down_by, entry.down_reason, entry.failures = UP, None, None, 0
                if self._current is not None:
                    entry.served_version = int(self._current[1])
                self._cond.notify_all()
                self._wake_next_waiter_locked()
            target, held = self._current, self._held_locked()
        if came_up:
            self._up_event(str(engine_id), "marked_up", target, held)

    def drain_engine(self, engine_id: str, *, mode: str = DRAIN_MODE_TURN_CUT,
                     timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S,
                     reason: str = "reclaimed_for_trainer") -> DrainReport:
        """Gracefully drain and take ``engine_id`` down (module doc).

        Transitions ``engine_id`` to :data:`DRAINING` so no new calls route to it
        (including later turns of bound trajectories and prompt-group primary
        bindings) and rolling/full loads skip it.

        * ``mode == "turn_cut"``: waits up to ``timeout_s`` for currently in-flight
          single-turn calls on ``engine_id`` to complete; on timeout, atomically
          advances ``engine_id``'s local ``switch_epoch`` and ``epoch`` under
          ``BY_EXTERNAL`` and runs ``abort_generations`` strictly against
          ``engine_id`` (never disturbing healthy peers), triggering lossless
          failover of interrupted calls to healthy :data:`UP` peers.
        * ``mode == "graceful_drain"``: waits up to ``timeout_s`` for in-flight
          calls on ``engine_id`` to reach zero, smoothly degrading to ``turn_cut``
          local abort + ``BY_EXTERNAL`` down on timeout.

        Idempotent for unknown or already :data:`DOWN` engines (upgrading any
        auto-readmittable :data:`DOWN` engine to ``BY_EXTERNAL`` so health probes
        do not re-admit it). When ``engine_id`` was the last healthy engine in the
        pool, sets ``last_engine_reclaimed=True`` in the report and emitted events;
        subsequent calls enter ``wait_limit_s`` without crashing."""
        engine_id = str(engine_id)
        if mode not in DRAIN_MODES:
            raise ValueError(f"engine pool: drain mode must be one of {DRAIN_MODES}, got {mode!r}")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
                or not 0.0 <= float(timeout_s) < float("inf"):
            raise ValueError(f"engine pool: drain timeout_s must be a finite number >= 0, got {timeout_s!r}")
        timeout = float(timeout_s)
        reason_str = str(reason)[:300]
        began = self._clock()
        limit = began + timeout
        was_last_up = False
        concurrent_drainer = False
        down_payload = None
        with self._cond:
            entry = self._entries.get(engine_id)
            if entry is None:
                return DrainReport(
                    engine_id=engine_id, mode=mode, drained_clean=True, aborted_calls=0,
                    waited_s=0.0, last_engine_reclaimed=False, already_down=True, reason=reason_str,
                )
            if entry.state == DOWN:
                if entry.down_by != BY_EXTERNAL:
                    down_payload = self._down_locked(engine_id, BY_EXTERNAL, reason_str, entry=entry)
                already = True
            elif entry.state == DRAINING:
                concurrent_drainer = True
                already = False
                was_last_up = not any(eid != engine_id and e.state == UP for eid, e in self._entries.items())
            else:
                already = False
                was_last_up = not any(eid != engine_id and e.state == UP for eid, e in self._entries.items())
                entry.state = DRAINING
                self._cond.notify_all()
        if already:
            if down_payload is not None:
                self._emit_down(engine_id, *down_payload)
            return DrainReport(
                engine_id=engine_id, mode=mode, drained_clean=True, aborted_calls=0,
                waited_s=0.0, last_engine_reclaimed=False, already_down=True, reason=reason_str,
            )
        while True:
            with self._cond:
                if (self._stopping.is_set()
                        or self._entries.get(engine_id) is not entry
                        or entry.state != DRAINING):
                    break
                if not concurrent_drainer and entry.inflight == 0:
                    break
                now = self._clock()
                if now >= limit:
                    break
                step = max(0.0, min(_ROLLING_POLL_S if self._sleep is None else self.poll_s, limit - now))
                if self._sleep is None:
                    self._cond.wait(step)
                    continue
            self._sleep(step)
        with self._cond:
            waited_s = round(max(self._clock() - began, 0.0), 3)
            current = self._entries.get(engine_id)
            if current is not entry:
                return DrainReport(
                    engine_id=engine_id, mode=mode, drained_clean=True, aborted_calls=0,
                    waited_s=waited_s, last_engine_reclaimed=False, already_down=True, reason=reason_str,
                )
            if entry.state == DOWN and entry.down_by == BY_EXTERNAL:
                return DrainReport(
                    engine_id=engine_id, mode=mode, drained_clean=True, aborted_calls=0,
                    waited_s=waited_s, last_engine_reclaimed=False, already_down=True, reason=reason_str,
                )
            if entry.state == DOWN:
                aborted_calls = 0
                drained_clean = True
                no_up_left = not any(eid != engine_id and e.state == UP for eid, e in self._entries.items())
                last_engine_reclaimed = was_last_up or no_up_left
                self._stats["drained"] += 1
                if not self._stopping.is_set():
                    down_payload = self._down_locked(engine_id, BY_EXTERNAL, reason_str, entry=entry)
            else:
                aborted_calls = entry.inflight
                drained_clean = aborted_calls == 0
                no_up_left = not any(eid != engine_id and e.state == UP for eid, e in self._entries.items())
                last_engine_reclaimed = was_last_up or no_up_left
                self._stats["drained"] += 1
                down_payload = self._down_locked(
                    engine_id, BY_EXTERNAL, reason_str, entry=entry,
                    bump_switch_epoch=aborted_calls > 0,
                )
        if down_payload is not None:
            extra = {"last_engine_reclaimed": True} if last_engine_reclaimed else None
            self._emit_down(engine_id, *down_payload, extra_event_fields=extra)
        if aborted_calls > 0:
            self._abort_targets([(engine_id, entry)])
        self._event(
            DRAIN_EVENT,
            engine_id=engine_id,
            mode=mode,
            drained_clean=drained_clean,
            aborted_calls=aborted_calls,
            waited_s=waited_s,
            last_engine_reclaimed=last_engine_reclaimed,
            already_down=False,
            degraded_to_turn_cut=(mode == DRAIN_MODE_GRACEFUL and aborted_calls > 0),
            reason=reason_str,
        )
        return DrainReport(
            engine_id=engine_id,
            mode=mode,
            drained_clean=drained_clean,
            aborted_calls=aborted_calls,
            waited_s=waited_s,
            last_engine_reclaimed=last_engine_reclaimed,
            already_down=False,
            reason=reason_str,
        )

    def _down_locked(self, engine_id: str, by: str, reason: str, *, entry: _Entry | None = None,
                     call: Any = _NO_CALL,
                     bump_switch_epoch: bool = False) -> tuple[str, str, int, list[str], dict[str, Any]] | None:
        """Under the lock: transition ``engine_id`` to :data:`DOWN` and return the
        payload for :meth:`_emit_down` (None when no transition took place)."""
        current = self._entries.get(engine_id)
        if current is None or (entry is not None and current is not entry):
            return None
        if current.state == DOWN and not (by == BY_EXTERNAL and current.down_by != BY_EXTERNAL) \
                and not (current.down_by in (BY_STOP, BY_STARTING) and by != current.down_by):
            return None
        if current.state in (UP, SWITCHING, DRAINING):
            self._stats["marked_down"] += 1
        reason_str = str(reason)[:300]
        current.state, current.down_by, current.down_reason = DOWN, by, reason_str
        current.epoch += 1
        if bump_switch_epoch:
            current.switch_epoch += 1
        voided, voided_keys = current.inflight, set(current.keys)
        self._cond.notify_all()
        found_by: dict[str, Any] = {}
        if call is not _NO_CALL:
            voided += 1
            if call is not None:
                voided_keys.add(call)
            found_by["call_affinity"] = call
        return by, reason_str, voided, sorted(voided_keys), found_by

    def _emit_down(self, engine_id: str, by: str, reason: str, voided: int, keys: list[str],
                   found_by: Mapping[str, Any], *,
                   extra_event_fields: Mapping[str, Any] | None = None) -> None:
        print(f"[engine-pool] {engine_id} down ({by}): {reason}", flush=True)
        extra = dict(extra_event_fields) if extra_event_fields else {}
        self._event(DOWN_EVENT, engine_id=engine_id, by=by, reason=reason, voided_calls=voided,
                    voided_affinity=keys[:VOIDED_KEYS_SHOWN], voided_affinity_total=len(keys),
                    **found_by, **extra)

    def _down(self, engine_id: str, by: str, reason: str, *, entry: _Entry | None = None,
              call: Any = _NO_CALL) -> None:
        """Take an engine out. ``call``: the affinity key (None: none) of the call that
        found the engine down; that call no longer counts in flight on it, so it is
        added to the voided calls here (once) and named in the event."""
        with self._cond:
            payload = self._down_locked(engine_id, by, reason, entry=entry, call=call)
        if payload is not None:
            self._emit_down(engine_id, *payload)

    def _event(self, event: str, **fields: Any) -> None:
        """One event to ``on_event`` (none without it); a failing writer is only logged."""
        sink = self.on_event
        if sink is None:
            return
        try:
            sink(event, time_unix=round(time.time(), 3), **fields)
        except Exception as error:  # noqa: BLE001 - an event never fails the pool
            print(f"[engine-pool] event {event} not written: {error}"[:300], flush=True)

    def _up_event(self, engine_id: str, how: str, target: tuple[Any, int] | None,
                  held: Mapping[str, Any]) -> None:
        """``held``: :meth:`_held_locked`, read under the lock where the engine came up
        (the calls it releases take themselves off the list as soon as the lock is free)."""
        release = None if target is None else target[0]
        seq = getattr(getattr(release, "release", release), "seq", None)
        self._event(UP_EVENT, engine_id=engine_id, how=how, version=None if target is None else int(target[1]),
                    seq=None if seq is None else int(seq), **held)

    def _held_locked(self) -> dict[str, Any]:
        """Under the lock: the calls waiting for an engine now and the oldest one's wait."""
        if not self._held:
            return {"held_calls": 0, "held_max_s": 0.0}
        return {"held_calls": len(self._held),
                "held_max_s": round(max(self._clock() - min(self._held.values()), 0.0), 3)}

    def engine_states(self) -> dict[str, dict[str, Any]]:
        with self._cond:
            return {eid: {"state": e.state, "down_by": e.down_by, "down_reason": e.down_reason,
                          "inflight": e.inflight, "failures": e.failures}
                    for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)}

    def up_ids(self) -> list[str]:
        """The engines up now, in pool order."""
        with self._cond:
            return [eid for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order) if e.state == UP]

    def member(self, engine_id: str) -> Any:
        """The engine admitted under ``engine_id`` (None: no such engine)."""
        with self._cond:
            entry = self._entries.get(str(engine_id))
            return None if entry is None else entry.engine

    def members(self) -> dict[str, Any]:
        """``{engine_id: engine}`` of every admitted engine (up or not), in pool order."""
        with self._cond:
            return {eid: e.engine for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)}

    def target(self) -> tuple[Any, int] | None:
        """The release the pool serves, as the last start / load got it, and its
        version (None before the first start)."""
        with self._cond:
            return self._current

    def retarget(self, target: tuple[Any, int] | None) -> None:
        """Serve ``target`` (a :meth:`target` read before a load) again after a load
        that no engine served: engines brought back attach to it, and
        ``served_version()`` is its version. The engines up keep what they serve: call
        it only when none serves the load's release."""
        with self._cond:
            self._current, self._generation = target, self._generation + 1
            self._cond.notify_all()

    def take_out(self, engine_id: str, reason: str) -> None:
        """Take an engine out of the routing as a failed load: the health probes
        attach it again (on the release the pool serves then), unlike
        :meth:`mark_down`."""
        self._down(str(engine_id), BY_LOAD, reason)

    def stats(self) -> dict[str, Any]:
        with self._cond:
            out = dict(self._stats)
            out["wait_s"] = round(out["wait_s"], 3)
            out["wait_max_s"] = round(out["wait_max_s"], 3)
            out.update(self._held_locked())
            out["engines_up"] = sum(1 for e in self._entries.values() if e.state == UP)
            out["engines_draining"] = sum(1 for e in self._entries.values() if e.state == DRAINING)
            out["engines"] = len(self._entries)
            return out

    @property
    def migrations(self) -> int:
        return self.stats()["migrations"]

    @property
    def resends(self) -> int:
        return self.stats()["resends"]

    @property
    def waits(self) -> int:
        return self.stats()["waits"]

    @property
    def wait_s(self) -> float:
        return self.stats()["wait_s"]

    # ------------------------------------------------------------------ health
    @staticmethod
    def _health_ok(engine: Any) -> bool:
        """One health check: ``check_health`` (raises when unhealthy) when the engine
        has it, else ``healthy()``, else whether it serves a version."""
        check = getattr(engine, "check_health", None)
        try:
            if callable(check):
                check()
                return True
            healthy = getattr(engine, "healthy", None)
            if callable(healthy):
                return bool(healthy())
        except Exception:  # noqa: BLE001 - a check that raises is a failed check
            return False
        return engine.served_version() is not None

    def probe(self, *, background: bool = False) -> dict[str, str]:
        """One health check of every engine: an engine up that no longer serves (it
        detached, e.g. its server restarted) goes down at once, one that fails
        ``health_failures`` checks in a row goes down; an engine that went down on
        its own and answers again is attached to the current release and put back
        (on its own thread with ``background``, else before this returns). Returns
        ``{engine_id: state}``."""
        with self._cond:
            entries = list(self._entries.items())
        for engine_id, entry in entries:
            if self._stopping.is_set():
                break
            if entry.busy():
                continue  # a start / load / readmission runs on it
            if entry.state == UP:
                ok = self._health_ok(entry.engine)
                if entry.engine.served_version() is None:
                    self._down(engine_id, BY_HEALTH, "the engine no longer serves a version (detached / restarted)",
                               entry=entry)
                    continue
                with self._cond:
                    entry.failures = 0 if ok else entry.failures + 1
                    out = entry.failures >= self.health_failures
                if out:
                    self._down(engine_id, BY_HEALTH, f"{entry.failures} failed health checks in a row", entry=entry)
            elif entry.state == DOWN and entry.down_by in AUTO_READMIT:  # SWITCHING and DRAINING engines are left alone
                if background and self._threaded:
                    if not entry.readmitting:
                        thread = threading.Thread(target=self._readmit, args=(engine_id, entry), daemon=True,
                                                  name=f"engine-pool-readmit-{engine_id}")
                        with self._cond:
                            self._readmitters = {t for t in self._readmitters if t.is_alive()}
                            self._readmitters.add(thread)
                        thread.start()
                else:
                    self._readmit(engine_id, entry)
        with self._cond:
            return {eid: e.state for eid, e in self._entries.items()}

    def _readmit(self, engine_id: str, entry: _Entry) -> None:
        with self._cond:
            if entry.readmitting or entry.state != DOWN or self._entries.get(engine_id) is not entry \
                    or self._stopping.is_set():
                return
            entry.readmitting = True
        if not entry.op_lock.acquire(blocking=False):  # a start / load runs on it
            with self._cond:
                entry.readmitting = False
            return
        try:
            if not self._health_ok(entry.engine):
                return
            while True:
                with self._cond:
                    target, generation = self._current, self._generation
                if self._stopping.is_set():
                    return
                if target is not None:
                    try:
                        self._rejoin(entry.engine)(*target)
                    except Exception as error:  # noqa: BLE001 - it stays down; the next probe tries again
                        print(f"[engine-pool] {engine_id} answers again but did not attach: {error}"[:400],
                              flush=True)
                        return
                with self._cond:
                    if self._stopping.is_set():
                        stale = True  # the pool stopped while it attached: leave it detached
                    elif self._entries.get(engine_id) is not entry or entry.state != DOWN \
                            or entry.down_by not in AUTO_READMIT:
                        return
                    elif self._generation != generation:
                        continue  # a load came while it attached: serve that release first
                    else:
                        stale = False
                        entry.state, entry.down_by, entry.down_reason, entry.failures = UP, None, None, 0
                        entry.served_version = None if target is None else int(target[1])
                        self._stats["readmitted"] += 1
                        held = self._held_locked()
                        self._cond.notify_all()
                        self._wake_next_waiter_locked()
                if stale:
                    self._stop_engine(engine_id, entry.engine)
                    return
                break
            print(f"[engine-pool] {engine_id} back up", flush=True)
            self._up_event(engine_id, "readmitted", target, held)
        finally:
            entry.op_lock.release()
            with self._cond:
                entry.readmitting = False
                self._cond.notify_all()

    def _probe_loop(self) -> None:
        assert self.probe_interval_s is not None
        last_stats = time.monotonic()
        while not self._stopping.wait(self.probe_interval_s):
            try:
                self.probe(background=True)
            except Exception as error:  # noqa: BLE001 - the probes go on
                print(f"[engine-pool] health probe failed: {error}"[:400], flush=True)
            if self.on_event is not None and time.monotonic() - last_stats >= self.stats_interval_s:
                last_stats = time.monotonic()
                self.emit_stats()

    def emit_stats(self, **fields: Any) -> None:
        """One ``rl_engine_pool_stats`` event: :meth:`stats` and the engines' states
        (the probe loop writes one every ``stats_interval_s``; none without ``on_event``)."""
        self._event(STATS_EVENT, **self.stats(), engine_states={eid: s["state"] for eid, s in
                                                                self.engine_states().items()}, **fields)

    # ------------------------------------------------------------------ the port
    @property
    def identity(self) -> EngineIdentity:
        assert self._caps is not None
        return self._caps["identity"]

    @property
    def max_model_len(self) -> int:
        assert self._caps is not None
        return int(self._caps["max_model_len"])

    @property
    def returns_routed_experts(self) -> bool:
        return bool(self._caps and self._caps["returns_routed_experts"])

    @property
    def top_logprobs_num(self) -> int:
        return int(self._caps["top_logprobs_num"]) if self._caps else 0

    @property
    def fp32_lm_head(self) -> bool:
        return bool(self._caps and self._caps["fp32_lm_head"])

    @property
    def updates_during_generation(self) -> bool:
        return bool(self._caps and self._caps["updates_during_generation"])

    @property
    def reloads_in_place(self) -> bool:
        """Every engine loads a release into its running server (:func:`reloads_in_place`):
        the ``turn`` weight switch needs that of the whole pool."""
        with self._cond:
            engines = [e.engine for e in self._entries.values()]
        return bool(engines) and all(reloads_in_place(engine) for engine in engines)

    @property
    def supports_streaming(self) -> bool:
        """Whether every admitted engine safely supports incremental streaming."""
        with self._cond:
            engines = [e.engine for e in self._entries.values()]
        return bool(engines) and all(supports_streaming(engine) for engine in engines)

    @property
    def abort_generations(self) -> Callable[[], dict[str, str]] | None:
        """Abort the running calls (the ``turn`` weight switch once the calls
        outlived its wait); None when no engine of the pool can abort, so a caller
        that checks ``callable(pool.abort_generations)`` waits the calls out instead.
        See :meth:`_abort_generations`."""
        with self._cond:
            engines = [e.engine for e in self._entries.values()]
        if not any(callable(getattr(engine, "abort_generations", None)) for engine in engines):
            return None
        return self._abort_generations

    @staticmethod
    def _rejoin(engine: Any) -> Callable[[Any, int], Any]:
        """How an engine that went down on its own is brought back on a release: its
        ``rejoin(release, version)`` when it has one (an attached adapter that never
        detached keeps watching the same server and only catches up, instead of
        attaching again), else ``start``."""
        rejoin = getattr(engine, "rejoin", None)
        return rejoin if callable(rejoin) else engine.start

    def _abort_generations(self) -> dict[str, str]:
        """End every call in flight or waiting for an engine with :class:`CallAborted`
        (the caller sends it again; the pool does not) and call
        ``abort_generations()`` on every engine up that has it, so the servers stop
        computing them (module doc: the deadline and the second abort). Returns
        ``{engine_id: "aborted" | "skipped" | "failed: ..." | "timed out"}`` (with
        ``"; second abort failed: ..."`` / ``"; second abort timed out"`` appended when
        the second abort did). An engine whose first abort fails is only logged; one
        that does not finish an abort within ``abort_timeout_s`` (one deadline for both
        passes), or whose second abort fails, is taken out: requests may still run on
        it."""
        with self._cond:
            self._abort_epoch += 1
            self._cond.notify_all()
            self._wake_all_waiters_locked()
            targets = [(eid, e) for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)
                       if e.state == UP]
        return self._abort_targets(targets)

    def _abort_targets(self, targets: list[tuple[str, _Entry]]) -> dict[str, str]:
        """Run the two-pass ``abort_generations()`` against ``targets`` only (never
        touching other engines or the pool-wide ``_abort_epoch``)."""
        deadline = time.monotonic() + self.abort_timeout_s
        out = self._abort_pass(targets, deadline)
        with self._cond:
            again = [(eid, e) for eid, e in targets if out.get(eid) == "aborted" and e.workers > 0]
        down: dict[str, str] = {eid: f"abort_generations did not finish within {self.abort_timeout_s:g} s"
                                for eid, _ in targets if out[eid] == "timed out"}
        if again:  # requests that may have reached their server after its abort
            for engine_id, result in self._abort_pass(again, deadline).items():
                if result == "aborted":
                    continue
                out[engine_id] = f"aborted; second abort {result}"
                down[engine_id] = (f"the second abort_generations ({result}) with attempts still running: they "
                                   "may still be computing")
        for engine_id, entry in targets:
            if engine_id in down:
                self._down(engine_id, BY_CALL, down[engine_id], entry=entry)
        return {eid: out[eid] for eid, _ in targets}

    def _abort_pass(self, targets: list[tuple[str, _Entry]], deadline: float) -> dict[str, str]:
        """One ``abort_generations()`` per engine, each on its own thread, waited for up
        to ``deadline`` (``time.monotonic``); an engine still running then is "timed out"."""
        out: dict[str, str] = {}
        threads = []

        def run(engine_id: str, entry: _Entry) -> None:
            abort = getattr(entry.engine, "abort_generations", None)
            try:
                abort()
            except Exception as error:  # noqa: BLE001 - one engine never fails the whole abort
                out[engine_id] = f"failed: {type(error).__name__}: {error}"[:300]
                print(f"[engine-pool] abort on {engine_id} failed: {error}"[:400], flush=True)
                return
            out[engine_id] = "aborted"

        for engine_id, entry in targets:
            if not callable(getattr(entry.engine, "abort_generations", None)):
                out[engine_id] = "skipped"
                continue
            thread = threading.Thread(target=run, args=(engine_id, entry), daemon=True,
                                      name=f"engine-pool-abort-{engine_id}")
            thread.start()
            threads.append((engine_id, thread))
        for engine_id, thread in threads:
            thread.join(max(deadline - time.monotonic(), 0.0))
            if thread.is_alive():
                out.setdefault(engine_id, "timed out")
        return {eid: out.get(eid, "timed out") for eid, _ in targets}

    def _each(self, targets: list[tuple[str, _Entry]], run: Callable[[str, _Entry], None], name: str) -> None:
        if self._threaded and len(targets) > 1:
            threads = [threading.Thread(target=run, args=t, daemon=True, name=f"engine-pool-{name}-{t[0]}")
                       for t in targets]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        else:
            for target in targets:
                run(*target)

    def start(self, release: Any, version: int) -> LoadReport:
        """Start (attach) every engine on the release (passed to the engines as
        given); an engine that fails is taken out. Raises when none started. Starts
        the background health probes."""
        with self._cond:
            self._stopping.clear()  # a pool stopped before starts again
            for entry in self._entries.values():
                if entry.down_by == BY_STOP:  # a failed start takes it out as a failed load (readmitted)
                    entry.down_by, entry.down_reason = BY_STARTING, "starting after a stop"
            self._current, self._generation = (release, int(version)), self._generation + 1
            targets = sorted(self._entries.items(), key=lambda kv: kv[1].order)
        report = self._fan_out("start", release, int(version), targets)
        if self.probe_interval_s is not None and self._prober is None:
            self._prober = threading.Thread(target=self._probe_loop, daemon=True, name="engine-pool-probe")
            self._prober.start()
        return report

    @contextlib.contextmanager
    def rolling_context(self, config: RollingConfig | None):
        """Scope a delegated switch from :class:`~.turn_switch.TurnSwitch`.

        ``config`` is the effective :class:`RollingConfig` (a rolling switch runs
        without closing the global gate), or ``None`` when the caller already closed
        its global gate (suppresses batch splitting inside :meth:`load`). Yields the
        :class:`_RollingContext` whose ``summary`` is populated by :meth:`load`."""
        ctx = _RollingContext(config=config)
        with self._cond:
            previous = self._active_rolling
            self._active_rolling = ctx
        try:
            yield ctx
        finally:
            with self._cond:
                self._active_rolling = previous

    def load(self, release: Any, version: int, *, fallback: Any = _NO_FALLBACK,
             rolling: RollingConfig | None = None,
             should_stop: Callable[[], bool] | None = None,
             on_batch: Callable[[Mapping[str, Any]], None] | None = None) -> LoadReport:
        """Load the release on every engine up; an engine that fails is taken out
        (it comes back on the current release through the probes). The release is the
        pool's target from here on: an engine being brought back meanwhile attaches to
        it before it is put back. With no engine up, or every engine up failing the
        load and none back meanwhile, raises :class:`NoEngineToLoad` at once (the
        target stays: engines brought back later attach to it, and a call waits for
        one in :meth:`generate_tokens` within ``wait_limit_s``). The load never waits
        for an engine itself: the ``turn`` switch holds every call while it runs.

        With ``rolling`` (or an active :meth:`rolling_context` with a non-None
        :class:`RollingConfig`), healthy engines are switched in staggered batches of
        at most ``rolling.max_concurrent_reloads`` engines (when called directly
        without an active rolling context and healthy engines <=
        ``max_concurrent_reloads``, the standard full-pool load runs unchanged).

        ``fallback`` (a :meth:`target` read before the load): when no engine serves the
        release, the pool serves ``fallback`` again instead, decided under the pool's
        lock together with whether an engine brought back meanwhile attached to the
        release (then the load stands). The move voids every readmission in flight
        (it attaches ``fallback`` before it is put back), so no engine is put back on
        the release while the pool stamps ``fallback``'s version. The report's
        ``detail["targets"]`` (and :class:`NoEngineToLoad`'s ``targets``) are the engines
        the load was sent to."""
        with self._cond:
            active_ctx = self._active_rolling
            targets = [(eid, e) for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)
                       if e.state == UP]
            effective: RollingConfig | None = None
            delegated = False
            if active_ctx is not None:
                if active_ctx.config is not None:
                    effective = active_ctx.config
                    delegated = True
                # else active_ctx.config is None: TurnSwitch already closed its sync gate
            elif rolling is not None and len(targets) > rolling.max_concurrent_reloads:
                effective = rolling
            if effective is not None:
                if not targets:
                    if fallback is _NO_FALLBACK:
                        self._current, self._generation = (release, int(version)), self._generation + 1
                    # raise outside the lock below
                else:
                    self._current, self._generation = (release, int(version)), self._generation + 1
                    generation = self._generation
                    self._rolling_affinity_wait_s = float(effective.affinity_wait_s)
                    self._rolling_in_progress = True
                    waits_before = self._stats["rolling_affinity_waits"]
                    overflows_before = self._stats["rolling_affinity_overflows"]
            else:
                if targets or fallback is _NO_FALLBACK:
                    self._current, self._generation = (release, int(version)), self._generation + 1
                # else nothing to load it on: the pool stays on the fallback it serves (no move)
                generation = self._generation
        if not targets:
            back = "it" if fallback is _NO_FALLBACK else "the fallback"
            raise NoEngineToLoad(f"engine pool: no engine up for the load of v{int(version)}; engines brought "
                                 f"back attach to {back}: {self.engine_states()}")
        if effective is not None:
            return self._load_rolling(
                release, int(version), targets, effective, generation=generation, fallback=fallback,
                should_stop=should_stop, on_batch=on_batch, waits_before=waits_before,
                overflows_before=overflows_before, ctx=active_ctx if delegated else None)
        began = self._clock()
        sent = [eid for eid, _ in targets]
        try:
            report = self._fan_out("load", release, int(version), targets)
            return replace(report, detail={**(report.detail or {}), "targets": sent})
        except SamplerEngineError as error:
            with self._cond:  # an engine brought back meanwhile attached to this release
                up = [eid for eid, e in self._entries.items() if e.state == UP]
                newer = self._generation != generation
                if not up and not newer and fallback is not _NO_FALLBACK:
                    self._current, self._generation = fallback, self._generation + 1
                    self._cond.notify_all()
            if up and not newer:
                return LoadReport(reload_mode=RELOAD_IN_PLACE, pause_s=self._clock() - began,
                                  detail={"engines": {eid: {"attached_on_return": True} for eid in up},
                                          "loaded_up": str(error)[:300], "targets": sent})
            raise NoEngineToLoad(str(error), targets=sent) from error

    def _load_rolling(self, release: Any, version: int, targets: list[tuple[str, _Entry]],
                      rolling: RollingConfig, *, generation: int, fallback: Any,
                      should_stop: Callable[[], bool] | None,
                      on_batch: Callable[[Mapping[str, Any]], None] | None,
                      waits_before: int, overflows_before: int,
                      ctx: _RollingContext | None) -> LoadReport:
        """Execute a staggered multi-batch reload across ``targets`` (module doc)."""
        began = self._clock()
        batch_size = max(1, int(rolling.max_concurrent_reloads))
        batches = [targets[i:i + batch_size] for i in range(0, len(targets), batch_size)]
        detail: dict[str, Any] = {}
        reports: list[LoadReport] = []
        sent: list[str] = []
        batch_details: list[dict[str, Any]] = []
        seen_spans: list[tuple[int | None, int | None]] = []
        total_resent_tokens = 0
        stopped_early = False
        try:
            for batch_idx, batch in enumerate(batches):
                if self._stopping.is_set() or (should_stop is not None and should_stop()):
                    stopped_early = True
                    break
                with self._cond:
                    if self._generation != generation:
                        break
                    active = [(eid, e) for eid, e in batch if self._entries.get(eid) is e and e.state == UP]
                    if not active:
                        continue
                    batch_began = self._clock()
                    for _, entry in active:
                        entry.state = SWITCHING
                    batch_in_flight = sum(e.inflight for _, e in active)
                    self._cond.notify_all()
                can_abort = any(callable(getattr(e.engine, "abort_generations", None)) for _, e in active)
                limit = None if (rolling.wait_s is None or not can_abort) else batch_began + float(rolling.wait_s)
                while True:
                    with self._cond:
                        if self._stopping.is_set() or not any(e.inflight > 0 for _, e in active):
                            break
                        now = self._clock()
                        if limit is not None and now >= limit:
                            break
                        step = _ROLLING_POLL_S if limit is None else max(0.0, min(_ROLLING_POLL_S, limit - now))
                        if self._sleep is None:
                            self._cond.wait(step)
                            continue
                    self._sleep(step)
                with self._cond:
                    batch_wait_s = max(self._clock() - batch_began, 0.0)
                    if self._stopping.is_set():
                        stopped_early = True
                        break
                    victims = [(eid, e) for eid, e in active if e.inflight > 0]
                    batch_aborted = sum(e.inflight for _, e in victims)
                    batch_resent_tokens = sum(e.inflight_tokens for _, e in victims)
                    total_resent_tokens += batch_resent_tokens
                    for _, entry in victims:
                        entry.switch_epoch += 1
                    if victims:
                        self._cond.notify_all()
                if victims:
                    self._abort_targets(victims)
                    grace_limit = self._clock() + float(rolling.abort_grace_s)
                    while True:
                        with self._cond:
                            if (self._stopping.is_set()
                                    or not any(e.workers > 0 or e.inflight > 0 for _, e in victims)
                                    or self._clock() >= grace_limit):
                                break
                            step = max(0.0, min(_ROLLING_POLL_S, grace_limit - self._clock()))
                            if self._sleep is None:
                                self._cond.wait(step)
                                continue
                        self._sleep(step)
                with self._cond:
                    load_targets = [(eid, e) for eid, e in active
                                    if self._entries.get(eid) is e and e.state == SWITCHING]
                sent.extend(eid for eid, _ in load_targets)
                load_began = self._clock()
                results: dict[str, Any] = {}

                def run_load(engine_id: str, entry: _Entry) -> None:
                    with entry.op_lock:
                        try:
                            results[engine_id] = entry.engine.load(release, version)
                        except Exception as error:  # noqa: BLE001 - recorded per engine below
                            results[engine_id] = error

                self._each(load_targets, run_load, "load")
                batch_loaded: list[str] = []
                batch_failed: list[str] = []
                for engine_id, entry in load_targets:
                    result = results.get(engine_id)
                    if isinstance(result, LoadReport):
                        reports.append(result)
                        batch_loaded.append(engine_id)
                        detail[engine_id] = {"reload_mode": result.reload_mode, "pause_s": round(result.pause_s, 3)}
                        with self._cond:
                            if (self._entries.get(engine_id) is entry and entry.down_by != BY_EXTERNAL
                                    and entry.state != DRAINING
                                    and self._generation == generation and not self._stopping.is_set()):
                                entry.served_version = version
                                entry.state, entry.down_by, entry.down_reason, entry.failures = UP, None, None, 0
                                self._cond.notify_all()
                                self._wake_next_waiter_locked()
                    else:
                        batch_failed.append(engine_id)
                        detail[engine_id] = {"error": f"{type(result).__name__}: {result}"[:300]}
                        self._down(engine_id, BY_LOAD, f"load of v{version} failed: {result}", entry=entry)
                batch_load_s = max(self._clock() - load_began, 0.0)
                batch_total_s = max(self._clock() - batch_began, 0.0)
                span = self.version_span()
                seen_spans.append(span)
                batch_info: dict[str, Any] = {
                    "batch": batch_idx,
                    "engines": [eid for eid, _ in active],
                    "loaded": batch_loaded,
                    "failed": batch_failed,
                    "in_flight_at_close": batch_in_flight,
                    "wait_s": round(batch_wait_s, 3),
                    "aborted_calls": batch_aborted,
                    "load_s": round(batch_load_s, 3),
                    "total_s": round(batch_total_s, 3),
                    "version_span": list(span) if span != (None, None) else None,
                }
                batch_details.append(batch_info)
                if on_batch is not None:
                    on_batch(batch_info)
                if batch_idx + 1 < len(batches) and batch_loaded and rolling.inter_batch_delay_s > 0:
                    delay_limit = self._clock() + float(rolling.inter_batch_delay_s)
                    while True:
                        if self._stopping.is_set() or (should_stop is not None and should_stop()):
                            stopped_early = True
                            break
                        rem = delay_limit - self._clock()
                        if rem <= 0:
                            break
                        step = (rem if (self._sleep is not None and should_stop is None)
                                else min(_ROLLING_POLL_S, rem))
                        if self._sleep is not None:
                            self._sleep(step)
                        else:
                            self._stopping.wait(step)
                    if stopped_early:
                        break
        finally:
            with self._cond:
                self._rolling_affinity_wait_s = 0.0
                self._rolling_in_progress = False
                for engine_id, entry in targets:
                    if (self._entries.get(engine_id) is entry and entry.state == SWITCHING
                            and not self._stopping.is_set()):
                        entry.state = UP
                self._cond.notify_all()
                self._wake_next_waiter_locked()
                affinity_waits = self._stats["rolling_affinity_waits"] - waits_before
                affinity_overflows = self._stats["rolling_affinity_overflows"] - overflows_before
        span_values = [v for lo, hi in seen_spans for v in (lo, hi) if v is not None]
        window_span = [min(span_values), max(span_values)] if span_values else None
        rolling_summary: dict[str, Any] = {
            "batches": len(batch_details),
            "planned_batches": len(batches),
            "max_concurrent_reloads": int(rolling.max_concurrent_reloads),
            "inter_batch_delay_s": round(float(rolling.inter_batch_delay_s), 3),
            "affinity_wait_s": round(float(rolling.affinity_wait_s), 3),
            "per_batch_s": [b["total_s"] for b in batch_details],
            "batch_details": batch_details,
            "version_span": window_span,
            "affinity_waits": affinity_waits,
            "affinity_overflows": affinity_overflows,
            "in_flight_at_close": sum(b["in_flight_at_close"] for b in batch_details),
            "wait_s": round(sum(b["wait_s"] for b in batch_details), 3),
            "aborted_calls": sum(b["aborted_calls"] for b in batch_details),
            "resent_prompt_tokens": total_resent_tokens,
            "load_s": round(sum(b["load_s"] for b in batch_details), 3),
            "stopped_early": stopped_early,
        }
        if ctx is not None:
            ctx.summary = rolling_summary
        if reports:
            mode = RELOAD_IN_PLACE if all(r.reload_mode == RELOAD_IN_PLACE for r in reports) else RELOAD_RESTART
            return LoadReport(reload_mode=mode, pause_s=max(r.pause_s for r in reports),
                              detail={"engines": detail, "pool_s": round(self._clock() - began, 3),
                                      "targets": sent, "rolling": rolling_summary})
        with self._cond:
            up_on_new = [eid for eid, e in self._entries.items()
                         if e.state == UP and e.served_version == version]
            newer = self._generation != generation
            if not up_on_new and not newer and fallback is not _NO_FALLBACK:
                self._current, self._generation = fallback, self._generation + 1
                self._cond.notify_all()
        if up_on_new and not newer:
            return LoadReport(reload_mode=RELOAD_IN_PLACE, pause_s=self._clock() - began,
                              detail={"engines": {eid: {"attached_on_return": True} for eid in up_on_new},
                                      "targets": sent, "rolling": rolling_summary})
        raise NoEngineToLoad(f"engine pool: no engine served the load of v{version}: {detail}",
                             targets=sent, rolling=rolling_summary)

    def _fan_out(self, op: str, release: Any, version: int, targets: list[tuple[str, _Entry]]) -> LoadReport:
        began = self._clock()
        results: dict[str, Any] = {}

        with self._cond:
            generation = self._generation

        def run(engine_id: str, entry: _Entry) -> None:
            with entry.op_lock:  # after a readmission that runs on it (that one serves this release too)
                try:
                    results[engine_id] = getattr(entry.engine, op)(release, version)
                except Exception as error:  # noqa: BLE001 - recorded per engine below
                    results[engine_id] = error

        self._each(targets, run, op)
        detail: dict[str, Any] = {}
        reports = []
        for engine_id, entry in targets:
            result = results.get(engine_id)
            if isinstance(result, LoadReport):
                reports.append(result)
                detail[engine_id] = {"reload_mode": result.reload_mode, "pause_s": round(result.pause_s, 3)}
                came_up = False
                with self._cond:  # it serves the release: up, unless the lifecycle manager took it out
                    if self._entries.get(engine_id) is entry and entry.down_by != BY_EXTERNAL \
                            and entry.state != DRAINING \
                            and (op == "start" or self._generation == generation) and not self._stopping.is_set():
                        came_up = op == "start" or entry.state != UP
                        was_down = entry.state != UP
                        entry.served_version = int(version)
                        entry.state, entry.down_by, entry.down_reason, entry.failures = UP, None, None, 0
                        if was_down:
                            self._cond.notify_all()
                        if came_up:
                            self._wake_next_waiter_locked()
                        held = self._held_locked()
                if came_up:
                    self._up_event(engine_id, op, (release, version), held)
            else:
                detail[engine_id] = {"error": f"{type(result).__name__}: {result}"[:300]}
                self._down(engine_id, BY_LOAD, f"{op} of v{version} failed: {result}", entry=entry)
        if not reports:
            raise SamplerEngineError(f"engine pool: no engine served the {op} of v{version}: {detail}")
        mode = RELOAD_IN_PLACE if all(r.reload_mode == RELOAD_IN_PLACE for r in reports) else RELOAD_RESTART
        return LoadReport(reload_mode=mode, pause_s=max(r.pause_s for r in reports),
                          detail={"engines": detail, "pool_s": round(self._clock() - began, 3)})

    def version_span(self) -> tuple[int | None, int | None]:
        """``(min_version, max_version)`` across all engines currently :data:`UP`
        with a known ``served_version``, or ``(None, None)`` when none is up."""
        with self._cond:
            versions = [e.served_version for e in self._entries.values()
                        if e.state == UP and e.served_version is not None]
            if not versions:
                return None, None
            return min(versions), max(versions)

    def engine_versions(self) -> dict[str, int | None]:
        """Per-engine ``served_version`` snapshot in pool order (no engine RPCs)."""
        with self._cond:
            return {eid: e.served_version
                    for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)}

    def served_version(self) -> int | None:
        """The version of the release the pool serves (None before the first start).
        While a rolling load is in progress and no :data:`UP` engine has finished
        loading the new target yet, returns the version served by the remaining
        :data:`UP` engines; once at least one :data:`UP` engine serves the target (or
        when no engine is up, or outside a rolling load), returns the target version."""
        with self._cond:
            if self._current is None:
                return None
            target_v = int(self._current[1])
            if not self._rolling_in_progress:
                return target_v
            up_versions = [e.served_version for e in self._entries.values()
                           if e.state == UP and e.served_version is not None]
            if not up_versions or target_v in up_versions:
                return target_v
            return up_versions[-1]

    def generate(self, prompts: Sequence[str], sampling: SamplingParams) -> list[list[Completion]]:
        return self._dispatch(lambda engine: engine.generate(prompts, sampling), None).completions

    def generate_tokens(self, prompts: Sequence[Sequence[int]], sampling: SamplingParams, *,
                        stop_token_ids: Sequence[int] = (), affinity: str | None = None,
                        group_key: str | None = None, fast_lane: bool = False,
                        priority: int | None = None) -> list[list[Completion]]:
        """``TokenSamplerEngine.generate_tokens`` on one engine of the pool (module
        doc); ``affinity``: the trajectory id the call belongs to; ``group_key``:
        optional prompt-group key used to concentrate sibling trials on a primary engine;
        ``fast_lane`` / ``priority``: optional group-blocking fast-lane hints."""
        return self.generate_tokens_routed(prompts, sampling, stop_token_ids=stop_token_ids,
                                           affinity=affinity, group_key=group_key,
                                           fast_lane=fast_lane, priority=priority).completions

    def generate_tokens_routed(self, prompts: Sequence[Sequence[int]], sampling: SamplingParams, *,
                               stop_token_ids: Sequence[int] = (),
                               affinity: str | None = None,
                               group_key: str | None = None,
                               fast_lane: bool = False,
                               priority: int | None = None) -> RoutedCompletions:
        """:meth:`generate_tokens` with the :class:`Route` of the call."""
        prompt_tokens = sum(len(p) for p in prompts)

        def call(engine: Any) -> Any:
            if priority is not None and _accepts_kwarg(getattr(engine, "generate_tokens", None), "priority"):
                return engine.generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids,
                                              priority=int(priority))
            return engine.generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

        return self._dispatch(call, affinity, group_key=group_key, prompt_tokens=prompt_tokens,
                              fast_lane=bool(fast_lane))

    def generate_tokens_stream(
        self,
        prompts: Sequence[Sequence[int]],
        sampling: SamplingParams,
        *,
        stop_token_ids: Sequence[int] = (),
        affinity: str | None = None,
        group_key: str | None = None,
        fast_lane: bool = False,
        priority: int | None = None,
        on_delta: Callable[[Sequence[int]], None] | None = None,
        emitted: Callable[[], bool] | None = None,
        on_reset: Callable[[], None] | None = None,
    ) -> list[list[Completion]]:
        """Streaming counterpart of :meth:`generate_tokens` with pre/post
        first-delta fault semantics:

        * before the first client-visible delta (``emitted()`` is False),
          engine failures and Pre-Dispatch retries migrate/replay as usual
          (invoking ``on_reset`` before each retry);
        * after the first client-visible delta (``emitted()`` is True), any
          engine failure, take-out or abort raises :class:`StreamAbortedAfterEmit`
          without replaying on another engine."""
        return self.generate_tokens_stream_routed(
            prompts, sampling, stop_token_ids=stop_token_ids, affinity=affinity,
            group_key=group_key, fast_lane=fast_lane, priority=priority,
            on_delta=on_delta, emitted=emitted, on_reset=on_reset).completions

    def generate_tokens_stream_routed(
        self,
        prompts: Sequence[Sequence[int]],
        sampling: SamplingParams,
        *,
        stop_token_ids: Sequence[int] = (),
        affinity: str | None = None,
        group_key: str | None = None,
        fast_lane: bool = False,
        priority: int | None = None,
        on_delta: Callable[[Sequence[int]], None] | None = None,
        emitted: Callable[[], bool] | None = None,
        on_reset: Callable[[], None] | None = None,
    ) -> RoutedCompletions:
        """:meth:`generate_tokens_stream` with the :class:`Route` of the call."""
        prompt_tokens = sum(len(p) for p in prompts)

        def make_call(guarded_delta: Callable[[Sequence[int]], None]) -> Callable[[Any], Any]:
            def _invoke(engine: Any) -> Any:
                if priority is not None and _accepts_kwarg(getattr(engine, "generate_tokens_stream", None), "priority"):
                    return engine.generate_tokens_stream(
                        prompts, sampling, stop_token_ids=stop_token_ids,
                        on_delta=guarded_delta, priority=int(priority))
                return engine.generate_tokens_stream(
                    prompts, sampling, stop_token_ids=stop_token_ids, on_delta=guarded_delta)

            return _invoke

        return self._dispatch(
            None, affinity, group_key=group_key, prompt_tokens=prompt_tokens,
            fast_lane=bool(fast_lane),
            make_stream_call=make_call,
            on_delta=on_delta, emitted=emitted, on_reset=on_reset)

    def score(self, prompt: str, continuation: str) -> list[float]:
        return self._dispatch(lambda engine: engine.score(prompt, continuation), None).completions

    def last_route(self, affinity: str) -> Route | None:
        """The route of the last finished call with this affinity key."""
        with self._cond:
            return self._last_route.get(str(affinity))

    def forget(self, affinity: str) -> None:
        """Drop a finished trajectory's affinity and last route. A call with the key
        still in flight does not write them back when it ends."""
        key = str(affinity)
        with self._cond:
            self._affinity.pop(key, None)
            self._last_route.pop(key, None)
            self._forgotten[key] = self._forgotten.get(key, 0) + 1
            self._forgotten.move_to_end(key)
            while len(self._forgotten) > self._affinity_capacity:
                self._forgotten.popitem(last=False)
            self._wake_all_waiters_locked(key=key)

    def forget_group(self, group_key: str) -> None:
        """Drop a finished prompt group's primary engine binding."""
        key = str(group_key)
        with self._cond:
            self._group_affinity.pop(key, None)

    def _common(self, name: str) -> Any:
        with self._cond:
            engines = [e.engine for e in self._entries.values() if e.state == UP]
        values = {getattr(engine, name)() for engine in engines}
        return values.pop() if len(values) == 1 else None

    def loaded_expert_matrices(self) -> int | None:
        return self._common("loaded_expert_matrices")

    def weight_gib_per_card(self) -> float | None:
        return self._common("weight_gib_per_card")

    def stop(self) -> None:
        """End the health probes and the readmissions (joined), take every engine out
        (calls in flight or waiting end with :class:`PoolStopped`; one the lifecycle
        manager took out stays its), wait for the starts / loads in flight (up to
        ``stop_wait_s`` in all; an engine still in one then is stopped anyway and
        logged: its server may be left paused) and stop every engine (an attached one
        detaches)."""
        if self.on_event is not None and not self._stopping.is_set():
            self.emit_stats(final=True)
        self._stopping.set()
        with self._cond:
            self._cond.notify_all()
            self._wake_all_waiters_locked()
        prober, self._prober = self._prober, None
        with self._cond:
            readmitters, self._readmitters = list(self._readmitters), set()
        for thread in ([prober] if prober is not None else []) + readmitters:
            thread.join(STOP_JOIN_S)
            if thread.is_alive():
                print(f"[engine-pool] {thread.name} did not end within {STOP_JOIN_S:g} s", flush=True)
        with self._cond:
            entries = list(self._entries.items())
            for _, entry in entries:
                if entry.down_by != BY_EXTERNAL:
                    entry.state, entry.down_by, entry.down_reason = DOWN, BY_STOP, "the pool stopped"
                entry.epoch += 1
            self._cond.notify_all()
            self._wake_all_waiters_locked()
        deadline = time.monotonic() + self.stop_wait_s
        for engine_id, entry in entries:
            held = entry.op_lock.acquire(timeout=max(deadline - time.monotonic(), 0.0))
            if not held:
                print(f"[engine-pool] {engine_id}: a start / load still ran after {self.stop_wait_s:g} s; stopped "
                      "anyway (its server may be left paused)", flush=True)
            try:
                self._stop_engine(engine_id, entry.engine)
            finally:
                if held:
                    entry.op_lock.release()

    @staticmethod
    def _stop_engine(engine_id: str, engine: Any) -> None:
        try:
            engine.stop()
        except Exception as error:  # noqa: BLE001 - stop the others
            print(f"[engine-pool] stop of {engine_id} failed: {error}", flush=True)

    # ------------------------------------------------------------------ routing
    def _bind_group_locked(self, group_key: str, engine_id: str) -> None:
        """Under the lock: bind ``group_key`` to ``engine_id`` with bounded LRU eviction."""
        self._group_seq += 1
        self._entries[engine_id].last_group_seq = self._group_seq
        self._group_affinity[group_key] = engine_id
        self._group_affinity.move_to_end(group_key)
        while len(self._group_affinity) > self._affinity_capacity:
            self._group_affinity.popitem(last=False)

    def _overloaded(self, entry: _Entry, candidates: Sequence[tuple[str, _Entry]],
                    prompt_tokens: int = 0, *, fast_lane: bool = False) -> bool:
        """Under the lock: whether ``entry`` crossed a group overflow watermark while
        another healthy candidate engine is available. When ``fast_lane_reserve_slots``
        is positive, normal calls reserve that much headroom ahead of the watermark so
        fast-lane calls can still land on low-concurrency slots."""
        if len(candidates) <= 1:
            return False
        reserve = 0 if fast_lane else self.fast_lane_reserve_slots
        if self.group_overflow_inflight is not None:
            limit = max(1, self.group_overflow_inflight - reserve)
            if entry.inflight >= limit:
                return True
        else:
            min_inflight = min(e.inflight for _, e in candidates)
            slack = max(1, self.group_overflow_slack - reserve)
            if entry.inflight >= max(min_inflight + slack, 1):
                return True
        if self.group_overflow_tokens is not None and entry.inflight_tokens > 0:
            if (entry.inflight_tokens >= self.group_overflow_tokens
                    or entry.inflight_tokens + prompt_tokens > self.group_overflow_tokens):
                return True
        return False

    def _pick(self, affinity: str | None, avoid: set[str], *,
              group_key: str | None = None, prompt_tokens: int = 0,
              fast_lane: bool = False) -> str | None:
        """Under the lock: the engine for the next attempt (None: no engine up)."""
        up = [(eid, e) for eid, e in self._entries.items() if e.state == UP]
        if not up:
            return None
        up_map = dict(up)
        # Tier 1: per-trajectory prefix-cache affinity is always preserved for healthy
        # engines (both normal and fast-lane calls), keeping engine_migrations unchanged.
        if affinity is not None:
            mapped = self._affinity.get(affinity)
            if mapped is not None and mapped not in avoid and mapped in up_map:
                return mapped
        fresh = [(eid, e) for eid, e in up if eid not in avoid] or up
        if self.group_affinity and group_key is not None:
            primary = self._group_affinity.get(group_key)
            primary_up = primary is not None and primary in up_map
            if primary_up and primary not in avoid:
                assert primary is not None
                primary_entry = up_map[primary]
                # When reserve_slots is configured, a new fast-lane trajectory can spill
                # directly to a strictly lighter healthy peer without overwriting primary.
                if fast_lane and self.fast_lane_reserve_slots > 0 and len(fresh) > 1:
                    min_inflight = min(e.inflight for _, e in fresh)
                    if primary_entry.inflight > min_inflight:
                        chosen = min(fresh, key=lambda kv: (kv[1].inflight, kv[1].inflight_tokens, kv[1].order))[0]
                        if chosen != primary:
                            self._stats["group_overflows"] += 1
                            return chosen
                if not self._overloaded(primary_entry, fresh, prompt_tokens, fast_lane=fast_lane):
                    self._group_affinity.move_to_end(group_key)
                    self._stats["group_affinity_hits"] += 1
                    return primary
                # Temporary watermark overflow: spill to a lighter healthy peer without
                # overwriting the group's primary engine binding.
                candidates = [(eid, e) for eid, e in fresh
                              if eid != primary and not self._overloaded(e, fresh, prompt_tokens, fast_lane=fast_lane)]
                if candidates:
                    chosen = min(candidates, key=lambda kv: (kv[1].inflight, kv[1].inflight_tokens, kv[1].order))[0]
                    self._stats["group_overflows"] += 1
                    return chosen
                chosen = min(fresh, key=lambda kv: (kv[1].inflight, kv[1].inflight_tokens, kv[1].order))[0]
                if chosen != primary:
                    self._stats["group_overflows"] += 1
                return chosen
            chosen = min(
                fresh,
                key=lambda kv: (kv[1].inflight, kv[1].inflight_tokens, kv[1].last_group_seq, kv[1].order),
            )[0]
            primary_entry = None if primary is None else self._entries.get(primary)
            if not primary_up and (primary_entry is None or primary_entry.state in (DOWN, DRAINING)):
                self._bind_group_locked(group_key, chosen)
            return chosen
        if not fast_lane and self.fast_lane_reserve_slots > 0 and self.group_overflow_inflight is not None \
                and len(fresh) > 1:
            normal_cap = max(1, self.group_overflow_inflight - self.fast_lane_reserve_slots)
            below_cap = [(eid, e) for eid, e in fresh if e.inflight < normal_cap]
            if below_cap:
                return min(below_cap, key=lambda kv: (kv[1].inflight, kv[1].order))[0]
        return min(fresh, key=lambda kv: (kv[1].inflight, kv[1].order))[0]

    def _register_waiter_locked(self, *, fast_lane: bool, key: str | None) -> _Waiter:
        """Under the lock: enqueue a priority-ordered waiter (fast_lane 0 before normal 1)."""
        self._waiter_seq += 1
        waiter = _Waiter(priority=0 if fast_lane else 1, seq=self._waiter_seq,
                         event=threading.Event(), key=key)
        self._waiters.append(waiter)
        self._waiters.sort(key=lambda w: (w.priority, w.seq))
        return waiter

    def _remove_waiter_locked(self, waiter: _Waiter | None) -> None:
        if waiter is not None:
            try:
                self._waiters.remove(waiter)
            except ValueError:
                pass

    def _wake_next_waiter_locked(self, *, exclude: _Waiter | None = None) -> None:
        """Under the lock: wake the highest-priority unready waiter."""
        if not self._waiters:
            return
        for waiter in self._waiters:
            if waiter is exclude or waiter.ready:
                continue
            if waiter.priority == 0 and any(other.priority > 0 for other in self._waiters):
                self._stats["fast_lane_wait_wakeups"] += 1
            waiter.ready = True
            waiter.event.set()
            return

    def _wake_all_waiters_locked(self, *, key: str | None = None) -> None:
        """Under the lock: wake all waiters (or only waiters matching ``key``)."""
        for waiter in self._waiters:
            if key is None or waiter.key == key:
                waiter.ready = True
                waiter.event.set()

    def _higher_priority_ready_locked(self, waiter: _Waiter | None, fast_lane: bool) -> bool:
        my_priority = 0 if fast_lane else 1
        return any(w is not waiter and w.priority < my_priority and w.ready for w in self._waiters)

    def _pause(self, seconds: float) -> None:
        if self._sleep is not None:
            self._sleep(seconds)
            return
        with self._cond:
            self._cond.wait(seconds)

    def _aborted(self, abort_epoch: int, *, entry: _Entry | None = None,
                 switch_epoch: int | None = None, epoch: int | None = None) -> SamplerEngineError | None:
        """Under the lock: the error of a call begun before an abort or a stop (None:
        neither since). A local drain timeout bumps both ``switch_epoch`` and
        ``epoch`` under ``BY_EXTERNAL`` so the call fails over to a healthy peer
        instead of raising :class:`CallAborted`."""
        if self._stopping.is_set():
            return PoolStopped("engine pool: stopped")
        if (entry is not None and switch_epoch is not None and entry.switch_epoch != switch_epoch
                and not (epoch is not None and entry.epoch != epoch and entry.down_by == BY_EXTERNAL)):
            self._stats["aborted"] += 1
            return CallAborted("engine pool: rolling batch abort_generations ended the call "
                               "(finish_reason abort); nothing of it is returned", rolling=True)
        if self._abort_epoch == abort_epoch:
            return None
        self._stats["aborted"] += 1
        return CallAborted("engine pool: abort_generations ended the call (finish_reason abort); "
                           "nothing of it is returned")

    def _dispatch(
        self,
        call: Callable[[Any], Any] | None,
        affinity: str | None,
        *,
        group_key: str | None = None,
        prompt_tokens: int = 0,
        fast_lane: bool = False,
        make_stream_call: Callable[[Callable[[Sequence[int]], None]], Callable[[Any], Any]] | None = None,
        on_delta: Callable[[Sequence[int]], None] | None = None,
        emitted: Callable[[], bool] | None = None,
        on_reset: Callable[[], None] | None = None,
    ) -> RoutedCompletions:
        held = _HeldCall()
        try:
            return self._route_call(
                call, affinity, held, group_key=group_key, prompt_tokens=prompt_tokens,
                fast_lane=fast_lane,
                make_stream_call=make_stream_call, on_delta=on_delta, emitted=emitted, on_reset=on_reset)
        finally:
            if held.waiting or held.waiter is not None:  # ended while waiting (abort, stop, forgotten)
                with self._cond:
                    self._held.pop(held, None)
                    if held.waiter is not None:
                        self._remove_waiter_locked(held.waiter)
                        held.waiter = None
                        if any(e.state == UP for e in self._entries.values()):
                            self._wake_next_waiter_locked()

    def _route_call(
        self,
        call: Callable[[Any], Any] | None,
        affinity: str | None,
        held: _HeldCall,
        *,
        group_key: str | None = None,
        prompt_tokens: int = 0,
        fast_lane: bool = False,
        make_stream_call: Callable[[Callable[[Sequence[int]], None]], Callable[[Any], Any]] | None = None,
        on_delta: Callable[[Sequence[int]], None] | None = None,
        emitted: Callable[[], bool] | None = None,
        on_reset: Callable[[], None] | None = None,
    ) -> RoutedCompletions:
        key = None if affinity is None else str(affinity)
        gkey = str(group_key) if group_key else None
        tokens = max(0, int(prompt_tokens))
        avoid: set[str] = set()
        affinity_waited: set[str] = set()
        attempts = resends = request_failures = 0
        waited = 0.0  # seconds this call waited for an engine, over all its waits
        waiting_since: float | None = None
        affinity_wait_since: float | None = None
        affinity_wait_engine: str | None = None
        is_stream = make_stream_call is not None
        with self._cond:
            self._stats["calls"] += 1
            if fast_lane:
                self._stats["fast_lane_calls"] += 1
            abort_epoch = self._abort_epoch
            # a forget() of the key while the call runs: its routing is not written back
            forgotten = None if key is None else self._forgotten.get(key)
        while True:
            affinity_sleep: float | None = None
            yield_to_fast = False
            engine_id: str | None = None
            with self._cond:
                aborted = self._aborted(abort_epoch)
                if aborted is not None:
                    raise aborted
                # Rolling affinity wait: a trajectory already bound to a SWITCHING engine may
                # wait up to affinity_wait_s for its engine to come back UP before spilling over.
                mapped = None if key is None else self._affinity.get(key)
                mapped_entry = (None if mapped is None or mapped in avoid or mapped in affinity_waited
                                else self._entries.get(mapped))
                if affinity_wait_since is not None and (mapped != affinity_wait_engine
                                                        or mapped_entry is None
                                                        or mapped_entry.state != SWITCHING):
                    waited += max(self._clock() - affinity_wait_since, 0.0)
                    prev = None if affinity_wait_engine is None else self._entries.get(affinity_wait_engine)
                    if prev is None or prev.state != UP:
                        self._stats["rolling_affinity_overflows"] += 1
                        if affinity_wait_engine is not None:
                            affinity_waited.add(affinity_wait_engine)
                    affinity_wait_since = None
                    affinity_wait_engine = None
                if mapped_entry is not None and mapped_entry.state == SWITCHING:
                    assert mapped is not None
                    wait_cap = self._rolling_affinity_wait_s
                    gone = key is not None and key in self._forgotten
                    if gone:
                        affinity_waited.add(mapped)
                    elif wait_cap <= 0.0:
                        if any(e.state == UP for e in self._entries.values()):
                            self._stats["rolling_affinity_overflows"] += 1
                        affinity_waited.add(mapped)
                    else:
                        now = self._clock()
                        if affinity_wait_since is None:
                            affinity_wait_since = now
                            affinity_wait_engine = mapped
                            self._stats["rolling_affinity_waits"] += 1
                        elapsed = max(now - affinity_wait_since, 0.0)
                        if elapsed >= wait_cap or self.stop_waiting():
                            waited += elapsed
                            affinity_wait_since = None
                            affinity_wait_engine = None
                            affinity_waited.add(mapped)
                            self._stats["rolling_affinity_overflows"] += 1
                        else:
                            step = max(min(self.poll_s, _ROLLING_POLL_S if self._sleep is None else self.poll_s,
                                           wait_cap - elapsed), 0.0)
                            if self._sleep is None:
                                self._cond.wait(step)
                                continue
                            affinity_sleep = step
                if affinity_sleep is None:
                    if held.waiter is not None:
                        held.waiter.ready = False
                        held.waiter.event.clear()
                    if self._sleep is None and self._higher_priority_ready_locked(held.waiter, fast_lane):
                        yield_to_fast = True
                    else:
                        engine_id = self._pick(key, avoid, group_key=gkey, prompt_tokens=tokens,
                                               fast_lane=fast_lane)
                        if engine_id is not None:
                            if held.waiter is not None:
                                self._remove_waiter_locked(held.waiter)
                                held.waiter = None
                                self._wake_next_waiter_locked()
                            entry = self._entries[engine_id]
                            entry.inflight += 1
                            entry.inflight_tokens += tokens
                            if key is not None:
                                entry.keys[key] += 1
                            epoch = entry.epoch
                            switch_epoch = entry.switch_epoch
                            version = (entry.served_version if entry.served_version is not None
                                       else (None if self._current is None else int(self._current[1])))
                            if key is not None and self._forgotten.get(key) == forgotten:
                                self._affinity[key] = engine_id
                                self._affinity.move_to_end(key)
                                while len(self._affinity) > self._affinity_capacity:
                                    self._affinity.popitem(last=False)
                        elif held.waiter is not None and any(e.state == UP for e in self._entries.values()):
                            # This waiter could not use the UP engine (e.g. avoided it); wake the next waiter.
                            self._wake_next_waiter_locked(exclude=held.waiter)
            if affinity_sleep is not None:
                self._sleep(affinity_sleep)
                continue
            if yield_to_fast:
                with self._cond:
                    if held.waiter is None:
                        held.waiter = self._register_waiter_locked(fast_lane=fast_lane, key=key)
                    ev = held.waiter.event
                ev.wait(0.01)
                continue
            if engine_id is None:
                with self._cond:  # forgotten before or while it waits (a key is forgotten for good)
                    gone = key is not None and key in self._forgotten
                if gone:  # its trajectory ended while it waited: no engine, no thread held for it
                    raise CallForgotten(f"engine pool: the call's trajectory ended (affinity {key!r} forgotten) "
                                        "while it waited for an engine")
                now = self._clock()
                if waiting_since is None:
                    waiting_since = now
                    with self._cond:
                        self._stats["waits"] += 1
                        self._held[held], held.waiting = now, True
                given_up = self.stop_waiting()
                if given_up or waited + (now - waiting_since) >= self.wait_limit_s:
                    waited += now - waiting_since
                    with self._cond:
                        self._stats["wait_s"] += now - waiting_since
                        self._stats["wait_max_s"] = max(self._stats["wait_max_s"], waited)
                        self._held.pop(held, None)
                        held.waiting = False
                        if held.waiter is not None:
                            self._remove_waiter_locked(held.waiter)
                            held.waiter = None
                        aborted = self._aborted(abort_epoch)
                    if aborted is not None:
                        raise aborted
                    why = "the pool's owner stops" if given_up else f"wait_limit_s {self.wait_limit_s:g}"
                    raise NoHealthyEngine(f"engine pool: no engine up after waiting {waited:.0f} s "
                                          f"({why}); engines: {self.engine_states()}")
                step = max(min(self.poll_s, self.wait_limit_s - waited - (now - waiting_since)), 0.0)
                if self._sleep is not None:
                    self._sleep(step)
                else:
                    with self._cond:
                        if self._aborted(abort_epoch) is not None or (key is not None and key in self._forgotten):
                            continue
                        if held.waiter is None:
                            held.waiter = self._register_waiter_locked(fast_lane=fast_lane, key=key)
                        if (any(e.state == UP and eid not in avoid for eid, e in self._entries.items())
                                and not self._higher_priority_ready_locked(held.waiter, fast_lane)):
                            continue
                        ev = held.waiter.event
                    ev.wait(step)
                continue
            if waiting_since is not None:
                step = max(self._clock() - waiting_since, 0.0)
                waited += step
                waiting_since = None
                with self._cond:
                    self._stats["wait_s"] += step
                    self._stats["wait_max_s"] = max(self._stats["wait_max_s"], waited)
                    self._held.pop(held, None)
                    held.waiting = False
            attempt_lock = threading.Lock()
            attempt_closed = False
            attempt_emitted = False

            def guarded_delta(chunk: Sequence[int]) -> None:
                nonlocal attempt_emitted
                with attempt_lock:
                    if attempt_closed:
                        return
                    if on_delta is not None:
                        on_delta(chunk)
                    if emitted is None or emitted():
                        attempt_emitted = True

            def freeze_emitted() -> bool:
                nonlocal attempt_closed
                with attempt_lock:
                    attempt_closed = True
                    return attempt_emitted or (emitted is not None and bool(emitted()))

            attempt_call = make_stream_call(guarded_delta) if make_stream_call is not None else call
            assert attempt_call is not None
            try:
                attempt = self._run(entry, epoch, abort_epoch, switch_epoch, attempt_call, prompt_tokens=tokens)
            finally:
                if key is not None:
                    with self._cond:
                        entry.keys[key] -= 1
                        if entry.keys[key] <= 0:
                            del entry.keys[key]
            was_emitted = freeze_emitted() if is_stream else False
            attempts += 1
            with self._cond:
                aborted = self._aborted(abort_epoch, entry=entry, switch_epoch=switch_epoch, epoch=epoch)
            if aborted is not None:
                if was_emitted:
                    raise StreamAbortedAfterEmit(
                        f"engine pool: {aborted} after first delta was emitted to client", cause=aborted
                    ) from aborted
                raise aborted from attempt.error
            if attempt.done and attempt.error is None:
                with self._cond:
                    # a migration: another engine than the one that last served the key (a
                    # pick that failed or was aborted served nothing and does not count)
                    last = None if key is None else self._last_route.get(key)
                    migrated = last is not None and last.engine_id != engine_id
                    if last is not None:
                        self._stats["migrations" if migrated else "affinity_hits"] += 1
                    route = Route(engine_id=engine_id, identity=entry.engine.identity, version=version,
                                  attempts=attempts, migrated=migrated, waited_s=round(waited, 3))
                    if key is not None and self._forgotten.get(key) == forgotten:
                        self._last_route[key] = route
                        self._last_route.move_to_end(key)
                        while len(self._last_route) > self._affinity_capacity:
                            self._last_route.popitem(last=False)
                return RoutedCompletions(completions=attempt.value, route=route)
            if attempt.done and isinstance(attempt.error, StreamAbortedAfterEmit):
                raise attempt.error
            if attempt.done and not isinstance(attempt.error, EngineUnavailable):
                assert attempt.error is not None
                if was_emitted:
                    raise StreamAbortedAfterEmit(
                        f"engine pool: streaming call failed after first delta was emitted: {attempt.error}",
                        cause=attempt.error,
                    ) from attempt.error
                self._raise_unless_aborted(abort_epoch, attempt.error, entry=entry,
                                           switch_epoch=switch_epoch, epoch=epoch)
            avoid.add(engine_id)
            if attempt.done:
                error: BaseException = attempt.error  # type: ignore[assignment]
                if self._engine_at_fault(engine_id, entry, epoch, error, key):
                    if was_emitted:
                        raise StreamAbortedAfterEmit(
                            f"engine pool: engine {engine_id} failed after first delta was emitted to client: {error}",
                            cause=error,
                        ) from error
                    last = error
                else:  # the engine is healthy: this request failed, not the engine
                    if was_emitted:
                        with self._cond:
                            self._stats["request_failures"] += 1
                            self._stats["post_dispatch_failures"] += 1
                        raise StreamAbortedAfterEmit(
                            f"engine pool: streaming request failed after first delta was emitted to client: {error}",
                            cause=error,
                        ) from error
                    if not getattr(error, "non_delivery", False):
                        with self._cond:
                            self._stats["request_failures"] += 1
                            self._stats["post_dispatch_failures"] += 1
                        self._raise_unless_aborted(abort_epoch, error, entry=entry,
                                                   switch_epoch=switch_epoch, epoch=epoch)
                    request_failures += 1
                    with self._cond:
                        self._stats["request_failures"] += 1
                    if request_failures > self.request_retries:
                        self._raise_unless_aborted(abort_epoch, error, entry=entry,
                                                   switch_epoch=switch_epoch, epoch=epoch)
                    if is_stream and on_reset is not None:
                        on_reset()
                    continue
            else:
                last = EngineUnavailable(f"engine {engine_id} was taken out while the call ran")
                if was_emitted:
                    raise StreamAbortedAfterEmit(
                        f"engine pool: {last} after first delta was emitted to client", cause=last
                    ) from last
            resends += 1
            if resends > self.max_resends:
                self._raise_unless_aborted(abort_epoch, EngineUnavailable(
                    f"engine pool: the call failed on {attempts} attempts (max_resends {self.max_resends}); "
                    f"last: {last}"), cause=last, entry=entry, switch_epoch=switch_epoch, epoch=epoch)
            with self._cond:
                self._stats["resends"] += 1
            if is_stream and on_reset is not None:
                on_reset()

    def _raise_unless_aborted(self, abort_epoch: int, error: BaseException, *,
                              cause: BaseException | None = None, entry: _Entry | None = None,
                              switch_epoch: int | None = None, epoch: int | None = None) -> None:
        """Raise ``error`` (from ``cause``), or :class:`CallAborted` / :class:`PoolStopped`
        when the pool aborted / stopped meanwhile (e.g. during the health check)."""
        with self._cond:
            aborted = self._aborted(abort_epoch, entry=entry, switch_epoch=switch_epoch, epoch=epoch)
        if aborted is not None:
            raise aborted from error
        if cause is not None:
            raise error from cause
        raise error

    def _engine_at_fault(self, engine_id: str, entry: _Entry, epoch: int, error: BaseException,
                         key: str | None = None) -> bool:
        """After a call failed with ``error`` (EngineUnavailable): whether the engine is
        at fault. An engine taken out meanwhile is; else one health check decides:
        healthy -> the request's fault (nothing changes); unhealthy -> taken out at
        once without any answer (status 0), else one more failure towards
        ``health_failures``. A take-out here counts the call (affinity ``key``) among
        the voided ones."""
        with self._cond:
            if entry.epoch != epoch or self._entries.get(engine_id) is not entry:
                return True
        if entry.busy():
            return True  # a start / load runs on it: send the call elsewhere, take nothing out
        if self._health_ok(entry.engine) and entry.engine.served_version() is not None:
            return False
        if getattr(error, "status", 0) == 0 or entry.engine.served_version() is None:
            self._down(engine_id, BY_CALL, f"no answer and a failed health check: {error}", entry=entry, call=key)
            return True
        with self._cond:
            entry.failures += 1
            out = entry.failures >= self.health_failures
        if out:
            self._down(engine_id, BY_CALL, f"{entry.failures} failed health checks in a row (last call: {error})",
                       entry=entry, call=key)
        return True

    def _run(self, entry: _Entry, epoch: int, abort_epoch: int, switch_epoch: int,
             call: Callable[[Any], Any], *, prompt_tokens: int = 0) -> _Attempt:
        """One attempt; returns when it finished, its engine was taken out or the
        pool aborted (then ``done`` is False and its answer, whenever it comes, is
        dropped)."""
        attempt = _Attempt()
        with self._cond:
            entry.workers += 1

        def work() -> None:
            try:
                value = call(entry.engine)
            except BaseException as error:  # noqa: BLE001 - handed to the caller
                with self._cond:
                    attempt.error, attempt.done = error, True
                    entry.workers -= 1
                    self._cond.notify_all()
                return
            with self._cond:
                attempt.value, attempt.done = value, True
                entry.workers -= 1
                self._cond.notify_all()

        if self._threaded:
            threading.Thread(target=work, daemon=True, name="engine-pool-call").start()
        else:
            work()
        with self._cond:
            self._cond.wait_for(lambda: attempt.done or entry.epoch != epoch
                                or entry.switch_epoch != switch_epoch
                                or self._abort_epoch != abort_epoch
                                or self._stopping.is_set())
            entry.inflight -= 1
            entry.inflight_tokens = max(0, entry.inflight_tokens - prompt_tokens)
            if entry.inflight == 0 or entry.state != UP:
                self._cond.notify_all()
            if not attempt.done:
                return _Attempt()  # a snapshot: the answer that may still come is not looked at
            error = attempt.error
            if entry.epoch != epoch and error is not None and not isinstance(error, EngineUnavailable):
                error = EngineUnavailable(f"engine taken out while the call ran: {error}")
            return _Attempt(done=True, value=attempt.value, error=error)
