"""Several inference engines behind one :class:`~.sampler_engine.TokenSamplerEngine`
(the session host of an agentic sampler and its remote engines).

The records proxy sends every turn's whole token stream as the prompt, so a
generation can be served by any engine that serves the same weights. The pool
routes each call, takes engines out of the routing when they fail and sends the
same call again elsewhere:

* affinity: ``generate_tokens(..., affinity=<trajectory id>)`` stays on the engine
  that served the trajectory last (its prefix cache holds the trajectory); without
  an affinity, or when that engine is out, the call goes to the engine with the
  fewest calls in flight, and a trajectory that changes engine counts as a
  migration;
* a failed call: when a call gets no answer, a timeout or an HTTP 5xx
  (:class:`~.sampler_engine.EngineUnavailable`), the pool checks the engine's health
  at once. A healthy engine means the request failed, not the engine: nothing is
  taken out and the call goes to another engine up to ``request_retries`` times,
  then its error is raised (one request that a server keeps failing cannot take
  the whole pool down). An engine that also fails the health check is at fault:
  without any answer it is taken out at once, after an HTTP 5xx it counts one
  failure, and the call is sent again elsewhere (up to ``max_resends`` times). A
  request the engine refuses (4xx, a malformed answer: a plain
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
  serves (a load that comes meanwhile is applied before it is put back). An engine
  taken out by :meth:`mark_down` comes back only through :meth:`mark_up` or
  :meth:`add`;
* no engine up: the call waits for one and raises :class:`NoHealthyEngine` after
  ``wait_limit_s`` (default 900 s: one node replacement, measured at 9-12 minutes)
  of waiting in that call.

Each finished call says which engine served it (:class:`Route`: engine id, its
:class:`~.sampler_engine.EngineIdentity`, the policy version it served):
:meth:`EnginePool.generate_tokens_routed` returns it with the completions and
:meth:`EnginePool.last_route` keeps the last one per affinity key. Counters
(:meth:`EnginePool.stats`): affinity hits, migrations, resends, request failures,
waits and wait seconds, engines taken out / back. Events are the caller's.

For the ``turn`` weight switch the pool says whether every engine reloads in place
(``reloads_in_place``) and fans ``abort_generations()`` out to its engines (None
when none can abort). Every call in flight or waiting for an engine when the pool
aborts ends with :class:`CallAborted`, whatever its engine answers: the caller that
aborted sends it again; the pool does not.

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

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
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
    returns_routed_experts,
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
STOP_JOIN_S = 60.0

UP = "up"
DOWN = "down"
# why an engine is down; all but "external" come back through the health probes
BY_CALL, BY_HEALTH, BY_LOAD, BY_EXTERNAL = "call", "health", "load", "external"
AUTO_READMIT = (BY_CALL, BY_HEALTH, BY_LOAD)


class NoHealthyEngine(SamplerEngineError):
    """No engine of the pool came up within the wait limit (an infra failure of
    the call, not of the request)."""


class CallAborted(SamplerEngineError):
    """The pool's ``abort_generations`` ended the call while it ran or waited for
    an engine; nothing of it is returned and the pool does not send it again."""


@dataclass(frozen=True)
class Route:
    """Which engine served one call: ``engine_id``, its ``identity``, the policy
    ``version`` it served when the call was sent, ``attempts`` (1: no resend),
    whether the trajectory moved to another engine for this call (``migrated``) and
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
    down_by: str | None = None
    down_reason: str | None = None
    failures: int = 0  # consecutive failed health checks
    inflight: int = 0
    epoch: int = 0  # moves on every take-out: an attempt sent before it is void
    readmitting: bool = False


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


class EnginePool:
    """The pool (module doc). ``engines``: ``{engine_id: engine}`` (or pairs), at
    least one. ``sleep(seconds)`` / ``clock()`` drive the waits for an engine (tests
    inject both; default: a wait that ends early when an engine comes up, and
    ``time.monotonic``). ``probe_interval_s`` None: no background probe thread (call
    :meth:`probe` yourself). ``threaded=False`` runs each attempt on the calling
    thread (tests): an engine taken out while an attempt runs then does not cut it
    short."""

    def __init__(self, engines: Mapping[str, Any] | Iterable[tuple[str, Any]], *,
                 wait_limit_s: float = DEFAULT_WAIT_LIMIT_S, poll_s: float = DEFAULT_POLL_S,
                 probe_interval_s: float | None = DEFAULT_PROBE_INTERVAL_S,
                 health_failures: int = DEFAULT_HEALTH_FAILURES, max_resends: int = DEFAULT_MAX_RESENDS,
                 request_retries: int = DEFAULT_REQUEST_RETRIES,
                 affinity_capacity: int = DEFAULT_AFFINITY_CAPACITY,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] | None = None,
                 threaded: bool = True) -> None:
        pairs = list(engines.items() if isinstance(engines, Mapping) else engines)
        if not pairs:
            raise SamplerEngineError("engine pool: at least one engine")
        if (int(health_failures) < 1 or int(max_resends) < 0 or int(request_retries) < 0
                or float(wait_limit_s) < 0 or float(poll_s) <= 0
                or (probe_interval_s is not None and float(probe_interval_s) <= 0)):
            raise SamplerEngineError("engine pool: health_failures >= 1, max_resends >= 0, request_retries >= 0, "
                                     "wait_limit_s >= 0, poll_s > 0 and probe_interval_s > 0 or None")
        self.wait_limit_s = float(wait_limit_s)
        self.poll_s = float(poll_s)
        self.probe_interval_s = None if probe_interval_s is None else float(probe_interval_s)
        self.health_failures = int(health_failures)
        self.max_resends = int(max_resends)
        self.request_retries = int(request_retries)
        self._clock = clock
        self._sleep = sleep
        self._threaded = threaded
        self._cond = threading.Condition(threading.Lock())
        self._entries: dict[str, _Entry] = {}
        self._order = 0
        self._caps: dict[str, Any] | None = None
        self._affinity: OrderedDict[str, str] = OrderedDict()
        self._affinity_capacity = max(1, int(affinity_capacity))
        self._last_route: OrderedDict[str, Route] = OrderedDict()
        # the release the pool serves, as start / load got it (opaque: a path or a release object)
        self._current: tuple[Any, int] | None = None
        self._generation = 0  # moves on every start / load: a start begun before it is stale
        self._abort_epoch = 0  # moves on every abort_generations
        self._prober: threading.Thread | None = None
        self._stopping = threading.Event()
        self._stats = {"calls": 0, "affinity_hits": 0, "migrations": 0, "resends": 0, "request_failures": 0,
                       "aborted": 0, "waits": 0, "wait_s": 0.0, "marked_down": 0, "readmitted": 0}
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

    def _insert(self, engine_id: str, engine: Any) -> None:
        """Under the lock: admit an engine up (a replacement voids the old one's attempts)."""
        old = self._entries.get(engine_id)
        if old is not None:
            old.epoch += 1
            old.state = DOWN
        self._order += 1
        self._entries[engine_id] = _Entry(engine=engine, order=self._order)
        self._cond.notify_all()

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
                    self._insert(engine_id, engine)
                    return report
            report = engine.start(*target)
            with self._cond:
                if self._generation == generation:
                    self._insert(engine_id, engine)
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
            if entry.state != UP:
                entry.state, entry.down_by, entry.down_reason, entry.failures = UP, None, None, 0
                self._cond.notify_all()

    def _down(self, engine_id: str, by: str, reason: str, *, entry: _Entry | None = None) -> None:
        with self._cond:
            current = self._entries.get(engine_id)
            if current is None or (entry is not None and current is not entry):
                return
            if current.state == DOWN and not (by == BY_EXTERNAL and current.down_by != BY_EXTERNAL):
                return
            if current.state == UP:
                self._stats["marked_down"] += 1
            current.state, current.down_by, current.down_reason = DOWN, by, str(reason)[:300]
            current.epoch += 1
            self._cond.notify_all()
        print(f"[engine-pool] {engine_id} down ({by}): {str(reason)[:300]}", flush=True)

    def engine_states(self) -> dict[str, dict[str, Any]]:
        with self._cond:
            return {eid: {"state": e.state, "down_by": e.down_by, "down_reason": e.down_reason,
                          "inflight": e.inflight, "failures": e.failures}
                    for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)}

    def stats(self) -> dict[str, Any]:
        with self._cond:
            out = dict(self._stats)
            out["wait_s"] = round(out["wait_s"], 3)
            out["engines_up"] = sum(1 for e in self._entries.values() if e.state == UP)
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
            elif entry.down_by in AUTO_READMIT:
                if background and self._threaded:
                    if not entry.readmitting:
                        threading.Thread(target=self._readmit, args=(engine_id, entry), daemon=True,
                                         name=f"engine-pool-readmit-{engine_id}").start()
                else:
                    self._readmit(engine_id, entry)
        with self._cond:
            return {eid: e.state for eid, e in self._entries.items()}

    def _readmit(self, engine_id: str, entry: _Entry) -> None:
        with self._cond:
            if entry.readmitting or entry.state == UP or self._entries.get(engine_id) is not entry:
                return
            entry.readmitting = True
        try:
            if not self._health_ok(entry.engine):
                return
            while True:
                with self._cond:
                    target, generation = self._current, self._generation
                if target is not None:
                    try:
                        entry.engine.start(*target)
                    except Exception as error:  # noqa: BLE001 - it stays down; the next probe tries again
                        print(f"[engine-pool] {engine_id} answers again but did not attach: {error}"[:400],
                              flush=True)
                        return
                with self._cond:
                    if self._entries.get(engine_id) is not entry or entry.state != DOWN \
                            or entry.down_by not in AUTO_READMIT:
                        return
                    if self._generation != generation:
                        continue  # a load came while it attached: serve that release first
                    entry.state, entry.down_by, entry.down_reason, entry.failures = UP, None, None, 0
                    self._stats["readmitted"] += 1
                    self._cond.notify_all()
                    break
            print(f"[engine-pool] {engine_id} back up", flush=True)
        finally:
            with self._cond:
                entry.readmitting = False
                self._cond.notify_all()

    def _probe_loop(self) -> None:
        assert self.probe_interval_s is not None
        while not self._stopping.wait(self.probe_interval_s):
            try:
                self.probe(background=True)
            except Exception as error:  # noqa: BLE001 - the probes go on
                print(f"[engine-pool] health probe failed: {error}"[:400], flush=True)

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

    def _abort_generations(self) -> dict[str, str]:
        """End every call in flight or waiting for an engine with :class:`CallAborted`
        (the caller sends it again; the pool does not) and call
        ``abort_generations()`` on every engine up that has it, so the servers stop
        computing them. Returns ``{engine_id: "aborted" | "skipped" | "failed: ..."}``.
        An engine whose abort fails is only logged: the calls end either way and
        nothing is taken out on an abort."""
        with self._cond:
            self._abort_epoch += 1
            self._cond.notify_all()
            targets = [(eid, e) for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)
                       if e.state == UP]
        out: dict[str, str] = {}

        def run(engine_id: str, entry: _Entry) -> None:
            abort = getattr(entry.engine, "abort_generations", None)
            if not callable(abort):
                out[engine_id] = "skipped"
                return
            try:
                abort()
            except Exception as error:  # noqa: BLE001 - one engine never fails the whole abort
                out[engine_id] = f"failed: {type(error).__name__}: {error}"[:300]
                print(f"[engine-pool] abort on {engine_id} failed: {error}"[:400], flush=True)
                return
            out[engine_id] = "aborted"

        self._each(targets, run, "abort")
        return {eid: out[eid] for eid, _ in targets}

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
            self._current, self._generation = (release, int(version)), self._generation + 1
            targets = sorted(self._entries.items(), key=lambda kv: kv[1].order)
        report = self._fan_out("start", release, int(version), targets)
        if self.probe_interval_s is not None and self._prober is None:
            self._stopping.clear()
            self._prober = threading.Thread(target=self._probe_loop, daemon=True, name="engine-pool-probe")
            self._prober.start()
        return report

    def load(self, release: Any, version: int) -> LoadReport:
        """Load the release on every engine up; an engine that fails is taken out
        (it comes back on the current release through the probes). An engine being
        brought back meanwhile attaches to this release before it is put back: with
        no engine up but one coming back, the load waits for it (up to
        ``wait_limit_s``). Raises when no engine serves the release."""
        with self._cond:
            self._current, self._generation = (release, int(version)), self._generation + 1
            generation = self._generation
            targets = [(eid, e) for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)
                       if e.state == UP]
        try:
            return self._fan_out("load", release, int(version), targets)
        except SamplerEngineError as error:
            began = self._clock()
            while True:
                with self._cond:
                    up = [eid for eid, e in self._entries.items() if e.state == UP]
                    coming = any(e.readmitting for e in self._entries.values())
                    newer = self._generation != generation
                if up and not newer:
                    return LoadReport(reload_mode=RELOAD_IN_PLACE, pause_s=self._clock() - began,
                                      detail={"engines": {eid: {"attached_on_return": True} for eid in up},
                                              "loaded_up": str(error)[:300]})
                waited = self._clock() - began
                if not coming or newer or waited >= self.wait_limit_s:
                    raise
                self._pause(max(min(self.poll_s, self.wait_limit_s - waited), 0.0))

    def _fan_out(self, op: str, release: Any, version: int, targets: list[tuple[str, _Entry]]) -> LoadReport:
        began = self._clock()
        results: dict[str, Any] = {}

        def run(engine_id: str, entry: _Entry) -> None:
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
                if op == "start":
                    with self._cond:
                        if self._entries.get(engine_id) is entry and entry.down_by != BY_EXTERNAL:
                            entry.state, entry.down_by, entry.down_reason, entry.failures = UP, None, None, 0
            else:
                detail[engine_id] = {"error": f"{type(result).__name__}: {result}"[:300]}
                self._down(engine_id, BY_LOAD, f"{op} of v{version} failed: {result}", entry=entry)
        if not reports:
            raise SamplerEngineError(f"engine pool: no engine served the {op} of v{version}: {detail}")
        mode = RELOAD_IN_PLACE if all(r.reload_mode == RELOAD_IN_PLACE for r in reports) else RELOAD_RESTART
        return LoadReport(reload_mode=mode, pause_s=max(r.pause_s for r in reports),
                          detail={"engines": detail, "pool_s": round(self._clock() - began, 3)})

    def served_version(self) -> int | None:
        """The version the engines up serve; the lowest when they differ (an engine
        that failed a load is taken out, so they differ only while a load runs), None
        when no engine up serves one."""
        with self._cond:
            engines = [e.engine for e in self._entries.values() if e.state == UP]
        versions = [v for v in (engine.served_version() for engine in engines) if v is not None]
        return min(versions) if versions else None

    def generate(self, prompts: Sequence[str], sampling: SamplingParams) -> list[list[Completion]]:
        return self._dispatch(lambda engine: engine.generate(prompts, sampling), None).completions

    def generate_tokens(self, prompts: Sequence[Sequence[int]], sampling: SamplingParams, *,
                        stop_token_ids: Sequence[int] = (), affinity: str | None = None) -> list[list[Completion]]:
        """``TokenSamplerEngine.generate_tokens`` on one engine of the pool (module
        doc); ``affinity``: the trajectory id the call belongs to."""
        return self.generate_tokens_routed(prompts, sampling, stop_token_ids=stop_token_ids,
                                           affinity=affinity).completions

    def generate_tokens_routed(self, prompts: Sequence[Sequence[int]], sampling: SamplingParams, *,
                               stop_token_ids: Sequence[int] = (),
                               affinity: str | None = None) -> RoutedCompletions:
        """:meth:`generate_tokens` with the :class:`Route` of the call."""
        def call(engine: Any) -> Any:
            return engine.generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

        return self._dispatch(call, affinity)

    def score(self, prompt: str, continuation: str) -> list[float]:
        return self._dispatch(lambda engine: engine.score(prompt, continuation), None).completions

    def last_route(self, affinity: str) -> Route | None:
        """The route of the last finished call with this affinity key."""
        with self._cond:
            return self._last_route.get(str(affinity))

    def forget(self, affinity: str) -> None:
        """Drop a finished trajectory's affinity and last route."""
        with self._cond:
            self._affinity.pop(str(affinity), None)
            self._last_route.pop(str(affinity), None)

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
        """End the health probes (joined) and stop every engine (an attached one detaches)."""
        self._stopping.set()
        prober, self._prober = self._prober, None
        if prober is not None:
            prober.join(STOP_JOIN_S)
            if prober.is_alive():
                print(f"[engine-pool] the health probe thread did not end within {STOP_JOIN_S:g} s", flush=True)
        with self._cond:
            engines = [(eid, e.engine) for eid, e in self._entries.items()]
        for engine_id, engine in engines:
            try:
                engine.stop()
            except Exception as error:  # noqa: BLE001 - stop the others
                print(f"[engine-pool] stop of {engine_id} failed: {error}", flush=True)

    # ------------------------------------------------------------------ routing
    def _pick(self, affinity: str | None, avoid: set[str]) -> str | None:
        """Under the lock: the engine for the next attempt (None: no engine up)."""
        up = [(eid, e) for eid, e in self._entries.items() if e.state == UP]
        if not up:
            return None
        if affinity is not None:
            mapped = self._affinity.get(affinity)
            if mapped is not None and mapped not in avoid and any(eid == mapped for eid, _ in up):
                return mapped
        fresh = [(eid, e) for eid, e in up if eid not in avoid] or up
        return min(fresh, key=lambda kv: (kv[1].inflight, kv[1].order))[0]

    def _pause(self, seconds: float) -> None:
        if self._sleep is not None:
            self._sleep(seconds)
            return
        with self._cond:
            self._cond.wait(seconds)

    def _aborted(self, abort_epoch: int) -> CallAborted | None:
        """Under the lock: the error of a call begun before an abort (None: no abort since)."""
        if self._abort_epoch == abort_epoch:
            return None
        self._stats["aborted"] += 1
        return CallAborted("engine pool: abort_generations ended the call (finish_reason abort); "
                           "nothing of it is returned")

    def _dispatch(self, call: Callable[[Any], Any], affinity: str | None) -> RoutedCompletions:
        key = None if affinity is None else str(affinity)
        avoid: set[str] = set()
        attempts = resends = request_failures = 0
        migrated = False
        waited = 0.0  # seconds this call waited for an engine, over all its waits
        waiting_since: float | None = None
        with self._cond:
            self._stats["calls"] += 1
            abort_epoch = self._abort_epoch
        while True:
            with self._cond:
                aborted = self._aborted(abort_epoch)
                if aborted is not None:
                    raise aborted
                engine_id = self._pick(key, avoid)
                if engine_id is not None:
                    entry = self._entries[engine_id]
                    entry.inflight += 1
                    epoch = entry.epoch
                    if key is not None:
                        previous = self._affinity.get(key)
                        if previous == engine_id:
                            self._stats["affinity_hits"] += 1
                        elif previous is not None:
                            self._stats["migrations"] += 1
                            migrated = True
                        self._affinity[key] = engine_id
                        self._affinity.move_to_end(key)
                        while len(self._affinity) > self._affinity_capacity:
                            self._affinity.popitem(last=False)
            if engine_id is None:
                now = self._clock()
                if waiting_since is None:
                    waiting_since = now
                    with self._cond:
                        self._stats["waits"] += 1
                if waited + (now - waiting_since) >= self.wait_limit_s:
                    waited += now - waiting_since
                    with self._cond:
                        self._stats["wait_s"] += now - waiting_since
                    raise NoHealthyEngine(f"engine pool: no engine up after waiting {waited:.0f} s "
                                          f"(wait_limit_s {self.wait_limit_s:g}); engines: {self.engine_states()}")
                self._pause(max(min(self.poll_s, self.wait_limit_s - waited - (now - waiting_since)), 0.0))
                continue
            if waiting_since is not None:
                step = max(self._clock() - waiting_since, 0.0)
                waited += step
                waiting_since = None
                with self._cond:
                    self._stats["wait_s"] += step
            version = entry.engine.served_version()
            attempt = self._run(entry, epoch, abort_epoch, call)
            attempts += 1
            with self._cond:
                aborted = self._aborted(abort_epoch)
            if aborted is not None:
                raise aborted from attempt.error
            if attempt.done and attempt.error is None:
                route = Route(engine_id=engine_id, identity=entry.engine.identity, version=version,
                              attempts=attempts, migrated=migrated, waited_s=round(waited, 3))
                if key is not None:
                    with self._cond:
                        self._last_route[key] = route
                        self._last_route.move_to_end(key)
                        while len(self._last_route) > self._affinity_capacity:
                            self._last_route.popitem(last=False)
                return RoutedCompletions(completions=attempt.value, route=route)
            if attempt.done and not isinstance(attempt.error, EngineUnavailable):
                assert attempt.error is not None
                raise attempt.error  # the request, not the engine: any engine would refuse it
            avoid.add(engine_id)
            if attempt.done:
                error: BaseException = attempt.error  # type: ignore[assignment]
                if self._engine_at_fault(engine_id, entry, epoch, error):
                    last = error
                else:  # the engine is healthy: this request failed, not the engine
                    request_failures += 1
                    with self._cond:
                        self._stats["request_failures"] += 1
                    if request_failures > self.request_retries:
                        raise error
                    continue
            else:
                last = EngineUnavailable(f"engine {engine_id} was taken out while the call ran")
            resends += 1
            if resends > self.max_resends:
                raise EngineUnavailable(f"engine pool: the call failed on {attempts} attempts "
                                        f"(max_resends {self.max_resends}); last: {last}") from last
            with self._cond:
                self._stats["resends"] += 1

    def _engine_at_fault(self, engine_id: str, entry: _Entry, epoch: int, error: BaseException) -> bool:
        """After a call failed with ``error`` (EngineUnavailable): whether the engine is
        at fault. An engine taken out meanwhile is; else one health check decides:
        healthy -> the request's fault (nothing changes); unhealthy -> taken out at
        once without any answer (status 0), else one more failure towards
        ``health_failures``."""
        with self._cond:
            if entry.epoch != epoch or self._entries.get(engine_id) is not entry:
                return True
        if self._health_ok(entry.engine) and entry.engine.served_version() is not None:
            return False
        if getattr(error, "status", 0) == 0 or entry.engine.served_version() is None:
            self._down(engine_id, BY_CALL, f"no answer and a failed health check: {error}", entry=entry)
            return True
        with self._cond:
            entry.failures += 1
            out = entry.failures >= self.health_failures
        if out:
            self._down(engine_id, BY_CALL, f"{entry.failures} failed health checks in a row (last call: {error})",
                       entry=entry)
        return True

    def _run(self, entry: _Entry, epoch: int, abort_epoch: int, call: Callable[[Any], Any]) -> _Attempt:
        """One attempt; returns when it finished, its engine was taken out or the
        pool aborted (then ``done`` is False and its answer, whenever it comes, is
        dropped)."""
        attempt = _Attempt()

        def work() -> None:
            try:
                value = call(entry.engine)
            except BaseException as error:  # noqa: BLE001 - handed to the caller
                with self._cond:
                    attempt.error, attempt.done = error, True
                    self._cond.notify_all()
                return
            with self._cond:
                attempt.value, attempt.done = value, True
                self._cond.notify_all()

        if self._threaded:
            threading.Thread(target=work, daemon=True, name="engine-pool-call").start()
        else:
            work()
        with self._cond:
            self._cond.wait_for(lambda: attempt.done or entry.epoch != epoch or self._abort_epoch != abort_epoch)
            entry.inflight -= 1
            if not attempt.done:
                return _Attempt()  # a snapshot: the answer that may still come is not looked at
            error = attempt.error
            if entry.epoch != epoch and error is not None and not isinstance(error, EngineUnavailable):
                error = EngineUnavailable(f"engine taken out while the call ran: {error}")
            return _Attempt(done=True, value=attempt.value, error=error)
