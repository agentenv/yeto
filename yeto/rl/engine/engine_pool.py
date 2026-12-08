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
* taking an engine out ("down"): its HTTP connection failed (no answer, a
  timeout: :class:`~.sampler_engine.EngineUnavailable` with status 0), it failed
  ``health_failures`` health probes or calls (HTTP 5xx) in a row, a load or start
  on it failed, or :meth:`EnginePool.mark_down` was called (the node's lifecycle
  manager reports a reclaim / replacement);
* resend: a call in flight on an engine that fails (no answer, 5xx) or is taken
  out while it runs is dropped as a whole, never returned in part, and the same
  prompt goes to another engine (or, when no other is up, to the same one again),
  up to ``max_resends`` times. A request the engine refuses (4xx, a malformed
  answer: a plain :class:`~.sampler_engine.SamplerEngineError`) is raised as is:
  any engine would refuse it;
* no engine up: the call waits (polling every ``poll_s``; :meth:`probe` brings
  back engines that went down on their own once they answer their health check
  again, attaching them to the current release), and raises
  :class:`NoHealthyEngine` after ``wait_limit_s`` (default 900 s: one node
  replacement, measured at 9-12 minutes) of waiting in that call.
  An engine taken out by :meth:`mark_down` comes back only through
  :meth:`mark_up` or :meth:`add` (a replacement under the same or a new id).

Each finished call says which engine served it (:class:`Route`: engine id, its
:class:`~.sampler_engine.EngineIdentity`, the policy version it served):
:meth:`EnginePool.generate_tokens_routed` returns it with the completions and
:meth:`EnginePool.last_route` keeps the last one per affinity key. Counters
(:meth:`EnginePool.stats`): affinity hits, migrations, resends, waits and wait
seconds, engines taken out. Events are the caller's.

For the ``turn`` weight switch the pool says whether every engine reloads in place
(``reloads_in_place``) and fans ``abort_generations()`` out to its engines (None
when none can abort).

Every engine must have the same identity, ``max_model_len`` and capabilities
(R3, top-K, fp32 head): the samples of one pool are one source. Thread safe: the
records proxy calls ``generate_tokens`` from many threads at once. Each attempt
runs on its own daemon thread so that a call on an engine taken out returns at
once (the abandoned HTTP request ends on the engine's own timeout and its answer
is dropped).
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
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
DEFAULT_HEALTH_FAILURES = 3
DEFAULT_MAX_RESENDS = 8
DEFAULT_AFFINITY_CAPACITY = 100_000

UP = "up"
DOWN = "down"
# why an engine is down; only the first three come back through probe()
BY_CALL, BY_HEALTH, BY_LOAD, BY_EXTERNAL = "call", "health", "load", "external"
AUTO_READMIT = (BY_CALL, BY_HEALTH, BY_LOAD)


class NoHealthyEngine(SamplerEngineError):
    """No engine of the pool came up within the wait limit (an infra failure of
    the call, not of the request)."""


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
    failures: int = 0  # consecutive failed health probes / 5xx calls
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


def _capabilities(engine: Any) -> dict[str, Any]:
    return {"identity": engine.identity, "max_model_len": int(engine.max_model_len),
            "returns_routed_experts": returns_routed_experts(engine), "top_logprobs_num": top_logprobs_num(engine),
            "fp32_lm_head": getattr(engine, "fp32_lm_head", False) is True,
            "updates_during_generation": updates_during_generation(engine)}


class EnginePool:
    """The pool (module doc). ``engines``: ``{engine_id: engine}`` (or pairs), at
    least one. ``sleep(seconds)`` / ``clock()`` drive the wait for an engine (tests
    inject both; default: a wait that ends early when an engine comes up, and
    ``time.monotonic``). ``threaded=False`` runs each attempt on the calling thread
    (tests): an engine taken out while an attempt runs then does not cut it short."""

    def __init__(self, engines: Mapping[str, Any] | Iterable[tuple[str, Any]], *,
                 wait_limit_s: float = DEFAULT_WAIT_LIMIT_S, poll_s: float = DEFAULT_POLL_S,
                 health_failures: int = DEFAULT_HEALTH_FAILURES, max_resends: int = DEFAULT_MAX_RESENDS,
                 affinity_capacity: int = DEFAULT_AFFINITY_CAPACITY,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] | None = None,
                 threaded: bool = True) -> None:
        pairs = list(engines.items() if isinstance(engines, Mapping) else engines)
        if not pairs:
            raise SamplerEngineError("engine pool: at least one engine")
        if int(health_failures) < 1 or int(max_resends) < 0 or float(wait_limit_s) < 0 or float(poll_s) <= 0:
            raise SamplerEngineError("engine pool: health_failures >= 1, max_resends >= 0, wait_limit_s >= 0 "
                                     "and poll_s > 0")
        self.wait_limit_s = float(wait_limit_s)
        self.poll_s = float(poll_s)
        self.health_failures = int(health_failures)
        self.max_resends = int(max_resends)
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
        self._current: tuple[Path | None, int] | None = None  # the release the pool serves (start / load)
        self._last_probe: float | None = None
        self._stats = {"calls": 0, "affinity_hits": 0, "migrations": 0, "resends": 0, "waits": 0,
                       "wait_s": 0.0, "marked_down": 0, "readmitted": 0}
        for engine_id, engine in pairs:
            self._admit(str(engine_id), engine)

    # ------------------------------------------------------------------ membership
    def _admit(self, engine_id: str, engine: Any) -> None:
        caps = _capabilities(engine)
        with self._cond:
            if self._caps is None:
                self._caps = caps
            else:
                diff = {k: (self._caps[k], v) for k, v in caps.items() if self._caps[k] != v}
                if diff:
                    raise SamplerEngineError(f"engine pool: {engine_id!r} differs from the pool's engines in "
                                             f"{sorted(diff)}: {diff}")
            old = self._entries.get(engine_id)
            if old is not None:
                old.epoch += 1  # attempts on the replaced engine are void
            self._order += 1
            self._entries[engine_id] = _Entry(engine=engine, order=self._order)
            self._cond.notify_all()

    def add(self, engine_id: str, engine: Any, *, start: bool = True) -> LoadReport | None:
        """Admit an engine (a replacement under an old id replaces it). ``start``:
        after the pool started, attach it to the release the pool serves first; a
        failed start raises and admits nothing."""
        report = None
        if start and self._current is not None:
            report = engine.start(*self._current)
        self._admit(str(engine_id), engine)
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
    def probe(self) -> dict[str, str]:
        """One health check of every engine: an engine up that fails
        ``health_failures`` probes in a row goes down; an engine that went down on
        its own and answers again is attached to the current release and put back.
        Returns ``{engine_id: state}``."""
        with self._cond:
            entries = list(self._entries.items())
        for engine_id, entry in entries:
            if entry.state == UP:
                if self._healthy(entry.engine):
                    with self._cond:
                        entry.failures = 0
                else:
                    with self._cond:
                        entry.failures += 1
                        out = entry.failures >= self.health_failures
                    if out:
                        self._down(engine_id, BY_HEALTH, f"{entry.failures} failed health checks in a row",
                                   entry=entry)
            elif entry.down_by in AUTO_READMIT:
                self._readmit(engine_id, entry)
        with self._cond:
            return {eid: e.state for eid, e in self._entries.items()}

    @staticmethod
    def _healthy(engine: Any) -> bool:
        check = getattr(engine, "healthy", None)
        if callable(check):
            try:
                return bool(check())
            except Exception:  # noqa: BLE001 - a probe that raises is a failed probe
                return False
        return engine.served_version() is not None

    def _readmit(self, engine_id: str, entry: _Entry) -> None:
        with self._cond:
            if entry.readmitting or entry.state == UP or self._entries.get(engine_id) is not entry:
                return
            entry.readmitting = True
        try:
            if not self._healthy_probe(entry.engine):
                return
            if self._current is not None:
                try:
                    entry.engine.start(*self._current)
                except Exception as error:  # noqa: BLE001 - it stays down; the next probe tries again
                    print(f"[engine-pool] {engine_id} answers again but did not attach: {error}"[:400], flush=True)
                    return
            with self._cond:
                if self._entries.get(engine_id) is entry and entry.state == DOWN and entry.down_by in AUTO_READMIT:
                    entry.state, entry.down_by, entry.down_reason, entry.failures = UP, None, None, 0
                    self._stats["readmitted"] += 1
                    self._cond.notify_all()
            print(f"[engine-pool] {engine_id} back up", flush=True)
        finally:
            with self._cond:
                entry.readmitting = False

    @staticmethod
    def _healthy_probe(engine: Any) -> bool:
        """The health check of an engine that is down: ``check_health`` when it has one
        (an attached adapter that detached itself still answers it), else ``healthy``."""
        check = getattr(engine, "check_health", None)
        if callable(check):
            try:
                check()
                return True
            except Exception:  # noqa: BLE001
                return False
        return EnginePool._healthy(engine)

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
        """Abort the running calls of every engine up (the ``turn`` weight switch once
        the calls outlived its wait); None when no engine of the pool can abort, so a
        caller that checks ``callable(pool.abort_generations)`` waits the calls out
        instead. See :meth:`_abort_generations`."""
        with self._cond:
            engines = [e.engine for e in self._entries.values()]
        if not any(callable(getattr(engine, "abort_generations", None)) for engine in engines):
            return None
        return self._abort_generations

    def _abort_generations(self) -> dict[str, str]:
        """``abort_generations()`` on every engine up that has it; returns
        ``{engine_id: "aborted" | "skipped" | "failed: ..."}``. A failure never fails
        the whole call: an engine that does not answer (:class:`EngineUnavailable`)
        counts as a failed call (taken out on no answer, as a generation would be);
        any other error is only logged. The aborted calls fail on their engine with a
        plain :class:`SamplerEngineError`, which the pool raises as is (no resend):
        the caller that aborted them sends them again once the weights are loaded."""
        with self._cond:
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
                if isinstance(error, EngineUnavailable):
                    self._count_failure(engine_id, entry, error)
                return
            out[engine_id] = "aborted"

        if self._threaded and len(targets) > 1:
            threads = [threading.Thread(target=run, args=t, daemon=True, name=f"engine-pool-abort-{t[0]}")
                       for t in targets]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        else:
            for target in targets:
                run(*target)
        return {eid: out[eid] for eid, _ in targets}

    def start(self, release_dir: Path | None, version: int) -> LoadReport:
        """Start (attach) every engine on the release; an engine that fails is taken
        out. Raises when none started."""
        self._current = (None if release_dir is None else Path(release_dir), int(version))
        return self._fan_out("start", release_dir, int(version), only_up=False)

    def load(self, release_dir: Path, version: int) -> LoadReport:
        """Load the release on every engine up; an engine that fails is taken out
        (it comes back on the current release through :meth:`probe`). Raises when
        no engine loaded it."""
        self._current = (Path(release_dir), int(version))
        return self._fan_out("load", release_dir, int(version), only_up=True)

    def _fan_out(self, op: str, release_dir: Path | None, version: int, *, only_up: bool) -> LoadReport:
        began = self._clock()
        with self._cond:
            targets = [(eid, e) for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)
                       if e.state == UP or not only_up]
        results: dict[str, Any] = {}

        def run(engine_id: str, entry: _Entry) -> None:
            try:
                results[engine_id] = getattr(entry.engine, op)(release_dir, version)
            except Exception as error:  # noqa: BLE001 - recorded per engine below
                results[engine_id] = error

        if self._threaded and len(targets) > 1:
            threads = [threading.Thread(target=run, args=t, daemon=True, name=f"engine-pool-{op}-{t[0]}")
                       for t in targets]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        else:
            for target in targets:
                run(*target)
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

    def _dispatch(self, call: Callable[[Any], Any], affinity: str | None) -> RoutedCompletions:
        key = None if affinity is None else str(affinity)
        avoid: set[str] = set()
        attempts = 0
        migrated = False
        waited = 0.0  # seconds this call waited for an engine, over all its waits
        waiting_since: float | None = None
        with self._cond:
            self._stats["calls"] += 1
        while True:
            with self._cond:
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
                self._probe_while_waiting(now)  # brings back an engine that answers again
                with self._cond:
                    back = any(e.state == UP for e in self._entries.values())
                if not back:
                    self._pause(max(min(self.poll_s, self.wait_limit_s - waited - (now - waiting_since)), 0.0))
                continue
            if waiting_since is not None:
                step = max(self._clock() - waiting_since, 0.0)
                waited += step
                waiting_since = None
                with self._cond:
                    self._stats["wait_s"] += step
            version = entry.engine.served_version()
            attempt = self._run(entry, epoch, call)
            attempts += 1
            if attempt.done and attempt.error is None:
                with self._cond:
                    entry.failures = 0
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
            if attempt.done:
                last_error: BaseException = attempt.error  # type: ignore[assignment]
                self._count_failure(engine_id, entry, last_error)
            else:
                last_error = EngineUnavailable(f"engine {engine_id} was taken out while the call ran")
            if attempts > self.max_resends:
                raise EngineUnavailable(f"engine pool: the call failed on {attempts} attempts "
                                        f"(max_resends {self.max_resends}); last: {last_error}") from last_error
            avoid.add(engine_id)
            with self._cond:
                self._stats["resends"] += 1

    def _probe_while_waiting(self, now: float) -> None:
        """:meth:`probe` at most once per ``poll_s`` however many calls wait."""
        with self._cond:
            if self._last_probe is not None and now - self._last_probe < self.poll_s:
                return
            self._last_probe = now
        self.probe()

    def _count_failure(self, engine_id: str, entry: _Entry, error: BaseException) -> None:
        status = getattr(error, "status", 0)
        if status == 0:
            self._down(engine_id, BY_CALL, f"no answer: {error}", entry=entry)
            return
        with self._cond:
            entry.failures += 1
            out = entry.failures >= self.health_failures
        if out:
            self._down(engine_id, BY_CALL, f"{entry.failures} failed calls in a row (last: {error})", entry=entry)

    def _run(self, entry: _Entry, epoch: int, call: Callable[[Any], Any]) -> _Attempt:
        """One attempt; returns when it finished or its engine was taken out (then
        ``done`` is False and its answer, whenever it comes, is dropped)."""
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
            self._cond.wait_for(lambda: attempt.done or entry.epoch != epoch)
            entry.inflight -= 1
            if not attempt.done:
                return _Attempt()  # a snapshot: the answer that may still come is not looked at
            error = attempt.error
            if entry.epoch != epoch and error is not None and not isinstance(error, EngineUnavailable):
                error = EngineUnavailable(f"engine taken out while the call ran: {error}")
            return _Attempt(done=True, value=attempt.value, error=error)
