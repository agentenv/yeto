"""The release half of a session host (``session_host``): how the host's
:class:`~.policy_release.PolicyFollower` fetches and loads releases on engines it
does not hold the files of.

A session host has no cards and never holds the weights; each engine node's engine
agent (:mod:`.engine_agent`) fetches a release into the node's cache and loads it
there. The follower is unchanged: the host gives it two objects instead of the
release store's ``resolve`` and the port loader.

:class:`AgentResolvingReleases` (the follower's ``releases``): ``latest()``,
``records()`` and every other read go to the real store; ``resolve(release)`` never
touches this host's disk. It asks every engine up to prefetch the release
(``POST /agent/prefetch``) and waits until each has the files on its disk
(``GET /agent/ready``). An engine still fetching after ``quorum_s`` is taken out of
the pool (the pool's probes attach it again, on whatever release the pool serves
then); an engine whose fetch failed while another one has the files is taken out
too. With no engine holding the files the agents' errors come back as the
follower's own: ``incomplete`` -> :class:`~.policy_release.ReleaseIncomplete` (read
again later), ``digest`` -> :class:`~.policy_release.ReleaseDigestMismatch`,
``delta`` -> :class:`~.release_delta.ReleaseDeltaError` (the follower's rebuild
count, then ``from_store``), anything else a failed download (retried).
``mark_served`` goes to every engine up (``POST /agent/mark_served``).

:class:`PoolReleaseLoader` (the follower's ``load``; ``verifies_files``: the agents
check the files against the record, the host has none to check): one release load is
one :meth:`~.engine_pool.EnginePool.load`, inside the ``turn`` switch like any load.

* One engine that fails is only taken out (the pool does that); the release loads on
  the others and the failure is not counted: an engine that fails is never left
  serving unchecked weights, so ``weights_state()`` is always ``(True, 0)`` and
  ``unchecked_loads`` stays 0.
* No engine up: :class:`~.policy_release.ReleaseNotLoaded` with reason
  :data:`NO_ENGINE`, not counted (the follower tries again at its next refresh).
* Every engine failed, but not every engine that answered judged the release (one
  did not answer, one lacked the files): reason :data:`ENGINES_FAILED`, not counted.
* Every engine that answered refused the release itself (its loader refused it, or a
  post-load check failed: ``release_refused:*``, ``scheme_mismatch``,
  ``check_failed:*``): reason :data:`REFUSED_BY_EVERY_ENGINE`, counted as the port
  loader counts a failed load (``max_consecutive_failures`` in a row raise
  :class:`~.sampler_checks.SamplerLoadFatal`). The release is never sent to an
  engine again: each agent counts its own failed loads and goes fatal at its limit,
  and a bad release sent again and again would take every engine node down
  (each agent would exit and its node be replaced). A later try of the same release
  is counted without asking the engines; a newer release clears it.
* A load no engine served leaves the pool on the release it served before
  (:meth:`HostEnginePool.retarget`): the engines that were taken out come back on
  it, and the version the pool stamps stays the follower's.
* ``ready``: the pool started and at least one engine is up (an engine is up only
  once its agent checked the release the pool serves).
* ``start``: the host may start before any engine: the start waits for the first
  engine, writing ``rl_sampler_waiting`` with reason ``engines`` every
  ``heartbeat_s``, without a limit (until ``should_stop``).

:class:`HostEngine` wraps each engine of the pool: it records each engine's outcome
of a load (what the loader judges by), refuses to attach to a release that every
engine refused (or one this engine refused during the load being judged), and
attaches without blocking on a download: an agent that does not have the release on
its disk yet is asked to fetch it and the attach fails at once (the pool's next
probe tries again), so a re-admission never holds the engine for a whole 207 GB
download. ``rejoin`` (the pool's readmission) runs the same checks, then the
adapter's own bounded ``rejoin``. After every attach the vLLM server gets one
``/resume`` (idempotent): a server left paused by an abort whose resume failed, or
by a host that died inside a turn switch, answers ``/health`` but never generates.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .engine_agent import DELTA, DIGEST, INCOMPLETE
from .engine_pool import BY_LOAD, EnginePool
from .policy_release import (
    PolicyRelease,
    PolicyReleaseError,
    ReleaseDigestMismatch,
    ReleaseIncomplete,
    ReleaseNotLoaded,
)
from .release_delta import ReleaseDeltaError
from .sampler_breakers import trip
from .sampler_checks import LOAD_CHECK_FAILED_EVENT, LOAD_CHECKED_EVENT, SamplerLoadFatal
from .sampler_engine import EngineUnavailable, LoadReport, SamplerEngineError

WAITING_EVENT = "rl_sampler_waiting"
WAITING_FOR_ENGINES = "engines"  # rl_sampler_waiting reason: the host started before any engine
PREFETCH_EVENT = "rl_session_host_prefetch"  # one resolve: who got the files, who was taken out
NO_ENGINE = "no_engine"  # ReleaseNotLoaded.reason: no engine up, nothing was sent
ENGINES_FAILED = "engines_failed"  # every engine failed, not all on the release itself
REFUSED_BY_EVERY_ENGINE = "release_refused:every_engine"  # counted (module doc)
DEFAULT_HEARTBEAT_S = 60.0
DEFAULT_START_POLL_S = 5.0
DEFAULT_PREFETCH_POLL_S = 2.0
PREFETCH_ANSWERED = (200, 202)  # the agent answers a prefetch 202 (started or running) with its ready state
_VERDICT_PREFIXES = ("release_refused", "check_failed", "scheme_mismatch")


def release_key(release: Any) -> tuple[Any, ...] | None:
    """What tells two releases apart (seq, version, policy hash, path); None for the
    start weights."""
    if release is None:
        return None
    inner = getattr(release, "release", release)
    return (int(inner.seq), int(inner.version), str(inner.policy_hash), str(inner.path))


def release_verdict(outcome: Any) -> bool:
    """An engine's load outcome is a judgment of the release itself: its loader
    refused it or a post-load check failed (not a missing file, no answer, a download)."""
    return isinstance(outcome, ReleaseNotLoaded) and str(outcome.reason).startswith(_VERDICT_PREFIXES)


def _answered(outcome: Any) -> bool:
    """The engine told something about the release (a verdict or a load)."""
    return isinstance(outcome, LoadReport) or release_verdict(outcome)


def _record(release: PolicyRelease) -> dict[str, Any]:
    return asdict(getattr(release, "release", release))


class ReleaseHold:
    """Which releases the engines may not be attached to: one every engine refused
    (``condemned``), and, while a load is judged, the release of that load on the
    engines that refused it (shared by the loader and every :class:`HostEngine`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.condemned: tuple[Any, ...] | None = None
        self.judging: tuple[Any, ...] | None = None

    def held(self, key: tuple[Any, ...] | None, refused_by_engine: bool) -> str | None:
        """Why ``key`` may not be attached now (None: it may)."""
        if key is None:
            return None
        with self._lock:
            if self.condemned == key:
                return "every engine refused this release; it is not sent to an engine again"
            if self.judging == key and refused_by_engine:
                return "this engine refused this release in the load being judged"
        return None

    def judge(self, key: tuple[Any, ...] | None) -> None:
        with self._lock:
            self.judging = key

    def condemn(self, key: tuple[Any, ...] | None) -> None:
        with self._lock:
            self.condemned = key


class HostEngine:
    """One engine of the host's pool (module doc). Every other attribute is the
    wrapped engine's."""

    pool_member = True

    def __init__(self, engine: Any, engine_id: str, hold: ReleaseHold) -> None:
        self.engine = engine
        self.engine_id = str(engine_id)
        self.hold = hold
        self._lock = threading.Lock()
        self._outcome: tuple[tuple[Any, ...] | None, Any] | None = None  # (release key, report | error)

    def __getattr__(self, name: str) -> Any:
        if name == "engine":
            raise AttributeError(name)
        return getattr(self.engine, name)

    # -- what the pool calls by name
    @property
    def identity(self) -> Any:
        return self.engine.identity

    @property
    def max_model_len(self) -> int:
        return self.engine.max_model_len

    def served_version(self) -> int | None:
        return self.engine.served_version()

    def generate_tokens(self, prompts: Any, sampling: Any, *, stop_token_ids: Any = ()) -> Any:
        return self.engine.generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    def generate(self, prompts: Any, sampling: Any) -> Any:
        return self.engine.generate(prompts, sampling)

    def score(self, prompt: str, continuation: str) -> Any:
        return self.engine.score(prompt, continuation)

    def stop(self) -> None:
        self.engine.stop()

    # -- outcomes
    def outcome(self, key: tuple[Any, ...] | None) -> Any:
        """This engine's last load outcome of ``key`` (a LoadReport or the error), else None."""
        with self._lock:
            if self._outcome is None or self._outcome[0] != key:
                return None
            return self._outcome[1]

    def forget_outcome(self) -> None:
        with self._lock:
            self._outcome = None

    def _note(self, key: tuple[Any, ...] | None, value: Any) -> None:
        with self._lock:
            self._outcome = (key, value)

    # -- lifecycle
    def load(self, release: Any, version: int) -> LoadReport:
        key = release_key(release)
        try:
            report = self.engine.load(release, version)
        except BaseException as error:
            self._note(key, error)
            raise
        self._note(key, report)
        return report

    def start(self, release: Any, version: int) -> LoadReport:
        """Attach to ``release`` (None: the agent's start weights) without blocking on a
        download (module doc)."""
        self._admit(release)
        return self._resumed(self.engine.start(release, version))

    def rejoin(self, release: Any, version: int) -> LoadReport:
        """Back after a take-out (the pool's readmission): the same checks as
        :meth:`start`, then the adapter's own bounded ``rejoin`` when it has one."""
        self._admit(release)
        rejoin = getattr(self.engine, "rejoin", None)
        return self._resumed(rejoin(release, version) if callable(rejoin) else self.engine.start(release, version))

    def _resumed(self, report: LoadReport) -> LoadReport:
        """One ``POST /resume`` to the vLLM server after an attach (idempotent). An
        attach-only adapter whose ``/resume`` kept failing after an abort only
        detaches, and a host that died between a turn switch's abort and its resume
        leaves the server paused: ``/health`` answers, the agent reports it checked,
        and every generation would hang. A resume that fails keeps the engine out
        (the pool's next probe tries again)."""
        call = getattr(self.engine, "call", None)
        if not callable(call) or not callable(getattr(self.engine, "agent_call", None)):
            return report
        try:
            call("POST", "/resume")
        except SamplerEngineError as error:
            raise EngineUnavailable(f"engine {self.engine_id}: attached, but its server did not resume: {error}",
                                    status=int(getattr(error, "status", 0) or 0)) from error
        return report

    def _admit(self, release: Any) -> None:
        """Refuse a release this engine may not attach (:class:`ReleaseHold`), and one
        whose files are not on the node's disk yet: the agent starts fetching it and the
        pool's next probe tries again."""
        key = release_key(release)
        why = self.hold.held(key, refused_by_engine=release_verdict(self.outcome(key)))
        if why is not None:
            raise SamplerEngineError(f"engine {self.engine_id}: not attached to r{key[0]}-v{key[1]}: {why}")
        agent_call = getattr(self.engine, "agent_call", None)
        if release is None or not callable(agent_call):
            return
        status, ready = agent_call("POST", "/agent/prefetch", {"record": _record(release)})
        if status not in PREFETCH_ANSWERED or not isinstance(ready, Mapping):
            raise EngineUnavailable(f"engine {self.engine_id}: prefetch of r{key[0]}-v{key[1]} refused: "
                                    f"HTTP {status}: {str(ready)[:300]}", status=status)
        if not ready.get("on_disk"):
            kind = ready.get("error_kind")
            if kind == DIGEST:
                raise ReleaseDigestMismatch(f"engine {self.engine_id}: {ready.get('error')}",
                                            file=ready.get("file"))
            if kind == DELTA:
                raise ReleaseDeltaError(f"engine {self.engine_id}: {ready.get('error')}", file=ready.get("file"))
            raise EngineUnavailable(f"engine {self.engine_id}: r{key[0]}-v{key[1]} is not on the node's disk yet "
                                    f"({kind or 'downloading'}); the agent fetches it and the pool's next probe "
                                    "attaches it", status=0)

    def agent_state(self) -> Mapping[str, Any] | None:
        state = getattr(self.engine, "agent_state", None)
        if not callable(state):
            return None
        try:
            return state(fresh=True)
        except SamplerEngineError:
            return None


class HostEnginePool(EnginePool):
    """The engine pool of a session host: :class:`~.engine_pool.EnginePool` plus the
    few operations the host's loader and resolver need. Its members are
    :class:`HostEngine` wrappers sharing one :class:`ReleaseHold`."""

    def __init__(self, engines: Mapping[str, Any] | Iterable[tuple[str, Any]], **kw: Any) -> None:
        self.hold = ReleaseHold()
        pairs = list(engines.items() if isinstance(engines, Mapping) else engines)
        wrapped = [(str(eid), e if isinstance(e, HostEngine) else HostEngine(e, str(eid), self.hold))
                   for eid, e in pairs]
        for _, engine in wrapped:
            engine.hold = self.hold
        super().__init__(wrapped, **kw)

    def add(self, engine_id: str, engine: Any, *, start: bool = True) -> LoadReport | None:
        if not isinstance(engine, HostEngine):
            engine = HostEngine(engine, str(engine_id), self.hold)
        return super().add(engine_id, engine, start=start)

    def up_ids(self) -> list[str]:
        """The engines up now, in pool order."""
        return [eid for eid, state in self.engine_states().items() if state["state"] == "up"]

    def member(self, engine_id: str) -> HostEngine | None:
        with self._cond:
            entry = self._entries.get(str(engine_id))
            return None if entry is None else entry.engine

    def members(self) -> dict[str, HostEngine]:
        with self._cond:
            return {eid: e.engine for eid, e in sorted(self._entries.items(), key=lambda kv: kv[1].order)}

    def target(self) -> tuple[Any, int] | None:
        """The release the pool serves, as start / load got it, and its version."""
        with self._cond:
            return self._current

    def retarget(self, target: tuple[Any, int] | None) -> None:
        """Serve ``target`` again after a load that no engine served: the engines the
        load took out come back on it, and ``served_version()`` is its version."""
        with self._cond:
            self._current, self._generation = target, self._generation + 1
            self._cond.notify_all()

    def take_out(self, engine_id: str, reason: str) -> None:
        """Take an engine out until the probes attach it again (on the release the
        pool serves then)."""
        self._down(str(engine_id), BY_LOAD, reason)


def build_host_pool(engines: Mapping[str, Any] | Iterable[tuple[str, Any]], **kw: Any) -> HostEnginePool:
    """The host's pool of ``{engine_id: engine}`` (``vllm-agent`` adapters)."""
    return HostEnginePool(engines, **kw)


class PoolReleaseLoader:
    """The follower's ``load`` on a session host (module doc). ``emit(event, **fields)``
    writes the tape; ``should_stop()`` ends the wait for the first engine."""

    verifies_files = True  # the agents check the files against the record
    unchecked_never_serves = True  # an engine that fails a load or check is taken out at once

    def __init__(self, pool: HostEnginePool, emit: Callable[..., None], *, max_consecutive_failures: int = 3,
                 should_stop: Callable[[], bool] = lambda: False, heartbeat_s: float = DEFAULT_HEARTBEAT_S,
                 poll_s: float = DEFAULT_START_POLL_S, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if int(max_consecutive_failures) < 1:
            raise ValueError("max_consecutive_failures must be >= 1")
        self.pool = pool
        self.emit = emit
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.should_stop = should_stop
        self.heartbeat_s = float(heartbeat_s)
        self.poll_s = float(poll_s)
        self.clock = clock
        self.sleep = sleep
        self.started = False
        self.failures = 0  # releases every engine refused, in a row
        self.unchecked_loads = 0  # never moves: a failed engine is taken out, never left serving
        self.last_load: dict[str, Any] | None = None
        self.base_fingerprint: str | None = None  # the agents' start checkpoint, when they agree
        self.waited_s = 0.0  # the start's wait for the first engine

    @property
    def ready(self) -> bool:
        """The pool started and at least one engine is up (it serves the pool's release, checked)."""
        return self.started and bool(self.pool.up_ids())

    def weights_state(self) -> tuple[bool, int]:
        """``(True, 0)``: no engine ever serves weights that failed a load or a check."""
        return True, 0

    # ------------------------------------------------------------------ start
    def start(self, directory: Any, version: int, release: PolicyRelease | None = None) -> None:
        """Start the pool on ``release`` (None: the agents' start weights) at
        ``version``, waiting for the first engine without a limit (module doc).
        ``directory`` is the engine nodes' business, never read here."""
        began = self.clock()
        beat: float | None = None
        while True:
            try:
                report = self.pool.start(release, int(version))
            except SamplerEngineError as error:
                now = self.clock()
                if beat is None or now - beat >= self.heartbeat_s:
                    beat = now
                    self.emit(WAITING_EVENT, reason=WAITING_FOR_ENGINES, waited_s=round(now - began, 1),
                              policy_version=int(version), engines=self.pool.engine_states(),
                              error=str(error)[:300])
                if self.should_stop():
                    return
                self.sleep(self.poll_s)
                continue
            break
        self.started = True
        self.waited_s = round(self.clock() - began, 3)
        self.base_fingerprint = self._base_fingerprint()
        self.last_load = self._summary(report, version=int(version), loaded=self.pool.up_ids())
        self.emit(LOAD_CHECKED_EVENT, policy_version=int(version), waited_for_engines_s=self.waited_s,
                  **self.last_load)

    def _base_fingerprint(self) -> str | None:
        prints = set()
        for engine_id in self.pool.up_ids():
            member = self.pool.member(engine_id)
            state = None if member is None else member.agent_state()
            if state is None:
                return None
            prints.add(state.get("base_fingerprint"))
        return prints.pop() if len(prints) == 1 else None

    # ------------------------------------------------------------------ load
    def __call__(self, release: PolicyRelease, directory: Any = None) -> None:
        key = release_key(release)
        version = int(release.version)
        if key is not None and self.pool.hold.condemned == key:
            self._count(release, dispatched=False, engines={})
        up = self.pool.up_ids()
        if not up:
            raise ReleaseNotLoaded(f"r{release.seq}-v{version}: no engine is up; the engines keep the release the "
                                   "pool serves and the load is tried again", reason=NO_ENGINE,
                                   fields={"release_version": version})
        previous = self.pool.target()
        members = self.pool.members()
        for engine_id in up:
            members[engine_id].forget_outcome()
        self.pool.hold.judge(key)
        try:
            try:
                report = self.pool.load(release, version)
            except SamplerEngineError as error:
                outcomes = {eid: members[eid].outcome(key) for eid in up}
                self.pool.retarget(previous)  # nothing serves it: back on the served release
                engines = {eid: _describe(o) for eid, o in outcomes.items()}
                answered = [o for o in outcomes.values() if _answered(o)]
                if answered and all(release_verdict(o) for o in answered):
                    self.pool.hold.condemn(key)
                    self._count(release, dispatched=True, engines=engines)
                raise ReleaseNotLoaded(f"r{release.seq}-v{version}: no engine loaded it ({error}); the engines "
                                       "keep the release the pool serves", reason=ENGINES_FAILED,
                                       fields={"release_version": version,
                                               "engines_failed": len(engines)}) from error
        finally:
            self.pool.hold.judge(None)
        self.failures = 0
        self.pool.hold.condemn(None)
        loaded = [eid for eid in up if isinstance(members[eid].outcome(key), LoadReport)]
        self.last_load = self._summary(report, version=version, loaded=loaded,
                                       failed={eid: _describe(members[eid].outcome(key))
                                               for eid in up if eid not in loaded})
        self.emit(LOAD_CHECKED_EVENT, policy_version=version, **self.last_load)

    def _count(self, release: PolicyRelease, *, dispatched: bool, engines: Mapping[str, Any]) -> None:
        """One more release every engine refused (module doc); raises."""
        version = int(release.version)
        self.failures += 1
        self.emit(LOAD_CHECK_FAILED_EVENT, policy_version=version, step="every_engine", detail=dict(engines),
                  failures=self.failures, max_consecutive_failures=self.max_consecutive_failures,
                  engine_touched=False, dispatched=dispatched, seq=int(release.seq))
        if self.failures >= self.max_consecutive_failures:
            trip(self.emit, "sampler.load_failures", self.failures, self.max_consecutive_failures,
                 detail=f"every engine refused v{version}", legacy_event="SamplerLoadFatal")
            raise SamplerLoadFatal(f"every engine refused a release {self.failures} times in a row "
                                   f"(last: r{release.seq}-v{version}): {dict(engines)}"[:600])
        raise ReleaseNotLoaded(f"r{release.seq}-v{version}: every engine refused the release "
                               f"({'judged now' if dispatched else 'judged before, not sent again'}); the engines "
                               "keep the release the pool serves", reason=REFUSED_BY_EVERY_ENGINE,
                               fields={"release_version": version, "dispatched": dispatched})

    @staticmethod
    def _summary(report: LoadReport, *, version: int, loaded: list[str],
                 failed: Mapping[str, Any] | None = None) -> dict[str, Any]:
        engines = dict((report.detail or {}).get("engines") or {})
        return {"reload_mode": report.reload_mode, "pause_s": round(float(report.pause_s), 3),
                "scheme": None, "engines_loaded": sorted(loaded), "engines_failed": dict(failed or {}),
                "engines": engines}

    def loaded_fields(self) -> dict[str, Any]:
        """Extra fields of ``rl_sampler_policy_loaded``: how the load went per engine."""
        if self.last_load is None:
            return {}
        return {k: self.last_load[k] for k in ("reload_mode", "pause_s", "engines_loaded", "engines_failed")}


def _describe(outcome: Any) -> Any:
    if outcome is None:
        return "not reached"
    if isinstance(outcome, LoadReport):
        return {"reload_mode": outcome.reload_mode, "pause_s": round(float(outcome.pause_s), 3)}
    if isinstance(outcome, ReleaseNotLoaded):
        return {"error": type(outcome).__name__, "reason": outcome.reason, "message": str(outcome)[:200]}
    return {"error": type(outcome).__name__, "message": str(outcome)[:200]}


@dataclass(frozen=True)
class AgentFetched:
    """What :meth:`AgentResolvingReleases.resolve` returns: the release (the pool's
    target is the release itself) and the engines that hold its files."""

    release: PolicyRelease
    engines: tuple[str, ...]

    @property
    def directory(self) -> None:  # the files are on the engine nodes, never here
        return None


class AgentResolvingReleases:
    """The follower's release store on a session host (module doc). ``store``: the
    real :class:`~.policy_release.PolicyReleaseStore`; ``pool``: the host's pool."""

    def __init__(self, store: Any, pool: HostEnginePool, *, quorum_s: float,
                 poll_s: float = DEFAULT_PREFETCH_POLL_S, emit: Callable[..., None] | None = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> None:
        if float(quorum_s) <= 0 or float(poll_s) <= 0:
            raise ValueError("quorum_s and poll_s must be > 0")
        self.store = store
        self.pool = pool
        self.quorum_s = float(quorum_s)
        self.poll_s = float(poll_s)
        self.emit = emit or (lambda *_a, **_k: None)
        self.clock = clock
        self.sleep = sleep

    def __getattr__(self, name: str) -> Any:
        if name in ("store", "resolve"):
            raise AttributeError(name)
        return getattr(self.store, name)

    def latest(self) -> PolicyRelease | None:
        return self.store.latest()

    def records(self) -> list[PolicyRelease]:
        return self.store.records()

    def resolve(self, release: PolicyRelease, *, from_store: bool = False) -> AgentFetched:
        """Have every engine up fetch ``release`` and wait for the files on their disks
        (module doc); this host's disk is never touched."""
        seq = int(release.seq)
        record = _record(release)
        members = self.pool.members()
        asked: dict[str, Any] = {}
        errors: dict[str, Mapping[str, Any]] = {}
        for engine_id in self.pool.up_ids():
            member = members.get(engine_id)
            if member is None:
                continue
            try:
                status, ready = member.agent_call("POST", "/agent/prefetch",
                                                  {"record": record, "from_store": bool(from_store)})
            except SamplerEngineError as error:  # no answer: the pool's own calls take it out
                errors[engine_id] = {"error_kind": "unavailable", "error": str(error)[:300]}
                continue
            if status not in PREFETCH_ANSWERED or not isinstance(ready, Mapping):
                errors[engine_id] = {"error_kind": "refused", "error": f"HTTP {status}: {str(ready)[:300]}"}
                continue
            asked[engine_id] = ready
        began = self.clock()
        on_disk: list[str] = []
        late: list[str] = []
        while asked:
            for engine_id, ready in list(asked.items()):
                if ready.get("on_disk"):
                    on_disk.append(engine_id)
                    del asked[engine_id]
                elif ready.get("error_kind"):
                    errors[engine_id] = dict(ready)
                    del asked[engine_id]
            if not asked:
                break
            if self.clock() - began >= self.quorum_s:
                late = sorted(asked)
                break
            self.sleep(self.poll_s)
            for engine_id in list(asked):
                try:
                    status, ready = members[engine_id].agent_call("GET", f"/agent/ready?seq={seq}")
                except SamplerEngineError as error:
                    errors[engine_id] = {"error_kind": "unavailable", "error": str(error)[:300]}
                    del asked[engine_id]
                    continue
                asked[engine_id] = ready if status == 200 and isinstance(ready, Mapping) else \
                    {"error_kind": "refused", "error": f"HTTP {status}: {str(ready)[:300]}"}
        if on_disk:
            for engine_id in late:
                self.pool.take_out(engine_id, f"r{seq}-v{release.version} not on its disk within the prefetch "
                                              f"quorum ({self.quorum_s:g} s)")
            for engine_id, error in errors.items():
                if error.get("error_kind") not in ("unavailable",):
                    self.pool.take_out(engine_id, f"r{seq}-v{release.version} fetch failed: "
                                                  f"{error.get('error_kind')}: {str(error.get('error'))[:200]}")
        self.emit(PREFETCH_EVENT, seq=seq, release_version=int(release.version), on_disk=sorted(on_disk),
                  late=late, failed={k: v.get("error_kind") for k, v in errors.items()},
                  waited_s=round(self.clock() - began, 3), from_store=bool(from_store))
        if on_disk:
            return AgentFetched(release=release, engines=tuple(sorted(on_disk)))
        raise self._error(release, errors, late)

    @staticmethod
    def _error(release: PolicyRelease, errors: Mapping[str, Mapping[str, Any]], late: list[str]) -> Exception:
        """The follower's error when no engine has the files (module doc)."""
        name = f"r{release.seq}-v{release.version}"
        kinds = {str(e.get("error_kind")) for e in errors.values()}
        detail = {k: f"{v.get('error_kind')}: {str(v.get('error'))[:200]}" for k, v in errors.items()}
        if not errors and not late:
            return ReleaseIncomplete(f"{name}: no engine is up to fetch it")
        if INCOMPLETE in kinds or (late and not errors):
            return ReleaseIncomplete(f"{name}: not on any engine's disk yet ({detail or {'late': late}})")
        for kind, error_type in ((DIGEST, ReleaseDigestMismatch), (DELTA, ReleaseDeltaError)):
            hit = next((e for e in errors.values() if e.get("error_kind") == kind), None)
            if hit is not None:
                return error_type(f"{name}: the engines' fetch failed its check: {detail}", file=hit.get("file"))
        return PolicyReleaseError(f"{name}: no engine fetched it: {detail}")

    def mark_served(self, release: PolicyRelease) -> None:
        """The follower settled on ``release``: the engines drop their other downloads."""
        members = self.pool.members()
        for engine_id in self.pool.up_ids():
            member = members.get(engine_id)
            call = getattr(member, "agent_call", None)
            if not callable(call):
                continue
            try:
                call("POST", "/agent/mark_served", {"seq": int(release.seq)})
            except SamplerEngineError:
                pass  # an engine that does not answer keeps its downloads until the next one

