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
(``GET /agent/ready``) or ``quorum_s`` passed. Engines still fetching after
``quorum_s``, or whose fetch failed, are only recorded (``rl_session_host_prefetch``),
never taken out: taking one out would void its calls in flight for nothing, and the
load that follows takes out an engine that lacks the files (its agent answers 409
``not_on_disk``; the readmission fetches them without blocking). With no engine
holding the files the agents' errors come back as the follower's own:
``incomplete`` -> :class:`~.policy_release.ReleaseIncomplete` (read again later),
``digest`` -> :class:`~.policy_release.ReleaseDigestMismatch`, ``delta`` ->
:class:`~.release_delta.ReleaseDeltaError` (the follower's rebuild count, then
``from_store``); agents that do not answer or refuse the request are
:class:`~.policy_release.ReleaseIncomplete` too (no download failed: they are read
again at the next refresh); anything else a failed download (retried).
``mark_served`` goes to every engine up (``POST /agent/mark_served``).

:class:`PoolReleaseLoader` (the follower's ``load``; ``verifies_files``: the agents
check the files against the record, the host has none to check): one release load is
one :meth:`~.engine_pool.EnginePool.load`, inside the ``turn`` switch like any load
(or in staggered rolling batches when configured with a
:class:`~.engine_pool.RollingConfig`, preserving all ``ReleaseHold`` condemnation and
fallback invariants).

* One engine that fails is only taken out (the pool does that); the release loads on
  the others and the failure is not counted: an engine that fails is never left
  serving unchecked weights, so ``weights_state()`` is always ``(True, 0)`` and
  ``unchecked_loads`` stays 0.
* No engine up: :class:`~.policy_release.ReleaseNotLoaded` with reason
  :data:`NO_ENGINE`, not counted (the follower tries again at its next refresh).
* Every engine failed, but not every engine the load was sent to judged the release
  (one did not answer, one lacked the files, one's engine failed): reason
  :data:`ENGINES_FAILED`, not counted as a condemned release. "Sent to" is what the
  pool's load sent it to (``NoEngineToLoad.targets``), not a look before the load.
* A release the engines answer and fail on at every load (a load that crashes the
  server: the agent puts it on its engine) never gets a verdict; after
  ``max_consecutive_failures`` loads of it in a row that no engine loaded (only
  loads where some engine answered: no answer at all is :data:`NO_ENGINE`) it is
  condemned and counted as below, with ``why`` "engines failed on this release N
  times in a row" in the event.
* What judges a release is the agent's own answer (:func:`release_verdict`): its 422
  ``not_loaded`` with ``release_error`` true (``vllm_agent.release_error`` keeps it in
  ``fields``; ``known_bad``: judged on that node before). A failure the agent puts on
  its engine (a server that exited or stopped answering) is no verdict, whatever the
  loader's reason.
* Every engine the load was sent to judged the release bad: the release is condemned,
  reason :data:`REFUSED_BY_EVERY_ENGINE`, and counted as the port loader counts a
  failed release: each condemned release once, ``max_consecutive_failures`` condemned
  releases in a row raise :class:`~.sampler_checks.SamplerLoadFatal`, a release that
  loads clears the count. A condemned release is never sent to an engine again (a
  later try of it raises the same reason, not counted): a bad release sent again and
  again would make every agent restart its engine. A release only some engines judged
  is not condemned; it is sent again once an engine up has not judged it (one that
  joined, or that came back after missing the load), and not while every engine up
  already refused it.
* A load no engine served leaves the pool on the release it served before (the
  pool's ``load(..., fallback=...)``, under the pool's lock, so an engine brought back
  meanwhile attaches to the release the pool stamps): the engines that were taken
  out come back on it, and the version the pool stamps stays the follower's.
* ``ready``: the pool started and at least one engine is up (an engine is up only
  once its agent checked the release the pool serves).
* ``start``: the host may start before any engine: the start waits for the first
  engine, writing ``rl_sampler_waiting`` with reason ``engines`` every
  ``heartbeat_s``, without a limit (until ``should_stop``). A start release every
  engine judged bad is condemned and counted as above, and the wait goes on with
  reason ``release_refused``: with ``latest`` (``start_on_latest``) each try starts on
  the newest release, so a newer one from the trainer is started on; never the base
  (the policy age would drop every group of it). With no newer release within
  ``release_wait_s`` (default: the pool's ``wait_limit_s``) the start is fatal
  (:class:`~.sampler_checks.SamplerLoadFatal`): one island's trainer gets no group and
  publishes nothing newer. A start counts engines that fail on its release as a load
  does. ``started_on`` is the release and version the engines started on; a start
  clears the count.

:class:`HostEngine` wraps each engine of the pool: it records each engine's outcome
of a load (what the loader judges by), refuses to attach to a release that every
engine refused (or one this engine refused during the load being judged), and
attaches without blocking on a download: an agent that does not have the release on
its disk yet is asked to fetch it and the attach fails at once (the pool's next
probe tries again), so a re-admission never holds the engine for a whole 207 GB
download. ``rejoin`` (the pool's readmission) runs the same checks, then the
adapter's own bounded ``rejoin`` (the ``vllm-agent`` adapter resumes its server
after every attach).
"""

from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .engine_agent import (
    DELIVERY_DIRECT_WAN,
    DELIVERY_P2P_FANOUT,
    DELIVERY_STORE_FALLBACK,
    DELTA,
    DIGEST,
    INCOMPLETE,
)
from .engine_pool import EnginePool, PoolStopped, RollingConfig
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
WAITING_FOR_RELEASE = "release_refused"  # rl_sampler_waiting reason: every engine refused the start release
PREFETCH_EVENT = "rl_session_host_prefetch"  # one resolve: who got the files, who was taken out
SEED_REELECTED_EVENT = "rl_session_host_seed_reelected"
SEED_FALLBACK_EVENT = "rl_session_host_seed_fallback"
NO_ENGINE = "no_engine"  # ReleaseNotLoaded.reason: no engine up, nothing was sent
ENGINES_FAILED = "engines_failed"  # every engine failed, not all on the release itself
REFUSED_BY_EVERY_ENGINE = "release_refused:every_engine"  # counted (module doc)
DEFAULT_HEARTBEAT_S = 60.0
DEFAULT_RELEASE_WAIT_S = 900.0  # PoolReleaseLoader.release_wait_s without a pool wait limit
DEFAULT_START_POLL_S = 5.0
DEFAULT_PREFETCH_POLL_S = 2.0
PREFETCH_ANSWERED = (200, 202)  # the agent answers a prefetch 202 (started or running) with its ready state
_NO_ANSWER = ("unavailable", "refused")  # resolve: an agent that did not answer, or refused the request


def release_key(release: Any) -> tuple[Any, ...] | None:
    """What tells two releases apart (seq, version, policy hash, path); None for the
    start weights."""
    if release is None:
        return None
    inner = getattr(release, "release", release)
    return (int(inner.seq), int(inner.version), str(inner.policy_hash), str(inner.path))


def release_verdict(outcome: Any) -> bool:
    """An engine's load outcome is its agent's judgment of the release itself (module
    doc): the agent's 422 ``not_loaded`` answer with ``release_error`` true, which
    ``vllm_agent.release_error`` keeps in the error's ``fields``. A missing file, no
    answer, a download or a failure of the engine is none."""
    return isinstance(outcome, ReleaseNotLoaded) and (outcome.fields or {}).get("release_error") is True


def _no_answer(outcome: Any) -> bool:
    """The engine never answered the load (not reached, or no connection: status 0)."""
    return outcome is None or (isinstance(outcome, EngineUnavailable) and int(getattr(outcome, "status", 0)) == 0)


def _record(release: PolicyRelease) -> dict[str, Any]:
    return asdict(getattr(release, "release", release))


class ReleaseHold:
    """Which releases the engines may not be attached to: one every engine refused
    (``condemned``), and, while a load is judged, the release of that load on the
    engines that refused it (shared by the loader and every :class:`HostEngine`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.condemned: set[tuple[Any, ...]] = set()
        self.judging: tuple[Any, ...] | None = None

    def held(self, key: tuple[Any, ...] | None, refused_by_engine: bool) -> str | None:
        """Why ``key`` may not be attached now (None: it may)."""
        if key is None:
            return None
        with self._lock:
            if key in self.condemned:
                return "every engine refused this release; it is not sent to an engine again"
            if self.judging == key and refused_by_engine:
                return "this engine refused this release in the load being judged"
        return None

    def judge(self, key: tuple[Any, ...] | None) -> None:
        with self._lock:
            self.judging = key

    def condemn(self, key: tuple[Any, ...]) -> None:
        with self._lock:
            self.condemned.add(key)

    def is_condemned(self, key: tuple[Any, ...] | None) -> bool:
        with self._lock:
            return key is not None and key in self.condemned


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

    def generate_tokens(self, prompts: Any, sampling: Any, *, stop_token_ids: Any = (),
                        priority: int | None = None) -> Any:
        if priority is not None:
            fn = getattr(self.engine, "generate_tokens", None)
            try:
                params = inspect.signature(fn).parameters if callable(fn) else {}
            except (TypeError, ValueError):
                params = {}
            accepts = ("priority" in params and params["priority"].kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)) or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            if accepts:
                return self.engine.generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids,
                                                   priority=int(priority))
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
        download (module doc); the outcome is recorded as a load's."""
        key = release_key(release)
        try:
            self._admit(release)
            report = self.engine.start(release, version)
        except BaseException as error:
            self._note(key, error)
            raise
        self._note(key, report)
        return report

    def rejoin(self, release: Any, version: int) -> LoadReport:
        """Back after a take-out (the pool's readmission): the same checks as
        :meth:`start`, then the adapter's own bounded ``rejoin`` when it has one."""
        self._admit(release)
        rejoin = getattr(self.engine, "rejoin", None)
        return rejoin(release, version) if callable(rejoin) else self.engine.start(release, version)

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

    def agent_stream_status(self, seq: int) -> Mapping[str, Any] | None:
        """Query the node agent's ``GET /agent/stream_status?seq=N`` when available."""
        getter = getattr(self.engine, "agent_stream_status", None)
        if callable(getter):
            try:
                return getter(int(seq))
            except SamplerEngineError:
                return None
        call = getattr(self.engine, "agent_call", None)
        if not callable(call):
            return None
        try:
            status, data = call("GET", f"/agent/stream_status?seq={int(seq)}")
        except SamplerEngineError:
            return None
        return data if status == 200 and isinstance(data, Mapping) else None


class HostEnginePool(EnginePool):
    """The engine pool of a session host: an :class:`~.engine_pool.EnginePool` whose
    members are :class:`HostEngine` wrappers sharing one :class:`ReleaseHold`.
    ``registry``: the :class:`~.engine_registry.EngineRegistry` that adds and takes
    out its engines (``engines.pool``), stopped first by :meth:`stop` (its admissions
    in flight joined); a stopped pool admits no engine (:class:`PoolStopped`), and an
    engine the health probe would put back is first asked who it is (its agent must
    still be the engine id and incarnation the registry admitted)."""

    def __init__(self, engines: Mapping[str, Any] | Iterable[tuple[str, Any]], **kw: Any) -> None:
        self.hold = ReleaseHold()
        self.registry: Any = None
        pairs = list(engines.items() if isinstance(engines, Mapping) else engines)
        wrapped = [(str(eid), e if isinstance(e, HostEngine) else HostEngine(e, str(eid), self.hold))
                   for eid, e in pairs]
        for _, engine in wrapped:
            engine.hold = self.hold
        super().__init__(wrapped, **kw)

    def add(self, engine_id: str, engine: Any, *, start: bool = True) -> LoadReport | None:
        if self._stopping.is_set():
            raise PoolStopped(f"engine pool: stopped; engine {engine_id} is not admitted")
        if not isinstance(engine, HostEngine):
            engine = HostEngine(engine, str(engine_id), self.hold)
        report = super().add(engine_id, engine, start=start)
        if self._stopping.is_set():  # the pool stopped while it attached: take it back out
            with self._cond:
                admitted = self._entries.get(str(engine_id))
            if admitted is not None and admitted.engine is engine:
                self.remove(engine_id)
            self._stop_engine(str(engine_id), engine)
            raise PoolStopped(f"engine pool: stopped while engine {engine_id} attached; it is not admitted")
        return report

    def stop(self) -> None:
        if self.registry is not None:  # no engine is added while the pool stops
            self.registry.stop()
        super().stop()

    def _readmit(self, engine_id: str, entry: Any) -> None:
        registry = self.registry
        if registry is not None and registry.identity_changed(engine_id) is not None:
            return  # another agent answers on its port: it stays down (the registry decides)
        super()._readmit(engine_id, entry)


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
                 sleep: Callable[[float], None] = time.sleep, release_wait_s: float | None = None,
                 rolling: RollingConfig | None = None) -> None:
        if int(max_consecutive_failures) < 1:
            raise ValueError("max_consecutive_failures must be >= 1")
        self.pool = pool
        self.rolling = rolling
        # the start's wait for a newer release after every engine refused the start release
        # (None: the pool's wait_limit_s)
        self.release_wait_s = float(getattr(pool, "wait_limit_s", DEFAULT_RELEASE_WAIT_S)
                                    if release_wait_s is None else release_wait_s)
        self.emit = emit
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.should_stop = should_stop
        self.heartbeat_s = float(heartbeat_s)
        self.poll_s = float(poll_s)
        self.clock = clock
        self.sleep = sleep
        self.started = False
        self.failures = 0  # condemned releases, in a row
        # (release key, loads of it in a row that engines failed and none loaded): module doc
        self._engine_failures: tuple[Any, int] | None = None
        self.unchecked_loads = 0  # never moves: a failed engine is taken out, never left serving
        self.last_load: dict[str, Any] | None = None
        self.base_fingerprint: str | None = None  # the agents' start checkpoint, when they agree
        self.waited_s = 0.0  # the start's wait for the first engine
        self.started_on: tuple[PolicyRelease | None, int] | None = None  # (release, version) the start served

    @property
    def ready(self) -> bool:
        """The pool started and at least one engine is up (it serves the pool's release, checked)."""
        return self.started and bool(self.pool.up_ids())

    def weights_state(self) -> tuple[bool, int]:
        """``(True, 0)``: no engine ever serves weights that failed a load or a check."""
        return True, 0

    # ------------------------------------------------------------------ start
    def start(self, directory: Any, version: int, release: PolicyRelease | None = None, *,
              latest: Callable[[], PolicyRelease | None] | None = None) -> None:
        """Start the pool on ``release`` (None: the agents' start weights) at
        ``version``, waiting for the first engine without a limit (module doc).
        ``latest``: the store's newest release, read at every try (``start_on_latest``);
        a newer one replaces the start release. ``directory`` is the engine nodes'
        business, never read here."""
        began = self.clock()
        beat: tuple[float, str] | None = None
        refused_since: float | None = None  # the start release was condemned: waiting for a newer one
        target, target_version = release, int(version)
        while True:
            if latest is not None and target is not None:
                newest = latest()
                if newest is not None and int(newest.seq) > int(target.seq):
                    target, target_version = newest, int(newest.version)
                    refused_since = None
            key = release_key(target)
            report = None
            if self.pool.hold.is_condemned(key):
                reason, error = WAITING_FOR_RELEASE, (f"every engine refused r{target.seq}-v{target_version}; "
                                                      "waiting for a newer release")
            else:
                reason, error, report = self._try_start(target, target_version, key)
            if report is not None:
                break
            now = self.clock()
            if reason == WAITING_FOR_RELEASE:
                refused_since = now if refused_since is None else refused_since
                if now - refused_since >= self.release_wait_s:
                    self._no_newer_release(target, target_version, now - refused_since)
            if beat is None or now - beat[0] >= self.heartbeat_s or beat[1] != reason:
                beat = (now, reason)
                self.emit(WAITING_EVENT, reason=reason, waited_s=round(now - began, 1),
                          policy_version=target_version, engines=self.pool.engine_states(),
                          error=str(error)[:300], **({} if target is None else {"seq": int(target.seq)}))
            if self.should_stop():
                return
            self.sleep(self.poll_s)
        self.started = True
        self.failures = 0
        self._engine_failures = None
        self.started_on = (target, target_version)
        self.waited_s = round(self.clock() - began, 3)
        self.base_fingerprint = self._base_fingerprint()
        self.last_load = self._summary(report, version=target_version, loaded=self.pool.up_ids())
        self.emit(LOAD_CHECKED_EVENT, policy_version=target_version, waited_for_engines_s=self.waited_s,
                  **self.last_load)

    def _try_start(self, release: PolicyRelease | None, version: int,
                   key: tuple[Any, ...] | None) -> tuple[str, Any, LoadReport | None]:
        """One start of the pool: ``(wait reason, error, None)`` when no engine started,
        ``("", None, report)`` when one did. A release every engine judged bad is
        condemned and counted (module doc; fatal at the limit)."""
        members = self.pool.members()
        for member in members.values():
            member.forget_outcome()
        self.pool.hold.judge(key)
        try:
            return "", None, self.pool.start(release, version)
        except SamplerEngineError as error:
            outcomes = {eid: member.outcome(key) for eid, member in members.items()}
            if key is None or not outcomes or all(_no_answer(o) for o in outcomes.values()):
                return WAITING_FOR_ENGINES, error, None
            engines = {eid: _describe(o) for eid, o in outcomes.items()}
            why = None
            if all(release_verdict(o) for o in outcomes.values()):
                why = "every engine it was sent to refused the release"
            else:  # engines answered and failed on it: counted like a load's (module doc)
                tries = self._engine_failures[1] + 1 if self._engine_failures and self._engine_failures[0] == key else 1
                self._engine_failures = (key, tries)
                if tries >= self.max_consecutive_failures:
                    why = f"engines failed on this release {tries} times in a row and none started on it"
            if why is None:
                return WAITING_FOR_ENGINES, error, None
            self.pool.hold.condemn(key)
            self._engine_failures = None
            self._condemned(release, engines=engines, why=why)
            return WAITING_FOR_RELEASE, error, None
        finally:
            self.pool.hold.judge(None)

    def _no_newer_release(self, release: PolicyRelease, version: int, waited_s: float) -> None:
        """The start release was condemned and no newer one came within
        ``release_wait_s``: the island stops (one island's trainer gets no group and
        publishes no newer release, so the wait would never end)."""
        detail = (f"every engine refused the start release r{release.seq}-v{version} and no newer release came "
                  f"in {waited_s:.0f} s (release_wait_s {self.release_wait_s:g})")
        trip(self.emit, "sampler.load_failures", round(waited_s, 1), self.release_wait_s, detail=detail,
             legacy_event="SamplerLoadFatal")
        raise SamplerLoadFatal(detail)

    def _base_fingerprint(self) -> str | None:
        prints = set()
        for engine_id in self.pool.up_ids():
            member = self.pool.member(engine_id)
            state = None if member is None else member.agent_state()
            if state is None:
                return None
            prints.add(state.get("base_fingerprint"))
        return prints.pop() if len(prints) == 1 else None

    def not_ready_reason(self) -> str | None:
        """Why the sampler may not generate now (``rl_sampler_waiting``'s reason; None:
        it may): ``engines`` while no engine is up."""
        return None if self.ready else WAITING_FOR_ENGINES

    # ------------------------------------------------------------------ load
    def __call__(self, release: PolicyRelease, directory: Any = None) -> None:
        key = release_key(release)
        version = int(release.version)
        name = f"r{release.seq}-v{version}"
        if self.pool.hold.is_condemned(key):  # judged before: never sent again, not counted again
            raise ReleaseNotLoaded(f"{name}: every engine refused the release before; it is not sent to an "
                                   "engine again and the engines keep the release the pool serves",
                                   reason=REFUSED_BY_EVERY_ENGINE,
                                   fields={"release_version": version, "dispatched": False, "counted": False})
        up = self.pool.up_ids()
        if not up:
            raise ReleaseNotLoaded(f"{name}: no engine is up; the engines keep the release the "
                                   "pool serves and the load is tried again", reason=NO_ENGINE,
                                   fields={"release_version": version})
        members = self.pool.members()
        judged = [eid for eid in up if release_verdict(members[eid].outcome(key))]
        if len(judged) == len(up):  # only engines that refused it are up: wait for one that did not judge it
            raise ReleaseNotLoaded(f"{name}: every engine up ({judged}) refused it, and not every engine it was "
                                   "sent to; it is sent again once another engine is up", reason=ENGINES_FAILED,
                                   fields={"release_version": version, "dispatched": False, "refused_by": judged})
        previous = self.pool.target()
        for engine_id in up:
            members[engine_id].forget_outcome()
        self.pool.hold.judge(key)
        try:
            try:
                # nothing serves it: the pool is back on the served release, under its own lock
                load_kw: dict[str, Any] = {"fallback": previous}
                if self.rolling is not None:
                    load_kw["rolling"] = self.rolling
                    load_kw["should_stop"] = self.should_stop
                report = self.pool.load(release, version, **load_kw)
            except SamplerEngineError as error:
                self._failed_load(release, key, error, members)
                raise  # not reached: _failed_load raises
        finally:
            self.pool.hold.judge(None)
        self.failures = 0
        self._engine_failures = None
        sent = list((report.detail or {}).get("targets") or up)
        members = self.pool.members()
        loaded = [eid for eid in sent if eid in members and isinstance(members[eid].outcome(key), LoadReport)]
        self.last_load = self._summary(report, version=version, loaded=loaded,
                                       failed={eid: _describe(members[eid].outcome(key))
                                               for eid in sent if eid in members and eid not in loaded})
        self.emit(LOAD_CHECKED_EVENT, policy_version=version, **self.last_load)

    def _failed_load(self, release: PolicyRelease, key: tuple[Any, ...] | None, error: SamplerEngineError,
                     members: Mapping[str, Any]) -> None:
        """A load no engine served (module doc): raises the follower's error, after
        condemning and counting the release when the engines it was sent to judged it
        bad, or when engines failed on it ``max_consecutive_failures`` times in a row."""
        version = int(release.version)
        name = f"r{release.seq}-v{version}"
        sent = [eid for eid in getattr(error, "targets", ()) if eid in members]  # what the pool sent it to
        outcomes = {eid: members[eid].outcome(key) for eid in sent}
        engines = {eid: _describe(o) for eid, o in outcomes.items()}
        if not outcomes or all(_no_answer(o) for o in outcomes.values()):
            # no engine up, or every engine went (no answer) before it loaded
            raise ReleaseNotLoaded(f"{name}: no engine answered the load ({error}); the engines come back on "
                                   "the release the pool serves and the load is tried again", reason=NO_ENGINE,
                                   fields={"release_version": version}) from error
        if all(release_verdict(o) for o in outcomes.values()):  # every engine it was sent to
            self._condemn(release, key, engines, why="every engine it was sent to refused the release", error=error)
        tries = self._engine_failures[1] + 1 if self._engine_failures and self._engine_failures[0] == key else 1
        self._engine_failures = (key, tries)
        if tries >= self.max_consecutive_failures:  # a release that takes every engine it is sent to down
            self._condemn(release, key, engines, error=error,
                          why=f"engines failed on this release {tries} times in a row and none loaded it")
        raise ReleaseNotLoaded(f"{name}: no engine loaded it ({error}); the engines keep the release the pool "
                               "serves", reason=ENGINES_FAILED,
                               fields={"release_version": version, "dispatched": True, "engines_failed": len(engines),
                                       "engine_failed_tries": tries}) from error

    def _condemn(self, release: PolicyRelease, key: tuple[Any, ...] | None, engines: Mapping[str, Any], *,
                 why: str, error: BaseException) -> None:
        """Condemn and count ``release`` (module doc); raises (fatal at the limit)."""
        self.pool.hold.condemn(key)
        self._engine_failures = None
        self._condemned(release, engines=engines, why=why)
        raise ReleaseNotLoaded(f"r{release.seq}-v{release.version}: {why}; it is not sent to an engine again "
                               "and the engines keep the release the pool serves", reason=REFUSED_BY_EVERY_ENGINE,
                               fields={"release_version": int(release.version), "dispatched": True,
                                       "counted": True, "why": why}) from error

    def _condemned(self, release: PolicyRelease, *, engines: Mapping[str, Any],
                   why: str = "every engine it was sent to refused the release") -> None:
        """One more condemned release, in a row (module doc); raises
        :class:`~.sampler_checks.SamplerLoadFatal` at the limit."""
        version = int(release.version)
        self.failures += 1
        self.emit(LOAD_CHECK_FAILED_EVENT, policy_version=version, step="every_engine", detail=dict(engines),
                  failures=self.failures, max_consecutive_failures=self.max_consecutive_failures,
                  engine_touched=False, dispatched=True, seq=int(release.seq), why=why)
        if self.failures >= self.max_consecutive_failures:
            trip(self.emit, "sampler.load_failures", self.failures, self.max_consecutive_failures,
                 detail=f"r{release.seq}-v{version}: {why}", legacy_event="SamplerLoadFatal")
            raise SamplerLoadFatal(f"{self.failures} releases in a row condemned (last: r{release.seq}-v{version}: "
                                   f"{why}): {dict(engines)}"[:600])

    @staticmethod
    def _summary(report: LoadReport, *, version: int, loaded: list[str],
                 failed: Mapping[str, Any] | None = None) -> dict[str, Any]:
        engines = dict((report.detail or {}).get("engines") or {})
        out: dict[str, Any] = {"reload_mode": report.reload_mode, "pause_s": round(float(report.pause_s), 3),
                               "scheme": None, "engines_loaded": sorted(loaded), "engines_failed": dict(failed or {}),
                               "engines": engines}
        rolling = (report.detail or {}).get("rolling")
        if rolling is not None:
            out["rolling"] = rolling
        return out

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
                 direct_stream_enabled: bool = False,
                 pool_zone: str | None = None,
                 direct_stream_config: Any = None,
                 static_entries: Sequence[Any] = (),
                 fanout: int = 2,
                 seeds_per_zone: int = 1,
                 seed_stall_timeout_s: float | None = None,
                 max_seed_reelections: int | None = None,
                 late_joiner_grace_s: float | None = None,
                 on_seed_reelected: Callable[[dict[str, Any]], None] | None = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> None:
        if float(quorum_s) <= 0 or float(poll_s) <= 0:
            raise ValueError("quorum_s and poll_s must be > 0")
        self.store = store
        self.pool = pool
        self.quorum_s = float(quorum_s)
        self.poll_s = float(poll_s)
        self.emit = (lambda *_a, **_k: None) if emit is None else emit
        self.direct_stream_enabled = bool(direct_stream_enabled)
        self.direct_stream_config = direct_stream_config
        self.pool_zone = (
            pool_zone
            if pool_zone is not None
            else (None if direct_stream_config is None else getattr(direct_stream_config, "pool_zone", None))
        )
        self.static_entries = tuple(static_entries)
        self.fanout = max(1, int(fanout))
        self.seeds_per_zone = max(1, min(2, int(seeds_per_zone)))
        self.seed_stall_timeout_s = float(
            seed_stall_timeout_s
            if seed_stall_timeout_s is not None
            else getattr(direct_stream_config, "chunk_timeout_s", 30.0)
        )
        self.stream_timeout_s: float | None = (
            None
            if direct_stream_config is None
            else getattr(direct_stream_config, "stream_timeout_s", None)
        )
        self.max_seed_reelections = max(
            0,
            int(
                max_seed_reelections
                if max_seed_reelections is not None
                else getattr(direct_stream_config, "max_seed_reelections", 2)
            ),
        )
        self.late_joiner_grace_s: float | None = (
            None if late_joiner_grace_s is None else float(late_joiner_grace_s)
        )
        self.on_seed_reelected = on_seed_reelected
        self.last_topology: Any = None
        self.last_reelections: list[dict[str, Any]] = []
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

    def _build_direct_stream_topology(self, up_ids: Sequence[str]) -> tuple[list[Any], Any]:
        from .session_host import collect_pool_fanout_members  # noqa: PLC0415
        from .weight_fanout import build_pool_topology  # noqa: PLC0415

        fanout_members = collect_pool_fanout_members(
            self.pool,
            static_entries=self.static_entries,
            up_ids=up_ids,
            default_pool_zone=self.pool_zone,
        )
        if not fanout_members:
            return [], None
        pool_topo = build_pool_topology(
            fanout_members,
            fanout=self.fanout,
            seeds_per_zone=self.seeds_per_zone,
        )
        return fanout_members, pool_topo

    def _hint_for_engine(
        self,
        engine_id: str,
        *,
        zone_topologies: Mapping[str, Any],
        reelections_by_zone: Mapping[str, int],
        failed_seeds_by_zone: Mapping[str, list[str]],
        caller_hint: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        from .session_host import build_direct_stream_hint  # noqa: PLC0415

        hint: dict[str, Any] = {}
        for zone, ztopo in zone_topologies.items():
            if engine_id in ztopo.members:
                hint = build_direct_stream_hint(
                    ztopo,
                    engine_id,
                    late_joiner_grace_s=self.late_joiner_grace_s,
                    chunk_timeout_s=(
                        self.seed_stall_timeout_s if self.direct_stream_config is not None else None
                    ),
                    stream_timeout_s=self.stream_timeout_s,
                    reelection_attempt=reelections_by_zone.get(zone, 0),
                    failed_seeds=failed_seeds_by_zone.get(zone, ()),
                )
                break
        if not hint:
            if self.pool_zone is not None:
                hint["pool_zone"] = self.pool_zone
            if self.late_joiner_grace_s is not None:
                hint["late_joiner_grace_s"] = self.late_joiner_grace_s
        if caller_hint is not None:
            hint.update(dict(caller_hint))
        return hint if hint else None

    def _check_seed_failover(
        self,
        *,
        seq: int,
        release: PolicyRelease,
        record: Mapping[str, Any],
        now: float,
        members: Mapping[str, Any],
        asked: dict[str, Any],
        on_disk: list[str],
        errors: dict[str, Mapping[str, Any]],
        fanout_members: list[Any],
        zone_topologies: dict[str, Any],
        failed_seeds_by_zone: dict[str, list[str]],
        reelections_by_zone: dict[str, int],
        fallback_zones: set[str],
        seed_progress: dict[str, tuple[int, float]],
        reelection_events: list[dict[str, Any]],
        caller_hint: Mapping[str, Any] | None,
    ) -> None:
        from .session_host import build_direct_stream_hint, reelect_zone_seed  # noqa: PLC0415

        up_set = set(self.pool.up_ids())
        on_disk_set = set(on_disk)

        for zone, ztopo in list(zone_topologies.items()):
            if zone in fallback_zones or not ztopo.seeds:
                continue
            zone_waiting = [eid for eid in asked if eid in ztopo.members]
            if not zone_waiting:
                continue
            seed_id = ztopo.primary_seed
            if seed_id in on_disk_set:
                continue

            fail_reason: str | None = None
            if seed_id not in up_set or seed_id in errors:
                fail_reason = "seed_down"
            else:
                seed_member = members.get(seed_id)
                seed_st = None if seed_member is None else seed_member.agent_stream_status(seq)
                if seed_st is None:
                    fail_reason = "seed_down"
                else:
                    st_name = str(seed_st.get("state") or "idle")
                    if st_name in ("failed", "fallback_store", "aborted"):
                        fail_reason = str(seed_st.get("fallback_reason") or "seed_failed")
                    elif st_name != "ready":
                        cur_chunks = int(seed_st.get("verified_chunks") or 0)
                        prev = seed_progress.get(seed_id)
                        if prev is None or cur_chunks > prev[0]:
                            seed_progress[seed_id] = (cur_chunks, now)
                        elif now - prev[1] >= self.seed_stall_timeout_s:
                            fail_reason = "seed_stalled"

            if fail_reason is None:
                continue

            failed_list = failed_seeds_by_zone.setdefault(zone, [])
            if seed_id not in failed_list:
                failed_list.append(seed_id)

            surviving_waiting = [eid for eid in zone_waiting if eid != seed_id and eid in up_set]
            attempt = reelections_by_zone.get(zone, 0)
            new_ztopo = None
            detail: dict[str, Any] = {}

            if surviving_waiting and attempt < self.max_seed_reelections:
                statuses: dict[str, Mapping[str, Any]] = {}
                for eid in ztopo.members:
                    if eid in failed_list or eid not in up_set:
                        continue
                    m = members.get(eid)
                    st = None if m is None else m.agent_stream_status(seq)
                    if isinstance(st, Mapping):
                        statuses[eid] = st
                new_ztopo, detail = reelect_zone_seed(
                    zone,
                    fanout_members,
                    statuses,
                    failed_seed_id=seed_id,
                    excluded_ids=failed_list,
                    fanout=self.fanout,
                )

            if new_ztopo is not None:
                attempt += 1
                reelections_by_zone[zone] = attempt
                zone_topologies[zone] = new_ztopo
                new_seed_id = new_ztopo.primary_seed
                new_seed_chunks = int((statuses.get(new_seed_id) or {}).get("verified_chunks") or 0)
                seed_progress[new_seed_id] = (new_seed_chunks, now)
                ev = {
                    "seq": seq,
                    "release_version": int(release.version),
                    "pool_zone": zone,
                    "old_seed_id": seed_id,
                    "new_seed_id": new_seed_id,
                    "reason": fail_reason,
                    "attempt": attempt,
                    "candidate_ratios": detail.get("candidate_ratios", {}),
                    "failed_seeds": list(failed_list),
                }
                reelection_events.append(ev)
                self.emit(SEED_REELECTED_EVENT, **ev)
                if self.on_seed_reelected is not None:
                    try:
                        self.on_seed_reelected(dict(ev))
                    except Exception:  # noqa: BLE001
                        pass
                # Push updated Seed & tree topology hints to surviving engines in this zone.
                for eid in surviving_waiting:
                    m = members.get(eid)
                    if m is None:
                        continue
                    updated_hint = build_direct_stream_hint(
                        new_ztopo,
                        eid,
                        late_joiner_grace_s=self.late_joiner_grace_s,
                        chunk_timeout_s=(
                            self.seed_stall_timeout_s if self.direct_stream_config is not None else None
                        ),
                        stream_timeout_s=self.stream_timeout_s,
                        reelection_attempt=attempt,
                        failed_seeds=failed_list,
                    )
                    if caller_hint is not None:
                        updated_hint.update(dict(caller_hint))
                    try:
                        status, ready = m.agent_call(
                            "POST",
                            "/agent/prefetch",
                            {"record": record, "from_store": False, "direct_stream_hint": updated_hint},
                        )
                    except SamplerEngineError:
                        continue
                    if status in PREFETCH_ANSWERED and isinstance(ready, Mapping):
                        asked[eid] = ready
            else:
                fallback_zones.add(zone)
                self.emit(
                    SEED_FALLBACK_EVENT,
                    seq=seq,
                    release_version=int(release.version),
                    pool_zone=zone,
                    reason="seed_lost",
                    affected_nodes=sorted(surviving_waiting),
                    reelections_attempted=attempt,
                    failed_seeds=list(failed_list),
                )
                for eid in surviving_waiting:
                    m = members.get(eid)
                    if m is None:
                        continue
                    fb_hint = {
                        "pool_zone": zone,
                        "failed_seeds": list(failed_list),
                        "fallback_reason": "seed_lost",
                    }
                    try:
                        status, ready = m.agent_call(
                            "POST",
                            "/agent/prefetch",
                            {"record": record, "from_store": True, "direct_stream_hint": fb_hint},
                        )
                    except SamplerEngineError:
                        continue
                    if status in PREFETCH_ANSWERED and isinstance(ready, Mapping):
                        asked[eid] = ready

    def resolve(self, release: PolicyRelease, *, from_store: bool = False,
                direct_stream_hint: Mapping[str, Any] | None = None) -> AgentFetched:
        """Have every engine up fetch ``release`` and wait for the files on their disks
        (module doc); this host's disk is never touched.

        When direct weight streaming is active, elects per-``pool_zone`` Seeds and
        populates topology metadata in ``direct_stream_hint``, monitors Seed health
        for automatic bitmap-ranked Seed re-election on loss/stall, adopts already-ready
        engines without redundant object-store downloads, and emits structured telemetry.
        """
        seq = int(release.seq)
        record = _record(release)
        members = self.pool.members()
        up_ids = list(self.pool.up_ids())
        asked: dict[str, Any] = {}
        errors: dict[str, Mapping[str, Any]] = {}
        on_disk: list[str] = []
        telemetry_by_engine: dict[str, Mapping[str, Any]] = {}
        use_direct = self.direct_stream_enabled or direct_stream_hint is not None

        fanout_members: list[Any] = []
        zone_topologies: dict[str, Any] = {}
        failed_seeds_by_zone: dict[str, list[str]] = {}
        reelections_by_zone: dict[str, int] = {}
        fallback_zones: set[str] = set()
        seed_progress: dict[str, tuple[int, float]] = {}
        reelection_events: list[dict[str, Any]] = []

        if use_direct and not from_store:
            fanout_members, pool_topo = self._build_direct_stream_topology(up_ids)
            self.last_topology = pool_topo
            if pool_topo is not None:
                zone_topologies = dict(pool_topo.zones)
                now_init = self.clock()
                for ztopo in zone_topologies.values():
                    if ztopo.seeds:
                        seed_progress[ztopo.primary_seed] = (0, now_init)
        else:
            self.last_topology = None

        for engine_id in up_ids:
            member = members.get(engine_id)
            if member is None:
                continue
            if use_direct and not from_store:
                stream_info = member.agent_stream_status(seq)
                if (
                    isinstance(stream_info, Mapping)
                    and stream_info.get("enabled")
                    and stream_info.get("state") == "ready"
                    and stream_info.get("on_disk")
                    and (stream_info.get("path") in (None, release.path))
                ):
                    on_disk.append(engine_id)
                    telemetry_by_engine[engine_id] = dict(stream_info)
                    continue
            payload: dict[str, Any] = {"record": record, "from_store": bool(from_store)}
            if use_direct and not from_store:
                engine_hint = self._hint_for_engine(
                    engine_id,
                    zone_topologies=zone_topologies,
                    reelections_by_zone=reelections_by_zone,
                    failed_seeds_by_zone=failed_seeds_by_zone,
                    caller_hint=direct_stream_hint,
                )
                if engine_hint is not None:
                    payload["direct_stream_hint"] = engine_hint
            elif direct_stream_hint is not None:
                payload["direct_stream_hint"] = dict(direct_stream_hint)
            try:
                status, ready = member.agent_call("POST", "/agent/prefetch", payload)
            except SamplerEngineError as error:  # no answer: the pool's own calls take it out
                errors[engine_id] = {"error_kind": "unavailable", "error": str(error)[:300]}
                continue
            if status not in PREFETCH_ANSWERED or not isinstance(ready, Mapping):
                errors[engine_id] = {"error_kind": "refused", "error": f"HTTP {status}: {str(ready)[:300]}"}
                continue
            asked[engine_id] = ready
        began = self.clock()
        late: list[str] = []
        while asked:
            for engine_id, ready in list(asked.items()):
                if ready.get("on_disk"):
                    on_disk.append(engine_id)
                    if ready.get("delivery_source") is not None:
                        telemetry_by_engine[engine_id] = dict(ready)
                    del asked[engine_id]
                elif ready.get("error_kind"):
                    errors[engine_id] = dict(ready)
                    if ready.get("delivery_source") is not None:
                        telemetry_by_engine[engine_id] = dict(ready)
                    del asked[engine_id]
            if not asked:
                break
            now = self.clock()
            if use_direct and not from_store and zone_topologies:
                self._check_seed_failover(
                    seq=seq,
                    release=release,
                    record=record,
                    now=now,
                    members=members,
                    asked=asked,
                    on_disk=on_disk,
                    errors=errors,
                    fanout_members=fanout_members,
                    zone_topologies=zone_topologies,
                    failed_seeds_by_zone=failed_seeds_by_zone,
                    reelections_by_zone=reelections_by_zone,
                    fallback_zones=fallback_zones,
                    seed_progress=seed_progress,
                    reelection_events=reelection_events,
                    caller_hint=direct_stream_hint,
                )
            if now - began >= self.quorum_s:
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
        self.last_reelections = list(reelection_events)
        # recorded only (module doc): the load takes out an engine without the files
        extra_fields = self._direct_stream_event_fields(
            telemetry_by_engine,
            waited_s=self.clock() - began,
            zone_topologies=zone_topologies if (use_direct and not from_store) else None,
            reelection_events=reelection_events if reelection_events else None,
        )
        self.emit(PREFETCH_EVENT, seq=seq, release_version=int(release.version), on_disk=sorted(on_disk),
                  late=late, failed={k: v.get("error_kind") for k, v in errors.items()},
                  waited_s=round(self.clock() - began, 3), from_store=bool(from_store), **extra_fields)
        if on_disk:
            return AgentFetched(release=release, engines=tuple(sorted(on_disk)))
        raise self._error(release, errors, late)

    @staticmethod
    def _direct_stream_event_fields(
        telemetry: Mapping[str, Mapping[str, Any]],
        *,
        waited_s: float,
        zone_topologies: Mapping[str, Any] | None = None,
        reelection_events: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Aggregate direct-stream/fallback observability fields; empty dict when disabled."""
        if not telemetry and not reelection_events:
            return {}
        delivery_sources: dict[str, str] = {}
        fallback_reasons: dict[str, str] = {}
        wan_bytes = 0
        p2p_bytes = 0
        store_bytes = 0
        chunks_resumed = 0
        mbps_values: list[float] = []
        direct_hits = 0
        for eid in sorted(telemetry):
            info = telemetry[eid]
            src = info.get("delivery_source")
            if isinstance(src, str) and src:
                delivery_sources[eid] = src
                if src in (DELIVERY_DIRECT_WAN, DELIVERY_P2P_FANOUT):
                    direct_hits += 1
            reason = info.get("fallback_reason")
            if isinstance(reason, str) and reason:
                fallback_reasons[eid] = reason
            wan_bytes += int(info.get("wan_bytes") or 0)
            p2p_bytes += int(info.get("p2p_bytes") or 0)
            store_bytes += int(info.get("store_bytes") or 0)
            chunks_resumed += int(info.get("chunks_resumed") or 0)
            val = info.get("effective_mbps")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                mbps_values.append(float(val))
        if not delivery_sources:
            if not reelection_events:
                return {}
            out_only: dict[str, Any] = {"seed_reelections": [dict(e) for e in reelection_events]}
            if zone_topologies:
                out_only["elected_seeds"] = {
                    z: list(t.seeds) for z, t in sorted(zone_topologies.items()) if t.seeds
                }
            return out_only
        unique_sources = set(delivery_sources.values())
        if DELIVERY_STORE_FALLBACK in unique_sources:
            summary_source = DELIVERY_STORE_FALLBACK
        elif DELIVERY_P2P_FANOUT in unique_sources:
            summary_source = DELIVERY_P2P_FANOUT
        else:
            summary_source = DELIVERY_DIRECT_WAN
        summary_fallback: str | None = None
        if fallback_reasons:
            summary_fallback = next(iter(fallback_reasons.values()))
        total_bytes = wan_bytes + p2p_bytes + store_bytes
        if mbps_values:
            effective_mbps = round(sum(mbps_values) / len(mbps_values), 3)
        elif total_bytes > 0 and waited_s > 0:
            effective_mbps = round(total_bytes / (1_000_000.0 * max(waited_s, 1e-6)), 3)
        else:
            effective_mbps = 0.0
        out: dict[str, Any] = {
            "delivery_source": summary_source,
            "fallback_reason": summary_fallback,
            "delivery_sources": delivery_sources,
            "fallback_reasons": fallback_reasons,
            "direct_hit_rate": round(direct_hits / len(delivery_sources), 4),
            "effective_mbps": effective_mbps,
            "chunks_resumed": chunks_resumed,
            "wan_bytes": wan_bytes,
            "p2p_bytes": p2p_bytes,
            "fanout_bytes": p2p_bytes,
            "store_bytes": store_bytes,
        }
        if zone_topologies:
            out["elected_seeds"] = {
                z: list(t.seeds) for z, t in sorted(zone_topologies.items()) if t.seeds
            }
        if reelection_events:
            out["seed_reelections"] = [dict(e) for e in reelection_events]
        return out

    @staticmethod
    def _error(release: PolicyRelease, errors: Mapping[str, Mapping[str, Any]], late: list[str]) -> Exception:
        """The follower's error when no engine has the files (module doc)."""
        name = f"r{release.seq}-v{release.version}"
        kinds = {str(e.get("error_kind")) for e in errors.values()}
        detail = {k: f"{v.get('error_kind')}: {str(v.get('error'))[:200]}" for k, v in errors.items()}
        if not errors and not late:
            return ReleaseIncomplete(f"{name}: no engine is up to fetch it")
        if kinds <= set(_NO_ANSWER):  # no agent answered the request: no download failed, read again later
            return ReleaseIncomplete(f"{name}: no engine's agent took the fetch ({detail or {'late': late}})")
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

