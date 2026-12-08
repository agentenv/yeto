"""The engine agent: the process next to the inference server on an engine node of
a session host (the host runs the agentic sessions and owns every write; the
engine nodes only serve generations).

The host decides when weights change (the ``turn`` weight switch loads a release
between model calls), but it has no cards and does not hold the weights. The agent
does the node-local half of every release:

* it starts and watches the node's engine (``build_engine(spec)``, the same adapter
  and start checks as an engine sampler: the ROCm card check, the score_centering
  environment check);
* ``prefetch``: download a release into the node's cache in the background
  (:class:`~.policy_release.PolicyReleaseStore` and its ``_Fetch``), then check the
  files against the record (:func:`~.policy_release.check_release_files`);
* ``load``: load a release that is on disk and run the post-load checks
  (:class:`~.sampler_checks.PortReleaseLoader` over
  :class:`~.sampler_checks.PostLoadChecks`), exactly as an engine sampler does;
* ``attach``: make sure the engine serves a release (download it first when it is
  not on disk), for the host pool's start and re-admission;
* ``mark_served``: drop the other downloads once the host settled on a release.

State (:meth:`EngineAgent.state`): ``engine_id``, ``incarnation``, ``served``
(``seq``, ``version``, ``policy_hash`` of what the engine serves; None while it
serves nothing checked), ``checked`` (the engine serves ``served`` and every
post-load check passed), ``on_disk`` (the seqs whose files are in the cache and
checked), ``downloading``, ``base_fingerprint`` and ``last_error``.

Self-healing: when the engine process exits on its own (the server adapter's own
exit check), the agent restarts it on the release it was last ordered to serve and
runs the checks again; ``checked`` is false until they pass. The loader counts
failed loads and checks in a row (``max_consecutive_load_failures``, the sampler's
breaker); at the limit the agent goes fatal and its process exits non-zero, so the
node's lifecycle manager replaces the node.

``start_on_latest``: the agent reads the newest release and starts the engine on it
(resolved on this node; the host never resolves a release).

The HTTP surface is :mod:`.engine_agent_entry`; the host side is the ``vllm-agent``
adapter (``yeto.rl.adapters.sampler_engines.vllm_agent``).
"""

from __future__ import annotations

import os
import signal
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .object_store import is_fatal_store_error
from .policy_release import (
    PolicyRelease,
    PolicyReleaseError,
    ReleaseDigestMismatch,
    ReleaseIncomplete,
    ReleaseNotLoaded,
    _Fetch,
    check_release_files,
    checkpoint_fingerprint,
)
from .release_delta import ReleaseDeltaError
from .sampler_checks import PortReleaseLoader, PostLoadChecks, SamplerLoadFatal
from .sampler_engine import SamplerEngineError

SECRET_HEADER = "X-Yeto-Agent-Secret"  # every request carries the shared secret in this header
DEBUG_ENV = "YETO_ENGINE_AGENT_DEBUG"  # "1": the debug endpoints are served
DEFAULT_POLL_S = 5.0

# error kinds of a fetch (``ready``) and of a load; the host maps them back to the
# follower's errors (``vllm_agent.release_error``)
INCOMPLETE = "incomplete"  # not all files in the store yet: try again later
DELTA = "delta"  # a delta release did not rebuild to the released files
DIGEST = "digest"  # a full release whose files are not the released ones
DOWNLOAD = "download"  # the transfer failed: try again later
FATAL = "fatal"  # the store refused the node (credentials, no such bucket), or the agent is going down
NOT_ON_DISK = "not_on_disk"  # a load of a release whose files are not in the cache
NOT_LOADED = "not_loaded"  # the loader refused the release or a post-load check failed
NOT_SERVED = "not_served"  # mark_served of a release the engine does not serve
VERSION_MISMATCH = "version_mismatch"  # attach to the start weights at another version
ERROR = "error"  # anything else
FETCH_ERROR_KINDS = (INCOMPLETE, DELTA, DIGEST, DOWNLOAD, FATAL)

START_EVENT = "rl_engine_agent_start"
PREFETCH_EVENT = "rl_engine_agent_prefetch"
FETCHED_EVENT = "rl_engine_agent_fetched"
LOADED_EVENT = "rl_engine_agent_loaded"
LOAD_FAILED_EVENT = "rl_engine_agent_load_failed"
EXITED_EVENT = "rl_engine_agent_engine_exited"
RESTARTED_EVENT = "rl_engine_agent_engine_restarted"
MARK_SERVED_EVENT = "rl_engine_agent_mark_served"
FATAL_EVENT = "rl_engine_agent_fatal"
START_ON_LATEST_EVENT = "rl_engine_agent_start_on_latest"
DEBUG_KILL_EVENT = "rl_engine_agent_debug_kill"


class AgentError(Exception):
    """A refused or failed agent call: ``status`` (the HTTP status) and ``body``
    (a JSON object with at least ``error_kind`` and ``message``)."""

    def __init__(self, status: int, error_kind: str, message: str, **fields: Any) -> None:
        super().__init__(message)
        self.status = int(status)
        self.body = {"error_kind": error_kind, "message": str(message)[:2000], **fields}


class AgentStartError(RuntimeError):
    """The engine did not come up checked at the agent's start (no served weights to
    fall back to): the process exits non-zero."""


def fetch_error_kind(error: BaseException) -> str:
    """The error kind of a failed fetch (module constants)."""
    if isinstance(error, ReleaseIncomplete):
        return INCOMPLETE
    if isinstance(error, ReleaseDigestMismatch):
        return DIGEST
    if isinstance(error, ReleaseDeltaError):
        return DELTA
    if is_fatal_store_error(error):
        return FATAL
    return DOWNLOAD


def release_of(record: Any) -> PolicyRelease:
    """The release of a request's ``record`` (a release record object)."""
    if not isinstance(record, Mapping):
        raise AgentError(400, ERROR, f"record must be a release record object, got {type(record).__name__}")
    try:
        return PolicyRelease.from_record(dict(record))
    except (PolicyReleaseError, TypeError, ValueError) as error:
        raise AgentError(400, ERROR, f"not a release record: {error}") from None


def record_of(release: PolicyRelease) -> dict[str, Any]:
    return asdict(release)


def engine_exit(engine: Any) -> str | None:
    """Why the node's engine stopped serving on its own, else None. A server
    adapter's own check (``ServerEngine._check_alive``: the process exited while
    serving; it also ends the dead server's process group and records
    ``last_exit``); an engine without one stopped when it serves no version."""
    check = getattr(engine, "_check_alive", None)
    if callable(check):
        if getattr(engine, "_process", True) is None:
            return "the engine process is not running"
        try:
            check()
        except SamplerEngineError as error:
            return str(error)
        return None
    return None if engine.served_version() is not None else "the engine serves no version"


@dataclass(frozen=True)
class Target:
    """What the engine is to serve: ``release`` (None: the start weights at
    ``directory``, the engine's base when that is None too) at ``version``."""

    release: PolicyRelease | None
    directory: Path | None
    version: int

    @property
    def seq(self) -> int | None:
        return None if self.release is None else int(self.release.seq)

    def describe(self) -> dict[str, Any]:
        return {"seq": self.seq, "version": int(self.version),
                "policy_hash": None if self.release is None else self.release.policy_hash}


class AgentFetch:
    """One background download (:class:`~.policy_release._Fetch`) followed by the
    check of the files against the record. ``done`` is set once both ended;
    ``error`` / ``error_kind`` say why the release is not on disk."""

    def __init__(self, release: PolicyRelease, *, from_store: bool) -> None:
        self.release = release
        self.from_store = bool(from_store)
        self.fetch = _Fetch(release)
        self.done = threading.Event()
        self.directory: Path | None = None
        self.error: BaseException | None = None
        self.error_kind: str | None = None
        self.seconds = 0.0
        self.verify_s = 0.0

    def start(self, releases: Any, *, timer: Callable[[], float],
              on_done: Callable[["AgentFetch"], None]) -> None:
        self.fetch.start(releases, from_store=self.from_store, timer=timer)

        def verify() -> None:
            self.fetch.done.wait()
            self.seconds = self.fetch.seconds
            error = self.fetch.error
            if error is None and self.fetch.directory is not None:
                began = timer()
                try:
                    check_release_files(self.release, self.fetch.directory)
                    self.directory = Path(self.fetch.directory)
                except BaseException as failed:  # noqa: BLE001 - reported by ready()
                    error = failed
                self.verify_s = round(timer() - began, 3)
            if error is not None:
                self.error, self.error_kind = error, fetch_error_kind(error)
            self.done.set()
            on_done(self)

        threading.Thread(target=verify, name=f"engine-agent-verify-r{self.release.seq}", daemon=True).start()

    def on_disk(self) -> bool:
        return self.done.is_set() and self.error is None and self.directory is not None and self.directory.is_dir()

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"seq": int(self.release.seq), "on_disk": self.on_disk(),
                               "downloading": not self.done.is_set(), "error_kind": self.error_kind,
                               "error": None if self.error is None else f"{type(self.error).__name__}: {self.error}"[:600]}
        if self.error is not None and getattr(self.error, "file", None) is not None:
            out["file"] = self.error.file
        if self.done.is_set():
            out["download_s"] = self.seconds
            out["verify_s"] = self.verify_s
        return out


class EngineAgent:
    """The agent (module doc). ``engine``: the node's engine adapter (not started);
    ``releases``: a :class:`~.policy_release.PolicyReleaseStore` (or the same
    ``latest`` / ``resolve`` / ``mark_served`` / ``serving`` surface); ``emit(event,
    **fields)`` writes the tape. ``on_fatal(reason)`` runs once when the agent goes
    fatal (the entry ends the process). ``exited(engine)``: why the engine stopped
    on its own (default :func:`engine_exit`)."""

    def __init__(self, engine: Any, releases: Any, *, engine_id: str, incarnation: str,
                 emit: Callable[..., None], checks: PostLoadChecks | None = None,
                 base_dir: str | os.PathLike[str] | None = None, base_version: int = 0,
                 start_on_latest: bool = False, max_consecutive_load_failures: int = 3,
                 expected_selection_sha256: str | None = None, expected_trainable_sha256: str | None = None,
                 poll_s: float = DEFAULT_POLL_S, on_fatal: Callable[[str], None] | None = None,
                 exited: Callable[[Any], str | None] = engine_exit,
                 timer: Callable[[], float] = time.perf_counter, wall: Callable[[], float] = time.time) -> None:
        if float(poll_s) <= 0:
            raise ValueError("poll_s must be > 0")
        self.engine = engine
        self.releases = releases
        self.engine_id = str(engine_id)
        self.incarnation = str(incarnation)
        self.emit = emit
        self.loader = PortReleaseLoader(engine, checks or PostLoadChecks(), emit,
                                        max_consecutive_failures=int(max_consecutive_load_failures),
                                        expected_selection_sha256=expected_selection_sha256,
                                        expected_trainable_sha256=expected_trainable_sha256)
        self.base_dir = None if base_dir is None else Path(base_dir)
        self.base_version = int(base_version)
        self.start_on_latest = bool(start_on_latest)
        self.poll_s = float(poll_s)
        self.on_fatal = on_fatal
        self._exited_of = exited
        self.timer = timer
        self.wall = wall
        self.base_fingerprint = checkpoint_fingerprint(
            self.base_dir or getattr(getattr(engine, "config", None), "base_dir", None))
        self._lock = threading.RLock()  # the fields below
        self._op = threading.Lock()  # one engine operation at a time (boot, load, attach, heal)
        self._busy: str | None = None  # the engine operation that runs
        self._fetches: dict[int, AgentFetch] = {}
        self._running: AgentFetch | None = None  # the download that runs (one at a time: they prune the cache)
        self._queued: tuple[PolicyRelease, bool] | None = None  # the next one, newest wins
        self.served: Target | None = None  # what the engine serves, checked (None: nothing checked)
        self._ordered: Target | None = None  # what the agent was last told to serve (self-healing restarts it)
        self._start: Target | None = None  # the start weights (base, or the newest release with start_on_latest)
        self._exited: str | None = None  # why the engine stopped on its own, until it is restarted
        self.last_error: dict[str, Any] | None = None
        self.fatal: str | None = None
        self.fatal_error: BaseException | None = None  # what made the agent fatal (its breaker's stop reason)
        self.fatal_event = threading.Event()
        self.restarts = 0
        self._stop = threading.Event()
        self._monitor: threading.Thread | None = None

    # ------------------------------------------------------------------ state
    @property
    def checked(self) -> bool:
        with self._lock:
            return self.served is not None and self.loader.ready and self._exited is None and self.fatal is None

    def state(self) -> dict[str, Any]:
        with self._lock:
            on_disk = sorted(seq for seq, fetch in self._fetches.items() if fetch.on_disk())
            running = self._running
            return {
                "engine_id": self.engine_id, "incarnation": self.incarnation,
                "served": None if self.served is None else self.served.describe(),
                "checked": self.checked, "on_disk": on_disk,
                "downloading": None if running is None or running.done.is_set() else int(running.release.seq),
                "queued": None if self._queued is None else int(self._queued[0].seq),
                "base_fingerprint": self.base_fingerprint, "last_error": self.last_error,
                "ordered": None if self._ordered is None else self._ordered.describe(),
                "busy": self._busy, "engine_exited": self._exited, "restarts": self.restarts,
                "load_failures": self.loader.failures,
                "max_consecutive_load_failures": self.loader.max_consecutive_failures,
                "start_on_latest": self.start_on_latest, "fatal": self.fatal,
            }

    def _note_error(self, kind: str, message: str, **fields: Any) -> None:
        with self._lock:
            self.last_error = {"kind": kind, "message": str(message)[:600], "time_unix": round(self.wall(), 3),
                               **fields}

    def _go_fatal(self, reason: str, error: BaseException | None = None) -> None:
        with self._lock:
            if self.fatal is not None:
                return
            self.fatal = str(reason)[:600]
            self.fatal_error = error
        self._note_error(FATAL, reason)
        self.emit(FATAL_EVENT, engine_id=self.engine_id, reason=self.fatal)
        self.fatal_event.set()
        self._stop.set()
        if self.on_fatal is not None:
            self.on_fatal(self.fatal)

    def _check_not_fatal(self) -> None:
        if self.fatal is not None:
            raise AgentError(503, FATAL, f"the agent is going down: {self.fatal}")

    # ------------------------------------------------------------------ fetch
    def prefetch(self, record: Any, *, from_store: bool = False) -> dict[str, Any]:
        """Start the background download of ``record`` (nothing when it is on disk or
        downloading; a failed one starts again); returns :meth:`ready` of it."""
        self._check_not_fatal()
        release = release_of(record)
        self._prefetch(release, from_store=bool(from_store))
        return self.ready(int(release.seq))

    def _prefetch(self, release: PolicyRelease, *, from_store: bool = False) -> AgentFetch | None:
        """The fetch of ``release`` once it started (None while another download runs:
        it is queued and starts when that one ends)."""
        seq = int(release.seq)
        with self._lock:
            fetch = self._fetches.get(seq)
            if fetch is not None and fetch.release.path == release.path:
                if not fetch.done.is_set() or (fetch.on_disk() and not from_store):
                    return fetch  # downloading, or on disk: nothing to start
            if self._running is not None and not self._running.done.is_set():
                if int(self._running.release.seq) != seq:
                    self._queued = (release, from_store)
                return None
            fetch = AgentFetch(release, from_store=from_store)
            self._fetches[seq] = fetch
            self._running = fetch
        self.emit(PREFETCH_EVENT, engine_id=self.engine_id, seq=seq, release_version=int(release.version),
                  from_store=bool(from_store))
        fetch.start(self.releases, timer=self.timer, on_done=self._fetched)
        return fetch

    def _fetched(self, fetch: AgentFetch) -> None:
        self.emit(FETCHED_EVENT, engine_id=self.engine_id, **fetch.describe())
        if fetch.error is not None:
            self._note_error(fetch.error_kind or DOWNLOAD, f"{type(fetch.error).__name__}: {fetch.error}",
                             seq=int(fetch.release.seq))
        with self._lock:
            queued, self._queued = self._queued, None
        if queued is not None:
            self._prefetch(queued[0], from_store=queued[1])

    def ready(self, seq: int) -> dict[str, Any]:
        """Whether release ``seq`` is on disk, still downloading, queued, or why not."""
        with self._lock:
            fetch = self._fetches.get(int(seq))
            queued = self._queued is not None and int(self._queued[0].seq) == int(seq)
        if fetch is None:
            return {"seq": int(seq), "known": queued, "on_disk": False, "downloading": False, "queued": queued,
                    "error_kind": None, "error": None}
        return {"known": True, "queued": queued, **fetch.describe()}

    def _on_disk(self, release: PolicyRelease) -> AgentFetch | None:
        with self._lock:
            fetch = self._fetches.get(int(release.seq))
        if fetch is None or fetch.release.path != release.path or not fetch.on_disk():
            return None
        return fetch

    # ------------------------------------------------------------------ load
    def load(self, record: Any) -> dict[str, Any]:
        """Load a release whose files are on disk and check it (409 when they are not)."""
        release = release_of(record)
        with self._op:
            self._check_not_fatal()
            fetch = self._on_disk(release)
            if fetch is None:
                raise AgentError(409, NOT_ON_DISK, f"release r{release.seq}-v{release.version} is not on this "
                                 "node's disk: prefetch it and wait for ready", ready=self.ready(int(release.seq)))
            report = self._serve(Target(release, fetch.directory, int(release.version)), op="load")
        return {"report": report, "state": self.state()}

    def attach(self, record: Any, version: int | None = None) -> tuple[int, dict[str, Any]]:
        """Make sure the engine serves ``record`` (None: its start weights), checked.
        ``(202, ready)`` while the release downloads (call again); ``(200, ...)`` once
        it is served. ``version``: the version the caller expects of the start weights."""
        release = None if record is None else release_of(record)
        with self._op:
            self._check_not_fatal()
            if release is None:
                target = self._start
                if target is None:
                    raise AgentError(503, ERROR, "the agent has not started its engine yet")
                if version is not None and int(version) != target.version:
                    raise AgentError(409, VERSION_MISMATCH, f"the start weights are v{target.version}, the caller "
                                     f"expects v{int(version)}; attach with the release record instead",
                                     start=target.describe())
            else:
                if version is not None and int(version) != int(release.version):
                    raise AgentError(400, ERROR, f"version {version} is not the record's {release.version}")
                if self._serves(Target(release, None, int(release.version))):
                    return 200, {"attached": True, "report": None, "state": self.state()}
                fetch = self._on_disk(release)
                if fetch is None:
                    with self._lock:
                        known = self._fetches.get(int(release.seq))
                    if known is not None and known.done.is_set() and known.error is not None:
                        retry = known.error_kind in (INCOMPLETE, DOWNLOAD)
                        ready = self.ready(int(release.seq))
                        if not retry:
                            raise AgentError(422, known.error_kind or DOWNLOAD,
                                             ready.get("error") or "the download failed", ready=ready,
                                             **({"file": ready["file"]} if "file" in ready else {}))
                    self._prefetch(release)
                    return 202, {"attached": False, "ready": self.ready(int(release.seq))}
                target = Target(release, fetch.directory, int(release.version))
            if self._serves(target):
                return 200, {"attached": True, "report": None, "state": self.state()}
            report = self._serve(target, op="attach")
        return 200, {"attached": True, "report": report, "state": self.state()}

    def _serves(self, target: Target) -> bool:
        with self._lock:
            served = self.served
        return (self.checked and served is not None and served.seq == target.seq
                and served.version == target.version
                and (target.release is None or served.release == target.release))

    def _serve(self, target: Target, *, op: str) -> dict[str, Any]:
        """Load ``target`` and check it (the op lock is held). A release the loader
        refuses before touching the engine leaves the order where it was."""
        with self._lock:
            previous, self._ordered, self._busy = self._ordered, target, op
            served, self.served = self.served, None
        began = self.timer()
        try:
            if target.release is None:
                self.loader.start(target.directory, target.version)
            else:
                assert target.directory is not None, "a release is loaded from its directory on this node"
                self.loader(target.release, target.directory)
        except ReleaseNotLoaded as error:
            touched = not (error.reason.startswith("release_refused") or error.reason == "scheme_mismatch")
            with self._lock:
                if not touched:  # the engine still serves what it served, checked
                    self._ordered, self.served = previous, served
            self._note_error(NOT_LOADED, str(error), reason=error.reason, seq=target.seq)
            self.emit(LOAD_FAILED_EVENT, engine_id=self.engine_id, op=op, reason=error.reason, **target.describe())
            raise AgentError(422, NOT_LOADED, str(error), reason=error.reason, fields=_plain(error.fields),
                             engine_touched=touched) from None
        except SamplerLoadFatal as error:
            self._go_fatal(str(error), error)
            raise AgentError(503, FATAL, str(error)) from None
        except AgentError:
            raise
        except Exception as error:  # noqa: BLE001 - an overlay / merge that failed: reported, the engine is not checked
            self._note_error(ERROR, f"{type(error).__name__}: {error}", seq=target.seq)
            self.emit(LOAD_FAILED_EVENT, engine_id=self.engine_id, op=op, reason="error",
                      error=f"{type(error).__name__}: {error}"[:300], **target.describe())
            raise AgentError(500, ERROR, f"{type(error).__name__}: {error}") from None
        finally:
            with self._lock:
                self._busy = None
        with self._lock:
            self.served = target
            self._exited = None
        if target.release is not None:
            # the served release's files are what a restart reads: no download prunes them
            # (mark_served drops the other downloads once the host settled on it)
            try:
                self.releases.serving = target.release.path
            except AttributeError:
                pass
        report = dict(self.loader.last_load or {})
        self.emit(LOADED_EVENT, engine_id=self.engine_id, op=op, load_s=round(self.timer() - began, 3),
                  reload_mode=report.get("reload_mode"), **target.describe())
        return _plain(report)

    # ------------------------------------------------------------------ cache
    def mark_served(self, seq: int) -> dict[str, Any]:
        """The host settled on release ``seq``: drop the other downloads."""
        with self._lock:
            served = self.served
        if served is None or served.seq != int(seq) or served.release is None:
            raise AgentError(409, NOT_SERVED, f"release seq {seq} is not what this engine serves "
                             f"({None if served is None else served.describe()})")
        mark = getattr(self.releases, "mark_served", None)
        if callable(mark):
            mark(served.release)
        with self._lock:
            self._fetches = {s: f for s, f in self._fetches.items() if s == int(seq) or not f.done.is_set()}
        self.emit(MARK_SERVED_EVENT, engine_id=self.engine_id, seq=int(seq))
        return {"marked": int(seq), "state": self.state()}

    # ------------------------------------------------------------------ start
    def boot(self) -> dict[str, Any]:
        """Start the engine on its start weights and check it: the base, or with
        ``start_on_latest`` the newest release, resolved on this node. Raises
        :class:`AgentStartError` when it does not come up checked."""
        latest = None
        if self.start_on_latest:
            latest = self.releases.latest()
        try:
            if latest is None:
                target = Target(None, self.base_dir, self.base_version)
            else:
                fetch = self._prefetch(latest)
                assert fetch is not None  # nothing else downloads before the start
                fetch.done.wait()
                if fetch.error is not None:
                    raise AgentStartError(f"start_on_latest: release r{latest.seq}-v{latest.version} could not be "
                                          f"fetched ({fetch.error_kind}): {fetch.error}")
                target = Target(latest, fetch.directory, int(latest.version))
                self.emit(START_ON_LATEST_EVENT, engine_id=self.engine_id, seq=int(latest.seq),
                          base_version=int(latest.version), base_dir=str(fetch.directory))
            with self._op:
                self._start = target
                report = self._serve(target, op="boot")
        except AgentError as error:
            raise AgentStartError(f"the engine failed its start checks: {error}") from None
        self.emit(START_EVENT, engine_id=self.engine_id, incarnation=self.incarnation,
                  start=target.describe(), base_fingerprint=self.base_fingerprint,
                  identity=_plain(asdict(self.engine.identity)) if hasattr(self.engine, "identity") else None)
        return report

    # ------------------------------------------------------------------ self-healing
    def heal_once(self) -> str | None:
        """One look at the engine: when it exited on its own, restart it on the release
        it was last ordered to serve and check it. Returns ``"restarted"``,
        ``"failed"`` or None (nothing to do, or another operation runs)."""
        if self.fatal is not None or not self._op.acquire(blocking=False):
            return None
        try:
            with self._lock:
                target, exited = self._ordered, self._exited
            if target is None:
                return None
            if exited is None:
                why = self._exited_of(self.engine)
                if why is None:
                    return None
                with self._lock:
                    self._exited, self.served = why, None
                last_exit = getattr(self.engine, "last_exit", None)
                self.emit(EXITED_EVENT, engine_id=self.engine_id, reason=str(why)[:300],
                          last_exit=_plain(last_exit) if last_exit else None, **target.describe())
                self._note_error("engine_exited", why)
            try:
                self._serve(target, op="heal")
            except AgentError:
                return "failed"
            with self._lock:
                self.restarts += 1
            self.emit(RESTARTED_EVENT, engine_id=self.engine_id, restarts=self.restarts, **target.describe())
            return "restarted"
        finally:
            self._op.release()

    def start_monitor(self) -> "EngineAgent":
        def loop() -> None:
            while not self._stop.wait(self.poll_s):
                try:
                    self.heal_once()
                except Exception as error:  # noqa: BLE001 - the watcher never dies of one look
                    print(f"[engine-agent] heal check failed: {type(error).__name__}: {error}"[:400], flush=True)

        self._monitor = threading.Thread(target=loop, name="engine-agent-monitor", daemon=True)
        self._monitor.start()
        return self

    def stop(self) -> None:
        """Stop watching and stop the engine."""
        self._stop.set()
        if self._monitor is not None:
            self._monitor.join(timeout=self.poll_s + 5.0)
        try:
            self.engine.stop()
        except Exception as error:  # noqa: BLE001 - stopping
            print(f"[engine-agent] engine stop failed: {error}", flush=True)

    # ------------------------------------------------------------------ debug
    def kill_engine(self) -> dict[str, Any]:
        """Kill the engine process as a crash would (SIGKILL to the server's leader;
        the exit check then ends its process group). Debug endpoint only."""
        process = getattr(self.engine, "_process", None)
        pid = getattr(process, "pid", None)
        if isinstance(pid, int) and pid > 0:
            os.kill(pid, signal.SIGKILL)
            killed: Any = pid
        else:
            crash = getattr(self.engine, "crash", None)
            if not callable(crash):
                raise AgentError(409, ERROR, "the engine has no process to kill")
            crash()
            killed = "crash()"
        self.emit(DEBUG_KILL_EVENT, engine_id=self.engine_id, killed=killed)
        return {"killed": killed}


def _plain(value: Any) -> Any:
    """``value`` with every Path / tuple / set made JSON-friendly (for answers and the tape)."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
