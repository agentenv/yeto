"""Engine registration in the run store: how the engines of an engine pool reach
their session host.

An engine pool (``role: engine`` of a pool config, :mod:`yeto.launch.nc.engine_role`)
supplies the engines of a session host whose spec says ``session_host.engines.pool``.
Its nodes come and go (lease ends, reclaims, replacements); the host must add each new
engine to its :class:`~.engine_pool.EnginePool` and take out each one that left. Nothing
of the buffer moves: an engine node owns no shard, no lease and no sandbox, so a
replacement fences nothing, writes no handoff and sweeps nothing (the session host owns them). The only record
is this one:

* the engine agent on the node (:mod:`.engine_agent_entry`, ``engine_agent.register``)
  writes ``sample-buffer/engine-members/<engine_id>.<incarnation>.json`` in the member
  store (the store of the spec's ``buffer_root`` / ``store``) once its engine started
  checked, rewrites it every ``heartbeat_s`` (``beat`` counts up) and writes it a last
  time with ``state: "left"`` when it stops (:class:`EngineRegistration`). The record
  holds the engine's two endpoints as the session host reaches them: the host ends of
  the node's reverse tunnels (``http://127.0.0.1:<port>``);
* the session host polls the records (:class:`EngineRegistry`): a live record of an
  engine it does not have is built (``build(record)``: the ``vllm-agent`` adapter of
  :func:`~.session_host.agent_engine_spec` for ``record.entry``) and admitted with
  ``pool.add`` (which attaches it to the release the pool serves); a record that says
  ``left``, that is gone, or whose ``beat`` has not moved for ``stale_s`` (by the host's
  own clock: no clock skew between machines counts) takes its engine out with
  ``pool.mark_down`` (an engine marked down comes back only through a new ``pool.add``:
  a beat that moves again, or a new incarnation). A record first seen is fresh when its
  ``heartbeat_at`` is within ``stale_s`` of the host's wall clock, else it waits for its
  next beat.

A record is refused (an event, never admitted) unless both endpoints are
``http://127.0.0.1:<port>`` and, with the host's ``engines.pool`` port ranges, the
vLLM port lies in ``vllm_ports`` and the agent port is the agent port of the same
shard: the host sends the agents' shared secret to these endpoints, and the vLLM
dev-mode routes have no authentication, so nothing in the store may point the host
elsewhere.

Engines are admitted on their own threads (an attach may wait for a release download);
one admission per engine at a time, a failed one is tried again after ``retry_s``.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

ENGINE_MEMBERS_DIR = "sample-buffer/engine-members"
UP, LEFT = "up", "left"
LOOPBACK = "127.0.0.1"
DEFAULT_HEARTBEAT_S = 30.0
DEFAULT_POLL_S = 15.0
DEFAULT_STALE_S = 180.0  # six missed beats: a node that is gone, not a slow store write
DEFAULT_RETRY_S = 30.0
STOP_JOIN_S = 10.0
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")
_INCARNATION = re.compile(r"[A-Za-z0-9_-]{1,64}")

# the agent's events (its tape) and the host's
AGENT_REGISTERED_EVENT = "rl_engine_agent_registered"
AGENT_REGISTER_FAILED_EVENT = "rl_engine_agent_register_failed"
AGENT_DEREGISTERED_EVENT = "rl_engine_agent_deregistered"
HOST_ADDED_EVENT = "rl_session_host_engine_added"
HOST_ADD_FAILED_EVENT = "rl_session_host_engine_add_failed"
HOST_DOWN_EVENT = "rl_session_host_engine_down"
HOST_REFUSED_EVENT = "rl_session_host_engine_record_refused"
HOST_READ_FAILED_EVENT = "rl_session_host_engine_records_unread"


class RegistrationError(ValueError):
    """An ``engine_agent.register`` section or an engine record that is not valid."""


def record_key(engine_id: str, incarnation: str) -> str:
    return f"{ENGINE_MEMBERS_DIR}/{engine_id}.{incarnation}.json"


def loopback_url(value: Any, what: str) -> tuple[str, int]:
    """``(url, port)`` of ``http://127.0.0.1:<port>``; RegistrationError otherwise."""
    text = str(value or "").strip().rstrip("/")
    try:
        url = urlsplit(text)
        port = url.port
    except ValueError:
        url, port = None, None
    if url is None or url.scheme != "http" or url.hostname != LOOPBACK or port is None or url.path \
            or url.query or url.username or url.password:
        raise RegistrationError(f"{what} must be http://{LOOPBACK}:<port> (the host end of the engine node's "
                                f"reverse tunnel), got {value!r}")
    return text, int(port)


@dataclass(frozen=True)
class EngineRecord:
    """One engine incarnation's record (module doc)."""

    engine_id: str
    incarnation: str
    vllm: str
    agent: str
    state: str
    joined_at: float
    heartbeat_at: float
    beat: int
    left_at: float | None = None
    leave_reason: str | None = None

    @property
    def key(self) -> str:
        return record_key(self.engine_id, self.incarnation)

    @property
    def entry(self) -> Any:
        """The engine as a ``session_host.engines.static`` entry (the input of
        :func:`~.session_host.agent_engine_spec`)."""
        from .session_host import EngineEntry  # noqa: PLC0415

        return EngineEntry(id=self.engine_id, vllm=self.vllm, agent=self.agent)

    def as_dict(self) -> dict[str, Any]:
        return {"engine_id": self.engine_id, "incarnation": self.incarnation, "vllm": self.vllm,
                "agent": self.agent, "state": self.state, "joined_at": self.joined_at,
                "heartbeat_at": self.heartbeat_at, "beat": self.beat, "left_at": self.left_at,
                "leave_reason": self.leave_reason}

    @classmethod
    def parse(cls, doc: Any, *, ports: Any = None) -> EngineRecord:
        """A record read from the store; RegistrationError when it is malformed or
        names an endpoint the host must not call (module doc). ``ports``: the host's
        ``engines.pool`` (:class:`~.session_host.EnginePorts`)."""
        if not isinstance(doc, Mapping):
            raise RegistrationError("an engine record must be a JSON object")
        engine_id, incarnation = doc.get("engine_id"), doc.get("incarnation")
        if not isinstance(engine_id, str) or not _ID.fullmatch(engine_id):
            raise RegistrationError(f"engine_id must be a label of [A-Za-z0-9_.-], got {engine_id!r}")
        if not isinstance(incarnation, str) or not _INCARNATION.fullmatch(incarnation):
            raise RegistrationError(f"incarnation must be a label of [A-Za-z0-9_-], got {incarnation!r}")
        vllm, vllm_port = loopback_url(doc.get("vllm"), "vllm")
        agent, agent_port = loopback_url(doc.get("agent"), "agent")
        if vllm_port == agent_port:
            raise RegistrationError(f"vllm and agent are the same port {vllm_port}")
        if ports is not None:
            lo, hi = ports.vllm_ports
            if not lo <= vllm_port <= hi:
                raise RegistrationError(f"vllm port {vllm_port} is outside session_host.engines.pool.vllm_ports "
                                        f"{lo}-{hi}")
            want = ports.agent_ports[0] + (vllm_port - lo)
            if agent_port != want:
                raise RegistrationError(f"agent port {agent_port} is not the agent port of vllm port {vllm_port} "
                                        f"(session_host.engines.pool: {want})")
        state = doc.get("state")
        if state not in (UP, LEFT):
            raise RegistrationError(f"state must be {UP!r} or {LEFT!r}, got {state!r}")
        try:
            joined_at, heartbeat_at, beat = float(doc["joined_at"]), float(doc["heartbeat_at"]), int(doc["beat"])
        except (KeyError, TypeError, ValueError):
            raise RegistrationError("joined_at, heartbeat_at and beat are required numbers") from None
        left_at = doc.get("left_at")
        reason = doc.get("leave_reason")
        return cls(engine_id=engine_id, incarnation=incarnation, vllm=vllm, agent=agent, state=state,
                   joined_at=joined_at, heartbeat_at=heartbeat_at, beat=beat,
                   left_at=None if left_at is None else float(left_at),
                   leave_reason=None if reason is None else str(reason)[:300])


# -- the store ---------------------------------------------------------------------------

def write_record(store: Any, record: EngineRecord) -> None:
    from .sampler_resume import _put_record  # noqa: PLC0415

    _put_record(store, record.key, record.as_dict())


def read_records(store: Any) -> list[tuple[str, Any]]:
    """``(key, document or the error)`` of every engine record in ``store``."""
    import json  # noqa: PLC0415

    from .sampler_resume import _list_records, _read_record  # noqa: PLC0415

    out: list[tuple[str, Any]] = []
    for key in _list_records(store, ENGINE_MEMBERS_DIR):
        try:
            out.append((key, _read_record(store, key)))
        except (ValueError, json.JSONDecodeError) as error:
            out.append((key, error))
    return out


# -- the agent's side --------------------------------------------------------------------

@dataclass(frozen=True)
class RegisterSettings:
    """``engine_agent.register``: the engine's endpoints on the session host (the host
    ends of the node's reverse tunnels) and the beat."""

    vllm: str
    agent: str
    heartbeat_s: float = DEFAULT_HEARTBEAT_S


REGISTER_KEYS = frozenset({"vllm", "agent", "heartbeat_s"})


def register_settings(section: Any) -> RegisterSettings | None:
    """The ``engine_agent.register`` section (None: the agent registers nowhere)."""
    if section is None:
        return None
    if not isinstance(section, Mapping):
        raise RegistrationError('engine_agent.register must be {"vllm", "agent", "heartbeat_s"?}')
    unknown = sorted(set(section) - REGISTER_KEYS)
    if unknown:
        raise RegistrationError(f"engine_agent.register: unknown keys {unknown} (known: {sorted(REGISTER_KEYS)})")
    vllm, vllm_port = loopback_url(section.get("vllm"), "engine_agent.register.vllm")
    agent, agent_port = loopback_url(section.get("agent"), "engine_agent.register.agent")
    if vllm_port == agent_port:
        raise RegistrationError("engine_agent.register: vllm and agent are the same port")
    beat = section.get("heartbeat_s", DEFAULT_HEARTBEAT_S)
    if isinstance(beat, bool) or not isinstance(beat, (int, float)) or beat <= 0:
        raise RegistrationError(f"engine_agent.register.heartbeat_s must be > 0, got {beat!r}")
    return RegisterSettings(vllm=vllm, agent=agent, heartbeat_s=float(beat))


class EngineRegistration:
    """One agent incarnation's record (module doc). Every write is best effort: a
    failure is an event (:data:`AGENT_REGISTER_FAILED_EVENT`) and the next beat writes
    the whole record again; registration never stops the agent."""

    def __init__(self, store: Any, settings: RegisterSettings, *, engine_id: str, incarnation: str,
                 emit: Callable[..., None], wall: Callable[[], float] = time.time) -> None:
        self.store, self.settings, self.emit, self.wall = store, settings, emit, wall
        self.engine_id, self.incarnation = str(engine_id), str(incarnation)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._record: EngineRecord | None = None
        self._failures = 0

    def _write(self, record: EngineRecord) -> bool:
        try:
            write_record(self.store, record)
        except Exception as error:  # noqa: BLE001 - best effort (class doc)
            self._failures += 1
            if self._failures == 1 or self._failures % 10 == 0:
                self.emit(AGENT_REGISTER_FAILED_EVENT, engine_id=self.engine_id, incarnation=self.incarnation,
                          state=record.state, failures=self._failures, error=f"{type(error).__name__}: {error}"[:300])
            return False
        self._failures = 0
        return True

    def join(self, *, beat_thread: bool = True) -> bool:
        """Write the record ``up`` and start the beat (``beat_thread`` False: call
        :meth:`beat` yourself)."""
        now = self.wall()
        with self._lock:
            self._record = EngineRecord(engine_id=self.engine_id, incarnation=self.incarnation,
                                        vllm=self.settings.vllm, agent=self.settings.agent, state=UP,
                                        joined_at=now, heartbeat_at=now, beat=0)
            ok = self._write(self._record)
        if ok:
            self.emit(AGENT_REGISTERED_EVENT, engine_id=self.engine_id, incarnation=self.incarnation,
                      vllm=self.settings.vllm, agent=self.settings.agent, key=self._record.key)
        if beat_thread and self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="engine-registration", daemon=True)
            self._thread.start()
        return ok

    def beat(self) -> bool:
        with self._lock:
            if self._record is None or self._record.state != UP:
                return False
            prev = self._record
            self._record = EngineRecord(**{**prev.as_dict(), "heartbeat_at": self.wall(), "beat": prev.beat + 1})
            return self._write(self._record)

    def leave(self, reason: str) -> bool:
        """Stop the beat and write the record ``left`` (once; False when it never joined)."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_JOIN_S)
        with self._lock:
            if self._record is None or self._record.state != UP:
                return False
            now = self.wall()
            self._record = EngineRecord(**{**self._record.as_dict(), "state": LEFT, "heartbeat_at": now,
                                           "beat": self._record.beat + 1, "left_at": now,
                                           "leave_reason": str(reason)[:300]})
            ok = self._write(self._record)
        self.emit(AGENT_DEREGISTERED_EVENT, engine_id=self.engine_id, incarnation=self.incarnation,
                  reason=str(reason)[:300], written=ok)
        return ok

    def _loop(self) -> None:
        while not self._stop.wait(self.settings.heartbeat_s):
            self.beat()


def registration_of(spec: Mapping[str, Any], *, engine_id: str, incarnation: str, emit: Callable[..., None],
                    environ: Mapping[str, str] | None = None, store: Any = None) -> EngineRegistration | None:
    """The registration of an agent spec (``engine_agent.register``; None without it)
    in the spec's member store (``buffer_root`` / ``store``)."""
    section = spec.get("engine_agent") if isinstance(spec.get("engine_agent"), Mapping) else {}
    settings = register_settings(section.get("register"))
    if settings is None:
        return None
    if store is None:
        from .rollout_data_path import member_store_of  # noqa: PLC0415

        store = member_store_of(spec, environ)
    return EngineRegistration(store, settings, engine_id=engine_id, incarnation=incarnation, emit=emit)


# -- the session host's side ---------------------------------------------------------------

@dataclass
class _Seen:
    beat: int
    changed: float  # host clock: when the beat last moved (or the record was first seen fresh)


class EngineRegistry:
    """The session host's poll of the engine records (module doc).

    ``build(record) -> engine``: the pool member of a record (an engine that is not
    started: ``pool.add`` attaches it). ``ports``: the host's ``engines.pool``
    (:class:`~.session_host.EnginePorts`; None: no range check, tests). ``clock``:
    the host's monotonic clock (staleness); ``wall``: its wall clock (the freshness
    of a record first seen). ``threaded=False`` admits on the polling thread (tests).

    Use: :meth:`first_engines` (a pool needs one engine to be built) or
    :meth:`attach` an existing pool, then :meth:`start` (a background poll every
    ``poll_s``) or :meth:`poll` yourself; :meth:`stop` at the end."""

    def __init__(self, store: Any, build: Callable[[EngineRecord], Any], *, ports: Any = None,
                 emit: Callable[..., None] | None = None, poll_s: float = DEFAULT_POLL_S,
                 stale_s: float = DEFAULT_STALE_S, retry_s: float = DEFAULT_RETRY_S,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 threaded: bool = True) -> None:
        if float(poll_s) <= 0 or float(stale_s) <= 0 or float(retry_s) < 0:
            raise ValueError("engine registry: poll_s > 0, stale_s > 0 and retry_s >= 0")
        self.store, self.build, self.ports = store, build, ports
        self.emit = emit or (lambda event, **fields: None)
        self.poll_s, self.stale_s, self.retry_s = float(poll_s), float(stale_s), float(retry_s)
        self.clock, self.wall, self.threaded = clock, wall, threaded
        self.pool: Any = None
        self._lock = threading.Lock()
        self._seen: dict[str, _Seen] = {}  # record key -> its beat
        self._admitted: dict[str, str] = {}  # engine id -> the incarnation the pool has
        self._adding: set[str] = set()
        self._retry_at: dict[str, float] = {}
        self._refused: set[tuple[str, str]] = set()  # (key, reason) already reported
        self._read_failures = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- the pool
    def attach(self, pool: Any) -> None:
        self.pool = pool

    def admitted(self) -> dict[str, str]:
        with self._lock:
            return dict(self._admitted)

    def first_engines(self, *, wait_s: float, should_stop: Callable[[], bool] = lambda: False,
                      sleep: Callable[[float], None] | None = None) -> list[tuple[str, Any]]:
        """Wait (up to ``wait_s``) for live records and return their engines,
        built and not started, as ``[(engine_id, engine)]`` for the pool's
        constructor; they count as admitted. Empty when none came (or a stop)."""
        deadline = self.clock() + float(wait_s)
        pause = sleep or (lambda s: self._stop.wait(s))
        while True:
            live = self._live(self._read())
            out: list[tuple[str, Any]] = []
            for record in live.values():
                try:
                    engine = self.build(record)
                except Exception as error:  # noqa: BLE001 - reported; tried again at the next look
                    self.emit(HOST_ADD_FAILED_EVENT, engine_id=record.engine_id, incarnation=record.incarnation,
                              error=f"build: {type(error).__name__}: {error}"[:300])
                    continue
                out.append((record.engine_id, engine))
                with self._lock:
                    self._admitted[record.engine_id] = record.incarnation
                self.emit(HOST_ADDED_EVENT, engine_id=record.engine_id, incarnation=record.incarnation,
                          vllm=record.vllm, agent=record.agent, first=True)
            if out or should_stop() or self.clock() >= deadline:
                return out
            pause(min(self.poll_s, max(0.0, deadline - self.clock())))

    # -- the poll
    def start(self) -> None:
        if self.pool is None:
            raise RuntimeError("engine registry: attach a pool first")
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="engine-registry", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(STOP_JOIN_S)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll()
            except Exception as error:  # noqa: BLE001 - the poll thread never dies
                self.emit(HOST_READ_FAILED_EVENT, error=f"{type(error).__name__}: {error}"[:300])
            self._stop.wait(self.poll_s)

    def _read(self) -> list[EngineRecord] | None:
        try:
            raw = read_records(self.store)
        except Exception as error:  # noqa: BLE001 - nothing known this time: nothing changes
            self._read_failures += 1
            if self._read_failures == 1 or self._read_failures % 10 == 0:
                self.emit(HOST_READ_FAILED_EVENT, failures=self._read_failures,
                          error=f"{type(error).__name__}: {error}"[:300])
            return None
        self._read_failures = 0
        out: list[EngineRecord] = []
        for key, doc in raw:
            try:
                if isinstance(doc, BaseException):
                    raise RegistrationError(f"not JSON: {doc}")
                if doc is None:
                    continue  # listed, then gone
                record = EngineRecord.parse(doc, ports=self.ports)
                if record.key != key:
                    raise RegistrationError(f"stored under {key}, names {record.key}")
            except RegistrationError as error:
                if (key, str(error)) not in self._refused:
                    self._refused.add((key, str(error)))
                    self.emit(HOST_REFUSED_EVENT, key=key, reason=str(error)[:300])
                continue
            out.append(record)
        return out

    def _observe(self, records: Iterable[EngineRecord]) -> None:
        now, wall = self.clock(), self.wall()
        keys = set()
        for record in records:
            keys.add(record.key)
            seen = self._seen.get(record.key)
            if seen is None:
                fresh = wall - record.heartbeat_at <= self.stale_s
                self._seen[record.key] = _Seen(record.beat, now if fresh else now - self.stale_s - 1.0)
            elif record.beat != seen.beat:
                seen.beat, seen.changed = record.beat, now
        for key in set(self._seen) - keys:
            del self._seen[key]

    def _fresh(self, record: EngineRecord) -> bool:
        seen = self._seen.get(record.key)
        return seen is not None and self.clock() - seen.changed <= self.stale_s

    def _live(self, records: list[EngineRecord] | None) -> dict[str, EngineRecord]:
        """The newest live, fresh record of each engine id (after observing ``records``)."""
        if records is None:
            return {}
        self._observe(records)
        live: dict[str, EngineRecord] = {}
        for record in records:
            if record.state != UP or not self._fresh(record):
                continue
            have = live.get(record.engine_id)
            if have is None or (record.joined_at, record.incarnation) > (have.joined_at, have.incarnation):
                live[record.engine_id] = record
        return live

    def poll(self) -> dict[str, str]:
        """One look at the records: ``{engine_id: action}`` (``add`` / ``down:<why>``)."""
        if self.pool is None:
            raise RuntimeError("engine registry: attach a pool first")
        records = self._read()
        if records is None:
            return {}
        live = self._live(records)
        by_key = {r.key: r for r in records}
        actions: dict[str, str] = {}
        with self._lock:
            admitted = dict(self._admitted)
        for engine_id, incarnation in admitted.items():
            record = by_key.get(record_key(engine_id, incarnation))
            newer = live.get(engine_id)
            if newer is not None and newer.incarnation != incarnation:
                continue  # a new incarnation replaces it below (pool.add under the same id)
            if record is None:
                why, reason = "gone", "its registration record is gone"
            elif record.state == LEFT:
                why, reason = "left", f"its agent left: {record.leave_reason or 'no reason given'}"
            elif not self._fresh(record):
                why, reason = "stale", f"its registration has not moved for more than {self.stale_s:g} s"
            else:
                continue
            self._take_out(engine_id, incarnation, why, reason)
            actions[engine_id] = f"down:{why}"
        now = self.clock()
        for engine_id, record in live.items():
            with self._lock:
                if self._admitted.get(engine_id) == record.incarnation or engine_id in self._adding \
                        or now < self._retry_at.get(engine_id, float("-inf")):
                    continue
                self._adding.add(engine_id)
            actions[engine_id] = "add"
            if self.threaded:
                threading.Thread(target=self._add, args=(record,), name=f"engine-add-{engine_id}",
                                 daemon=True).start()
            else:
                self._add(record)
        return actions

    def _take_out(self, engine_id: str, incarnation: str, why: str, reason: str) -> None:
        with self._lock:
            if self._admitted.get(engine_id) != incarnation:
                return
            del self._admitted[engine_id]
        try:
            self.pool.mark_down(engine_id, f"engine registry: {reason}")
        except Exception as error:  # noqa: BLE001 - an id the pool no longer has
            reason = f"{reason} (mark_down: {type(error).__name__}: {error})"
        self.emit(HOST_DOWN_EVENT, engine_id=engine_id, incarnation=incarnation, why=why, reason=reason[:300])

    def _add(self, record: EngineRecord) -> None:
        engine_id = record.engine_id
        try:
            engine = self.build(record)
            self.pool.add(engine_id, engine, start=True)
        except Exception as error:  # noqa: BLE001 - tried again after retry_s
            with self._lock:
                self._adding.discard(engine_id)
                self._retry_at[engine_id] = self.clock() + self.retry_s
            self.emit(HOST_ADD_FAILED_EVENT, engine_id=engine_id, incarnation=record.incarnation,
                      error=f"{type(error).__name__}: {error}"[:300], retry_in_s=self.retry_s)
            return
        with self._lock:
            replaced = self._admitted.get(engine_id)
            self._admitted[engine_id] = record.incarnation
            self._adding.discard(engine_id)
            self._retry_at.pop(engine_id, None)
        self.emit(HOST_ADDED_EVENT, engine_id=engine_id, incarnation=record.incarnation, vllm=record.vllm,
                  agent=record.agent, **({"replaced": replaced} if replaced else {}))
