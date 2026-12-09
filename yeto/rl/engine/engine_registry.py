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
  ``pool.add`` (which attaches it to the release the pool serves); a record whose
  ``beat`` has not moved for ``stale_s`` (by the host's own clock: no clock skew between
  machines counts) takes its engine out with ``pool.mark_down`` (it comes back only
  through a new ``pool.add``: a beat that moves again, or a new incarnation); a record
  that says ``left`` or that is gone is final: ``pool.remove``. A record first seen is
  fresh when its ``heartbeat_at`` is within ``stale_s`` of the host's wall clock, else it
  waits for its next beat. A left record is not read again; a record nobody uses (left,
  or not moving) is deleted ``expire_s`` after it stopped moving.

A record is refused (an event, never admitted) unless both endpoints are
``http://127.0.0.1:<port>`` (no path, query or fragment), the two ports are the same
slot of the host's ``engines.pool`` ranges (``vllm_ports[0] + k`` and
``agent_ports[0] + k``), no other engine id holds that slot (the later claim is
refused), and its ``heartbeat_s`` is at most a third of the host's ``stale_s``: the host
sends the agents' shared secret to these endpoints, and the vLLM dev-mode routes have
no authentication, so nothing in the store may point the host elsewhere. Each poll
also lists the host's TCP listeners (``ss -Hltn``): an engine whose port listens on
anything but ``127.0.0.1`` (an sshd that forces reverse forwards onto every interface)
is taken out and not admitted until that is gone (an event per address).

Engines are admitted on their own threads (an attach may wait for a release download);
one admission per engine at a time, a failed one is tried again after ``retry_s``. An
engine id whose admission is in flight is never taken out by that poll: the add then
decides which incarnation the pool has.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ENGINE_MEMBERS_DIR = "sample-buffer/engine-members"
UP, DRAINING, LEFT = "up", "draining", "left"
RECLAIM_LEAVE_REASON = "reclaimed_for_trainer"
RECLAIM_NODES_DIR = "fleet/nodes"
RECLAIM_NAME = "reclaim.json"
RECLAIM_REQUESTED = "requested"
DEFAULT_DRAIN_MODE = "turn_cut"
DEFAULT_DRAIN_TIMEOUT_S = 30.0
LOOPBACK = "127.0.0.1"
DEFAULT_HEARTBEAT_S = 30.0
DEFAULT_POLL_S = 15.0
DEFAULT_STALE_S = 180.0  # six missed beats: a node that is gone, not a slow store write
DEFAULT_RETRY_S = 30.0
DEFAULT_EXPIRE_S = 3600.0
MAX_HEARTBEAT_S = DEFAULT_STALE_S / 3  # a beat at least three times within the host's stale_s
STOP_JOIN_S = 10.0
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")
_INCARNATION = re.compile(r"[A-Za-z0-9_-]{1,64}")
_ZONE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")
_HOSTNAME_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_-]{0,61}[A-Za-z0-9])?")
MTLS_SCHEME = "mtls"
MAX_FANOUT_ENDPOINT_LEN = 256

# the agent's events (its tape) and the host's
AGENT_REGISTERED_EVENT = "rl_engine_agent_registered"
AGENT_REGISTER_FAILED_EVENT = "rl_engine_agent_register_failed"
AGENT_DRAINING_EVENT = "rl_engine_agent_draining"
AGENT_DEREGISTERED_EVENT = "rl_engine_agent_deregistered"
HOST_ADDED_EVENT = "rl_session_host_engine_added"
HOST_ADD_FAILED_EVENT = "rl_session_host_engine_add_failed"
HOST_DRAINED_EVENT = "rl_session_host_engine_drained"
HOST_DOWN_EVENT = "rl_session_host_engine_down"
HOST_REFUSED_EVENT = "rl_session_host_engine_record_refused"
HOST_READ_FAILED_EVENT = "rl_session_host_engine_records_unread"
HOST_RECLAIM_READ_FAILED_EVENT = "rl_session_host_reclaim_unread"
HOST_EXPIRED_EVENT = "rl_session_host_engine_record_expired"
HOST_PORT_EXPOSED_EVENT = "rl_session_host_engine_port_exposed"
HOST_LISTEN_UNREAD_EVENT = "rl_session_host_listeners_unread"
AGENT_STATE_PATH = "/agent/state"


def is_reclaim_reason(reason: str | None) -> bool:
    """Whether ``reason`` identifies a trainer-spare reclaim leave or drain."""
    if not reason:
        return False
    text = str(reason)
    return text == RECLAIM_LEAVE_REASON or text.startswith(RECLAIM_LEAVE_REASON + ":")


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
            or url.query or url.fragment or "?" in text or "#" in text or url.username or url.password:
        raise RegistrationError(f"{what} must be http://{LOOPBACK}:<port> (the host end of the engine node's "
                                f"reverse tunnel), got {value!r}")
    return text, int(port)


def validate_pool_zone(value: Any, what: str) -> str | None:
    """Validate an optional ``pool_zone`` label; None stays None."""
    if value is None:
        return None
    if not isinstance(value, str) or not _ZONE.fullmatch(value):
        raise RegistrationError(f"{what} must be a label of [A-Za-z0-9_.-] (1-63 chars), got {value!r}")
    return value


def mtls_fanout_endpoint(value: Any, what: str) -> str | None:
    """Validate an optional authenticated ``mtls://<host>:<port>`` fanout endpoint.

    Plaintext schemes (``http://``, ``tcp://``), wildcard/unspecified bind addresses
    (``0.0.0.0``, ``::``, ``*``), out-of-range ports (outside 1..65535), credentials,
    paths, queries, and fragments are rejected with :class:`RegistrationError`.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise RegistrationError(f"{what} must be an mtls://<host>:<port> string, got {value!r}")
    text = value.strip()
    if not text or len(text) > MAX_FANOUT_ENDPOINT_LEN or any(c.isspace() or ord(c) < 32 for c in text):
        raise RegistrationError(f"{what} must be a valid mtls://<host>:<port> endpoint, got {value!r}")
    if not text.startswith(f"{MTLS_SCHEME}://"):
        raise RegistrationError(f"{what} must use the {MTLS_SCHEME}:// scheme (plaintext endpoints are forbidden), "
                                f"got {value!r}")
    try:
        url = urlsplit(text)
        port = url.port
    except ValueError:
        raise RegistrationError(f"{what} has an invalid host or out-of-range port, got {value!r}") from None
    if (url.scheme != MTLS_SCHEME or not url.hostname or port is None or not 1 <= int(port) <= 65535
            or url.path or url.query or url.fragment or "?" in text or "#" in text
            or url.username or url.password or "@" in text):
        raise RegistrationError(f"{what} must be mtls://<host>:<port> (port 1-65535, no path/query/fragment/"
                                f"credentials), got {value!r}")
    host = url.hostname
    if host in ("0.0.0.0", "::", "*"):
        raise RegistrationError(f"{what} must not name a wildcard host {host!r}")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        labels = host.split(".")
        if len(host) > 253 or any(not _HOSTNAME_LABEL.fullmatch(label) for label in labels):
            raise RegistrationError(f"{what} has an invalid hostname {host!r}")
    else:
        if ip.is_unspecified or ip.is_multicast:
            raise RegistrationError(f"{what} must not name an unspecified or multicast address {host!r}")
    return text


def _parse_bool_flag(value: Any, what: str, *, default: bool = False) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise RegistrationError(f"{what} must be a boolean, got {value!r}")
    return value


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
    heartbeat_s: float = DEFAULT_HEARTBEAT_S
    left_at: float | None = None
    leave_reason: str | None = None
    pool_zone: str | None = None
    fanout_endpoint: str | None = None
    direct_stream_capable: bool = False
    node: str | None = None
    drain_mode: str | None = None
    drain_timeout_s: float | None = None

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
        doc: dict[str, Any] = {
            "engine_id": self.engine_id, "incarnation": self.incarnation, "vllm": self.vllm,
            "agent": self.agent, "state": self.state, "joined_at": self.joined_at,
            "heartbeat_at": self.heartbeat_at, "beat": self.beat, "heartbeat_s": self.heartbeat_s,
            "left_at": self.left_at, "leave_reason": self.leave_reason,
        }
        if self.pool_zone is not None:
            doc["pool_zone"] = self.pool_zone
        if self.fanout_endpoint is not None:
            doc["fanout_endpoint"] = self.fanout_endpoint
        if self.direct_stream_capable:
            doc["direct_stream_capable"] = True
        if self.node is not None:
            doc["node"] = self.node
        if self.drain_mode is not None:
            doc["drain_mode"] = self.drain_mode
        if self.drain_timeout_s is not None:
            doc["drain_timeout_s"] = self.drain_timeout_s
        return doc

    def ports(self) -> tuple[int, int]:
        return int(urlsplit(self.vllm).port or 0), int(urlsplit(self.agent).port or 0)

    def slot(self, ports: Any) -> int:
        """The slot ``k`` of the host's ``engines.pool`` ranges this record's ports are."""
        return self.ports()[0] - ports.vllm_ports[0]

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
            alo, ahi = ports.agent_ports
            if not lo <= vllm_port <= hi:
                raise RegistrationError(f"vllm port {vllm_port} is outside session_host.engines.pool.vllm_ports "
                                        f"{lo}-{hi}")
            if not alo <= agent_port <= ahi:
                raise RegistrationError(f"agent port {agent_port} is outside session_host.engines.pool.agent_ports "
                                        f"{alo}-{ahi}")
            if agent_port - alo != vllm_port - lo:
                raise RegistrationError(f"agent port {agent_port} is not the agent port of the same slot as vllm port "
                                        f"{vllm_port} (session_host.engines.pool slot {vllm_port - lo}: agent port "
                                        f"{alo + vllm_port - lo})")
        state = doc.get("state")
        if state not in (UP, DRAINING, LEFT):
            raise RegistrationError(f"state must be {UP!r}, {DRAINING!r} or {LEFT!r}, got {state!r}")
        try:
            joined_at, heartbeat_at, beat = float(doc["joined_at"]), float(doc["heartbeat_at"]), int(doc["beat"])
            heartbeat_s = float(doc["heartbeat_s"])
        except (KeyError, TypeError, ValueError):
            raise RegistrationError("joined_at, heartbeat_at, beat and heartbeat_s are required numbers") from None
        if not heartbeat_s > 0:
            raise RegistrationError(f"heartbeat_s must be > 0, got {heartbeat_s!r}")
        left_at = doc.get("left_at")
        reason = doc.get("leave_reason")
        pool_zone = validate_pool_zone(doc.get("pool_zone"), "pool_zone")
        fanout_endpoint = mtls_fanout_endpoint(doc.get("fanout_endpoint"), "fanout_endpoint")
        direct_stream_capable = _parse_bool_flag(doc.get("direct_stream_capable"), "direct_stream_capable")
        raw_node = doc.get("node")
        node = None if raw_node is None else str(raw_node).strip() or None
        raw_mode = doc.get("drain_mode")
        drain_mode = None if raw_mode is None else str(raw_mode).strip() or None
        raw_timeout = doc.get("drain_timeout_s")
        drain_timeout_s: float | None = None
        if raw_timeout is not None:
            if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)) \
                    or not math.isfinite(float(raw_timeout)) or float(raw_timeout) < 0:
                raise RegistrationError(f"drain_timeout_s must be a finite number >= 0, got {raw_timeout!r}")
            drain_timeout_s = float(raw_timeout)
        return cls(engine_id=engine_id, incarnation=incarnation, vllm=vllm, agent=agent, state=state,
                   joined_at=joined_at, heartbeat_at=heartbeat_at, beat=beat, heartbeat_s=heartbeat_s,
                   left_at=None if left_at is None else float(left_at),
                   leave_reason=None if reason is None else str(reason)[:300],
                   pool_zone=pool_zone, fanout_endpoint=fanout_endpoint,
                   direct_stream_capable=direct_stream_capable,
                   node=node, drain_mode=drain_mode, drain_timeout_s=drain_timeout_s)


# -- the store ---------------------------------------------------------------------------

def write_record(store: Any, record: EngineRecord) -> None:
    from .sampler_resume import _put_record  # noqa: PLC0415

    _put_record(store, record.key, record.as_dict())


def read_records(store: Any, *, known: Mapping[str, Any] | None = None) -> list[tuple[str, Any]]:
    """``(key, document or the error)`` of every engine record in ``store``; a key in
    ``known`` is listed, not read (its value is returned as it is)."""
    import json  # noqa: PLC0415

    from .sampler_resume import _list_records, _read_record  # noqa: PLC0415

    out: list[tuple[str, Any]] = []
    for key in _list_records(store, ENGINE_MEMBERS_DIR):
        if known is not None and key in known:
            out.append((key, known[key]))
            continue
        try:
            out.append((key, _read_record(store, key)))
        except (ValueError, json.JSONDecodeError) as error:
            out.append((key, error))
    return out


def delete_record(store: Any, key: str) -> None:
    from .sampler_resume import _delete_record  # noqa: PLC0415

    _delete_record(store, key)
    if getattr(store, "objects", None) is None and callable(getattr(store, "commit", None)):
        store.commit()


def read_reclaim_requests(store: Any, *, run_id: str) -> list[dict[str, Any]]:
    """Read active same-run ``fleet/nodes/<name>/reclaim.json`` records (``state == 'requested'``)
    from ``store`` (an object store, a store with ``.objects``, or a local directory store
    with ``.root``). Records for any other ``run_id`` or unreadable JSON are strictly ignored."""
    want = str(run_id or "").strip()
    if not want:
        return []
    prefix = f"{RECLAIM_NODES_DIR}/"
    suffix = f"/{RECLAIM_NAME}"
    objects = store if (callable(getattr(store, "list", None)) and callable(getattr(store, "read", None))) \
        else getattr(store, "objects", None)
    raws: list[bytes | None] = []
    if objects is not None:
        for key in sorted(objects.list(prefix)):
            if key.endswith(suffix):
                raws.append(objects.read(key))
    else:
        root_attr = getattr(store, "root", None)
        if root_attr is None:
            return []
        base = Path(root_attr) / RECLAIM_NODES_DIR
        if base.is_dir():
            for path in sorted(base.glob(f"*/{RECLAIM_NAME}")):
                if path.is_file():
                    raws.append(path.read_bytes())
    out: list[dict[str, Any]] = []
    for raw in raws:
        if raw is None:
            continue
        try:
            doc = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(doc, Mapping):
            continue
        if str(doc.get("run_id") or "") != want:
            continue
        if str(doc.get("state") or "") != RECLAIM_REQUESTED:
            continue
        out.append(dict(doc))
    return out


def mark_engine_left(store: Any, engine_id: str, reason: str = RECLAIM_LEAVE_REASON, *,
                     wall: Callable[[], float] = time.time) -> list[str]:
    """Mark every active (``up`` or ``draining``) registration record for ``engine_id`` in
    ``store`` as ``left`` with ``reason`` (idempotent when already ``left``). Returns the
    updated record keys."""
    updated: list[str] = []
    target = str(engine_id)
    now = float(wall())
    reason_str = str(reason)[:300]
    for _key, doc in read_records(store):
        if not isinstance(doc, Mapping):
            continue
        try:
            record = EngineRecord.parse(doc)
        except RegistrationError:
            continue
        if record.engine_id != target or record.state not in (UP, DRAINING):
            continue
        left = EngineRecord(**{
            **record.as_dict(),
            "state": LEFT,
            "heartbeat_at": now,
            "beat": record.beat + 1,
            "left_at": now,
            "leave_reason": reason_str,
        })
        write_record(store, left)
        updated.append(left.key)
    return updated


def is_loopback(address: str) -> bool:
    """``127.0.0.0/8`` and ``::1`` (and an IPv4-mapped loopback); a wildcard or a name is not."""
    try:
        ip = ipaddress.ip_address(str(address).strip("[]").partition("%")[0])
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or (mapped is not None and mapped.is_loopback)


def agent_identity_check(secret: str, *, timeout_s: float = 10.0,
                         opener: Callable[..., Any] | None = None) -> Callable[[EngineRecord], str | None]:
    """``verify`` of :class:`EngineRegistry`: ``GET <record.agent>/agent/state`` with the
    agents' secret; a reason when the agent there is another engine id or incarnation
    than the record names (a port slot reused under a stale record), None when it is
    the record's. A call that fails raises (the admission is tried again)."""
    from urllib.request import Request, urlopen  # noqa: PLC0415

    from .engine_agent import SECRET_HEADER  # noqa: PLC0415

    open_ = opener or urlopen

    def verify(record: EngineRecord) -> str | None:
        request = Request(record.agent + AGENT_STATE_PATH, headers={SECRET_HEADER: secret})
        with open_(request, timeout=timeout_s) as response:
            state = json.loads(response.read() or b"{}")
        got = (state.get("engine_id"), state.get("incarnation")) if isinstance(state, Mapping) else (None, None)
        if got != (record.engine_id, record.incarnation):
            return (f"the agent at {record.agent} is engine {got[0]!r} incarnation {got[1]!r}, not the record's "
                    f"{record.engine_id!r} / {record.incarnation!r}")
        return None

    return verify


def local_listeners(*, run: Callable[..., Any] = subprocess.run) -> list[tuple[str, int]] | None:
    """``(address, port)`` of every TCP listener of this machine (``ss -Hltn``); None
    when ``ss`` cannot be run here."""
    try:
        out = run(["ss", "-Hltn"], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(out, "returncode", 1) != 0:
        return None
    found: list[tuple[str, int]] = []
    for line in (out.stdout or "").splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        address, _, port = fields[3].rpartition(":")
        if not port.isdigit():
            continue
        found.append((address.strip("[]").partition("%")[0], int(port)))
    return found


# -- the agent's side --------------------------------------------------------------------

@dataclass(frozen=True)
class RegisterSettings:
    """``engine_agent.register``: the engine's endpoints on the session host (the host
    ends of the node's reverse tunnels), the beat, and the optional inventory node name."""

    vllm: str
    agent: str
    heartbeat_s: float = DEFAULT_HEARTBEAT_S
    pool_zone: str | None = None
    fanout_endpoint: str | None = None
    direct_stream_capable: bool = False
    node: str | None = None


REGISTER_KEYS = frozenset({
    "vllm",
    "agent",
    "heartbeat_s",
    "pool_zone",
    "fanout_endpoint",
    "direct_stream_capable",
    "node",
})


def register_settings(section: Any) -> RegisterSettings | None:
    """The ``engine_agent.register`` section (None: the agent registers nowhere)."""
    if section is None:
        return None
    if not isinstance(section, Mapping):
        raise RegistrationError('engine_agent.register must be {"vllm", "agent", "heartbeat_s"?, "node"?}')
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
    if beat > MAX_HEARTBEAT_S:
        raise RegistrationError(f"engine_agent.register.heartbeat_s {beat:g} is more than a third of the session "
                                f"host's stale_s {DEFAULT_STALE_S:g}: the host would take a live engine out between "
                                f"two beats (at most {MAX_HEARTBEAT_S:g})")
    pool_zone = validate_pool_zone(section.get("pool_zone"), "engine_agent.register.pool_zone")
    fanout_endpoint = mtls_fanout_endpoint(section.get("fanout_endpoint"), "engine_agent.register.fanout_endpoint")
    direct_stream_capable = _parse_bool_flag(
        section.get("direct_stream_capable"),
        "engine_agent.register.direct_stream_capable",
    )
    raw_node = section.get("node")
    if raw_node is not None and (not isinstance(raw_node, str) or not raw_node.strip()):
        raise RegistrationError(f"engine_agent.register.node must be a non-empty string, got {raw_node!r}")
    node = None if raw_node is None else raw_node.strip()
    return RegisterSettings(
        vllm=vllm,
        agent=agent,
        heartbeat_s=float(beat),
        pool_zone=pool_zone,
        fanout_endpoint=fanout_endpoint,
        direct_stream_capable=direct_stream_capable,
        node=node,
    )


class EngineRegistration:
    """One agent incarnation's record (module doc). Every write is best effort: a
    failure is an event (:data:`AGENT_REGISTER_FAILED_EVENT`) and the next beat writes
    the whole record again; registration never stops the agent. The record is built
    under ``_lock`` and written outside it; ``_write_lock`` keeps the writes in order
    (a beat never lands after the leave)."""

    def __init__(self, store: Any, settings: RegisterSettings, *, engine_id: str, incarnation: str,
                 emit: Callable[..., None], wall: Callable[[], float] = time.time,
                 node: str | None = None) -> None:
        self.store, self.settings, self.emit, self.wall = store, settings, emit, wall
        self.engine_id, self.incarnation = str(engine_id), str(incarnation)
        self.node = settings.node if node is None else (str(node).strip() or None)
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._record: EngineRecord | None = None
        self._failures = 0

    @property
    def record(self) -> EngineRecord | None:
        with self._lock:
            return self._record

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
        with self._write_lock:
            now = self.wall()
            with self._lock:
                record = self._record = EngineRecord(
                    engine_id=self.engine_id, incarnation=self.incarnation, vllm=self.settings.vllm,
                    agent=self.settings.agent, state=UP, joined_at=now, heartbeat_at=now, beat=0,
                    heartbeat_s=self.settings.heartbeat_s, pool_zone=self.settings.pool_zone,
                    fanout_endpoint=self.settings.fanout_endpoint,
                    direct_stream_capable=self.settings.direct_stream_capable, node=self.node)
            ok = self._write(record)
        if ok:
            self.emit(AGENT_REGISTERED_EVENT, engine_id=self.engine_id, incarnation=self.incarnation,
                      vllm=self.settings.vllm, agent=self.settings.agent, key=record.key,
                      **({"node": self.node} if self.node else {}))
        if beat_thread and self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="engine-registration", daemon=True)
            self._thread.start()
        return ok

    def beat(self) -> bool:
        with self._write_lock:
            with self._lock:
                if self._record is None or self._record.state not in (UP, DRAINING):
                    return False
                prev = self._record
                record = self._record = EngineRecord(**{**prev.as_dict(), "heartbeat_at": self.wall(),
                                                        "beat": prev.beat + 1})
            return self._write(record)

    def drain(self, reason: str = RECLAIM_LEAVE_REASON, *, mode: str | None = None,
              timeout_s: float | None = None) -> bool:
        """Mark the record ``draining`` so the session host drains the engine via
        ``EnginePool.drain_engine`` before removal (idempotent while draining; False
        when not joined or already left)."""
        with self._write_lock:
            with self._lock:
                if self._record is None or self._record.state not in (UP, DRAINING):
                    return False
                now = self.wall()
                updates: dict[str, Any] = {
                    **self._record.as_dict(),
                    "state": DRAINING,
                    "heartbeat_at": now,
                    "beat": self._record.beat + 1,
                    "leave_reason": str(reason)[:300],
                }
                if mode is not None:
                    updates["drain_mode"] = str(mode)
                if timeout_s is not None:
                    updates["drain_timeout_s"] = float(timeout_s)
                record = self._record = EngineRecord(**updates)
            ok = self._write(record)
        self.emit(AGENT_DRAINING_EVENT, engine_id=self.engine_id, incarnation=self.incarnation,
                  reason=str(reason)[:300], written=ok,
                  **({"mode": str(mode)} if mode is not None else {}),
                  **({"timeout_s": float(timeout_s)} if timeout_s is not None else {}))
        return ok

    def leave(self, reason: str) -> bool:
        """Stop the beat and write the record ``left`` (once; False when it never joined
        or already left)."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_JOIN_S)
        with self._write_lock:
            with self._lock:
                if self._record is None or self._record.state not in (UP, DRAINING):
                    return False
                now = self.wall()
                record = self._record = EngineRecord(**{**self._record.as_dict(), "state": LEFT, "heartbeat_at": now,
                                                        "beat": self._record.beat + 1, "left_at": now,
                                                        "leave_reason": str(reason)[:300]})
            ok = self._write(record)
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
    (:class:`~.session_host.EnginePorts`; required: every record is checked against
    it). ``clock``: the host's monotonic clock (staleness, expiry); ``wall``: its wall
    clock (the freshness of a record first seen). ``listeners() -> [(address, port)]
    | None``: this machine's TCP listeners (:func:`local_listeners`; None from it: not
    readable here, an event; ``listeners=None``: no check). ``verify(record) -> reason |
    None``: asked before every admission (:func:`agent_identity_check`: the agent behind
    the record's port must be the record's engine id and incarnation; a reason refuses
    the record, an error retries after ``retry_s``; ``None``: no check, tests).
    ``threaded=False`` admits on the polling thread (tests).

    Use: :meth:`first_engines` (a pool needs one engine to be built) or
    :meth:`attach` an existing pool, then :meth:`start` (a background poll every
    ``poll_s``) or :meth:`poll` yourself; :meth:`stop` at the end."""

    def __init__(self, store: Any, build: Callable[[EngineRecord], Any], *, ports: Any,
                 verify: Callable[[EngineRecord], str | None] | None,
                 emit: Callable[..., None] | None = None, poll_s: float = DEFAULT_POLL_S,
                 stale_s: float = DEFAULT_STALE_S, retry_s: float = DEFAULT_RETRY_S,
                 expire_s: float = DEFAULT_EXPIRE_S,
                 listeners: Callable[[], list[tuple[str, int]] | None] | None = local_listeners,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 threaded: bool = True, run_id: str | None = None, reclaim_store: Any = None,
                 on_reclaim: Callable[[str, Mapping[str, Any]], None] | None = None,
                 drain_mode: str = DEFAULT_DRAIN_MODE,
                 drain_timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S) -> None:
        if ports is None:
            raise ValueError("engine registry: ports (the host's session_host.engines.pool) are required")
        if float(poll_s) <= 0 or float(stale_s) <= 0 or float(retry_s) < 0 or float(expire_s) < float(stale_s):
            raise ValueError("engine registry: poll_s > 0, stale_s > 0, retry_s >= 0 and expire_s >= stale_s")
        if reclaim_store is not None and not str(run_id or "").strip():
            raise ValueError("engine registry: run_id is required when reclaim_store is set")
        if isinstance(drain_timeout_s, bool) or not isinstance(drain_timeout_s, (int, float)) \
                or not math.isfinite(float(drain_timeout_s)) or float(drain_timeout_s) < 0:
            raise ValueError(f"engine registry: drain_timeout_s must be a finite number >= 0, got {drain_timeout_s!r}")
        self.store, self.build, self.ports, self.verify = store, build, ports, verify
        self.emit = emit or (lambda event, **fields: None)
        self.poll_s, self.stale_s, self.retry_s = float(poll_s), float(stale_s), float(retry_s)
        self.expire_s = float(expire_s)
        self.listeners = listeners
        self.clock, self.wall, self.threaded = clock, wall, threaded
        self.run_id = None if not str(run_id or "").strip() else str(run_id).strip()
        self._reclaim_store = reclaim_store
        self.on_reclaim = on_reclaim
        self.drain_mode = str(drain_mode)
        self.drain_timeout_s = float(drain_timeout_s)
        self.pool: Any = None
        self._lock = threading.Lock()
        self._seen: dict[str, _Seen] = {}  # record key -> its beat (only keys still listed)
        self._left: dict[str, EngineRecord] = {}  # record key -> its left record: final, not read again
        self._left_at: dict[str, float] = {}  # record key -> host clock when it was first seen left
        self._admitted: dict[str, str] = {}  # engine id -> the incarnation the pool has
        self._records: dict[str, EngineRecord] = {}  # engine id -> the record it was admitted by
        self._adders: set[threading.Thread] = set()  # admissions in flight (joined by stop)
        self._adding: set[str] = set()
        self._drainers: set[threading.Thread] = set()  # graceful drains in flight (joined by stop)
        self._draining: set[str] = set()
        self._retry_at: dict[str, float] = {}  # engine id -> host clock (only ids with a record)
        self._refused: dict[str, str] = {}  # record key -> why it does not parse (only keys still listed)
        self._claims: dict[str, str] = {}  # record key -> why its port slot is refused (only keys still listed)
        self._identity: dict[str, str] = {}  # record key -> why verify refused it (only keys still listed)
        self._exposed: set[tuple[str, int]] = set()  # (address, port) reported, while it lasts
        self._listen_unread = False
        self._read_failures = 0
        self._reclaim_read_failures = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- the pool
    def attach(self, pool: Any) -> None:
        self.pool = pool

    def admitted(self) -> dict[str, str]:
        with self._lock:
            return dict(self._admitted)

    def admitted_records(self) -> dict[str, EngineRecord]:
        """Current admitted :class:`EngineRecord` per engine id."""
        with self._lock:
            return dict(self._records)

    def first_engines(self, *, wait_s: float, should_stop: Callable[[], bool] = lambda: False,
                      sleep: Callable[[float], None] | None = None) -> list[tuple[str, Any]]:
        """Wait (up to ``wait_s``) for live records and return their engines,
        built and not started, as ``[(engine_id, engine)]`` for the pool's
        constructor; they count as admitted. Empty when none came (or a stop)."""
        deadline = self.clock() + float(wait_s)
        pause = sleep or (lambda s: self._stop.wait(s))
        while True:
            records = self._read()
            by_engine, by_node = self._index_reclaims(self._read_reclaims())
            live = {eid: rec for eid, rec in self._live(records).items()
                    if self._reclaim_for(eid, rec, None, by_engine, by_node) is None}
            live = self._admissible(live, self._exposed_ports())
            out: list[tuple[str, Any]] = []
            for record in live.values():
                try:
                    if self._identity_refused(record):
                        continue
                    engine = self.build(record)
                except Exception as error:  # noqa: BLE001 - reported; tried again at the next look
                    self.emit(HOST_ADD_FAILED_EVENT, engine_id=record.engine_id, incarnation=record.incarnation,
                              error=f"build: {type(error).__name__}: {error}"[:300])
                    continue
                out.append((record.engine_id, engine))
                with self._lock:
                    self._admitted[record.engine_id] = record.incarnation
                    self._records[record.engine_id] = record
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
        """End the poll and wait (up to ``STOP_JOIN_S`` each) for admissions and drains in flight."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(STOP_JOIN_S)
        with self._lock:
            workers = [*self._adders, *self._drainers]
        for thread in workers:
            thread.join(STOP_JOIN_S)

    def identity_changed(self, engine_id: str) -> str | None:
        """Why the agent behind an admitted engine's port is no longer the engine id
        and incarnation it was admitted as (``verify`` of its record; an event per
        reason), or None when it still is (or nothing is checked). A call that fails
        is a reason too: the engine is not put back on an unknown answer."""
        with self._lock:
            record = self._records.get(str(engine_id))
        if record is None:
            return f"engine {engine_id} is not admitted by the registry"
        if self.verify is None:
            return None
        try:
            reason = self.verify(record)
        except Exception as error:  # noqa: BLE001 - asked again at the next probe
            return f"identity unread: {type(error).__name__}: {error}"[:300]
        if reason is not None:
            self._refuse(record.key, f"identity: {reason}", self._identity)
        return reason

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll()
            except Exception as error:  # noqa: BLE001 - the poll thread never dies
                self.emit(HOST_READ_FAILED_EVENT, error=f"{type(error).__name__}: {error}"[:300])
            self._stop.wait(self.poll_s)

    def _refuse(self, key: str, reason: str, memory: dict[str, str] | None = None) -> None:
        memory = self._refused if memory is None else memory
        if memory.get(key) != reason:
            memory[key] = reason
            self.emit(HOST_REFUSED_EVENT, key=key, reason=reason[:300])

    def _read(self) -> list[EngineRecord] | None:
        try:
            raw = read_records(self.store, known=self._left)
        except Exception as error:  # noqa: BLE001 - nothing known this time: nothing changes
            self._read_failures += 1
            if self._read_failures == 1 or self._read_failures % 10 == 0:
                self.emit(HOST_READ_FAILED_EVENT, failures=self._read_failures,
                          error=f"{type(error).__name__}: {error}"[:300])
            return None
        self._read_failures = 0
        listed = {key for key, _ in raw}
        for memory in (self._refused, self._claims, self._identity, self._left, self._left_at):  # bounded
            for key in set(memory) - listed:
                del memory[key]
        out: list[EngineRecord] = []
        for key, doc in raw:
            if isinstance(doc, EngineRecord):  # a left record: final
                out.append(doc)
                continue
            try:
                if isinstance(doc, BaseException):
                    raise RegistrationError(f"not JSON: {doc}")
                if doc is None:
                    continue  # listed, then gone
                record = EngineRecord.parse(doc, ports=self.ports)
                if record.key != key:
                    raise RegistrationError(f"stored under {key}, names {record.key}")
                if record.heartbeat_s * 3 > self.stale_s:
                    raise RegistrationError(f"heartbeat_s {record.heartbeat_s:g} is more than a third of this "
                                            f"host's stale_s {self.stale_s:g}: a live engine would go stale between "
                                            "two beats")
            except RegistrationError as error:
                self._refuse(key, str(error))
                continue
            self._refused.pop(key, None)
            if record.state == LEFT:
                self._left[key] = record
                self._left_at.setdefault(key, self.clock())
            out.append(record)
        with self._lock:
            ids = {r.engine_id for r in out} | self._adding
            for engine_id in set(self._retry_at) - ids:
                del self._retry_at[engine_id]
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

    def _exposed_ports(self) -> dict[int, str]:
        """``{port: address}`` of this machine's listeners on an engine port range that
        are not ``127.0.0.1`` (an event per address while it lasts)."""
        if self.listeners is None:
            return {}
        found = self.listeners()
        if found is None:
            if not self._listen_unread:
                self._listen_unread = True
                self.emit(HOST_LISTEN_UNREAD_EVENT, why="ss -Hltn could not be run here: the engine ports are not "
                                                        "checked for a listener off 127.0.0.1")
            return {}
        self._listen_unread = False
        (vlo, vhi), (alo, ahi) = self.ports.vllm_ports, self.ports.agent_ports
        exposed = {(address, port) for address, port in found
                   if (vlo <= port <= vhi or alo <= port <= ahi) and not is_loopback(address)}
        for address, port in sorted(exposed - self._exposed):
            self.emit(HOST_PORT_EXPOSED_EVENT, address=address, port=port,
                      why="an engine port listens off 127.0.0.1 (sshd GatewayPorts forces the reverse forwards "
                          "onto every interface?): its engine is taken out and not admitted")
        self._exposed = exposed
        return {port: address for address, port in exposed}

    def _admissible(self, live: dict[str, EngineRecord], exposed: dict[int, str],
                    holders: dict[int, str] | None = None) -> dict[str, EngineRecord]:
        """The live records that may be admitted: none on an exposed port, one engine
        id per slot (an id holding it already, else the earliest record; the others
        are refused)."""
        holders = dict(holders or {})
        out: dict[str, EngineRecord] = {}
        for record in sorted(live.values(), key=lambda r: (r.joined_at, r.incarnation)):
            if any(port in exposed for port in record.ports()):
                continue
            slot = record.slot(self.ports)
            holder = holders.get(slot)
            if holder is not None and holder != record.engine_id:
                self._refuse(record.key, f"port slot {slot} ({record.vllm} / {record.agent}) is held by engine "
                                         f"{holder}: one engine id per slot, the later claim is refused", self._claims)
                continue
            self._claims.pop(record.key, None)
            holders[slot] = record.engine_id
            out[record.engine_id] = record
        return out

    def _read_reclaims(self) -> list[dict[str, Any]]:
        """Read active same-run ``fleet/nodes/*/reclaim.json`` records (empty when ``run_id`` is unset)."""
        if self.run_id is None:
            return []
        source = self._reclaim_store if self._reclaim_store is not None else self.store
        try:
            docs = read_reclaim_requests(source, run_id=self.run_id)
        except Exception as error:  # noqa: BLE001 - best effort; next poll retries
            self._reclaim_read_failures += 1
            if self._reclaim_read_failures == 1 or self._reclaim_read_failures % 10 == 0:
                self.emit(HOST_RECLAIM_READ_FAILED_EVENT, failures=self._reclaim_read_failures,
                          error=f"{type(error).__name__}: {error}"[:300])
            return []
        self._reclaim_read_failures = 0
        return docs

    @staticmethod
    def _index_reclaims(docs: Iterable[Mapping[str, Any]]) -> tuple[
        dict[str, dict[str, Any]], dict[str, dict[str, Any]]
    ]:
        by_engine: dict[str, dict[str, Any]] = {}
        by_node: dict[str, dict[str, Any]] = {}
        for doc in docs:
            entry = dict(doc)
            eid = entry.get("engine_id")
            if isinstance(eid, str) and eid:
                by_engine[eid] = entry
            node = entry.get("node")
            if isinstance(node, str) and node:
                by_node[node] = entry
        return by_engine, by_node

    @staticmethod
    def _reclaim_for(engine_id: str, record: EngineRecord | None, admitted_record: EngineRecord | None,
                     by_engine: Mapping[str, dict[str, Any]],
                     by_node: Mapping[str, dict[str, Any]]) -> dict[str, Any] | None:
        if engine_id in by_engine:
            return by_engine[engine_id]
        for rec in (record, admitted_record):
            if rec is not None and rec.node and rec.node in by_node:
                return by_node[rec.node]
        return None

    def poll(self) -> dict[str, str]:
        """One look at the records: ``{engine_id: action}`` (``add`` / ``down:<why>``)."""
        if self.pool is None:
            raise RuntimeError("engine registry: attach a pool first")
        records = self._read()
        if records is None:
            return {}
        live = self._live(records)
        exposed = self._exposed_ports()
        by_engine, by_node = self._index_reclaims(self._read_reclaims())
        by_key = {r.key: r for r in records}
        actions: dict[str, str] = {}
        with self._lock:
            admitted = dict(self._admitted)
            admitted_records = dict(self._records)
            adding = set(self._adding)
            draining = set(self._draining)
        holders: dict[int, str] = {}
        for engine_id, incarnation in admitted.items():
            record = by_key.get(record_key(engine_id, incarnation))
            admitted_record = admitted_records.get(engine_id)
            newer = live.get(engine_id)
            if engine_id in adding or engine_id in draining:
                continue  # an admission or graceful drain in flight decides (class doc)
            reclaim_doc = self._reclaim_for(engine_id, record, admitted_record, by_engine, by_node)
            if reclaim_doc is not None:
                mode = str(reclaim_doc.get("mode") or self.drain_mode)
                raw_timeout = reclaim_doc.get("drain_timeout_s")
                timeout_s = self.drain_timeout_s if raw_timeout is None else float(raw_timeout)
                node = reclaim_doc.get("node") or (admitted_record.node if admitted_record is not None else None)
                self._start_drain(engine_id, incarnation, why="reclaimed", reason=RECLAIM_LEAVE_REASON,
                                  mode=mode, timeout_s=timeout_s, node=node, reclaim=reclaim_doc)
                actions[engine_id] = "down:reclaimed"
                continue
            if newer is not None and newer.incarnation != incarnation \
                    and self._reclaim_for(engine_id, newer, admitted_record, by_engine, by_node) is None:
                holders[newer.slot(self.ports)] = engine_id
                continue  # a new incarnation replaces it below (pool.add under the same id)
            if record is not None and record.state == DRAINING:
                reclaimed = is_reclaim_reason(record.leave_reason)
                why = "reclaimed" if reclaimed else "draining"
                reason = record.leave_reason or RECLAIM_LEAVE_REASON
                mode = record.drain_mode or self.drain_mode
                timeout_s = self.drain_timeout_s if record.drain_timeout_s is None else float(record.drain_timeout_s)
                self._start_drain(engine_id, incarnation, why=why, reason=reason, mode=mode,
                                  timeout_s=timeout_s, node=record.node, reclaim=None)
                actions[engine_id] = f"down:{why}"
                continue
            if record is not None and record.state == LEFT and is_reclaim_reason(record.leave_reason):
                reason = record.leave_reason or RECLAIM_LEAVE_REASON
                mode = record.drain_mode or self.drain_mode
                timeout_s = self.drain_timeout_s if record.drain_timeout_s is None else float(record.drain_timeout_s)
                self._start_drain(engine_id, incarnation, why="reclaimed", reason=reason, mode=mode,
                                  timeout_s=timeout_s, node=record.node, reclaim=None)
                actions[engine_id] = "down:reclaimed"
                continue
            final = False
            if record is None:
                why, reason, final = "gone", "its registration record is gone", True
            elif record.state == LEFT:
                why, reason, final = "left", f"its agent left: {record.leave_reason or 'no reason given'}", True
            elif any(port in exposed for port in record.ports()):
                port = next(port for port in record.ports() if port in exposed)
                why, reason, final = "exposed", f"its port {port} listens on {exposed[port]}, not {LOOPBACK}", True
            elif not self._fresh(record):
                why, reason = "stale", f"its registration has not moved for more than {self.stale_s:g} s"
            else:
                holders[record.slot(self.ports)] = engine_id
                continue
            self._take_out(engine_id, incarnation, why, reason, final=final)
            actions[engine_id] = f"down:{why}"
        admissible_live = {eid: rec for eid, rec in live.items()
                           if self._reclaim_for(eid, rec, None, by_engine, by_node) is None}
        now = self.clock()
        for engine_id, record in self._admissible(admissible_live, exposed, holders).items():
            with self._lock:
                if self._admitted.get(engine_id) == record.incarnation or engine_id in self._adding \
                        or engine_id in self._draining \
                        or now < self._retry_at.get(engine_id, float("-inf")):
                    continue
                self._adding.add(engine_id)
            if self._stop.is_set():  # stopping: no admission begins
                with self._lock:
                    self._adding.discard(engine_id)
                break
            actions[engine_id] = "add"
            if self.threaded:
                thread = threading.Thread(target=self._add, args=(record,), name=f"engine-add-{engine_id}",
                                          daemon=True)
                with self._lock:
                    self._adders = {t for t in self._adders if t.is_alive()} | {thread}
                thread.start()
            else:
                self._add(record)
        self._expire(records, admitted)
        return actions

    def _start_drain(self, engine_id: str, incarnation: str, *, why: str, reason: str, mode: str,
                     timeout_s: float, node: str | None, reclaim: Mapping[str, Any] | None) -> None:
        """Begin graceful drain + removal of ``engine_id`` (inline when ``threaded=False``,
        else on a dedicated drain thread tracked in ``_drainers``)."""
        with self._lock:
            if self._admitted.get(engine_id) != incarnation or engine_id in self._adding \
                    or engine_id in self._draining:
                return
            self._draining.add(engine_id)
        if self.threaded:
            thread = threading.Thread(
                target=self._drain_and_take_out,
                args=(engine_id, incarnation, why, reason, mode, timeout_s, node, reclaim),
                name=f"engine-drain-{engine_id}",
                daemon=True,
            )
            with self._lock:
                self._drainers = {t for t in self._drainers if t.is_alive()} | {thread}
            thread.start()
        else:
            self._drain_and_take_out(engine_id, incarnation, why, reason, mode, timeout_s, node, reclaim)

    def _drain_and_take_out(self, engine_id: str, incarnation: str, why: str, reason: str, mode: str,
                            timeout_s: float, node: str | None, reclaim: Mapping[str, Any] | None) -> None:
        """Execute ``EnginePool.drain_engine`` (when supported) before ``pool.remove``, emit
        :data:`HOST_DRAINED_EVENT` and :data:`HOST_DOWN_EVENT`, and invoke ``on_reclaim``."""
        report: Any = None
        drain_error: str | None = None
        try:
            drain_fn = getattr(self.pool, "drain_engine", None)
            if callable(drain_fn):
                try:
                    report = drain_fn(engine_id, mode=mode, timeout_s=timeout_s, reason=reason)
                except Exception as error:  # noqa: BLE001 - still remove the engine cleanly
                    drain_error = f"{type(error).__name__}: {error}"[:300]
            drained_fields: dict[str, Any] = {
                "engine_id": engine_id, "incarnation": incarnation, "why": why,
                "reason": str(reason)[:300], "mode": mode,
            }
            if node:
                drained_fields["node"] = str(node)
            if report is not None:
                for attr in ("drained_clean", "aborted_calls", "waited_s",
                             "last_engine_reclaimed", "already_down"):
                    if hasattr(report, attr):
                        drained_fields[attr] = getattr(report, attr)
            if drain_error is not None:
                drained_fields["error"] = drain_error
            self.emit(HOST_DRAINED_EVENT, **drained_fields)

            with self._lock:
                still_ours = self._admitted.get(engine_id) == incarnation and engine_id not in self._adding
                if still_ours:
                    del self._admitted[engine_id]
                    self._records.pop(engine_id, None)
            if still_ours:
                down_reason = str(reason)
                try:
                    self.pool.remove(engine_id)
                except Exception as error:  # noqa: BLE001 - an id the pool no longer has
                    down_reason = f"{down_reason} (remove: {type(error).__name__}: {error})"
                self.emit(HOST_DOWN_EVENT, engine_id=engine_id, incarnation=incarnation, why=why,
                          reason=down_reason[:300], removed=True)
            if self.on_reclaim is not None:
                try:
                    self.on_reclaim(engine_id, {
                        "engine_id": engine_id, "incarnation": incarnation, "why": why,
                        "reason": str(reason)[:300], "mode": mode, "timeout_s": timeout_s,
                        "node": node, "reclaim": dict(reclaim) if reclaim is not None else None,
                        "report": report,
                    })
                except Exception:  # noqa: BLE001 - hook errors never break registry state
                    pass
        finally:
            with self._lock:
                self._draining.discard(engine_id)

    def _expire(self, records: list[EngineRecord], admitted: Mapping[str, str]) -> None:
        """Delete the records nobody uses ``expire_s`` after they stopped moving (left, or
        no beat); an admitted one stays."""
        now = self.clock()
        for record in records:
            if admitted.get(record.engine_id) == record.incarnation and record.state != LEFT:
                continue
            seen = self._seen.get(record.key)
            since = self._left_at.get(record.key) if record.state == LEFT else (None if seen is None else seen.changed)
            if since is None or now - since < self.expire_s:
                continue
            try:
                delete_record(self.store, record.key)
            except Exception as error:  # noqa: BLE001 - tried again at the next poll
                self.emit(HOST_READ_FAILED_EVENT, error=f"delete {record.key}: {type(error).__name__}: {error}"[:300])
                continue
            for memory in (self._seen, self._left, self._left_at, self._refused, self._claims, self._identity):
                memory.pop(record.key, None)
            self.emit(HOST_EXPIRED_EVENT, key=record.key, engine_id=record.engine_id, state=record.state,
                      idle_s=round(now - since))

    def _take_out(self, engine_id: str, incarnation: str, why: str, reason: str, *, final: bool) -> None:
        """``pool.remove`` (``final``: the record left, is gone, or its port is exposed)
        or ``pool.mark_down`` (a stale beat), only while the pool has this incarnation
        and no admission of the id is in flight."""
        with self._lock:
            if self._admitted.get(engine_id) != incarnation or engine_id in self._adding:
                return
            del self._admitted[engine_id]
            self._records.pop(engine_id, None)
        try:
            if final:
                self.pool.remove(engine_id)
            else:
                self.pool.mark_down(engine_id, f"engine registry: {reason}")
        except Exception as error:  # noqa: BLE001 - an id the pool no longer has
            reason = f"{reason} ({'remove' if final else 'mark_down'}: {type(error).__name__}: {error})"
        self.emit(HOST_DOWN_EVENT, engine_id=engine_id, incarnation=incarnation, why=why, reason=reason[:300],
                  removed=final)

    def _identity_refused(self, record: EngineRecord) -> bool:
        """``verify`` says the agent behind the record is another engine: refused (an
        event per reason). Its errors propagate (the caller retries)."""
        if self.verify is None:
            return False
        reason = self.verify(record)
        if reason is None:
            return False
        self._refuse(record.key, f"identity: {reason}", self._identity)
        return True

    def _add(self, record: EngineRecord) -> None:
        engine_id = record.engine_id
        try:
            if self._stop.is_set():
                with self._lock:
                    self._adding.discard(engine_id)
                return
            if self._identity_refused(record):
                with self._lock:
                    self._adding.discard(engine_id)
                    self._retry_at[engine_id] = self.clock() + self.retry_s
                return
            engine = self.build(record)
            if self._stop.is_set():  # stopped while it was built: not admitted
                with self._lock:
                    self._adding.discard(engine_id)
                return
            self.pool.add(engine_id, engine, start=True)
        except Exception as error:  # noqa: BLE001 - tried again after retry_s
            with self._lock:
                self._adding.discard(engine_id)
                self._retry_at[engine_id] = self.clock() + self.retry_s
            if self._stop.is_set():
                return  # the pool stopped meanwhile (PoolStopped): nothing to try again
            self.emit(HOST_ADD_FAILED_EVENT, engine_id=engine_id, incarnation=record.incarnation,
                      error=f"{type(error).__name__}: {error}"[:300], retry_in_s=self.retry_s)
            return
        with self._lock:
            replaced = self._admitted.get(engine_id)
            self._admitted[engine_id] = record.incarnation
            self._records[engine_id] = record
            self._adding.discard(engine_id)
            self._retry_at.pop(engine_id, None)
        self.emit(HOST_ADDED_EVENT, engine_id=engine_id, incarnation=record.incarnation, vllm=record.vllm,
                  agent=record.agent, **({"replaced": replaced} if replaced else {}))
