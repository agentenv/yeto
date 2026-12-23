"""Process entry of the engine agent (``python -m yeto.rl.engine.engine_agent_entry
--spec SPEC.json``): the HTTP surface of :class:`~.engine_agent.EngineAgent` on an
engine node of a session host.

The spec is an engine sampler spec's node half (:mod:`.engine_sampler_entry`):

* ``engine`` (with the optional ``platform`` / ``rollout_fields``): how the agent
  runs the node's engine (``build_engine``; the ROCm card check and the adapter's
  other start checks apply as on a sampler); ``rollout_quant`` is applied first;
* ``sampling`` (optional): only for the score_centering check of a top-K engine
  (the spec's sampling and the environment the engine server inherits);
* ``store`` / ``release_dir``: the release store the agent downloads from (the
  delta mirror of a sampler, ``release_delta.default_mirror``);
* ``base_dir``, ``base_version``, ``start_on_latest``, ``checks``,
  ``expert_selection_sha256``, ``expert_trainable_sha256``: as on a sampler;
  ``max_consecutive_load_failures`` and the ``vram_guard`` limits are the sampler
  breakers (``breakers`` section or the spec keys);
* ``event_tape``: the agent's tape (one file per incarnation, as a sampler's);
* ``engine_agent``: ``{"engine_id", "port", "secret": {"path"}, "poll_s"}`` and
  the optional restart and watchdog settings of :class:`~.engine_agent.EngineAgent`
  (``max_heal_failures``, ``heal_backoff_s``, ``heal_backoff_max_s``,
  ``watchdog_interval_s`` (0: off), ``watchdog_timeout_s``,
  ``watchdog_stall_window_s``, ``watchdog_health_failures``, ``release_bad_after``,
  ``stop_wait_s``), and ``register`` (an engine of an engine pool:
  ``{"vllm", "agent", "heartbeat_s"}``, the engine's endpoints on the session host;
  the agent registers in the member store once its engine started checked, beats
  and leaves there, :mod:`.engine_registry`; a member store that does not open
  ends the agent with 1 before its engine starts). The engine must reload in place
  (``server.in_place_reload``: true): the agent refuses any other at start. The
  server binds 127.0.0.1 only (the host reaches it through the node's reverse
  tunnel); every request must carry the secret (the file's content, stripped) in
  the ``X-Yeto-Agent-Secret`` header: none answers 401, another 403.

Security: the vLLM server's dev-mode routes (``/collective_rpc``, ``/pause``,
``/resume``, which the in-place reload and the ``turn`` switch need) have no
authentication at all. The node's tunnel to the session host (and anything else)
must never make the vLLM port or the agent port reachable from the sandboxes: only
the session host's control process may reach them.

The store credentials the agent reads from its environment are blanked in the
engine server's environment (``server.extra_env``): the vLLM process never holds
them.

RPC (JSON bodies and answers; an error answer is ``{"error_kind", "message", ...}``;
every route: 401 without the secret header, 403 with another secret, 400 for a
malformed body or record, 503 ``fatal`` once the agent goes down):

* ``GET /agent/state``: 200 :meth:`~.engine_agent.EngineAgent.state` (``booting``
  until the engine started checked);
* ``POST /agent/prefetch {"record", "from_store"?}``: always 202 (accepted: the
  download runs in the background, or the release is on disk already) with what
  ``ready`` answers; whether it landed is ``GET /agent/ready``;
* ``GET /agent/ready?seq=N``: 200 ``on_disk``, ``downloading``, ``queued``,
  ``error_kind`` (``incomplete`` / ``delta`` / ``digest`` / ``download`` /
  ``fatal``);
* ``POST /agent/load {"record"}``: load and check a release on disk. 200 with
  ``report`` and ``state`` (served, checked); 409 ``not_on_disk`` when its files are
  not on disk (prefetch first); 422 ``not_loaded`` when the loader refused it or a
  check failed (``reason``, ``engine_touched``, ``release_error``, ``rolled_back``:
  what the engine serves again, ``fields.known_bad``: refused before, not loaded
  again; ``release_error`` false with ``engine_error``: the engine failed, not the
  release, and is restarted on what it served before); 500 ``error`` for a node
  error (``engine_touched``); 503 while the agent still starts or the engine is
  down (``ready.engine_exited``: the agent restarts it first);
* ``POST /agent/attach {"record" | null, "version"?}``: make the engine serve the
  release (null: the start weights). 200 once it serves it, checked (``report``
  None: it served it already); 202 while the agent still starts (``ready.booting``),
  the engine is down or its restart backs off (``ready.engine_exited``,
  ``ready.retry_in_s``) or the release downloads (``ready``): call again; 409 ``version_mismatch`` for
  null at another version than the start weights; 422 for a download that cannot
  succeed (``digest`` / ``delta`` / ``fatal``) and as ``load`` (``not_loaded``);
* ``POST /agent/mark_served {"seq"}``: 200 once the other downloads are dropped
  (after the engine operation in progress); 409 ``not_served`` when the engine
  does not serve that release;
* ``POST /agent/debug/kill-engine``: kill the engine process as a crash would;
  served only when ``YETO_ENGINE_AGENT_DEBUG=1`` (404 otherwise).

The process exits 0 on SIGTERM / SIGINT (also during the start; the engine is
stopped), 1 when the agent went fatal or the engine did not start checked, 2 on a
refused spec, 64 on unknown command-line arguments.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from yeto.exact_argparse import ExactArgumentParser

from .engine_agent import (
    DEBUG_ENV,
    DEFAULT_HEAL_BACKOFF_MAX_S,
    DEFAULT_HEAL_BACKOFF_S,
    DEFAULT_POLL_S,
    DEFAULT_STOP_WAIT_S,
    DEFAULT_RELEASE_BAD_AFTER,
    DEFAULT_WATCHDOG_HEALTH_FAILURES,
    DEFAULT_WATCHDOG_INTERVAL_S,
    DEFAULT_WATCHDOG_STALL_WINDOW_S,
    DEFAULT_WATCHDOG_TIMEOUT_S,
    ERROR,
    SECRET_HEADER,
    AgentDirectStream,
    AgentError,
    DirectStreamConfig,
    EngineAgent,
    parse_direct_stream_config,
)
from .weight_fast_cache import FastCacheConfig, WeightFastCache, parse_fast_cache_config

AGENT_SECTION = "engine_agent"
LISTEN_HOST = "127.0.0.1"
FATAL_EXIT_CODE = 1
SPEC_EXIT_CODE = 2
USAGE_EXIT_CODE = 64  # unknown arguments (argparse's own 2 is the refused spec's)
FATAL_GRACE_S = 1.0  # the answer that made the agent fatal goes out before the server stops
MAX_BODY_BYTES = 16 << 20
SPEC_REJECTED_MARKER = "[engine-agent] spec rejected:"
PREEMPTIBLE_SPARE_ENV = "YETO_ENGINE_PREEMPTIBLE_SPARE"
RECLAIM_RUN_ID_ENV = "YETO_ENGINE_RUN_ID"
RECLAIM_NODE_ENV = "YETO_ENGINE_NODE"
RECLAIM_POLL_S_DEFAULT = 2.0
RECLAIM_MODES = ("turn_cut", "graceful_drain")
RECLAIM_KEYS = frozenset({"run_id", "node", "poll_s", "mode", "drain_timeout_s"})
AGENT_RECLAIM_EVENT = "rl_engine_agent_reclaim_requested"
# blanked in the engine server's environment (module doc): the store's and the clouds'
STORE_CREDENTIAL_ENV = frozenset({
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
    "YETO_RL_STORE_S3_ACCESS_KEY_ID", "YETO_RL_STORE_S3_SECRET_ACCESS_KEY", "YETO_RL_STORE_S3_SESSION_TOKEN",
    "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY",
})
# the optional settings of the section: (name, default, minimum, integer)
TUNING = (("max_heal_failures", None, 1, True), ("heal_backoff_s", DEFAULT_HEAL_BACKOFF_S, 0, False),
          ("heal_backoff_max_s", DEFAULT_HEAL_BACKOFF_MAX_S, 0, False),
          ("watchdog_interval_s", DEFAULT_WATCHDOG_INTERVAL_S, 0, False),
          ("watchdog_timeout_s", DEFAULT_WATCHDOG_TIMEOUT_S, 1e-9, False),
          ("watchdog_stall_window_s", DEFAULT_WATCHDOG_STALL_WINDOW_S, 1e-9, False),
          ("watchdog_health_failures", DEFAULT_WATCHDOG_HEALTH_FAILURES, 1, True),
          ("release_bad_after", DEFAULT_RELEASE_BAD_AFTER, 1, True),
          ("stop_wait_s", DEFAULT_STOP_WAIT_S, 0, False))


# optional engine_agent.direct_stream settings (opt-in; off when omitted)
DIRECT_STREAM_KEYS = frozenset({
    "enabled", "pool_zone", "fanout_endpoint", "run_id", "chunk_timeout_s",
    "stream_timeout_s", "max_seed_reelections", "max_buffer_mib",
    "late_joiner_grace_s",
})
DEFAULT_DIRECT_STREAM_CHUNK_TIMEOUT_S = 30.0
DEFAULT_DIRECT_STREAM_STREAM_TIMEOUT_S = 120.0
DEFAULT_DIRECT_STREAM_MAX_SEED_REELECTIONS = 2
DEFAULT_DIRECT_STREAM_MAX_BUFFER_MIB = 256
MAX_DIRECT_STREAM_BUFFER_MIB = 1024
DEFAULT_WAN_LATE_JOINER_GRACE_S = 15.0
DIRECT_STREAM_LISTENING_EVENT = "rl_engine_agent_direct_stream_listening"
_POOL_ZONE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")


class AgentSpecError(ValueError):
    """The agent spec is incomplete or contradicts itself."""


DirectStreamSettings = DirectStreamConfig


def validate_pool_zone(value: Any, *, where: str) -> str:
    """Validate an in-pool zone label (ASCII token without whitespace or path separators)."""
    if not isinstance(value, str) or not _POOL_ZONE_RE.fullmatch(value):
        raise AgentSpecError(f"{where} must be a zone label of [A-Za-z0-9_.-] (1..63 chars), got {value!r}")
    return value


def validate_fanout_endpoint(value: Any, *, where: str) -> str:
    """Validate an authenticated in-pool fanout endpoint (``mtls://<host>:<port>`` only)."""
    if not isinstance(value, str) or not value.strip():
        raise AgentSpecError(f"{where} must be an mtls://<host>:<port> endpoint, got {value!r}")
    text = value.strip()
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError:
        parsed, port = None, None
    if (parsed is None or parsed.scheme != "mtls" or not parsed.hostname or port is None
            or not 1 <= port <= 65535 or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise AgentSpecError(
            f"{where} must be an authenticated mtls://<host>:<port> endpoint (plaintext endpoints "
            f"are refused), got {value!r}")
    return text.rstrip("/")


def parse_direct_stream(raw: Any, *, where: str = f"spec.{AGENT_SECTION}.direct_stream") -> DirectStreamSettings | None:
    """Validate an optional ``direct_stream`` section; returns None when omitted."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise AgentSpecError(f"{where} must be an object, got {type(raw).__name__}")
    unknown = sorted(set(raw) - DIRECT_STREAM_KEYS)
    if unknown:
        raise AgentSpecError(f"{where}: unknown keys {unknown} (known: {sorted(DIRECT_STREAM_KEYS)})")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise AgentSpecError(f"{where}.enabled must be a boolean, got {enabled!r}")
    pool_zone_raw = raw.get("pool_zone")
    pool_zone = None if pool_zone_raw is None else validate_pool_zone(pool_zone_raw, where=f"{where}.pool_zone")
    endpoint_raw = raw.get("fanout_endpoint")
    fanout_endpoint = (None if endpoint_raw is None
                       else validate_fanout_endpoint(endpoint_raw, where=f"{where}.fanout_endpoint"))
    run_id_raw = raw.get("run_id")
    run_id: str | None = None
    if run_id_raw is not None:
        if not isinstance(run_id_raw, str) or not run_id_raw.strip() or "/" in run_id_raw:
            raise AgentSpecError(f"{where}.run_id must be a non-empty string without '/', got {run_id_raw!r}")
        run_id = run_id_raw.strip()
    chunk_timeout_s = raw.get("chunk_timeout_s", DEFAULT_DIRECT_STREAM_CHUNK_TIMEOUT_S)
    if (isinstance(chunk_timeout_s, bool) or not isinstance(chunk_timeout_s, (int, float))
            or not math.isfinite(chunk_timeout_s) or chunk_timeout_s <= 0):
        raise AgentSpecError(f"{where}.chunk_timeout_s must be a positive finite number, got {chunk_timeout_s!r}")
    stream_timeout_s = raw.get("stream_timeout_s", DEFAULT_DIRECT_STREAM_STREAM_TIMEOUT_S)
    if (isinstance(stream_timeout_s, bool) or not isinstance(stream_timeout_s, (int, float))
            or not math.isfinite(stream_timeout_s) or stream_timeout_s <= 0):
        raise AgentSpecError(f"{where}.stream_timeout_s must be a positive finite number, got {stream_timeout_s!r}")
    reelections = raw.get("max_seed_reelections", DEFAULT_DIRECT_STREAM_MAX_SEED_REELECTIONS)
    if isinstance(reelections, bool) or not isinstance(reelections, int) or reelections < 0:
        raise AgentSpecError(f"{where}.max_seed_reelections must be an integer >= 0, got {reelections!r}")
    max_buffer_mib = raw.get("max_buffer_mib", DEFAULT_DIRECT_STREAM_MAX_BUFFER_MIB)
    if (isinstance(max_buffer_mib, bool) or not isinstance(max_buffer_mib, int)
            or not 1 <= max_buffer_mib <= MAX_DIRECT_STREAM_BUFFER_MIB):
        raise AgentSpecError(
            f"{where}.max_buffer_mib must be an integer in 1..{MAX_DIRECT_STREAM_BUFFER_MIB}, "
            f"got {max_buffer_mib!r}")
    late_joiner_grace_s = raw.get("late_joiner_grace_s", 0.0)
    if (isinstance(late_joiner_grace_s, bool) or not isinstance(late_joiner_grace_s, (int, float))
            or not math.isfinite(late_joiner_grace_s) or late_joiner_grace_s < 0):
        raise AgentSpecError(
            f"{where}.late_joiner_grace_s must be a finite number >= 0, got {late_joiner_grace_s!r}")
    return DirectStreamSettings(
        enabled=enabled,
        pool_zone=pool_zone,
        fanout_endpoint=fanout_endpoint,
        run_id=run_id,
        chunk_timeout_s=float(chunk_timeout_s),
        stream_timeout_s=float(stream_timeout_s),
        max_seed_reelections=int(reelections),
        max_buffer_mib=int(max_buffer_mib),
        late_joiner_grace_s=float(late_joiner_grace_s),
    )


@dataclass(frozen=True)
class ReclaimSettings:
    """Opt-in preemptible-spare reclaim configuration (``engine_agent.reclaim`` or
    ``YETO_ENGINE_PREEMPTIBLE_SPARE=1``)."""

    run_id: str | None = None
    node: str | None = None
    poll_s: float = RECLAIM_POLL_S_DEFAULT
    mode: str = "turn_cut"
    drain_timeout_s: float = 30.0


def _truthy_env(value: str | None) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def reclaim_settings(spec: Mapping[str, Any],
                     environ: Mapping[str, str] | None = None) -> ReclaimSettings | None:
    """Parse opt-in preemptible-spare reclaim config from ``spec.engine_agent.reclaim`` or
    environment variables; returns None when not enabled (zero default behavior change)."""
    section = spec.get(AGENT_SECTION) if isinstance(spec.get(AGENT_SECTION), Mapping) else {}
    raw = section.get("reclaim")
    if raw is not None:
        if not isinstance(raw, Mapping):
            raise AgentSpecError(f"spec.{AGENT_SECTION}.reclaim must be a mapping")
        unknown = sorted(set(raw) - RECLAIM_KEYS)
        if unknown:
            raise AgentSpecError(f"spec.{AGENT_SECTION}.reclaim: unknown keys {unknown} "
                                 f"(known: {sorted(RECLAIM_KEYS)})")
        run_id = raw.get("run_id")
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise AgentSpecError(f"spec.{AGENT_SECTION}.reclaim.run_id must be a non-empty string, got {run_id!r}")
        node = raw.get("node")
        if node is not None and (not isinstance(node, str) or not node.strip()):
            raise AgentSpecError(f"spec.{AGENT_SECTION}.reclaim.node must be a non-empty string, got {node!r}")
        poll_s = raw.get("poll_s", RECLAIM_POLL_S_DEFAULT)
        if isinstance(poll_s, bool) or not isinstance(poll_s, (int, float)) \
                or not math.isfinite(float(poll_s)) or float(poll_s) <= 0:
            raise AgentSpecError(f"spec.{AGENT_SECTION}.reclaim.poll_s must be > 0, got {poll_s!r}")
        mode = raw.get("mode", "turn_cut")
        if mode not in RECLAIM_MODES:
            raise AgentSpecError(f"spec.{AGENT_SECTION}.reclaim.mode must be one of {RECLAIM_MODES}, got {mode!r}")
        drain_timeout_s = raw.get("drain_timeout_s", 30.0)
        if isinstance(drain_timeout_s, bool) or not isinstance(drain_timeout_s, (int, float)) \
                or not math.isfinite(float(drain_timeout_s)) or float(drain_timeout_s) < 0:
            raise AgentSpecError(f"spec.{AGENT_SECTION}.reclaim.drain_timeout_s must be >= 0, got {drain_timeout_s!r}")
        reg_node = None
        if isinstance(section.get("register"), Mapping):
            raw_rn = section["register"].get("node")
            reg_node = str(raw_rn).strip() if isinstance(raw_rn, str) and raw_rn.strip() else None
        return ReclaimSettings(
            run_id=None if run_id is None else run_id.strip(),
            node=(node.strip() if node is not None else reg_node),
            poll_s=float(poll_s),
            mode=str(mode),
            drain_timeout_s=float(drain_timeout_s),
        )
    env = environ or {}
    if not _truthy_env(env.get(PREEMPTIBLE_SPARE_ENV)):
        return None
    run_id = str(env.get(RECLAIM_RUN_ID_ENV) or "").strip() or None
    node = str(env.get(RECLAIM_NODE_ENV) or "").strip() or None
    if node is None and isinstance(section.get("register"), Mapping):
        raw_rn = section["register"].get("node")
        node = str(raw_rn).strip() if isinstance(raw_rn, str) and raw_rn.strip() else None
    return ReclaimSettings(run_id=run_id, node=node)


class ReclaimHook:
    """Thread-safe same-run preemptible-spare reclaim state and notification hook
    (instantiated only when preemptible reclaim is enabled)."""

    def __init__(self, settings: ReclaimSettings, *, engine_id: str, emit: Callable[..., None],
                 registration: Any = None, stop: threading.Event | None = None,
                 on_reclaim: Callable[[Mapping[str, Any]], None] | None = None,
                 wall: Callable[[], float] = time.time) -> None:
        self.settings = settings
        self.engine_id = str(engine_id)
        self.emit = emit
        self.registration = registration
        self._stop = stop
        self._on_reclaim = on_reclaim
        self._wall = wall
        self._lock = threading.Lock()
        self._reclaimed = False
        self._reason: str | None = None
        self._mode: str | None = None
        self._drain_timeout_s: float | None = None
        self._requested_by: str | None = None
        self._requested_at: float | None = None

    @property
    def reclaimed(self) -> bool:
        with self._lock:
            return self._reclaimed

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": True,
                "reclaimed": self._reclaimed,
                "run_id": self.settings.run_id,
                "node": self.settings.node,
                "reason": self._reason,
                "mode": self._mode or self.settings.mode,
                "drain_timeout_s": self.settings.drain_timeout_s if self._drain_timeout_s is None
                else self._drain_timeout_s,
                "requested_by": self._requested_by,
                "requested_at": self._requested_at,
            }

    def leave_reason(self, default: str = "stopped") -> str:
        from .engine_registry import RECLAIM_LEAVE_REASON  # noqa: PLC0415

        with self._lock:
            if self._reclaimed:
                return self._reason or RECLAIM_LEAVE_REASON
            return default

    def trigger(self, reason: str | None = None, *, mode: str | None = None,
                drain_timeout_s: float | None = None, requested_by: str | None = None,
                leave: bool = False) -> dict[str, Any]:
        from .engine_registry import RECLAIM_LEAVE_REASON  # noqa: PLC0415

        why = str(reason or RECLAIM_LEAVE_REASON)[:300]
        eff_mode = str(mode) if mode in RECLAIM_MODES else self.settings.mode
        eff_timeout = self.settings.drain_timeout_s if drain_timeout_s is None else float(drain_timeout_s)
        with self._lock:
            first = not self._reclaimed
            self._reclaimed = True
            self._reason = why
            self._mode = eff_mode
            self._drain_timeout_s = eff_timeout
            if requested_by is not None:
                self._requested_by = str(requested_by)
            if self._requested_at is None:
                self._requested_at = self._wall()
        snap = self.snapshot()
        if first:
            self.emit(AGENT_RECLAIM_EVENT, engine_id=self.engine_id, node=self.settings.node,
                      run_id=self.settings.run_id, reason=why, mode=eff_mode,
                      drain_timeout_s=eff_timeout, requested_by=self._requested_by)
        if self.registration is not None:
            if leave:
                self.registration.leave(why)
            elif first:
                self.registration.drain(why, mode=eff_mode, timeout_s=eff_timeout)
        if leave and self._stop is not None:
            self._stop.set()
        if first and self._on_reclaim is not None:
            try:
                self._on_reclaim(snap)
            except Exception:  # noqa: BLE001 - hook errors never fail reclaim handling
                pass
        return snap


@dataclass(frozen=True)
class AgentSettings:
    engine_id: str
    port: int
    secret_path: Path
    poll_s: float = DEFAULT_POLL_S
    tuning: Mapping[str, Any] = field(default_factory=dict)  # TUNING keys the spec set
    fast_cache: FastCacheConfig | None = None
    direct_stream: DirectStreamConfig | None = None


def agent_settings(spec: Mapping[str, Any]) -> AgentSettings:
    """The ``engine_agent`` section (module doc)."""
    section = spec.get(AGENT_SECTION)
    if not isinstance(section, Mapping):
        raise AgentSpecError(f"spec.{AGENT_SECTION} is required (engine_id, port, secret.path)")
    unknown = set(section) - {"engine_id", "port", "secret", "poll_s", "host", "register", "fast_cache",
                              "direct_stream", "reclaim",
                              *(name for name, *_ in TUNING)}
    if unknown:
        raise AgentSpecError(f"spec.{AGENT_SECTION}: unknown keys {sorted(unknown)}")
    if section.get("host", LISTEN_HOST) != LISTEN_HOST:
        raise AgentSpecError(f"spec.{AGENT_SECTION}.host: the agent binds {LISTEN_HOST} only (the host reaches it "
                             f"through the node's reverse tunnel), got {section.get('host')!r}")
    engine_id = section.get("engine_id")
    if not isinstance(engine_id, str) or not engine_id:
        raise AgentSpecError(f"spec.{AGENT_SECTION}.engine_id must be a non-empty string")
    port = section.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise AgentSpecError(f"spec.{AGENT_SECTION}.port must be a TCP port, got {port!r}")
    secret = section.get("secret")
    if not isinstance(secret, Mapping) or not secret.get("path"):
        raise AgentSpecError(f"spec.{AGENT_SECTION}.secret must be {{\"path\": <file>}}")
    poll_s = section.get("poll_s", DEFAULT_POLL_S)
    if isinstance(poll_s, bool) or not isinstance(poll_s, (int, float)) or poll_s <= 0:
        raise AgentSpecError(f"spec.{AGENT_SECTION}.poll_s must be > 0, got {poll_s!r}")
    tuning: dict[str, Any] = {}
    for name, _default, minimum, integer in TUNING:
        if name not in section:
            continue
        value = section[name]
        ok = not isinstance(value, bool) and isinstance(value, int if integer else (int, float))
        if not ok or value < minimum:
            raise AgentSpecError(f"spec.{AGENT_SECTION}.{name} must be {'an integer' if integer else 'a number'} "
                                 f">= {minimum:g}, got {value!r}")
        tuning[name] = int(value) if integer else float(value)
    fast_cache: FastCacheConfig | None = None
    if section.get("fast_cache") is not None:
        try:
            fast_cache = parse_fast_cache_config(section["fast_cache"], where=f"spec.{AGENT_SECTION}.fast_cache")
        except ValueError as error:
            raise AgentSpecError(str(error)) from None
    direct_stream: DirectStreamConfig | None = None
    if section.get("direct_stream") is not None:
        try:
            direct_stream = parse_direct_stream_config(
                section["direct_stream"], where=f"spec.{AGENT_SECTION}.direct_stream"
            )
        except ValueError as error:
            raise AgentSpecError(str(error)) from None
    if section.get("register") is not None:
        from .engine_registry import RegistrationError, register_settings  # noqa: PLC0415

        try:
            register_settings(section["register"])
        except RegistrationError as error:
            raise AgentSpecError(f"spec.{AGENT_SECTION}: {error}") from None
    if section.get("reclaim") is not None:
        reclaim_settings(spec)
    return AgentSettings(engine_id=engine_id, port=int(port), secret_path=Path(str(secret["path"])).expanduser(),
                         poll_s=float(poll_s), tuning=tuning, fast_cache=fast_cache, direct_stream=direct_stream)


def read_secret(path: str | os.PathLike[str]) -> str:
    """The shared secret: the file's content, stripped (never printed)."""
    try:
        value = Path(path).expanduser().read_text(encoding="utf-8").strip()
    except OSError as error:
        raise AgentSpecError(f"cannot read the agent secret file {path}: {error.strerror or error}") from None
    if not value:
        raise AgentSpecError(f"the agent secret file {path} is empty")
    return value


def check_agent_spec(spec: Mapping[str, Any]) -> AgentSettings:
    """What the spec alone decides (no file, no store, no engine)."""
    settings = agent_settings(spec)
    if not isinstance(spec.get("engine"), Mapping):
        raise AgentSpecError("spec.engine is required (how the agent runs the node's engine)")
    if not spec.get("store"):
        raise AgentSpecError("spec.store is required (the release store the agent downloads from)")
    if not spec.get("event_tape"):
        raise AgentSpecError("spec.event_tape is required")
    return settings


def agent_releases(spec: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> Any:
    """The release store of ``spec`` (as a sampler's r2 data path opens it)."""
    from .policy_release import RELEASE_DIR, PolicyReleaseStore  # noqa: PLC0415
    from .release_delta import default_mirror  # noqa: PLC0415
    from .resume import store_for  # noqa: PLC0415

    store = str(spec["store"])
    return PolicyReleaseStore(store_for(store, environ=environ), release_dir=str(spec.get("release_dir") or RELEASE_DIR),
                              mirror=default_mirror(environ, store=store))


def tape_writer(path: str | os.PathLike[str], engine_id: str) -> Callable[..., None]:
    from yeto.rl.event_echo import append_record  # noqa: PLC0415

    tape = Path(path).expanduser()
    tape.parent.mkdir(parents=True, exist_ok=True)

    def emit(event: str, **fields: Any) -> None:
        append_record(tape, {"engine_id": engine_id, "time_unix": time.time(), "event": event, **fields})

    return emit


# ---------------------------------------------------------------------- http

def _handler(agent: EngineAgent, secret: str, debug: bool,
             reclaim_hook: ReclaimHook | None = None) -> type[BaseHTTPRequestHandler]:
    expected = secret.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "yeto-engine-agent"
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - BaseHTTPRequestHandler's name
            return

        def _answer(self, status: int, body: Any) -> None:
            data = json.dumps(body, sort_keys=True, default=str).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            given = self.headers.get(SECRET_HEADER)
            if given is None:
                self._answer(401, {"error_kind": "unauthorized", "message": f"{SECRET_HEADER} header missing"})
                return False
            if not hmac.compare_digest(given.encode("utf-8"), expected):
                self._answer(403, {"error_kind": "forbidden", "message": f"{SECRET_HEADER} does not match"})
                return False
            return True

        def _body(self) -> dict[str, Any]:
            given = self.headers.get("Content-Length")
            try:
                length = int(given or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                self.close_connection = True  # the unread body would be taken for the next request
                if length < 0:
                    raise AgentError(400, ERROR, f"Content-Length {given!r} is not a byte count")
                raise AgentError(413, ERROR, f"body of {length} bytes is too large")
            raw = self.rfile.read(length) if length else b""
            if not raw:
                return {}
            try:
                doc = json.loads(raw)
            except ValueError as error:
                raise AgentError(400, ERROR, f"body is not JSON: {error}") from None
            if not isinstance(doc, dict):
                raise AgentError(400, ERROR, "body must be a JSON object")
            return doc

        def _route(self, method: str) -> None:
            if not self._authorized():
                if method == "POST":  # the unread body would be taken for the next request
                    self.close_connection = True
                return
            url = urlsplit(self.path)
            try:
                body = self._body() if method == "POST" else {}
                status, answer = route(agent, method, url.path, parse_qs(url.query), body, debug=debug,
                                       reclaim_hook=reclaim_hook)
            except AgentError as error:
                status, answer = error.status, error.body
            except Exception as error:  # noqa: BLE001 - a 500 answer, never a dead handler
                status, answer = 500, {"error_kind": ERROR, "message": f"{type(error).__name__}: {error}"[:600]}
            self._answer(status, answer)

        def do_GET(self) -> None:  # noqa: N802 - http.server's name
            self._route("GET")

        def do_POST(self) -> None:  # noqa: N802 - http.server's name
            self._route("POST")

    return Handler


def _seq(value: Any) -> int:
    if isinstance(value, list):
        value = value[0] if value else None
    try:
        return int(value)
    except (TypeError, ValueError):
        raise AgentError(400, ERROR, f"seq must be an integer, got {value!r}") from None


def route(agent: EngineAgent, method: str, path: str, query: Mapping[str, Any], body: Mapping[str, Any], *,
          debug: bool, reclaim_hook: ReclaimHook | None = None) -> tuple[int, Any]:
    """One authorized request -> ``(status, answer)``; raises :class:`AgentError`."""
    if method == "GET" and path == "/agent/state":
        state = agent.state()
        if reclaim_hook is not None and isinstance(state, dict):
            state = {**state, "reclaim": reclaim_hook.snapshot()}
        return 200, state
    if method == "GET" and path == "/agent/ready":
        return 200, agent.ready(_seq(query.get("seq")))
    if method == "GET" and path == "/agent/stream_status":
        return 200, agent.stream_status(_seq(query.get("seq")))
    if method == "POST" and path == "/agent/prefetch":
        hint = body.get("direct_stream_hint")
        if hint is not None and not isinstance(hint, Mapping):
            raise AgentError(400, ERROR, f"direct_stream_hint must be a JSON object, got {type(hint).__name__}")
        if hint is not None:
            _apply_direct_stream_hint_topology(agent, body.get("record"), hint)
            return 202, agent.prefetch(body.get("record"), from_store=bool(body.get("from_store", False)),
                                       direct_stream_hint=hint)
        return 202, agent.prefetch(body.get("record"), from_store=bool(body.get("from_store", False)))
    if method == "POST" and path == "/agent/load":
        return 200, agent.load(body.get("record"))
    if method == "POST" and path == "/agent/attach":
        version = body.get("version")
        return agent.attach(body.get("record"), None if version is None else _seq(version))
    if method == "POST" and path == "/agent/mark_served":
        return 200, agent.mark_served(_seq(body.get("seq")))
    if method == "POST" and path == "/agent/reclaim" and reclaim_hook is not None:
        given_run = body.get("run_id")
        if reclaim_hook.settings.run_id and given_run is not None \
                and str(given_run) != reclaim_hook.settings.run_id:
            raise AgentError(409, "wrong_run",
                             f"reclaim run_id {given_run!r} does not match this engine's run "
                             f"{reclaim_hook.settings.run_id!r}")
        given_node = body.get("node")
        if reclaim_hook.settings.node and given_node is not None \
                and str(given_node) != reclaim_hook.settings.node:
            raise AgentError(409, "wrong_node",
                             f"reclaim node {given_node!r} does not match this engine's node "
                             f"{reclaim_hook.settings.node!r}")
        raw_timeout = body.get("drain_timeout_s")
        timeout_s: float | None = None
        if raw_timeout is not None:
            if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)) \
                    or not math.isfinite(float(raw_timeout)) or float(raw_timeout) < 0:
                raise AgentError(400, ERROR, f"drain_timeout_s must be a finite number >= 0, got {raw_timeout!r}")
            timeout_s = float(raw_timeout)
        mode = body.get("mode")
        if mode is not None and mode not in RECLAIM_MODES:
            raise AgentError(400, ERROR, f"mode must be one of {RECLAIM_MODES}, got {mode!r}")
        return 200, reclaim_hook.trigger(
            reason=body.get("reason"),
            mode=mode,
            drain_timeout_s=timeout_s,
            requested_by=body.get("requested_by"),
            leave=bool(body.get("leave", False)),
        )
    if method == "POST" and path == "/agent/debug/kill-engine" and debug:
        return 200, agent.kill_engine()
    raise AgentError(404, "not_found", f"no {method} {path}")


def make_server(agent: EngineAgent, *, port: int, secret: str, debug: bool = False,
                host: str = LISTEN_HOST,
                reclaim_hook: ReclaimHook | None = None) -> ThreadingHTTPServer:
    """The agent's HTTP server on ``host:port`` (127.0.0.1 only; port 0: any free one)."""
    if host != LISTEN_HOST:
        raise AgentSpecError(f"the engine agent binds {LISTEN_HOST} only, not {host!r}")
    if not secret:
        raise AgentSpecError("the engine agent needs a non-empty secret")
    server = ThreadingHTTPServer((host, int(port)), _handler(agent, secret, debug, reclaim_hook=reclaim_hook))
    server.daemon_threads = True
    return server


def debug_enabled(environ: Mapping[str, str]) -> bool:
    return str(environ.get(DEBUG_ENV) or "").strip() == "1"


# ---------------------------------------------------------------------- run

def _wan_late_joiner_grace_default() -> float:
    from . import weight_fanout  # noqa: PLC0415

    return float(getattr(weight_fanout, "DEFAULT_WAN_LATE_JOINER_GRACE_S", DEFAULT_WAN_LATE_JOINER_GRACE_S))


def _apply_direct_stream_hint_topology(
    agent: EngineAgent,
    record: Any,
    hint: Mapping[str, Any],
) -> None:
    """Apply a ``pool_zone`` fanout topology hint onto the live ``FanoutNode`` receiver."""
    ds = getattr(agent, "direct_stream", None)
    receiver = None if ds is None else getattr(ds, "receiver", None)
    set_topo = None if receiver is None else getattr(receiver, "set_topology", None)
    if not callable(set_topo) or not isinstance(record, Mapping):
        return
    from .session_host import topology_from_hint  # noqa: PLC0415
    from .weight_stream import ReleaseKey  # noqa: PLC0415

    ztopo = topology_from_hint(hint)
    if ztopo is None:
        return
    try:
        rk = ReleaseKey(
            seq=int(record["seq"]),
            version=int(record["version"]),
            path=str(record["path"]),
            policy_hash=str(record["policy_hash"]),
        )
    except (KeyError, TypeError, ValueError):
        return
    try:
        set_topo(rk, ztopo)
    except Exception:  # noqa: BLE001 - hint topology errors never block prefetch
        pass


def _optional_fabric_client(environ: Mapping[str, str]) -> Any:
    """Instantiate a :class:`~yeto.fabric_client.FabricClient` when bridge env vars are set."""
    bridge_unix = str(environ.get("YETO_FABRIC_BRIDGE_UNIX") or "").strip() or None
    bridge_tcp_raw = str(environ.get("YETO_FABRIC_BRIDGE_TCP") or "").strip() or None
    admin_url = str(environ.get("YETO_FABRIC_ADMIN_URL") or "").strip() or None
    if not bridge_unix and not bridge_tcp_raw:
        return None
    from yeto.fabric_client import FabricClient  # noqa: PLC0415

    tcp_addr: tuple[str, int] | None = None
    if bridge_tcp_raw:
        host, _, port_s = bridge_tcp_raw.rpartition(":")
        if not host or not port_s.isdigit():
            raise AgentSpecError(f"invalid YETO_FABRIC_BRIDGE_TCP {bridge_tcp_raw!r}: expected host:port")
        tcp_addr = (host.strip("[]"), int(port_s))
    return FabricClient(
        bridge_unix_path=bridge_unix,
        bridge_tcp_addr=tcp_addr,
        admin_url=admin_url,
    )


def build_direct_stream_receiver(
    spec: Mapping[str, Any],
    settings: AgentSettings,
    *,
    releases: Any,
    environ: Mapping[str, str],
    emit: Callable[..., None],
    transport: Any = None,
) -> AgentDirectStream:
    """Instantiate a real loopback/UDS :class:`~yeto.rl.engine.weight_stream.StreamListener`
    and :class:`~yeto.rl.engine.weight_fanout.FanoutNode` into :class:`AgentDirectStream`
    (eliminating ``receiver=None``) with non-zero WAN default ``late_joiner_grace_s = 15.0``."""
    from .weight_fanout import FanoutNode, ROLE_RELAY  # noqa: PLC0415
    from .weight_stream import PeerIdentity  # noqa: PLC0415
    from .weight_stream_fabric import FabricWeightStreamTransport  # noqa: PLC0415

    ds_cfg = settings.direct_stream
    assert ds_cfg is not None and ds_cfg.enabled

    section = spec.get(AGENT_SECTION) if isinstance(spec.get(AGENT_SECTION), Mapping) else {}
    raw_ds = section.get("direct_stream") if isinstance(section, Mapping) else None
    reg_section = section.get("register") if isinstance(section, Mapping) else None

    pool_zone = (
        ds_cfg.pool_zone
        or (reg_section.get("pool_zone") if isinstance(reg_section, Mapping) else None)
        or "default"
    )
    run_id = (
        ds_cfg.run_id
        or str(environ.get("YETO_RUN_ID") or environ.get("YETO_FABRIC_RUN_ID") or "").strip()
        or str(spec.get("run_id") or "").strip()
        or f"run-{settings.engine_id}"
    )

    if isinstance(raw_ds, Mapping) and "late_joiner_grace_s" in raw_ds:
        effective_grace_s = float(ds_cfg.late_joiner_grace_s)
    elif str(environ.get("YETO_DIRECT_STREAM_LATE_JOINER_GRACE_S") or "").strip():
        effective_grace_s = float(environ["YETO_DIRECT_STREAM_LATE_JOINER_GRACE_S"])
    else:
        effective_grace_s = (
            float(ds_cfg.late_joiner_grace_s)
            if ds_cfg.late_joiner_grace_s > 0.0
            else _wan_late_joiner_grace_default()
        )

    cache_dir_raw = getattr(releases, "cache_dir", None)
    cache_dir = (
        Path(cache_dir_raw)
        if cache_dir_raw is not None
        else Path(tempfile.gettempdir()) / f"yeto-direct-stream-{settings.engine_id}"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)

    listen_unix_raw = str(environ.get("YETO_FABRIC_LISTEN_UNIX") or "").strip() or None
    listen_port_raw = str(environ.get("YETO_FABRIC_LISTEN_PORT") or "").strip()
    listen_port = int(listen_port_raw) if listen_port_raw else 0

    owned_transport = transport is None
    if transport is None:
        fabric_client = _optional_fabric_client(environ)
        local_identity = PeerIdentity(
            cluster_id=str(pool_zone),
            node_id=settings.engine_id,
            run_id=run_id,
            role=ROLE_RELAY,
        )
        transport = FabricWeightStreamTransport(
            run_id=run_id,
            local_identity=local_identity,
            client=fabric_client,
            cluster_id=str(pool_zone),
            listen_host=LISTEN_HOST,
            listen_port=listen_port,
            listen_unix_path=listen_unix_raw,
            listen_timeout_s=ds_cfg.chunk_timeout_s,
        )

    fanout_node = FanoutNode(
        engine_id=settings.engine_id,
        pool_zone=str(pool_zone),
        transport=transport,
        cache_dir=cache_dir,
        run_id=run_id,
        ring_buffer_bytes=int(ds_cfg.max_buffer_mib) * (1 << 20),
        stream_timeout_s=ds_cfg.stream_timeout_s,
        manifest_wait_timeout_s=ds_cfg.stream_timeout_s,
        late_joiner_grace_s=effective_grace_s,
    )
    try:
        listener = fanout_node.start()
    except BaseException:
        fanout_node.close()
        if owned_transport:
            transport.close()
        raise

    if owned_transport:
        orig_close = fanout_node.close

        def _close_with_transport() -> None:
            try:
                orig_close()
            finally:
                transport.close()

        fanout_node.close = _close_with_transport  # type: ignore[method-assign]

    endpoint = ds_cfg.fanout_endpoint
    if endpoint is None and not listener.address.startswith("unix://"):
        endpoint = fanout_node.fanout_endpoint

    bound = AgentDirectStream.from_config(
        ds_cfg,
        receiver=fanout_node,
        close_on_stop=True,
    )
    assert bound is not None
    bound.late_joiner_grace_s = effective_grace_s
    bound.pool_zone = str(pool_zone)
    bound.fanout_endpoint = endpoint

    emit(
        DIRECT_STREAM_LISTENING_EVENT,
        engine_id=settings.engine_id,
        pool_zone=str(pool_zone),
        listen_address=listener.address,
        fanout_endpoint=endpoint,
        late_joiner_grace_s=effective_grace_s,
        max_buffer_mib=int(ds_cfg.max_buffer_mib),
    )
    return bound


def build_agent(spec: Mapping[str, Any], *, environ: Mapping[str, str], incarnation: str,
                emit: Callable[..., None], engine: Any = None, releases: Any = None,
                direct_stream: Any = None,
                on_fatal: Callable[[str], None] | None = None) -> EngineAgent:
    """The agent of ``spec``: its engine (``build_engine``, then the score_centering
    check against the environment the engine server inherits), store and loader."""
    from .engine_sampler_entry import SamplerSpecError, build_engine, check_score_centering  # noqa: PLC0415
    from .sampler_breakers import spec_breakers  # noqa: PLC0415

    settings = agent_settings(spec)
    try:
        if engine is None:
            engine = build_engine(spec)
        check_score_centering(spec, engine, environ)
    except SamplerSpecError as error:
        raise AgentSpecError(str(error)) from None
    from .engine_pool import reloads_in_place  # noqa: PLC0415

    if not reloads_in_place(engine):
        raise AgentSpecError("the engine agent needs an engine that reloads releases in place "
                             "(server.in_place_reload: true): the turn switch loads a release "
                             "into the running server between model calls")
    hide_store_credentials(engine, environ)
    limits = spec_breakers(spec)
    from .sampler_checks import PostLoadChecks  # noqa: PLC0415

    releases_obj = agent_releases(spec, environ) if releases is None else releases
    fast_cache: WeightFastCache | None = None
    if settings.fast_cache is not None and settings.fast_cache.enabled:
        store_obj = getattr(releases_obj, "store", None)
        if store_obj is not None:
            from .policy_release import store_cache_key  # noqa: PLC0415

            store_key = store_cache_key(store_obj)
        else:
            store_key = hashlib.sha256(str(spec.get("store", "default")).encode("utf-8")).hexdigest()[:16]
        fast_cache = WeightFastCache(settings.fast_cache, engine_id=settings.engine_id, store_key=store_key, emit=emit)

    direct_stream_obj: Any = direct_stream
    owned_receiver = False
    if direct_stream_obj is None and settings.direct_stream is not None and settings.direct_stream.enabled:
        direct_stream_obj = build_direct_stream_receiver(
            spec,
            settings,
            releases=releases_obj,
            environ=environ,
            emit=emit,
        )
        owned_receiver = True

    try:
        return EngineAgent(
            engine, releases_obj,
            engine_id=settings.engine_id, incarnation=incarnation, emit=emit,
            checks=PostLoadChecks(**dict(spec.get("checks") or {})),
            base_dir=spec.get("base_dir"), base_version=int(spec.get("base_version", 0)),
            start_on_latest=bool(spec.get("start_on_latest", False)),
            max_consecutive_load_failures=limits.get("sampler.load_failures.max_consecutive_n"),
            expected_selection_sha256=None if spec.get("expert_selection_sha256") is None
            else str(spec["expert_selection_sha256"]),
            expected_trainable_sha256=None if spec.get("expert_trainable_sha256") is None
            else str(spec["expert_trainable_sha256"]),
            poll_s=settings.poll_s, fast_cache=fast_cache, direct_stream=direct_stream_obj,
            on_fatal=on_fatal, **settings.tuning)
    except BaseException:
        if owned_receiver and direct_stream_obj is not None and direct_stream_obj.receiver is not None:
            close_fn = getattr(direct_stream_obj.receiver, "close", None)
            if callable(close_fn):
                close_fn()
        raise


def hide_store_credentials(engine: Any, environ: Mapping[str, str]) -> list[str]:
    """Blank the credentials of the agent's environment in the engine server's
    (``server.extra_env`` wins over the inherited environment): the store client
    of the agent needs them, the vLLM process must not hold them. Returns the
    names blanked."""
    from yeto.island_credential_guard import CLOUD_CREDENTIAL_ENV_NAMES  # noqa: PLC0415

    config = getattr(engine, "config", None)
    extra = getattr(config, "extra_env", None)
    if not isinstance(extra, Mapping):
        return []
    hidden = sorted(n for n in STORE_CREDENTIAL_ENV | CLOUD_CREDENTIAL_ENV_NAMES if environ.get(n) and n not in extra)
    if hidden:
        config.extra_env = {**dict(extra), **{name: "" for name in hidden}}
    return hidden


def default_resource_sampler(spec: Mapping[str, Any]) -> Callable[[Callable[..., None]], Any]:
    """The card telemetry with the high-VRAM alert of an engine sampler
    (``vram_guard.VramWatch``; the ``sampler.vram_guard`` breakers)."""
    from .sampler_breakers import spec_breakers  # noqa: PLC0415
    from .telemetry import ResourceSampler  # noqa: PLC0415
    from .vram_guard import VramWatch  # noqa: PLC0415

    limits = spec_breakers(spec)

    def start(sink: Callable[..., None]) -> Any:
        emit_ = lambda event, **fields: sink(event, **fields)  # noqa: E731
        watch = VramWatch(emit_, high_frac=limits.get("sampler.vram_guard.high_frac_ratio"),
                          realert_s=limits.get("sampler.vram_guard.realert_s"))
        interval_s = limits.get("sampler.vram_guard.interval_s")
        kw = {"interval_s": interval_s} if interval_s else {}
        return ResourceSampler(emit_, vram_watch=watch, **kw).start()

    return start


def run(spec: Mapping[str, Any], *, environ: Mapping[str, str] | None = None, incarnation: str | None = None,
        engine: Any = None, releases: Any = None, direct_stream: Any = None, stop: threading.Event | None = None,
        resource_sampler: Callable[[Callable[..., None]], Any] | None = None,
        on_server: Callable[[ThreadingHTTPServer, EngineAgent], None] | None = None,
        on_reclaim: Callable[[Mapping[str, Any]], None] | None = None) -> int:
    """Serve the agent until ``stop`` is set (0) or the agent goes fatal (1). The
    server is up before the engine starts (``state`` answers during a long start);
    an engine that does not start checked ends the process (1). ``engine`` /
    ``releases`` / ``resource_sampler``: injected parts (tests); ``on_server(server,
    agent)`` sees the bound server; ``on_reclaim`` is invoked when opt-in preemptible
    reclaim is enabled and a same-run reclaim is triggered."""
    from .engine_sampler_entry import apply_rollout_quant, incarnation_tape  # noqa: PLC0415
    from .sampler_resume import new_incarnation  # noqa: PLC0415

    env = os.environ if environ is None else environ
    try:
        spec = apply_rollout_quant(spec)
    except ValueError as error:
        raise AgentSpecError(str(error)) from None
    settings = check_agent_spec(spec)
    reclaim_cfg = reclaim_settings(spec, env)
    secret = read_secret(settings.secret_path)
    incarnation = incarnation or new_incarnation()
    emit = tape_writer(incarnation_tape(spec["event_tape"], incarnation), settings.engine_id)
    try:
        registration = _registration(spec, settings, incarnation, emit, env)
    except Exception as error:  # noqa: BLE001 - a host that never hears of this engine: restart (exit 1)
        print(f"[engine-agent] engine_agent.register is set, but the registration does not open "
              f"({type(error).__name__}: {error}); exiting {FATAL_EXIT_CODE} so the pool restarts it",
              file=sys.stderr, flush=True)
        return FATAL_EXIT_CODE
    stop = stop or threading.Event()
    reclaim_hook: ReclaimHook | None = None
    if reclaim_cfg is not None:
        if registration is not None and registration.node is None and reclaim_cfg.node:
            registration.node = reclaim_cfg.node
        reclaim_hook = ReclaimHook(
            reclaim_cfg, engine_id=settings.engine_id, emit=emit,
            registration=registration, stop=stop, on_reclaim=on_reclaim,
        )
    agent = build_agent(spec, environ=env, incarnation=incarnation, emit=emit, engine=engine, releases=releases,
                        direct_stream=direct_stream, on_fatal=lambda reason: stop.set())
    server = make_server(agent, port=settings.port, secret=secret, debug=debug_enabled(env),
                         reclaim_hook=reclaim_hook)
    serving = threading.Thread(target=server.serve_forever, name="engine-agent-http", daemon=True)
    serving.start()
    print(f"[engine-agent] {settings.engine_id} (incarnation {incarnation}) listening on "
          f"{LISTEN_HOST}:{server.server_address[1]}", flush=True)
    if on_server is not None:
        on_server(server, agent)
    telemetry = (default_resource_sampler(spec) if resource_sampler is None else resource_sampler)(emit)
    code = 0
    joined = False
    reclaim_watch_stop = threading.Event()
    reclaim_watch: threading.Thread | None = None
    try:
        failure = _boot(agent, stop)
        if stop.is_set() and agent.fatal is None:
            return 0  # stopped during the start (the engine is stopped below)
        if failure is not None:
            print(f"[engine-agent] {failure}", file=sys.stderr, flush=True)
            emit("rl_engine_agent_start_failed", engine_id=settings.engine_id, error=str(failure)[:600])
            return FATAL_EXIT_CODE
        agent.start_monitor()
        if registration is not None:
            registration.join()
            joined = True
        if reclaim_hook is not None and registration is not None and reclaim_hook.settings.run_id \
                and reclaim_hook.settings.node:
            reclaim_watch = _start_reclaim_watch(
                registration.store, reclaim_hook, engine_id=settings.engine_id, stop=reclaim_watch_stop,
            )
        stop.wait()
        if agent.fatal is not None:
            from .sampler_breakers import stop_reason_of  # noqa: PLC0415

            print(f"[engine-agent] fatal: {agent.fatal}", file=sys.stderr, flush=True)
            tripped = None if agent.fatal_error is None else stop_reason_of(agent.fatal_error)
            if tripped is not None:
                print(f"[engine-agent] stopped: stop_reason={tripped}", file=sys.stderr, flush=True)
            if joined:  # the host takes the engine out now, not after the grace below
                registration.leave("fatal: " + str(agent.fatal)[:200])
            time.sleep(FATAL_GRACE_S)
            code = FATAL_EXIT_CODE
    finally:
        reclaim_watch_stop.set()
        if reclaim_watch is not None:
            reclaim_watch.join(2.0)
        if joined:  # the session host takes the engine out at once (a no-op after the fatal leave)
            if agent.fatal is not None:
                leave_why = "fatal: " + str(agent.fatal)[:200]
            elif reclaim_hook is not None:
                leave_why = reclaim_hook.leave_reason("stopped")
            else:
                leave_why = "stopped"
            registration.leave(leave_why)
        server.shutdown()
        server.server_close()
        agent.stop()
        if telemetry is not None:
            try:
                telemetry.stop()
            except Exception:  # noqa: BLE001 - stopping
                pass
    return code


def _start_reclaim_watch(store: Any, hook: ReclaimHook, *, engine_id: str,
                         stop: threading.Event) -> threading.Thread:
    """Background watcher polling only this run's ``fleet/nodes/<node>/reclaim.json``
    when opt-in preemptible-spare reclaim is enabled."""
    from .engine_registry import RECLAIM_LEAVE_REASON, read_reclaim_requests  # noqa: PLC0415

    want_run = str(hook.settings.run_id or "")
    want_node = str(hook.settings.node or "")
    poll_s = float(hook.settings.poll_s)

    def _watch() -> None:
        while not stop.is_set() and not hook.reclaimed:
            try:
                docs = read_reclaim_requests(store, run_id=want_run)
            except Exception:  # noqa: BLE001 - best effort; next poll retries
                docs = []
            for doc in docs:
                doc_node = str(doc.get("node") or "")
                doc_eid = doc.get("engine_id")
                if doc_node != want_node:
                    continue
                if doc_eid is not None and str(doc_eid) != str(engine_id):
                    continue
                hook.trigger(
                    RECLAIM_LEAVE_REASON,
                    mode=doc.get("mode"),
                    drain_timeout_s=doc.get("drain_timeout_s"),
                    requested_by=doc.get("requested_by"),
                )
                return
            stop.wait(poll_s)

    thread = threading.Thread(target=_watch, name="engine-reclaim-watch", daemon=True)
    thread.start()
    return thread


def _registration(spec: Mapping[str, Any], settings: AgentSettings, incarnation: str, emit: Callable[..., None],
                  environ: Mapping[str, str]) -> Any:
    """The engine's registration in the member store, not joined yet
    (``engine_agent.register``; None without it). A registration that is configured
    but does not open (no store, no credentials) raises: the agent exits 1 before its
    engine starts, and the pool restarts it, instead of serving an engine the session
    host never hears of."""
    from .engine_registry import AGENT_REGISTER_FAILED_EVENT, registration_of  # noqa: PLC0415

    try:
        return registration_of(spec, engine_id=settings.engine_id, incarnation=incarnation, emit=emit,
                               environ=environ)
    except Exception as error:
        emit(AGENT_REGISTER_FAILED_EVENT, engine_id=settings.engine_id, incarnation=incarnation, state="up",
             failures=1, error=f"{type(error).__name__}: {error}"[:300], fatal=True)
        raise


def _boot(agent: EngineAgent, stop: threading.Event) -> BaseException | None:
    """Boot the agent on its own thread so a stop (SIGTERM) is seen during a long
    start; the boot's error (None: it booted, or the stop came first)."""
    failure: list[BaseException] = []
    booted = threading.Event()

    def boot() -> None:
        try:
            agent.boot()
        except BaseException as error:  # noqa: BLE001 - reported by run
            failure.append(error)
        finally:
            booted.set()

    threading.Thread(target=boot, name="engine-agent-boot", daemon=True).start()
    while not booted.wait(0.2):
        if stop.is_set():
            return None
    return failure[0] if failure else None


def main(argv: list[str] | None = None) -> int:
    parser = ExactArgumentParser(prog="python -m yeto.rl.engine.engine_agent_entry",
                                 description="run the engine agent of a session host's engine node")
    parser.add_argument("--spec", required=True, help="the agent spec JSON (module doc)")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return 0 if exit_.code in (0, None) else USAGE_EXIT_CODE
    from .engine_sampler_entry import SamplerSpecError, load_spec  # noqa: PLC0415

    stop = threading.Event()

    def on_signal(signum: int, frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        return run(load_spec(args.spec), stop=stop)
    except (AgentSpecError, SamplerSpecError) as error:
        print(f"{SPEC_REJECTED_MARKER} {error}", file=sys.stderr, flush=True)
        return SPEC_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
