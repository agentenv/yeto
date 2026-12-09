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
checked), ``downloading``, ``base_fingerprint``, ``last_error``,
``bad_releases``, ``heal_failures``, ``engine_exited`` (why the engine is down,
until it is restarted), ``heal_retry_in_s`` (the backoff left), ``watchdog`` and
``r3_layers`` (``{"moe_layers", "dense_layers"}``: the R3 layer counts the node's
engine was started with, read from the checkpoint on this node; None without R3 or
until the engine started: the session host has no weights and shapes the routed
experts with these unless its own config says otherwise).

A release's errors and the engine's errors are told apart:

* the release's: with the engine healthy, the loader refused it before touching the
  engine, or the engine loaded it and a check of the model's output failed. The
  agent remembers the release as bad (another order of it is refused at once, the
  loader does not run again) and, when the engine was touched, loads the release it
  served checked before again (the rollback). The answer is 422 ``not_loaded``; it
  never counts toward going fatal (whether every engine refused one release is the
  host loader's count);
* the engine's: the engine does not come up or went away (a load or a check that
  failed because the server exited or stopped answering, a restart or a rollback
  that fails, a node-side error such as a full disk). Such a failure never marks a
  release bad, nor does a failure of the release the engine served checked before
  (the rollback target). They count in a row (``heal_failures``); the agent
  restarts the engine on the release it was last ordered to serve with a backoff
  (``heal_backoff_s``, times 3 per failure, at most ``heal_backoff_max_s``; every
  failed restart backs off), and at ``max_heal_failures`` it goes fatal (the
  ``sampler.load_failures`` breaker) and its process exits non-zero, so the node's
  lifecycle manager replaces the node. While the engine is down or the restart
  backs off, ``attach`` answers 202 (``ready.engine_exited``) and ``load`` 503;
* the same error of one release ordered again and again (a release whose index the
  overlay cannot read, one whose load crashes the server each time) counts once
  toward ``heal_failures``; at ``release_bad_after`` repeats it is the release's.

Self-healing: when the engine process exits on its own (the server adapter's own
exit check, also run by ``attach`` and ``load``), or the watchdog killed it, the
agent restarts it as above (from a fresh server process when a load broke it, never
an in-place reload of unknown weights); ``checked`` is false until the checks pass.
The watchdog (``watchdog_interval_s``; 0: off) looks at an idle engine:

* ``GET /health`` (``watchdog_timeout_s``) failing ``watchdog_health_failures``
  times in a row: ``/resume`` once (a server a failed host ``/resume`` left paused),
  one more failure: it kills the server process group it started;
* a one-token generation that it starts and does not wait for (it may queue behind
  long agentic requests): when it has not returned and the server generated no
  token for ``watchdog_stall_window_s`` (vLLM's ``generation_tokens_total`` in
  ``/metrics``), ``/resume`` once, then the kill. A long queue that makes progress
  is never a stall; a probe still waiting is never counted as a failure.

The restart follows the kill.

``start_on_latest``: the agent reads the newest release and starts the engine on it
(resolved on this node; the host never resolves a release). A newest release that
cannot be fetched, is refused or fails in any other way leaves the engine on its
base (the reason is on the tape, ``rl_engine_agent_start_fallback``); the agent
starts anyway.

The agent needs an engine that reloads a release into its running server
(``in_place_reload``); the entry refuses any other at start.

A download prunes the node's cache: the release being loaded and the one to roll
back to are pinned (:meth:`~.policy_release.PolicyReleaseStore.pinned`) while an
operation runs, and ``mark_served`` waits for the operation.

The HTTP surface is :mod:`.engine_agent_entry`; the host side is the ``vllm-agent``
adapter (``yeto.rl.adapters.sampler_engines.vllm_agent``).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .engine_registry import RegistrationError, mtls_fanout_endpoint, validate_pool_zone
from .object_store import is_fatal_store_error
from .policy_release import (
    RECORD,
    PolicyRelease,
    PolicyReleaseError,
    ReleaseDigestMismatch,
    ReleaseIncomplete,
    ReleaseNotLoaded,
    _Fetch,
    check_complete,
    check_release_files,
    checkpoint_fingerprint,
)
from .release_delta import ReleaseDeltaError
from .sampler_breakers import trip
from .sampler_checks import LOAD_CHECK_FAILED_EVENT, PortReleaseLoader, PostLoadChecks, SamplerLoadFatal
from .sampler_engine import EngineUnavailable, SamplerEngineError, SamplingParams
from .weight_fast_cache import TIER_NVME, TIER_SHM, TIER_STORE, WeightFastCache
from .weight_stream import DeltaBaseMissingError, DirectReleaseSession, IntegrityError, ReleaseKey, SessionState

SECRET_HEADER = "X-Yeto-Agent-Secret"  # every request carries the shared secret in this header
DEBUG_ENV = "YETO_ENGINE_AGENT_DEBUG"  # "1": the debug endpoints are served
DEFAULT_POLL_S = 5.0
DEFAULT_HEAL_BACKOFF_S = 5.0
DEFAULT_HEAL_BACKOFF_MAX_S = 300.0
HEAL_BACKOFF_FACTOR = 3.0
# the watchdog (module doc): a one-token request may queue behind long agentic
# requests, so it judges the server by its token progress, not by the probe's wait
DEFAULT_WATCHDOG_INTERVAL_S = 30.0
DEFAULT_WATCHDOG_TIMEOUT_S = 30.0  # each /health, /metrics and /resume call of the watchdog
DEFAULT_WATCHDOG_STALL_WINDOW_S = 900.0
DEFAULT_WATCHDOG_HEALTH_FAILURES = 3
DEFAULT_RELEASE_BAD_AFTER = 3  # the same engine-side error of one release this often: the release's
GENERATION_TOKENS_METRIC = "vllm:generation_tokens_total"
DEFAULT_STOP_WAIT_S = 30.0  # a stop waits this long for an engine operation in progress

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
START_FALLBACK_EVENT = "rl_engine_agent_start_fallback"
PREFETCH_EVENT = "rl_engine_agent_prefetch"
FETCHED_EVENT = "rl_engine_agent_fetched"
LOADED_EVENT = "rl_engine_agent_loaded"
LOAD_FAILED_EVENT = "rl_engine_agent_load_failed"
ROLLED_BACK_EVENT = "rl_engine_agent_rolled_back"
EXITED_EVENT = "rl_engine_agent_engine_exited"
RESTARTED_EVENT = "rl_engine_agent_engine_restarted"
STALLED_EVENT = "rl_engine_agent_engine_stalled"
MARK_SERVED_EVENT = "rl_engine_agent_mark_served"
FATAL_EVENT = "rl_engine_agent_fatal"
START_ON_LATEST_EVENT = "rl_engine_agent_start_on_latest"
DEBUG_KILL_EVENT = "rl_engine_agent_debug_kill"

# Direct weight streaming delivery sources and standardized fallback reasons
# (emitted only when direct_stream is enabled; disabled mode is byte-identical).
DELIVERY_DIRECT_WAN = "direct_wan"
DELIVERY_P2P_FANOUT = "p2p_fanout"
DELIVERY_STORE_FALLBACK = "object_store_fallback"
DELIVERY_SOURCES = (DELIVERY_DIRECT_WAN, DELIVERY_P2P_FANOUT, DELIVERY_STORE_FALLBACK)

FALLBACK_CHANNEL_DOWN = "channel_down"
FALLBACK_CHUNK_CORRUPT = "chunk_corrupt"
FALLBACK_SEED_LOST = "seed_lost"
FALLBACK_LATE_JOINER = "late_joiner"
FALLBACK_DELTA_BASE_MISSING = "delta_base_missing"
FALLBACK_TIMEOUT = "timeout"
FALLBACK_REASONS = (
    FALLBACK_CHANNEL_DOWN,
    FALLBACK_CHUNK_CORRUPT,
    FALLBACK_SEED_LOST,
    FALLBACK_LATE_JOINER,
    FALLBACK_DELTA_BASE_MISSING,
    FALLBACK_TIMEOUT,
)

DEFAULT_STREAM_CHUNK_TIMEOUT_S = 30.0
DEFAULT_STREAM_TIMEOUT_S = 120.0
DEFAULT_STREAM_MAX_SEED_REELECTIONS = 2
DEFAULT_STREAM_MAX_BUFFER_MIB = 256
DEFAULT_INCOMPLETE_RETRY_BASE_S = 0.5
DEFAULT_INCOMPLETE_RETRY_MAX_S = 5.0
DEFAULT_INCOMPLETE_RETRY_TIMEOUT_S = 60.0
DEFAULT_STREAM_POLL_INTERVAL_S = 0.02

DIRECT_STREAM_SPEC_KEYS = frozenset({
    "enabled",
    "pool_zone",
    "fanout_endpoint",
    "run_id",
    "chunk_timeout_s",
    "stream_timeout_s",
    "max_seed_reelections",
    "max_buffer_mib",
    "late_joiner_grace_s",
    "incomplete_retry_base_s",
    "incomplete_retry_max_s",
    "incomplete_retry_timeout_s",
})


def normalize_fallback_reason(reason: str | None) -> str:
    """Map an internal stream failure reason to one of the 6 standard fallback reasons."""
    if not reason:
        return FALLBACK_CHANNEL_DOWN
    lower = str(reason).strip().lower()
    if lower in FALLBACK_REASONS:
        return lower
    if "delta_base" in lower or "missing_base" in lower or "no_local_mirror" in lower:
        return FALLBACK_DELTA_BASE_MISSING
    if "seed" in lower or lower == "fallback_store":
        return FALLBACK_SEED_LOST
    if any(tok in lower for tok in ("corrupt", "sha256", "digest", "integrity", "size_mismatch", "manifest",
                                    "incomplete_release", "relay_corrupt")):
        return FALLBACK_CHUNK_CORRUPT
    if "timeout" in lower or "stall" in lower:
        return FALLBACK_TIMEOUT
    if "late" in lower:
        return FALLBACK_LATE_JOINER
    return FALLBACK_CHANNEL_DOWN


@dataclass(frozen=True)
class DirectStreamConfig:
    """Validated ``engine_agent.direct_stream`` configuration (opt-in, default off)."""

    enabled: bool = False
    pool_zone: str | None = None
    fanout_endpoint: str | None = None
    run_id: str | None = None
    chunk_timeout_s: float = DEFAULT_STREAM_CHUNK_TIMEOUT_S
    stream_timeout_s: float = DEFAULT_STREAM_TIMEOUT_S
    max_seed_reelections: int = DEFAULT_STREAM_MAX_SEED_REELECTIONS
    max_buffer_mib: int = DEFAULT_STREAM_MAX_BUFFER_MIB
    late_joiner_grace_s: float = 0.0
    incomplete_retry_base_s: float = DEFAULT_INCOMPLETE_RETRY_BASE_S
    incomplete_retry_max_s: float = DEFAULT_INCOMPLETE_RETRY_MAX_S
    incomplete_retry_timeout_s: float = DEFAULT_INCOMPLETE_RETRY_TIMEOUT_S

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "pool_zone": self.pool_zone,
            "fanout_endpoint": self.fanout_endpoint,
            "run_id": self.run_id,
            "chunk_timeout_s": self.chunk_timeout_s,
            "stream_timeout_s": self.stream_timeout_s,
            "max_seed_reelections": self.max_seed_reelections,
            "max_buffer_mib": self.max_buffer_mib,
            "late_joiner_grace_s": self.late_joiner_grace_s,
            "incomplete_retry_base_s": self.incomplete_retry_base_s,
            "incomplete_retry_max_s": self.incomplete_retry_max_s,
            "incomplete_retry_timeout_s": self.incomplete_retry_timeout_s,
        }


def parse_direct_stream_config(
    raw: Any,
    *,
    where: str = "engine_agent.direct_stream",
) -> DirectStreamConfig | None:
    """Parse and validate ``engine_agent.direct_stream`` (None when unset)."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be an object, got {type(raw).__name__}")
    unknown = sorted(set(raw) - DIRECT_STREAM_SPEC_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown} (known: {sorted(DIRECT_STREAM_SPEC_KEYS)})")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"{where}.enabled must be a boolean, got {enabled!r}")
    try:
        pool_zone = validate_pool_zone(raw.get("pool_zone"), f"{where}.pool_zone")
    except RegistrationError:
        raise ValueError(
            f"{where}.pool_zone must be a zone label of [A-Za-z0-9_.-] (1..63 chars), got {raw.get('pool_zone')!r}"
        ) from None
    try:
        fanout_endpoint = mtls_fanout_endpoint(raw.get("fanout_endpoint"), f"{where}.fanout_endpoint")
    except RegistrationError as error:
        raise ValueError(str(error)) from None
    run_id_raw = raw.get("run_id")
    run_id: str | None = None
    if run_id_raw is not None:
        if not isinstance(run_id_raw, str) or not run_id_raw.strip() or "/" in run_id_raw:
            raise ValueError(f"{where}.run_id must be a non-empty string without '/', got {run_id_raw!r}")
        run_id = run_id_raw.strip()

    def _pos_float(key: str, default: float, *, allow_zero: bool = False) -> float:
        val = raw.get(key, default)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{where}.{key} must be a finite number, got {val!r}")
        if (val < 0) if allow_zero else (val <= 0):
            op = ">=" if allow_zero else ">"
            raise ValueError(f"{where}.{key} must be {op} 0, got {val!r}")
        return float(val)

    def _int_min(key: str, default: int, minimum: int) -> int:
        val = raw.get(key, default)
        if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
            raise ValueError(f"{where}.{key} must be an integer >= {minimum}, got {val!r}")
        return int(val)

    chunk_timeout_s = _pos_float("chunk_timeout_s", DEFAULT_STREAM_CHUNK_TIMEOUT_S)
    stream_timeout_s = _pos_float("stream_timeout_s", DEFAULT_STREAM_TIMEOUT_S)
    max_seed_reelections = _int_min("max_seed_reelections", DEFAULT_STREAM_MAX_SEED_REELECTIONS, 0)
    max_buffer_mib = _int_min("max_buffer_mib", DEFAULT_STREAM_MAX_BUFFER_MIB, 1)
    if max_buffer_mib > 1024:
        raise ValueError(f"{where}.max_buffer_mib must be <= 1024, got {max_buffer_mib!r}")
    late_joiner_grace_s = _pos_float("late_joiner_grace_s", 0.0, allow_zero=True)
    incomplete_retry_base_s = _pos_float("incomplete_retry_base_s", DEFAULT_INCOMPLETE_RETRY_BASE_S)
    incomplete_retry_max_s = _pos_float("incomplete_retry_max_s", DEFAULT_INCOMPLETE_RETRY_MAX_S)
    if incomplete_retry_max_s < incomplete_retry_base_s:
        raise ValueError(f"{where}.incomplete_retry_max_s must be >= incomplete_retry_base_s")
    incomplete_retry_timeout_s = _pos_float(
        "incomplete_retry_timeout_s", DEFAULT_INCOMPLETE_RETRY_TIMEOUT_S, allow_zero=True
    )
    return DirectStreamConfig(
        enabled=enabled,
        pool_zone=pool_zone,
        fanout_endpoint=fanout_endpoint,
        run_id=run_id,
        chunk_timeout_s=chunk_timeout_s,
        stream_timeout_s=stream_timeout_s,
        max_seed_reelections=max_seed_reelections,
        max_buffer_mib=max_buffer_mib,
        late_joiner_grace_s=late_joiner_grace_s,
        incomplete_retry_base_s=incomplete_retry_base_s,
        incomplete_retry_max_s=incomplete_retry_max_s,
        incomplete_retry_timeout_s=incomplete_retry_timeout_s,
    )


@dataclass
class AgentDirectStream:
    """Runtime direct-stream receiver binding for :class:`EngineAgent`."""

    receiver: Any = None
    enabled: bool = True
    pool_zone: str | None = None
    fanout_endpoint: str | None = None
    chunk_timeout_s: float = DEFAULT_STREAM_CHUNK_TIMEOUT_S
    stream_timeout_s: float = DEFAULT_STREAM_TIMEOUT_S
    late_joiner_grace_s: float = 0.0
    incomplete_retry_base_s: float = DEFAULT_INCOMPLETE_RETRY_BASE_S
    incomplete_retry_max_s: float = DEFAULT_INCOMPLETE_RETRY_MAX_S
    incomplete_retry_timeout_s: float = DEFAULT_INCOMPLETE_RETRY_TIMEOUT_S
    poll_interval_s: float = DEFAULT_STREAM_POLL_INTERVAL_S
    close_on_stop: bool = False

    def __post_init__(self) -> None:
        if self.pool_zone is None and self.receiver is not None:
            self.pool_zone = getattr(self.receiver, "pool_zone", None)
        if self.fanout_endpoint is None and self.receiver is not None:
            try:
                ep = getattr(self.receiver, "fanout_endpoint", None)
            except Exception:  # noqa: BLE001 - listener may not be started yet
                ep = None
            if isinstance(ep, str) and ep:
                self.fanout_endpoint = ep

    @classmethod
    def from_config(
        cls,
        config: DirectStreamConfig,
        *,
        receiver: Any = None,
        close_on_stop: bool = False,
    ) -> "AgentDirectStream | None":
        if not config.enabled:
            return None
        return cls(
            receiver=receiver,
            enabled=True,
            pool_zone=config.pool_zone,
            fanout_endpoint=config.fanout_endpoint,
            chunk_timeout_s=config.chunk_timeout_s,
            stream_timeout_s=config.stream_timeout_s,
            late_joiner_grace_s=config.late_joiner_grace_s,
            incomplete_retry_base_s=config.incomplete_retry_base_s,
            incomplete_retry_max_s=config.incomplete_retry_max_s,
            incomplete_retry_timeout_s=config.incomplete_retry_timeout_s,
            close_on_stop=close_on_stop,
        )

    @classmethod
    def coerce(cls, value: Any) -> "AgentDirectStream | None":
        if value is None:
            return None
        if isinstance(value, cls):
            return value if value.enabled else None
        if isinstance(value, DirectStreamConfig):
            return cls.from_config(value)
        return cls(receiver=value, enabled=True)


def _dir_regular_bytes(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    total = 0
    for root, _dirs, files in os.walk(directory, followlinks=False):
        root_path = Path(root)
        for name in files:
            if name == RECORD:
                continue
            entry = root_path / name
            try:
                if entry.is_file() and not entry.is_symlink():
                    total += entry.stat().st_size
            except OSError:
                continue
    return total


def _effective_mbps(total_bytes: int, elapsed_s: float) -> float:
    if total_bytes <= 0 or elapsed_s <= 0.0:
        return 0.0
    return round(float(total_bytes) / (1_000_000.0 * max(float(elapsed_s), 1e-6)), 3)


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


def engine_health(engine: Any, timeout_s: float) -> None:
    """``GET /health`` within ``timeout_s`` (a server adapter's ``call``); an engine
    without one is healthy while it serves a version. Raises
    :class:`SamplerEngineError` when it fails."""
    call = getattr(engine, "call", None)
    if callable(call):
        call("GET", "/health", None, float(timeout_s))
    elif engine.served_version() is None:
        raise SamplerEngineError("the engine serves no version")


def engine_liveness(engine: Any, timeout_s: float) -> None:
    """The watchdog's one-token generation (it runs on its own thread and the
    watchdog never waits for it: a queue of long requests delays it). Raises
    :class:`SamplerEngineError` when it fails."""
    engine.generate_tokens([[0]], SamplingParams(max_tokens=1, temperature=0.0))


def metrics_generation_tokens(text: str) -> float | None:
    """The tokens the server generated so far: the sum of the
    ``vllm:generation_tokens_total`` samples of a Prometheus ``/metrics`` text (one
    per engine core); None when there is none."""
    total, seen = 0.0, False
    for line in str(text).splitlines():
        if not line.startswith(GENERATION_TOKENS_METRIC):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name != GENERATION_TOKENS_METRIC:
            continue
        try:
            total += float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        seen = True
    return total if seen else None


def engine_progress(engine: Any, timeout_s: float) -> float | None:
    """The tokens the node's server generated so far (``GET /metrics`` of a server
    adapter, :func:`metrics_generation_tokens`); None when it is not known."""
    url = getattr(getattr(engine, "config", None), "url", None)
    if not isinstance(url, str) or not url:
        return None
    import urllib.request  # noqa: PLC0415

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the node's own server: no proxy
    try:
        with opener.open(f"{url}/metrics", timeout=float(timeout_s)) as response:
            if response.status != 200:
                return None
            text = response.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return None
    return metrics_generation_tokens(text)


def engine_resume(engine: Any, timeout_s: float) -> None:
    """``POST /resume`` (idempotent): a server that a failed host ``/resume`` left
    paused generates again."""
    call = getattr(engine, "call", None)
    if callable(call):
        call("POST", "/resume", None, float(timeout_s))


def engine_kill(engine: Any) -> str:
    """Kill a stalled engine: a server adapter's own kill (SIGKILL to the process
    group of the server process it started, nothing else), else the engine's
    ``crash()`` / ``stop()``. Returns how."""
    kill = getattr(engine, "_kill", None)
    if callable(kill):
        kill()
        return "killed its server process group"
    crash = getattr(engine, "crash", None)
    if callable(crash):
        crash()
        return "crash()"
    engine.stop()
    return "stop()"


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


def _bad_key(release: PolicyRelease) -> tuple[int, str, str | None]:
    return int(release.seq), str(release.path), release.policy_hash


class AgentLoader(PortReleaseLoader):
    """The sampler's loader without its own breaker: every failed load or check is
    counted and recorded as on a sampler, but the agent decides what it means (a
    release's error or the engine's, module doc)."""

    def _count_failure(self, version: int, step: str, detail: Any, **fields: Any) -> None:
        self.failures += 1
        self.emit(LOAD_CHECK_FAILED_EVENT, policy_version=version, step=step, detail=detail,
                  failures=self.failures, **fields)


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
        # Direct weight streaming telemetry (None when direct streaming is disabled).
        self.delivery_source: str | None = None
        self.fallback_reason: str | None = None
        self.effective_mbps: float | None = None
        self.chunks_total: int | None = None
        self.chunks_resumed: int | None = None
        self.wan_bytes: int | None = None
        self.p2p_bytes: int | None = None
        self.store_bytes: int | None = None

    def set_telemetry(
        self,
        *,
        delivery_source: str,
        fallback_reason: str | None = None,
        effective_mbps: float = 0.0,
        chunks_total: int = 0,
        chunks_resumed: int = 0,
        wan_bytes: int = 0,
        p2p_bytes: int = 0,
        store_bytes: int = 0,
    ) -> None:
        self.delivery_source = str(delivery_source)
        self.fallback_reason = fallback_reason
        self.effective_mbps = round(float(effective_mbps), 3)
        self.chunks_total = int(chunks_total)
        self.chunks_resumed = int(chunks_resumed)
        self.wan_bytes = int(wan_bytes)
        self.p2p_bytes = int(p2p_bytes)
        self.store_bytes = int(store_bytes)

    def start(self, releases: Any, *, timer: Callable[[], float],
              on_done: Callable[["AgentFetch"], None],
              on_verified: Callable[["AgentFetch"], None] | None = None) -> None:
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
            elif on_verified is not None:
                try:
                    on_verified(self)
                except Exception:  # noqa: BLE001 - optional fast-cache staging never breaks fetch
                    pass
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
        if self.delivery_source is not None:
            out["delivery_source"] = self.delivery_source
            out["fallback_reason"] = self.fallback_reason
            out["effective_mbps"] = 0.0 if self.effective_mbps is None else round(float(self.effective_mbps), 3)
            out["chunks_total"] = int(self.chunks_total or 0)
            out["chunks_resumed"] = int(self.chunks_resumed or 0)
            out["wan_bytes"] = int(self.wan_bytes or 0)
            out["p2p_bytes"] = int(self.p2p_bytes or 0)
            out["store_bytes"] = int(self.store_bytes or 0)
        return out


class _Watch:
    """The watchdog's view of the engine (module doc); the agent's lock guards it."""

    def __init__(self) -> None:
        self.ops = -1  # the engine operations begun when the stall clock started
        self.probe: threading.Thread | None = None  # the one-token probe in flight
        self.probe_error: str | None = None
        self.forget_probe(0.0)

    def rebase(self, now: float, ops: int | None) -> None:
        """Start the stall clock and the counts again (an operation ran, or the engine
        is down or busy); a probe in flight is kept (never two at a time)."""
        self.health_failures = 0
        self.resumed_for: str | None = None  # "health" / "stall": /resume was sent, the kill is next
        self.probe_started_at = now
        self.progress_at = now
        self.tokens: float | None = None
        if ops is not None:
            self.ops = ops

    def forget_probe(self, now: float) -> None:
        """After a kill: the hung probe ends with the server."""
        self.probe, self.probe_error = None, None
        self.rebase(now, None)

    def start_probe(self, thread: threading.Thread, now: float, tokens: float | None) -> None:
        self.probe, self.probe_error = thread, None
        self.probe_started_at = self.progress_at = now
        self.tokens = tokens
        if self.resumed_for == "stall":
            self.resumed_for = None
        thread.start()

    def describe(self, now: float) -> dict[str, Any]:
        running = self.probe is not None and self.probe.is_alive()
        return {"health_failures": self.health_failures, "probe_running": running,
                "stalled_for_s": round(now - max(self.probe_started_at, self.progress_at), 3) if running else 0.0,
                "tokens": self.tokens, "resumed_for": self.resumed_for}


class EngineAgent:
    """The agent (module doc). ``engine``: the node's engine adapter (not started);
    ``releases``: a :class:`~.policy_release.PolicyReleaseStore` (or the same
    ``latest`` / ``resolve`` / ``mark_served`` / ``serving`` / ``pinned`` surface);
    ``emit(event, **fields)`` writes the tape. ``on_fatal(reason)`` runs once when
    the agent goes fatal (the entry ends the process). ``exited(engine)``: why the
    engine stopped on its own (default :func:`engine_exit`); ``health(engine,
    timeout_s)``, ``liveness(engine, timeout_s)``, ``progress(engine, timeout_s)``
    and ``unpause(engine, timeout_s)``: the watchdog's ``/health`` check, one-token
    probe, token counter and resume (:func:`engine_health`, :func:`engine_liveness`,
    :func:`engine_progress`, :func:`engine_resume`). ``max_heal_failures``: the
    engine failures in a row that make the agent fatal (default
    ``max_consecutive_load_failures``, the sampler breaker's limit)."""

    def __init__(self, engine: Any, releases: Any, *, engine_id: str, incarnation: str,
                 emit: Callable[..., None], checks: PostLoadChecks | None = None,
                 base_dir: str | os.PathLike[str] | None = None, base_version: int = 0,
                 start_on_latest: bool = False, max_consecutive_load_failures: int = 3,
                 max_heal_failures: int | None = None, heal_backoff_s: float = DEFAULT_HEAL_BACKOFF_S,
                 heal_backoff_max_s: float = DEFAULT_HEAL_BACKOFF_MAX_S,
                 watchdog_interval_s: float | None = DEFAULT_WATCHDOG_INTERVAL_S,
                 watchdog_timeout_s: float = DEFAULT_WATCHDOG_TIMEOUT_S,
                 watchdog_stall_window_s: float = DEFAULT_WATCHDOG_STALL_WINDOW_S,
                 watchdog_health_failures: int = DEFAULT_WATCHDOG_HEALTH_FAILURES,
                 release_bad_after: int = DEFAULT_RELEASE_BAD_AFTER,
                 stop_wait_s: float = DEFAULT_STOP_WAIT_S,
                 expected_selection_sha256: str | None = None, expected_trainable_sha256: str | None = None,
                 poll_s: float = DEFAULT_POLL_S, fast_cache: WeightFastCache | None = None,
                 direct_stream: Any = None,
                 on_fatal: Callable[[str], None] | None = None,
                 exited: Callable[[Any], str | None] = engine_exit,
                 health: Callable[[Any, float], None] = engine_health,
                 liveness: Callable[[Any, float], None] = engine_liveness,
                 progress: Callable[[Any, float], float | None] = engine_progress,
                 unpause: Callable[[Any, float], None] = engine_resume,
                 clock: Callable[[], float] = time.monotonic,
                 timer: Callable[[], float] = time.perf_counter, wall: Callable[[], float] = time.time) -> None:
        if float(poll_s) <= 0:
            raise ValueError("poll_s must be > 0")
        limit = int(max_consecutive_load_failures if max_heal_failures is None else max_heal_failures)
        if limit < 1 or float(heal_backoff_s) < 0 or float(heal_backoff_max_s) < float(heal_backoff_s):
            raise ValueError("max_heal_failures must be >= 1 and 0 <= heal_backoff_s <= heal_backoff_max_s")
        if float(watchdog_timeout_s) <= 0 or float(watchdog_stall_window_s) <= 0 \
                or int(watchdog_health_failures) < 1 or int(release_bad_after) < 1 or float(stop_wait_s) < 0:
            raise ValueError("watchdog_timeout_s and watchdog_stall_window_s must be > 0, watchdog_health_failures "
                             "and release_bad_after >= 1, stop_wait_s >= 0")
        self.engine = engine
        self.releases = releases
        self.engine_id = str(engine_id)
        self.incarnation = str(incarnation)
        self.emit = emit
        self.loader = AgentLoader(engine, checks or PostLoadChecks(), emit,
                                  max_consecutive_failures=limit,
                                  expected_selection_sha256=expected_selection_sha256,
                                  expected_trainable_sha256=expected_trainable_sha256)
        self.base_dir = None if base_dir is None else Path(base_dir)
        self.base_version = int(base_version)
        self.start_on_latest = bool(start_on_latest)
        self.max_heal_failures = limit
        self.heal_backoff_s = float(heal_backoff_s)
        self.heal_backoff_max_s = float(heal_backoff_max_s)
        self.watchdog_interval_s = float(watchdog_interval_s or 0.0)
        self.watchdog_timeout_s = float(watchdog_timeout_s)
        self.watchdog_stall_window_s = float(watchdog_stall_window_s)
        self.watchdog_health_failures = int(watchdog_health_failures)
        self.release_bad_after = int(release_bad_after)
        self.stop_wait_s = float(stop_wait_s)
        self.poll_s = float(poll_s)
        self.fast_cache: WeightFastCache | None = fast_cache if (fast_cache is not None and fast_cache.enabled) else None
        self.direct_stream: AgentDirectStream | None = AgentDirectStream.coerce(direct_stream)
        self.on_fatal = on_fatal
        self._exited_of = exited
        self._health = health
        self._liveness = liveness
        self._progress = progress
        self._unpause = unpause
        self.clock = clock
        self.timer = timer
        self.wall = wall
        self.base_fingerprint = checkpoint_fingerprint(
            self.base_dir or getattr(getattr(engine, "config", None), "base_dir", None))
        self._lock = threading.RLock()  # the fields below
        self._op = threading.Lock()  # one engine operation at a time (boot, load, attach, heal, mark_served)
        self._busy: str | None = None  # the engine operation that runs
        self._ops = 0  # engine operations begun (the watchdog drops a probe that raced one)
        self._fetches: dict[int, AgentFetch] = {}
        self._running: AgentFetch | None = None  # the download that runs (one at a time: they prune the cache)
        self._queued: tuple[PolicyRelease, bool] | None = None  # the next one, newest wins
        self._direct_records: dict[str, PolicyRelease] = {}
        self._direct_emitted_seqs: set[tuple[int, str]] = set()
        self.served: Target | None = None  # what the engine serves, checked (None: nothing checked)
        self._ordered: Target | None = None  # what the agent was last told to serve (self-healing restarts it)
        self._good: Target | None = None  # the last target served checked (a rollback loads it again)
        self._start: Target | None = None  # the start weights; None until the boot ended (attach answers 202)
        self._exited: str | None = None  # why the engine stopped on its own, until it is restarted
        self._bad: dict[tuple[int, str, str | None], str] = {}  # releases refused on this node -> the reason
        self.heal_failures = 0  # engine failures in a row (module doc)
        self._next_heal_at = 0.0  # no restart before this (clock): the backoff
        # releases whose engine-side errors repeat: (release, error type) -> the times seen
        self._repeats: dict[tuple[tuple[int, str, str | None], str], int] = {}
        self._watch = _Watch()  # the watchdog's view of the engine
        self.last_error: dict[str, Any] | None = None
        self.fatal: str | None = None
        self.fatal_error: BaseException | None = None  # what made the agent fatal (its breaker's stop reason)
        self.fatal_event = threading.Event()
        self.restarts = 0
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        if self.direct_stream is not None:
            self._wire_direct_stream_receiver()

    # ------------------------------------------------------------------ state
    @property
    def checked(self) -> bool:
        with self._lock:
            return self.served is not None and self.loader.ready and self._exited is None and self.fatal is None

    def state(self) -> dict[str, Any]:
        with self._lock:
            on_disk = sorted(seq for seq, fetch in self._fetches.items() if fetch.on_disk())
            running = self._running
            out = {
                "engine_id": self.engine_id, "incarnation": self.incarnation,
                "served": None if self.served is None else self.served.describe(),
                "checked": self.checked, "on_disk": on_disk,
                "downloading": None if running is None or running.done.is_set() else int(running.release.seq),
                "queued": None if self._queued is None else int(self._queued[0].seq),
                "base_fingerprint": self.base_fingerprint, "last_error": self.last_error,
                "ordered": None if self._ordered is None else self._ordered.describe(),
                "busy": self._busy, "booting": self._start is None, "engine_exited": self._exited,
                "restarts": self.restarts, "load_failures": self.loader.failures,
                "heal_failures": self.heal_failures, "max_heal_failures": self.max_heal_failures,
                "heal_retry_in_s": round(max(0.0, self._next_heal_at - self.clock()), 3) if self._exited else 0.0,
                "watchdog": self._watch.describe(self.clock()),
                "bad_releases": [{"seq": seq, "path": path, "policy_hash": policy_hash, "reason": reason}
                                 for (seq, path, policy_hash), reason in sorted(self._bad.items(),
                                                                                key=lambda kv: kv[0][0])],
                "start_on_latest": self.start_on_latest, "fatal": self.fatal,
                "r3_layers": self._r3_layers(),
            }
        if self.fast_cache is not None:
            out["fast_cache"] = self.fast_cache.status()
        if self.direct_stream is not None:
            out["direct_stream"] = self._direct_stream_summary()
        return out

    # ------------------------------------------------------------------ direct stream
    def _wire_direct_stream_receiver(self) -> None:
        ds = self.direct_stream
        if ds is None or ds.receiver is None:
            return
        receiver = ds.receiver
        if getattr(receiver, "_delta_materializer", None) is None:
            setter = getattr(receiver, "set_delta_materializer", None)
            if callable(setter):
                setter(self._materialize_direct_delta)
        prev_ready = getattr(receiver, "_on_release_ready", None)
        set_ready = getattr(receiver, "set_on_release_ready", None)
        if callable(set_ready):
            def _chained_ready(session: DirectReleaseSession) -> None:
                if callable(prev_ready):
                    prev_ready(session)
                self._on_direct_stream_ready(session)

            set_ready(_chained_ready)

    def _direct_stream_summary(self) -> dict[str, Any]:
        ds = self.direct_stream
        if ds is None:
            return {"enabled": False}
        receiver = ds.receiver
        endpoint = ds.fanout_endpoint
        if endpoint is None and receiver is not None:
            try:
                ep = getattr(receiver, "fanout_endpoint", None)
                if isinstance(ep, str) and ep:
                    endpoint = ep
            except Exception:  # noqa: BLE001
                endpoint = None
        sessions_count = 0
        ready_seqs: list[int] = []
        if receiver is not None:
            snap = getattr(receiver, "sessions_snapshot", None)
            sessions = snap() if callable(snap) else {}
            sessions_count = len(sessions)
            ready_seqs = sorted(
                int(rk.seq) for rk, sess in sessions.items() if sess.state == SessionState.READY
            )
        return {
            "enabled": True,
            "pool_zone": ds.pool_zone,
            "fanout_endpoint": endpoint,
            "sessions": sessions_count,
            "ready_seqs": ready_seqs,
        }

    def _find_direct_session(self, seq: int, *, path: str | None = None) -> DirectReleaseSession | None:
        ds = self.direct_stream
        if ds is None or ds.receiver is None:
            return None
        finder = getattr(ds.receiver, "session_for_seq", None)
        if callable(finder):
            return finder(int(seq), path=path)
        return None

    def _receiver_fallback_reason(self, seq: int, *, path: str | None = None) -> str | None:
        ds = self.direct_stream
        if ds is None or ds.receiver is None:
            return None
        fn = getattr(ds.receiver, "fallback_reason_for_seq", None)
        if callable(fn):
            return fn(int(seq), path=path)
        return None

    def _session_failure_reason(self, session: DirectReleaseSession | None, *, seq: int, path: str | None = None) -> str | None:
        fb = self._receiver_fallback_reason(seq, path=path)
        if fb:
            return fb
        if session is not None:
            if session.failure_reason:
                return session.failure_reason
            if session.last_disconnect_error:
                return FALLBACK_CHANNEL_DOWN
        return None

    def stream_status(self, seq: int) -> dict[str, Any]:
        """Return direct-stream status, chunk progress, received bytes, and fallback state for ``seq``."""
        target_seq = int(seq)
        with self._lock:
            fetch = self._fetches.get(target_seq)
        ds = self.direct_stream
        if ds is None:
            return {
                "enabled": False,
                "seq": target_seq,
                "state": "disabled",
                "on_disk": fetch.on_disk() if fetch is not None else False,
                "verified_chunks": 0,
                "total_chunks": 0,
                "completion_ratio": 0.0,
                "verified_bytes": 0,
                "expected_bytes": 0,
                "wan_bytes": 0,
                "p2p_bytes": 0,
                "store_bytes": 0,
                "chunks_resumed": 0,
                "effective_mbps": 0.0,
                "delivery_source": None,
                "fallback_reason": None,
                "file_bitmaps": {},
                "relay_corrupt_count": 0,
                "pool_zone": None,
                "fanout_endpoint": None,
                "path": None if fetch is None else fetch.release.path,
                "last_progress_at": None,
            }

        session = self._find_direct_session(target_seq)
        receiver_fb = self._receiver_fallback_reason(target_seq)
        endpoint = ds.fanout_endpoint
        if endpoint is None and ds.receiver is not None:
            try:
                ep = getattr(ds.receiver, "fanout_endpoint", None)
                if isinstance(ep, str) and ep:
                    endpoint = ep
            except Exception:  # noqa: BLE001
                endpoint = None

        verified_chunks = 0
        total_chunks = 0
        verified_bytes = 0
        expected_bytes = 0
        wan_bytes = 0
        p2p_bytes = 0
        chunks_resumed = 0
        file_bitmaps: dict[str, str] = {}
        relay_corrupt_count = 0
        last_progress_at: float | None = None
        path: str | None = None if fetch is None else fetch.release.path
        state = SessionState.IDLE.value
        delivery_source: str | None = None if fetch is None else fetch.delivery_source
        fallback_reason: str | None = None if fetch is None else fetch.fallback_reason
        store_bytes = 0 if fetch is None or fetch.store_bytes is None else int(fetch.store_bytes)
        effective_mbps = 0.0 if fetch is None or fetch.effective_mbps is None else float(fetch.effective_mbps)

        if session is not None:
            path = session.release_key.path
            verified_chunks, total_chunks = session.progress_counts()
            verified_bytes = int(session.stats.bytes_received)
            expected_bytes = sum(int(v) for v in session.expected_files.values())
            wan_bytes = int(session.stats.wan_bytes)
            p2p_bytes = int(session.stats.p2p_bytes)
            chunks_resumed = int(session.stats.chunks_resumed)
            file_bitmaps = session.file_bitmaps_b64()
            last_progress_at = session.stats.last_progress_at
            state = session.state.value
            if delivery_source is None and session.state == SessionState.READY:
                delivery_source = session.delivery_source()
            if fallback_reason is None and (receiver_fb or session.failure_reason):
                if session.state != SessionState.READY:
                    fallback_reason = normalize_fallback_reason(receiver_fb or session.failure_reason)
            if receiver_fb and session.state != SessionState.READY:
                state = SessionState.FALLBACK_STORE.value
            if effective_mbps == 0.0 and verified_bytes > 0 and session.stats.started_at is not None:
                end_t = session.stats.ready_at or session.stats.last_progress_at or time.monotonic()
                effective_mbps = _effective_mbps(verified_bytes, max(end_t - session.stats.started_at, 1e-6))
            node_status_fn = getattr(ds.receiver, "stream_status", None)
            if callable(node_status_fn):
                try:
                    ns = node_status_fn(session.release_key)
                    relay_corrupt_count = int(getattr(ns, "relay_corrupt_count", 0))
                    if last_progress_at is None:
                        last_progress_at = getattr(ns, "last_progress_at", None)
                except Exception:  # noqa: BLE001
                    pass
        elif receiver_fb:
            state = SessionState.FALLBACK_STORE.value
            fallback_reason = normalize_fallback_reason(receiver_fb)

        if fetch is not None and fetch.delivery_source == DELIVERY_STORE_FALLBACK:
            if state in (SessionState.IDLE.value, SessionState.PAUSED.value):
                state = SessionState.FALLBACK_STORE.value
            if fetch.wan_bytes is not None:
                wan_bytes = max(wan_bytes, int(fetch.wan_bytes))
            if fetch.p2p_bytes is not None:
                p2p_bytes = max(p2p_bytes, int(fetch.p2p_bytes))
            if fetch.chunks_resumed is not None:
                chunks_resumed = max(chunks_resumed, int(fetch.chunks_resumed))

        on_disk = bool(fetch is not None and fetch.on_disk()) or bool(
            session is not None
            and session.state == SessionState.READY
            and session.ready_dir is not None
            and session.ready_dir.is_dir()
        )
        completion_ratio = 1.0 if state == SessionState.READY.value else (
            round(verified_chunks / total_chunks, 6) if total_chunks > 0 else 0.0
        )
        return {
            "enabled": True,
            "engine_id": self.engine_id,
            "pool_zone": ds.pool_zone,
            "fanout_endpoint": endpoint,
            "seq": target_seq,
            "path": path,
            "state": state,
            "on_disk": on_disk,
            "verified_chunks": verified_chunks,
            "total_chunks": total_chunks,
            "completion_ratio": completion_ratio,
            "verified_bytes": verified_bytes,
            "expected_bytes": expected_bytes,
            "wan_bytes": wan_bytes,
            "p2p_bytes": p2p_bytes,
            "store_bytes": store_bytes,
            "chunks_resumed": chunks_resumed,
            "effective_mbps": round(effective_mbps, 3),
            "delivery_source": delivery_source,
            "fallback_reason": fallback_reason,
            "file_bitmaps": file_bitmaps,
            "relay_corrupt_count": relay_corrupt_count,
            "last_progress_at": last_progress_at,
        }

    def _local_release_dir_and_record(self, path: str) -> tuple[Path | None, PolicyRelease | None]:
        """Look up a previously verified local copy of ``path`` without hitting the remote object store."""
        with self._lock:
            rec = self._direct_records.get(path)
            for fetch in self._fetches.values():
                if fetch.release.path == path and fetch.on_disk() and fetch.directory is not None:
                    return fetch.directory, fetch.release
        candidates: list[Path] = []
        mirror = getattr(self.releases, "mirror", None)
        if mirror is not None:
            candidates.append(Path(mirror.root) / path)
        if self.direct_stream is not None and self.direct_stream.receiver is not None:
            recv_cache = getattr(self.direct_stream.receiver, "cache_dir", None)
            if recv_cache is not None:
                candidates.append(Path(recv_cache) / path)
        store_cache = getattr(self.releases, "cache_dir", None)
        if store_cache is not None:
            candidates.append(Path(store_cache) / path)
        for directory in candidates:
            if not directory.is_dir():
                continue
            record_file = directory / RECORD
            found_rec = rec
            if found_rec is None and record_file.is_file():
                try:
                    found_rec = PolicyRelease.from_record(json.loads(record_file.read_text(encoding="utf-8")))
                except (OSError, ValueError, PolicyReleaseError):
                    found_rec = None
            if found_rec is not None:
                return directory, found_rec
        return None, rec

    def _materialize_direct_delta(self, release: PolicyRelease, partial_dir: Path) -> Path:
        """Rebuild a direct-streamed delta release locally via ``DeltaMirror.materialize``.

        Never contacts the remote object store; raises :class:`DeltaBaseMissingError`
        when the local mirror/cache lacks any required base release so the caller
        cleanly falls back with ``fallback_reason="delta_base_missing"``.
        """
        mirror = getattr(self.releases, "mirror", None)
        if mirror is None:
            raise DeltaBaseMissingError(
                f"no local DeltaMirror configured on {self.engine_id} for delta release {release.path}"
            )

        def _local_record_of(base_path: str) -> PolicyRelease:
            if base_path == release.path:
                return release
            _dir, rec = self._local_release_dir_and_record(base_path)
            if rec is None:
                raise DeltaBaseMissingError(f"local DeltaMirror missing base record {base_path} for {release.path}")
            return rec

        def _local_weights_dir(link: PolicyRelease) -> Path:
            if link.path == release.path:
                return partial_dir
            if mirror.holds(link.path, link):
                return Path(mirror.root) / link.path
            directory, _rec = self._local_release_dir_and_record(link.path)
            if directory is None or not directory.is_dir():
                raise DeltaBaseMissingError(f"local DeltaMirror missing base weights {link.path} for {release.path}")
            try:
                check_complete(link, directory)
            except Exception as exc:  # noqa: BLE001 - incomplete local base triggers store fallback
                raise DeltaBaseMissingError(
                    f"local base {link.path} incomplete for delta {release.path}: {exc}"
                ) from exc
            return directory

        try:
            materialized = mirror.materialize(
                release,
                record_of=_local_record_of,
                weights_dir=_local_weights_dir,
                from_store=False,
            )
            check_release_files(release, materialized)
        except DeltaBaseMissingError:
            raise
        except (ReleaseDeltaError, ReleaseDigestMismatch) as exc:
            raise IntegrityError(f"materialized delta verification failed for {release.path}: {exc}") from exc
        except ReleaseIncomplete as exc:
            raise DeltaBaseMissingError(f"delta base missing for {release.path}: {exc}") from exc
        return materialized

    def _on_direct_stream_ready(self, session: DirectReleaseSession) -> None:
        """Register a push-first READY direct-stream release without redundant store downloads."""
        release = session.committed_release
        ready_dir = session.ready_dir
        if release is None or ready_dir is None or not ready_dir.is_dir():
            return
        seq = int(release.seq)
        with self._lock:
            self._direct_records[release.path] = release
            existing = self._fetches.get(seq)
            if existing is not None and existing.release.path == release.path:
                if not existing.done.is_set():
                    # An active prefetch watcher is waiting on this session and will finalize it.
                    return
                if existing.on_disk():
                    return

        began = self.timer()
        try:
            with self._pins(Target(release, ready_dir, int(release.version))):
                check_release_files(release, ready_dir)
        except BaseException as failed:  # noqa: BLE001 - corrupt commit forces clean store fallback
            self._cleanup_corrupt_direct(session, release)
            session.state = SessionState.FALLBACK_STORE
            session.failure_reason = FALLBACK_CHUNK_CORRUPT
            self._note_error(DIGEST, f"direct-stream verification failed for {release.path}: {failed}", seq=seq)
            return
        verify_s = round(self.timer() - began, 3)

        fetch = AgentFetch(release, from_store=False)
        self._populate_direct_ready_fetch(fetch, session, ready_dir, verify_s=verify_s)
        if self.fast_cache is not None:
            try:
                self._stage_fast_cache(fetch)
            except Exception:  # noqa: BLE001
                pass
        fetch.done.set()

        emit_now = False
        with self._lock:
            existing = self._fetches.get(seq)
            if existing is None or (existing.done.is_set() and not existing.on_disk()):
                self._fetches[seq] = fetch
                emit_key = (seq, release.path)
                if emit_key not in self._direct_emitted_seqs:
                    self._direct_emitted_seqs.add(emit_key)
                    emit_now = True
        if emit_now:
            self.emit(FETCHED_EVENT, engine_id=self.engine_id, **fetch.describe())

    def _populate_direct_ready_fetch(
        self,
        fetch: AgentFetch,
        session: DirectReleaseSession,
        ready_dir: Path,
        *,
        verify_s: float,
    ) -> None:
        source = session.delivery_source()
        verified_chunks, total_chunks = session.progress_counts()
        wan_bytes = int(session.stats.wan_bytes)
        p2p_bytes = int(session.stats.p2p_bytes)
        if wan_bytes == 0 and p2p_bytes == 0 and session.stats.bytes_received > 0:
            if source == DELIVERY_P2P_FANOUT:
                p2p_bytes = int(session.stats.bytes_received)
            else:
                wan_bytes = int(session.stats.bytes_received)
        if session.stats.started_at is not None and session.stats.ready_at is not None:
            elapsed_s = max(0.0, session.stats.ready_at - session.stats.started_at)
        else:
            elapsed_s = 0.0
        total_bytes = wan_bytes + p2p_bytes
        if total_bytes == 0:
            total_bytes = sum(int(v) for v in (fetch.release.files or {}).values()) or _dir_regular_bytes(ready_dir)
            if source == DELIVERY_P2P_FANOUT:
                p2p_bytes = total_bytes
            else:
                wan_bytes = total_bytes
        fetch.directory = Path(ready_dir)
        fetch.seconds = round(elapsed_s, 3)
        fetch.verify_s = round(verify_s, 3)
        fetch.set_telemetry(
            delivery_source=source,
            fallback_reason=None,
            effective_mbps=_effective_mbps(total_bytes, max(elapsed_s, 1e-6)),
            chunks_total=max(total_chunks, verified_chunks),
            chunks_resumed=int(session.stats.chunks_resumed),
            wan_bytes=wan_bytes,
            p2p_bytes=p2p_bytes,
            store_bytes=0,
        )

    def _cleanup_corrupt_direct(self, session: DirectReleaseSession | None, release: PolicyRelease) -> None:
        if session is not None:
            session.close()
            shutil.rmtree(session.partial_dir, ignore_errors=True)
            if session.ready_dir is not None and session.ready_dir.is_dir():
                shutil.rmtree(session.ready_dir, ignore_errors=True)
            if session.target_dir.is_dir():
                shutil.rmtree(session.target_dir, ignore_errors=True)
        store_cache = getattr(self.releases, "cache_dir", None)
        if store_cache is not None:
            target = Path(store_cache) / release.path
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)

    def _r3_layers(self) -> dict[str, int] | None:
        """The engine's R3 layer counts (module doc), once its start checks set them."""
        if self._start is None:
            return None
        counts = getattr(self.engine, "r3_layers", None)
        if not callable(counts):
            return None
        try:
            value = counts()
        except Exception:  # noqa: BLE001 - a state answer never fails on it
            return None
        return dict(value) if isinstance(value, Mapping) else None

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
    def prefetch(self, record: Any, *, from_store: bool = False,
                 direct_stream_hint: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Start the background download of ``record`` (nothing when it is on disk or
        downloading; a failed one starts again); returns :meth:`ready` of it."""
        self._check_not_fatal()
        release = release_of(record)
        self._prefetch(release, from_store=bool(from_store), direct_stream_hint=direct_stream_hint)
        return self.ready(int(release.seq))

    def _prefetch(self, release: PolicyRelease, *, from_store: bool = False,
                  direct_stream_hint: Mapping[str, Any] | None = None) -> AgentFetch | None:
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
        if self.direct_stream is not None:
            threading.Thread(
                target=self._run_direct_or_fallback_fetch,
                args=(fetch,),
                kwargs={"direct_stream_hint": direct_stream_hint},
                name=f"engine-agent-stream-r{seq}",
                daemon=True,
            ).start()
            return fetch
        fetch.start(self.releases, timer=self.timer, on_done=self._fetched,
                    on_verified=None if self.fast_cache is None else self._stage_fast_cache)
        return fetch

    def _finalize_direct_fetch(self, fetch: AgentFetch) -> None:
        if fetch.error is None and self.fast_cache is not None:
            try:
                self._stage_fast_cache(fetch)
            except Exception:  # noqa: BLE001 - optional fast-cache staging never breaks fetch
                pass
        with self._lock:
            if fetch.error is None:
                self._direct_records[fetch.release.path] = fetch.release
            self._direct_emitted_seqs.add((int(fetch.release.seq), fetch.release.path))
        fetch.done.set()
        self._fetched(fetch)

    def _run_direct_or_fallback_fetch(
        self,
        fetch: AgentFetch,
        *,
        direct_stream_hint: Mapping[str, Any] | None = None,
    ) -> None:
        """Direct-stream-first fetch with automatic 6-reason fallback to PolicyReleaseStore."""
        ds = self.direct_stream
        assert ds is not None
        release = fetch.release
        seq = int(release.seq)
        hint = dict(direct_stream_hint) if isinstance(direct_stream_hint, Mapping) else {}
        force_from_store = bool(fetch.from_store)
        fallback_reason: str | None = None
        session: DirectReleaseSession | None = self._find_direct_session(seq, path=release.path)
        receiver_fb = self._receiver_fallback_reason(seq, path=release.path)

        # Phase 1: adopt READY direct-stream release or wait for an in-flight stream.
        if not force_from_store:
            grace_s = float(hint.get("late_joiner_grace_s", ds.late_joiner_grace_s))
            stream_timeout_s = float(hint.get("stream_timeout_s", ds.stream_timeout_s))
            chunk_timeout_s = float(hint.get("chunk_timeout_s", ds.chunk_timeout_s))
            poll_s = max(0.005, float(ds.poll_interval_s))

            if session is None and receiver_fb is None and grace_s > 0.0:
                grace_deadline = self.clock() + grace_s
                while session is None and receiver_fb is None and self.clock() < grace_deadline:
                    if self._stop.wait(min(poll_s, max(0.0, grace_deadline - self.clock()))):
                        break
                    session = self._find_direct_session(seq, path=release.path)
                    receiver_fb = self._receiver_fallback_reason(seq, path=release.path)

            if receiver_fb is not None and (session is None or session.state != SessionState.READY):
                fallback_reason = normalize_fallback_reason(receiver_fb)
            elif session is None:
                fallback_reason = FALLBACK_LATE_JOINER
            else:
                wait_started = self.clock()
                last_progress_clock = wait_started
                last_progress_chunks = session.progress_counts()[0]
                while True:
                    if self._stop.is_set():
                        fetch.error = AgentStartError("the agent was stopped during direct-stream wait")
                        fetch.error_kind = FATAL
                        fetch.set_telemetry(
                            delivery_source=DELIVERY_STORE_FALLBACK,
                            fallback_reason=FALLBACK_CHANNEL_DOWN,
                            wan_bytes=int(session.stats.wan_bytes),
                            p2p_bytes=int(session.stats.p2p_bytes),
                            chunks_resumed=int(session.stats.chunks_resumed),
                            chunks_total=session.progress_counts()[1],
                        )
                        self._finalize_direct_fetch(fetch)
                        return

                    receiver_fb = self._receiver_fallback_reason(seq, path=release.path)
                    if receiver_fb is not None and session.state != SessionState.READY:
                        fallback_reason = normalize_fallback_reason(receiver_fb)
                        break

                    state = session.state
                    if state == SessionState.READY and session.ready_dir is not None and session.ready_dir.is_dir():
                        verify_began = self.timer()
                        try:
                            with self._pins(Target(release, session.ready_dir, int(release.version))):
                                check_release_files(release, session.ready_dir)
                        except BaseException:  # noqa: BLE001 - corrupt commit -> clean object-store fallback
                            self._cleanup_corrupt_direct(session, release)
                            session.state = SessionState.FALLBACK_STORE
                            session.failure_reason = FALLBACK_CHUNK_CORRUPT
                            fallback_reason = FALLBACK_CHUNK_CORRUPT
                            force_from_store = True
                            break
                        verify_s = round(self.timer() - verify_began, 3)
                        self._populate_direct_ready_fetch(fetch, session, session.ready_dir, verify_s=verify_s)
                        self._finalize_direct_fetch(fetch)
                        return

                    if state in (SessionState.FAILED, SessionState.FALLBACK_STORE, SessionState.ABORTED):
                        raw_reason = self._session_failure_reason(session, seq=seq, path=release.path)
                        fallback_reason = normalize_fallback_reason(raw_reason)
                        if fallback_reason == FALLBACK_CHUNK_CORRUPT:
                            self._cleanup_corrupt_direct(session, release)
                            force_from_store = True
                        break

                    cur_chunks = session.progress_counts()[0]
                    now = self.clock()
                    if cur_chunks != last_progress_chunks:
                        last_progress_chunks = cur_chunks
                        last_progress_clock = now

                    if (
                        state == SessionState.PAUSED
                        and session._active_streams == 0
                        and session.last_disconnect_error is not None
                        and (now - last_progress_clock) >= chunk_timeout_s
                    ):
                        fallback_reason = FALLBACK_CHANNEL_DOWN
                        self._mark_session_fallback(session, FALLBACK_CHANNEL_DOWN)
                        break

                    if (now - wait_started) >= stream_timeout_s or (
                        state in (SessionState.RECEIVING, SessionState.PAUSED)
                        and (now - last_progress_clock) >= chunk_timeout_s
                    ):
                        fallback_reason = FALLBACK_TIMEOUT
                        self._mark_session_fallback(session, FALLBACK_TIMEOUT)
                        break

                    remaining = min(
                        poll_s,
                        max(0.0, stream_timeout_s - (now - wait_started)),
                        max(0.0, chunk_timeout_s - (now - last_progress_clock)),
                    )
                    self._stop.wait(max(0.002, remaining))
        else:
            raw_reason = self._session_failure_reason(session, seq=seq, path=release.path)
            fallback_reason = normalize_fallback_reason(raw_reason) if raw_reason else FALLBACK_CHANNEL_DOWN

        assert fallback_reason is not None
        if fallback_reason == FALLBACK_CHUNK_CORRUPT:
            self._cleanup_corrupt_direct(session, release)
            force_from_store = True

        # Phase 2: automatic fallback to PolicyReleaseStore with ReleaseIncomplete backoff.
        prior_wan = 0 if session is None else int(session.stats.wan_bytes)
        prior_p2p = 0 if session is None else int(session.stats.p2p_bytes)
        prior_resumed = 0 if session is None else int(session.stats.chunks_resumed)
        prior_total_chunks = 0 if session is None else int(session.progress_counts()[1])

        began_wall = self.timer()
        retry_deadline = self.clock() + float(ds.incomplete_retry_timeout_s)
        attempt = 0
        error: BaseException | None = None
        directory: Path | None = None
        verify_s = 0.0

        while True:
            if self._stop.is_set():
                error = AgentStartError("the agent was stopped during object-store fallback")
                break
            try:
                resolved = Path(self.releases.resolve(release, from_store=force_from_store))
                verify_began = self.timer()
                with self._pins(Target(release, resolved, int(release.version))):
                    check_release_files(release, resolved)
                verify_s = round(self.timer() - verify_began, 3)
                directory = resolved
                error = None
                break
            except ReleaseIncomplete as exc:
                error = exc
                now = self.clock()
                if now >= retry_deadline or self._stop.is_set():
                    break
                # If a direct stream delivered this release while waiting on async archive, adopt it.
                live_session = self._find_direct_session(seq, path=release.path)
                if (
                    live_session is not None
                    and live_session.state == SessionState.READY
                    and live_session.ready_dir is not None
                    and live_session.ready_dir.is_dir()
                ):
                    verify_began = self.timer()
                    try:
                        with self._pins(Target(release, live_session.ready_dir, int(release.version))):
                            check_release_files(release, live_session.ready_dir)
                    except BaseException:  # noqa: BLE001
                        self._cleanup_corrupt_direct(live_session, release)
                    else:
                        self._populate_direct_ready_fetch(
                            fetch, live_session, live_session.ready_dir,
                            verify_s=round(self.timer() - verify_began, 3),
                        )
                        self._finalize_direct_fetch(fetch)
                        return
                delay = min(
                    float(ds.incomplete_retry_max_s),
                    float(ds.incomplete_retry_base_s) * (2.0 ** attempt),
                )
                delay = min(delay, max(0.0, retry_deadline - now))
                attempt += 1
                if delay > 0.0:
                    self._stop.wait(delay)
            except BaseException as failed:  # noqa: BLE001 - reported via ready()
                error = failed
                break

        elapsed_s = max(0.0, self.timer() - began_wall)
        fetch.seconds = round(elapsed_s, 3)
        fetch.verify_s = verify_s
        store_bytes = 0
        if error is None and directory is not None:
            fetch.directory = directory
            store_bytes = sum(int(v) for v in (release.files or {}).values()) or _dir_regular_bytes(directory)
        else:
            fetch.error = error
            fetch.error_kind = fetch_error_kind(error) if error is not None else DOWNLOAD

        total_bytes = prior_wan + prior_p2p + store_bytes
        fetch.set_telemetry(
            delivery_source=DELIVERY_STORE_FALLBACK,
            fallback_reason=fallback_reason,
            effective_mbps=_effective_mbps(total_bytes, max(elapsed_s, 1e-6)) if error is None else 0.0,
            chunks_total=prior_total_chunks,
            chunks_resumed=prior_resumed,
            wan_bytes=prior_wan,
            p2p_bytes=prior_p2p,
            store_bytes=store_bytes,
        )
        self._finalize_direct_fetch(fetch)

    def _mark_session_fallback(self, session: DirectReleaseSession, reason: str) -> None:
        ds = self.direct_stream
        if ds is not None and ds.receiver is not None:
            trigger = getattr(ds.receiver, "trigger_fallback", None)
            if callable(trigger):
                try:
                    trigger(session.release_key, reason=reason)
                    return
                except Exception:  # noqa: BLE001
                    pass
        session.close()
        if session.state != SessionState.READY:
            session.state = SessionState.FALLBACK_STORE
            session.failure_reason = reason

    def _serving_path(self) -> str | None:
        with self._lock:
            current = self.served or self._ordered
        return None if current is None or current.release is None else str(current.release.path)

    def _stage_fast_cache(self, fetch: AgentFetch) -> None:
        if self.fast_cache is None or fetch.directory is None:
            return
        self.fast_cache.stage(fetch.release, fetch.directory, serving=self._serving_path(),
                              base_dir=self.base_dir or getattr(getattr(self.engine, "config", None), "base_dir", None))

    def _fetched(self, fetch: AgentFetch) -> None:
        self.emit(FETCHED_EVENT, engine_id=self.engine_id, **fetch.describe())
        if fetch.error is not None:
            self._note_error(fetch.error_kind or DOWNLOAD, f"{type(fetch.error).__name__}: {fetch.error}",
                             seq=int(fetch.release.seq))
        with self._lock:
            queued, self._queued = self._queued, None
        if queued is not None:
            self._prefetch(queued[0], from_store=queued[1])

    def _fetch_and_wait(self, release: PolicyRelease, *, from_store: bool = False) -> AgentFetch:
        """The download of ``release`` once it ended (after the one that runs, when
        another does); raises :class:`AgentStartError` when the agent stops meanwhile."""
        while True:
            fetch = self._prefetch(release, from_store=from_store)
            if fetch is not None:
                self._wait(fetch.done)
                return fetch
            with self._lock:
                running = self._running
            if running is not None:
                self._wait(running.done)

    def _wait(self, event: threading.Event) -> None:
        while not event.wait(0.2):
            if self._stop.is_set():
                raise AgentStartError("the agent was stopped during its start")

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
        if fetch is not None and fetch.release.path == release.path and fetch.on_disk():
            return fetch
        if self.direct_stream is not None:
            session = self._find_direct_session(int(release.seq), path=release.path)
            if (
                session is not None
                and session.state == SessionState.READY
                and session.ready_dir is not None
                and session.ready_dir.is_dir()
            ):
                self._on_direct_stream_ready(session)
                with self._lock:
                    fetch = self._fetches.get(int(release.seq))
                if fetch is not None and fetch.release.path == release.path and fetch.on_disk():
                    return fetch
        return None

    # ------------------------------------------------------------------ bad releases
    def _refuse_known_bad(self, release: PolicyRelease) -> None:
        with self._lock:
            reason = self._bad.get(_bad_key(release))
        if reason is not None:
            raise AgentError(422, NOT_LOADED, f"release r{release.seq}-v{release.version} was refused on this node "
                             f"before ({reason}); it is not loaded again", reason=reason,
                             fields={"known_bad": True}, engine_touched=False, release_error=True)

    def _remember_bad(self, release: PolicyRelease, reason: str) -> None:
        with self._lock:
            self._bad[_bad_key(release)] = str(reason)

    # ------------------------------------------------------------------ load
    def load(self, record: Any) -> dict[str, Any]:
        """Load a release whose files are on disk and check it (409 when they are
        not; 503 while the engine is down: the agent restarts it first)."""
        release = release_of(record)
        self._check_not_fatal()
        if self._start is None:
            raise AgentError(503, ERROR, "the agent is still starting its engine")
        self._refuse_known_bad(release)
        with self._op:
            self._check_not_fatal()
            down = self._engine_down()
            if down is not None:
                raise AgentError(503, ERROR, f"the engine is down ({down['engine_exited']}); the agent restarts it "
                                 "on the release it was last ordered to serve: attach again later", ready=down)
            fetch = self._on_disk(release)
            if fetch is None:
                raise AgentError(409, NOT_ON_DISK, f"release r{release.seq}-v{release.version} is not on this "
                                 "node's disk: prefetch it and wait for ready", ready=self.ready(int(release.seq)))
            report = self._serve(Target(release, fetch.directory, int(release.version)), op="load")
            state = self.state()
        return {"report": report, "state": state}

    def attach(self, record: Any, version: int | None = None) -> tuple[int, dict[str, Any]]:
        """Make sure the engine serves ``record`` (None: its start weights), checked.
        ``(202, ready)`` while the agent starts, the engine is down or its restart
        backs off (``ready.engine_exited``), or the release downloads (call again);
        ``(200, ...)`` once it is served. ``version``: the version the caller expects
        of the start weights."""
        release = None if record is None else release_of(record)
        self._check_not_fatal()
        if self._start is None:
            return 202, {"attached": False, "ready": {"booting": True,
                                                      "seq": None if release is None else int(release.seq)}}
        with self._op:
            self._check_not_fatal()
            down = self._engine_down()
            if down is not None:
                return 202, {"attached": False,
                             "ready": {**down, "seq": None if release is None else int(release.seq)}}
            if release is None:
                target = self._start
                if version is not None and int(version) != target.version:
                    raise AgentError(409, VERSION_MISMATCH, f"the start weights are v{target.version}, the caller "
                                     f"expects v{int(version)}; attach with the release record instead",
                                     start=target.describe())
            else:
                if version is not None and int(version) != int(release.version):
                    raise AgentError(400, ERROR, f"version {version} is not the record's {release.version}")
                if self._serves(Target(release, None, int(release.version))):
                    return 200, {"attached": True, "report": None, "state": self.state()}
                self._refuse_known_bad(release)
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
            state = self.state()
        return 200, {"attached": True, "report": report, "state": state}

    def _serves(self, target: Target) -> bool:
        with self._lock:
            served = self.served
        return (self.checked and served is not None and served.seq == target.seq
                and served.version == target.version
                and (target.release is None or served.release == target.release))

    def _engine_down(self) -> dict[str, Any] | None:
        """Why the engine is down (the op lock is held): it exited, the watchdog killed
        it, or a restart failed and backs off; a process that died since the last look
        is noticed here. None while it is up."""
        with self._lock:
            target, exited = self._ordered, self._exited
        if exited is None and target is not None:
            why = self._exited_of(self.engine)
            if why is not None:
                self._mark_exited(why, target)
                exited = why
        if exited is None:
            return None
        with self._lock:
            retry = max(0.0, self._next_heal_at - self.clock())
            failures = self.heal_failures
        return {"engine_exited": str(exited)[:600], "retry_in_s": round(retry, 3), "heal_failures": failures}

    def _mark_exited(self, why: str, target: Target | None) -> None:
        """The engine stopped serving on its own: the next serve starts a fresh server."""
        with self._lock:
            self._exited, self.served = str(why)[:600], None
        self.loader._restart = True
        last_exit = getattr(self.engine, "last_exit", None)
        self.emit(EXITED_EVENT, engine_id=self.engine_id, reason=str(why)[:300],
                  last_exit=_plain(last_exit) if last_exit else None,
                  **(target.describe() if target is not None else {}))
        self._note_error("engine_exited", why)

    def _pins(self, *targets: Target | None) -> ExitStack:
        """Keep the releases of ``targets`` from the cache prunes of downloads while
        an operation reads them (the store's ``pinned`` and fast-cache pins)."""
        stack = ExitStack()
        pinned = getattr(self.releases, "pinned", None)
        for target in targets:
            if target is not None and target.release is not None:
                if callable(pinned):
                    stack.enter_context(pinned(target.release))
                if self.fast_cache is not None:
                    stack.enter_context(self.fast_cache.pinned(target.release))
        return stack

    def _resolve_exec_target(self, target: Target, *, fast_cache_hit: str | None = None) -> tuple[Target, str | None]:
        """Select the directory to hand to ``loader``: verified ``/dev/shm`` fast
        cache when enabled and valid, otherwise the local NVMe directory."""
        if self.fast_cache is None or target.release is None:
            return target, None
        if fast_cache_hit is not None:
            return target, fast_cache_hit
        lookup = self.fast_cache.lookup(target.release, nvme_dir=target.directory)
        if lookup.tier == TIER_SHM and lookup.directory is not None:
            return Target(target.release, lookup.directory, target.version), TIER_SHM
        if lookup.tier == TIER_NVME and lookup.directory is not None:
            return Target(target.release, lookup.directory, target.version), TIER_NVME
        return target, None

    def _run_loader(self, target: Target) -> None:
        if target.release is None:
            self.loader.start(target.directory, target.version)
        else:
            assert target.directory is not None, "a release is loaded from its directory on this node"
            self.loader(target.release, target.directory)

    def _serve(self, target: Target, *, op: str, exec_target: Target | None = None,
               fast_cache_hit: str | None = None) -> dict[str, Any]:
        """Load ``target`` and check it (the op lock is held); a failure raises
        :class:`AgentError` after it was handled as the release's error or the
        engine's (module doc). A release pruned from the disk before its pin held is
        fetched again (409 ``not_on_disk``, nothing changed)."""
        if self._stop.is_set():
            raise AgentError(503, ERROR, "the agent is stopping: no new engine operation")
        with self._lock:
            previous, served = self._ordered, self.served
            fallback = served or self._good  # what the engine served checked before: the rollback
        began = self.timer()
        with self._pins(target, fallback):
            if exec_target is None:
                load_target, cache_hit = self._resolve_exec_target(target, fast_cache_hit=fast_cache_hit)
            else:
                load_target, cache_hit = exec_target, fast_cache_hit
            if load_target.release is not None and (load_target.directory is None or not load_target.directory.is_dir()):
                self._prefetch(load_target.release)
                raise AgentError(409, NOT_ON_DISK, f"release r{target.seq}-v{target.version} left this node's "
                                 "disk before its load began; it is fetched again: wait for ready",
                                 ready=self.ready(int(target.release.seq)))
            with self._lock:
                self._ordered, self._busy, self.served = target, op, None
                self._ops += 1
            checked_before = self.loader.ready
            try:
                try:
                    self._run_loader(load_target)
                except ReleaseNotLoaded as error:
                    self._failed(target, op, error, previous=previous, served=served, fallback=fallback)
                except AgentError:
                    raise
                except Exception as error:  # noqa: BLE001 - an overlay / merge / engine call that failed: handled below
                    self._broke(target, op, error, previous=previous, served=served, fallback=fallback,
                                untouched=checked_before and self.loader.ready)
            finally:
                with self._lock:
                    self._busy = None
        self._settle(target)
        report = dict(self.loader.last_load or {})
        extra: dict[str, Any] = {}
        if self.fast_cache is not None:
            extra["fast_cache_hit"] = cache_hit
        self.emit(LOADED_EVENT, engine_id=self.engine_id, op=op, load_s=round(self.timer() - began, 3),
                  reload_mode=report.get("reload_mode"), **extra, **target.describe())
        return _plain(report)

    def _settle(self, target: Target) -> None:
        """``target`` is served, checked: the engine is well again."""
        with self._lock:
            self.served = target
            self._ordered = target
            self._good = target
            self._exited = None
            self.heal_failures = 0
            self._next_heal_at = 0.0
            if target.release is not None:
                key = _bad_key(target.release)
                self._repeats = {k: n for k, n in self._repeats.items() if k[0] != key}
        if target.release is not None:
            # the served release's files are what a restart reads: no download prunes them
            # (mark_served drops the other downloads once the host settled on it)
            try:
                self.releases.serving = target.release.path
            except AttributeError:
                pass
            if self.fast_cache is not None:
                self.fast_cache.serving = target.release.path

    def _engine_side(self, error: ReleaseNotLoaded) -> bool:
        """A failed load or check the engine caused: the server exited or stopped
        answering (a node-side error, not the release's)."""
        if not error.reason.startswith("check_failed:"):
            return False
        cause = error.__cause__ or error.__context__
        if isinstance(cause, EngineUnavailable):
            return True
        return self._exited_of(self.engine) is not None

    def _repeat(self, release: PolicyRelease, kind: str) -> int:
        """One more engine-side error ``kind`` of ``release``; the times seen."""
        key = (_bad_key(release), str(kind))
        with self._lock:
            self._repeats[key] = self._repeats.get(key, 0) + 1
            return self._repeats[key]

    def _failed(self, target: Target, op: str, error: ReleaseNotLoaded, *, previous: Target | None,
                served: Target | None, fallback: Target | None) -> None:
        """A refusal or a failed check (module doc): the release's error when the
        engine was healthy and the host or the boot ordered the release, else the
        engine's."""
        touched = not (error.reason.startswith("release_refused") or error.reason == "scheme_mismatch")
        if not touched:  # the engine still serves what it served, checked
            with self._lock:
                self._ordered, self.served = previous, served
        engine_side = touched and self._engine_side(error)
        same_as_fallback = fallback is not None and target.release is not None and fallback.release == target.release
        self._note_error(NOT_LOADED, str(error), reason=error.reason, seq=target.seq, engine_error=engine_side)
        self.emit(LOAD_FAILED_EVENT, engine_id=self.engine_id, op=op, reason=error.reason, engine_touched=touched,
                  engine_error=engine_side, **target.describe())
        answer: dict[str, Any] = {"reason": error.reason, "fields": _plain(error.fields), "engine_touched": touched,
                                  "release_error": False, "engine_error": engine_side}
        message = f"{op} of {target.describe()}: {error}"
        if op == "heal" or target.release is None or same_as_fallback:
            # a restart, the start weights, or what the engine served checked before: never the release's
            if op != "boot":
                self._engine_failed(message, restart_on=target, during_heal=op == "heal")
        elif engine_side and op != "boot":
            repeats = self._repeat(target.release, error.reason)
            if repeats >= self.release_bad_after:
                self._release_error(target, f"{error.reason} ({repeats} times)", answer, fallback, touched)
            else:
                self._engine_failed(message, restart_on=fallback or target, count=repeats == 1)
                answer["repeats"] = repeats
        elif not engine_side:
            self._release_error(target, error.reason, answer, fallback, touched)
        raise AgentError(422, NOT_LOADED, str(error), **answer) from None

    def _release_error(self, target: Target, reason: str, answer: dict[str, Any], fallback: Target | None,
                       touched: bool) -> None:
        assert target.release is not None
        self._remember_bad(target.release, reason)
        answer["release_error"] = True
        if touched:
            answer["rolled_back"] = self._roll_back(fallback, failed=target)

    def _broke(self, target: Target, op: str, error: Exception, *, previous: Target | None,
               served: Target | None, fallback: Target | None, untouched: bool) -> None:
        """Anything but a refusal or a check (a full disk, a crashed worker): a node
        error. Before the engine was touched it keeps serving what it served; after,
        it is restarted (a fresh server, never an in-place reload of unknown weights)
        on what it served checked before. The same error of one release ordered
        again counts once, at ``release_bad_after`` it is the release's."""
        message = f"{type(error).__name__}: {error}"
        self._note_error(ERROR, message, seq=target.seq, op=op)
        self.emit(LOAD_FAILED_EVENT, engine_id=self.engine_id, op=op, reason="error", error=message[:300],
                  engine_touched=not untouched, **target.describe())
        if untouched:
            with self._lock:
                self._ordered, self.served = previous, served
        else:
            self.loader._restart = True
        restart_on = None if untouched else (fallback or target)
        reason = f"{op} of {target.describe()}: {message}"
        if op == "boot":
            pass  # the boot decides (the base, or the start fails)
        elif op == "heal" or target.release is None or (fallback is not None and fallback.release == target.release):
            self._engine_failed(reason, restart_on=restart_on, during_heal=op == "heal")
        else:
            repeats = self._repeat(target.release, f"error:{type(error).__name__}")
            if repeats >= self.release_bad_after:
                answer: dict[str, Any] = {"reason": f"error:{type(error).__name__}", "fields": {},
                                          "engine_touched": not untouched, "release_error": False,
                                          "engine_error": False, "repeats": repeats}
                self._release_error(target, f"{message[:200]} ({repeats} times)", answer, fallback, not untouched)
                raise AgentError(422, NOT_LOADED, f"{message} ({repeats} times for this release)",
                                 **answer) from None
            self._engine_failed(reason, restart_on=restart_on, count=repeats == 1)
        raise AgentError(500, ERROR, message, engine_touched=not untouched) from None

    def _roll_back(self, fallback: Target | None, *, failed: Target) -> dict[str, Any] | None:
        """Load ``fallback`` (what the engine served checked before) again after a bad
        release touched the engine; None when there is none (the boot decides) or it
        failed (the engine's error: the restarts take over)."""
        if fallback is None:
            return None
        with self._lock:
            self._ordered = fallback
        try:
            with self._pins(fallback):
                load_fallback, _hit = self._resolve_exec_target(fallback)
                self._run_loader(load_fallback)
        except Exception as error:  # noqa: BLE001 - the engine's error from here
            reason = (f"the rollback to {fallback.describe()} after the bad release {failed.describe()} failed: "
                      f"{type(error).__name__}: {error}")
            self._engine_failed(reason, restart_on=fallback)
            return None
        self._settle(fallback)
        self.emit(ROLLED_BACK_EVENT, engine_id=self.engine_id, failed=failed.describe(), **fallback.describe())
        return fallback.describe()

    def _engine_failed(self, reason: str, *, restart_on: Target | None, during_heal: bool = False,
                       count: bool = True) -> None:
        """An engine failure (module doc), one more in a row when ``count``.
        ``restart_on``: the engine is down and is restarted on this target (a fresh
        server); None: it still serves (a node error before it was touched).
        ``during_heal``: a restart failed, the next one waits for the backoff."""
        with self._lock:
            if count:
                self.heal_failures += 1
            failures = self.heal_failures
            if during_heal:
                delay = min(self.heal_backoff_s * HEAL_BACKOFF_FACTOR ** (max(failures, 1) - 1),
                            self.heal_backoff_max_s)
                self._next_heal_at = self.clock() + delay
            elif restart_on is not None:
                self._next_heal_at = self.clock()
            if restart_on is not None:
                self._ordered, self.served = restart_on, None
                if self._exited is None:
                    self._exited = str(reason)[:600]
        if restart_on is not None:
            self.loader._restart = True
        self._note_error("engine_failed", reason, heal_failures=failures)
        if count and failures >= self.max_heal_failures:
            message = (f"the engine failed {failures} times in a row (restarts, rollbacks and node errors; "
                       f"last: {str(reason)[:300]})")
            trip(self.emit, "sampler.load_failures", failures, self.max_heal_failures, detail=str(reason)[:300],
                 legacy_event="SamplerLoadFatal")
            self._go_fatal(message, SamplerLoadFatal(message))

    # ------------------------------------------------------------------ cache
    def mark_served(self, seq: int) -> dict[str, Any]:
        """The host settled on release ``seq``: drop the other downloads (after the
        engine operation in progress: it may read one of them)."""
        with self._op:
            with self._lock:
                served = self.served
            if served is None or served.seq != int(seq) or served.release is None:
                raise AgentError(409, NOT_SERVED, f"release seq {seq} is not what this engine serves "
                                 f"({None if served is None else served.describe()})")
            mark = getattr(self.releases, "mark_served", None)
            if callable(mark):
                mark(served.release)
            if self.fast_cache is not None:
                self.fast_cache.serving = served.release.path
                self.fast_cache.prune_except((served.release.path,))
            with self._lock:
                self._fetches = {s: f for s, f in self._fetches.items() if s == int(seq) or not f.done.is_set()}
            state = self.state()
        self.emit(MARK_SERVED_EVENT, engine_id=self.engine_id, seq=int(seq))
        return {"marked": int(seq), "state": state}

    # ------------------------------------------------------------------ start
    def boot(self) -> dict[str, Any]:
        """Start the engine on its start weights and check it: the base, or with
        ``start_on_latest`` the newest release, resolved on this node (one that cannot
        be fetched, is refused or fails in any other way: the base, module doc).
        Raises :class:`AgentStartError` when the engine does not come up checked."""
        base = Target(None, self.base_dir, self.base_version)
        target, latest, fallback = base, None, None
        if self.start_on_latest:
            try:
                latest = self.releases.latest()
            except Exception as error:  # noqa: BLE001 - the base then
                fallback = f"reading the newest release failed: {type(error).__name__}: {error}"
        if latest is not None:
            fetch = self._fetch_and_wait(latest)
            if fetch.error is not None:
                fallback = (f"release r{latest.seq}-v{latest.version} could not be fetched ({fetch.error_kind}): "
                            f"{fetch.error}")
            else:
                target = Target(latest, fetch.directory, int(latest.version))
                self.emit(START_ON_LATEST_EVENT, engine_id=self.engine_id, seq=int(latest.seq),
                          base_version=int(latest.version), base_dir=str(fetch.directory))
        with self._op:
            try:
                report = self._serve(target, op="boot")
            except AgentError as error:
                if target.release is None:
                    raise AgentStartError(f"the engine failed its start checks: {error}") from None
                fallback = f"release r{target.seq}-v{target.version} did not start: {error}"
                target = base
                try:
                    report = self._serve(base, op="boot")
                except AgentError as failed:
                    raise AgentStartError(f"the engine failed its start checks on its base after {fallback}: "
                                          f"{failed}") from None
            self._start = target
        if fallback is not None:
            self._note_error("start_fallback", fallback)
            self.emit(START_FALLBACK_EVENT, engine_id=self.engine_id, reason=fallback[:600],
                      seq=None if latest is None else int(latest.seq),
                      release_version=None if latest is None else int(latest.version))
        self.emit(START_EVENT, engine_id=self.engine_id, incarnation=self.incarnation,
                  start=target.describe(), base_fingerprint=self.base_fingerprint,
                  identity=_plain(asdict(self.engine.identity)) if hasattr(self.engine, "identity") else None)
        return report

    # ------------------------------------------------------------------ self-healing
    def heal_once(self) -> str | None:
        """One look at the engine: when it exited on its own (or broke), restart it on
        the release it was last ordered to serve and check it, not before the backoff.
        Returns ``"restarted"``, ``"failed"`` or None (nothing to do, backing off, or
        another operation runs)."""
        if self.fatal is not None or self._start is None or self._stop.is_set():
            return None
        if self.clock() < self._next_heal_at:
            return None
        if not self._op.acquire(blocking=False):
            return None
        try:
            with self._lock:
                target = self._ordered
            if target is None or self._engine_down() is None:
                if self.fast_cache is not None:
                    self.fast_cache.check_memory_pressure(serving=self._serving_path())
                return None
            heal_began = self.timer()
            exec_target = target
            cache_hit: str | None = None
            if self.fast_cache is not None and target.release is not None:
                lookup = self.fast_cache.lookup(target.release, nvme_dir=target.directory)
                if lookup.tier == TIER_SHM and lookup.directory is not None:
                    exec_target = Target(target.release, lookup.directory, target.version)
                    cache_hit = TIER_SHM
                elif lookup.tier == TIER_NVME and lookup.directory is not None:
                    exec_target = Target(target.release, lookup.directory, target.version)
                    cache_hit = TIER_NVME
                else:
                    try:
                        fetch = self._fetch_and_wait(target.release, from_store=True)
                    except AgentStartError:
                        return None
                    if fetch.error is not None or fetch.directory is None:
                        self._engine_failed(
                            f"heal re-fetch of {target.describe()} failed ({fetch.error_kind}): {fetch.error}",
                            restart_on=target, during_heal=True)
                        return "failed"
                    target = Target(target.release, fetch.directory, target.version)
                    exec_target = target
                    cache_hit = TIER_STORE
            try:
                self._serve(target, op="heal", exec_target=exec_target, fast_cache_hit=cache_hit)
            except AgentError:
                return "failed"
            with self._lock:
                self.restarts += 1
            extra: dict[str, Any] = {}
            if self.fast_cache is not None:
                extra["fast_cache_hit"] = cache_hit
                extra["heal_s"] = round(self.timer() - heal_began, 3)
            self.emit(RESTARTED_EVENT, engine_id=self.engine_id, restarts=self.restarts,
                      **extra, **target.describe())
            return "restarted"
        finally:
            self._op.release()

    # ------------------------------------------------------------------ watchdog
    def watchdog_once(self) -> str | None:
        """One look at an idle, checked engine (module doc). Returns ``"unhealthy"``
        (a failed ``/health``), ``"resumed"``, ``"killed"`` or None (healthy, making
        progress, still within the stall window, or skipped: an operation ran
        meanwhile, the engine is down or the agent starts)."""
        if self.fatal is not None or self._start is None or self._stop.is_set():
            return None
        watch = self._watch
        with self._lock:
            now = self.clock()
            if self._busy is not None or self._exited is not None or self.served is None:
                watch.rebase(now, None)
                return None
            ops = self._ops
            if watch.ops != ops:  # an operation ran since the last look: its pause is no stall
                watch.rebase(now, ops)
        try:
            self._health(self.engine, self.watchdog_timeout_s)
            unhealthy = None
        except Exception as error:  # noqa: BLE001 - the check's answer
            unhealthy = f"{type(error).__name__}: {error}"
        with self._lock:
            if self._raced(ops):
                return None
            if unhealthy is None:
                watch.health_failures = 0
                if watch.resumed_for == "health":
                    watch.resumed_for = None
            else:
                watch.health_failures += 1
            failures = watch.health_failures
        if unhealthy is not None:
            self.emit(STALLED_EVENT, engine_id=self.engine_id, kind="health", failures=failures,
                      error=unhealthy[:300], health_failures=self.watchdog_health_failures)
            why = f"/health failed {failures} times in a row (last: {unhealthy})"
            if watch.resumed_for == "health":
                return "killed" if self._kill_stalled(why, ops=ops) else None
            if failures >= self.watchdog_health_failures:
                return self._resume(why, "health", ops=ops)
            return "unhealthy"
        return self._look_at_progress(ops)

    def _raced(self, ops: int) -> bool:
        """An operation ran (or runs) since the watchdog looked, or the engine is down."""
        return self._busy is not None or self._ops != ops or self._exited is not None

    def _look_at_progress(self, ops: int) -> str | None:
        """The one-token probe and the token counter (module doc)."""
        watch = self._watch
        try:
            tokens = self._progress(self.engine, self.watchdog_timeout_s)
        except Exception:  # noqa: BLE001 - unknown progress: the probe alone decides
            tokens = None
        with self._lock:
            now = self.clock()
            if self._raced(ops):
                return None
            probe = watch.probe
            if probe is None or not probe.is_alive():
                if probe is not None and watch.probe_error is not None:
                    self._note_error("engine_probe", watch.probe_error)
                watch.start_probe(self._probe_thread(), now, tokens)
                return None  # the last probe returned: the server answers
            if tokens is not None and tokens != watch.tokens:
                watch.tokens, watch.progress_at = tokens, now
                if watch.resumed_for == "stall":
                    watch.resumed_for = None
                return None
            stalled_for = now - max(watch.probe_started_at, watch.progress_at)
            resumed = watch.resumed_for == "stall"
        if stalled_for < self.watchdog_stall_window_s:
            return None
        why = (f"the one-token probe has waited {stalled_for:g} s and the server generated no token "
               f"(window {self.watchdog_stall_window_s:g} s)")
        self.emit(STALLED_EVENT, engine_id=self.engine_id, kind="stall", stalled_for_s=round(stalled_for, 3),
                  tokens=tokens, error=why[:300])
        if resumed:
            return "killed" if self._kill_stalled(why, ops=ops) else None
        return self._resume(why, "stall", ops=ops)

    def _probe_thread(self) -> threading.Thread:
        watch = self._watch

        def probe() -> None:
            try:
                self._liveness(self.engine, self.watchdog_timeout_s)
            except Exception as error:  # noqa: BLE001 - the probe's answer
                with self._lock:
                    watch.probe_error = f"{type(error).__name__}: {error}"[:600]

        return threading.Thread(target=probe, name="engine-agent-liveness", daemon=True)

    def _resume(self, why: str, kind: str, *, ops: int) -> str | None:
        """``/resume`` once (the watchdog's first answer); None when an operation began
        meanwhile."""
        with self._lock:
            if self._raced(ops):
                return None
            self._watch.resumed_for = kind
        self._note_error("engine_stalled", f"{why}: sent /resume")
        try:
            self._unpause(self.engine, self.watchdog_timeout_s)
        except Exception as failed:  # noqa: BLE001 - recorded; the kill follows if it stays stalled
            self._note_error("engine_stalled", f"/resume failed: {type(failed).__name__}: {failed}")
        return "resumed"

    def _kill_stalled(self, error: str, *, ops: int) -> bool:
        """Kill the stalled engine (the restart follows); False when an operation ran
        since the watchdog looked or runs now, or the engine is down already."""
        if not self._op.acquire(blocking=False):
            return False
        try:
            with self._lock:
                if self._raced(ops):
                    return False
            how = engine_kill(self.engine)
            reason = f"stalled: {error}; the agent killed it ({how})"
            with self._lock:
                self._exited, self.served = reason[:600], None
                target = self._ordered
                self._watch.forget_probe(self.clock())
            self.loader._restart = True
            self._note_error("engine_stalled", reason)
            self.emit(EXITED_EVENT, engine_id=self.engine_id, reason=reason[:300], last_exit=None,
                      **(target.describe() if target is not None else {}))
            return True
        finally:
            self._op.release()

    # ------------------------------------------------------------------ threads
    def start_monitor(self) -> "EngineAgent":
        """The self-healing loop (every ``poll_s``) and the watchdog (every
        ``watchdog_interval_s``, when on)."""
        def loop(look: Callable[[], Any], interval_s: float, name: str) -> None:
            while not self._stop.wait(interval_s):
                try:
                    look()
                except Exception as error:  # noqa: BLE001 - the watcher never dies of one look
                    print(f"[engine-agent] {name} failed: {type(error).__name__}: {error}"[:400], flush=True)

        looks = [(self.heal_once, self.poll_s, "heal check")]
        if self.watchdog_interval_s > 0:
            looks.append((self.watchdog_once, self.watchdog_interval_s, "watchdog"))
        for look, interval_s, name in looks:
            thread = threading.Thread(target=loop, args=(look, interval_s, name), daemon=True,
                                      name=f"engine-agent-{name.replace(' ', '-')}")
            thread.start()
            self._threads.append(thread)
        return self

    def stop(self) -> None:
        """Stop watching and stop the engine. An operation in progress (a boot, a
        restart, a load) may start a server process after the first stop: the engine
        is stopped again once it ends (waited for up to ``stop_wait_s``), so no server
        outlives the agent."""
        self._stop.set()
        deadline = time.monotonic() + self.stop_wait_s
        while True:
            self._stop_engine()
            if self._op.acquire(timeout=0.2):
                try:
                    self._stop_engine()
                finally:
                    self._op.release()
                break
            if time.monotonic() >= deadline:
                print(f"[engine-agent] an engine operation still ran {self.stop_wait_s:g} s after the stop; "
                      "stopped the engine without waiting for it", flush=True)
                break
        for thread in self._threads:
            thread.join(timeout=1.0)
        if self.fast_cache is not None:
            try:
                self.fast_cache.cleanup()
            except Exception as error:  # noqa: BLE001 - stopping
                print(f"[engine-agent] fast cache cleanup failed: {error}", flush=True)
        if self.direct_stream is not None and self.direct_stream.close_on_stop and self.direct_stream.receiver is not None:
            close_fn = getattr(self.direct_stream.receiver, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as error:  # noqa: BLE001 - stopping
                    print(f"[engine-agent] direct stream receiver close failed: {error}", flush=True)

    def _stop_engine(self) -> None:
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
