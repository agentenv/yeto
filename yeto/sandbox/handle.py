"""Serializable sandbox handles, reattachable provider protocol, and detached agent sentinel.

This module defines the provider-neutral contract that lets a SessionHost persist
live sandboxes across process restarts and reattach to them without destroying
in-flight trajectories:

* :class:`SandboxHandle`: JSON-serializable, frozen descriptor of a live sandbox
  (provider, sandbox_id, ownership metadata, endpoint, compose project, workdir,
  provider-specific extras, creation timestamp);
* :class:`ProbeResult`: structured liveness and ownership-verification verdict;
* :class:`ReattachableSandbox`: runtime-checkable protocol implemented by
  ``remote-docker``, ``agentenv`` (single-image and compose), and ``boat``;
* :class:`DetachedAgentSentinel`: detached shell wrapper and sentinel probe for
  durable mode (writes ``.yeto_agent.pid`` and atomically writes
  ``.yeto_agent.exit``). When durable mode is off, :func:`maybe_wrap_agent_command`
  returns the command unchanged.

Standard-library and local ``yeto.sandbox`` imports only (no Harbor or cloud SDK
imports).
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
import json
import shlex
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .docker import DockerHost
from .trial_labels import INC_KEY, OWNER_KEYS, PROJECT_KEY, RUN_KEY, SHARD_KEY, trial_labels

SUPPORTED_HANDLE_PROVIDERS = frozenset({"remote-docker", "agentenv", "boat"})

DEFAULT_AGENT_LOG_DIR = "/logs/agent"
SENTINEL_PID_FILE = ".yeto_agent.pid"
SENTINEL_EXIT_FILE = ".yeto_agent.exit"
SENTINEL_STDOUT_FILE = "stdout.log"

# Durable SessionHost trial hooks (both default to inactive so non-durable runs are untouched).
SANDBOX_HANDLE_CALLBACK: ContextVar[Callable[[Any, str | None], None] | None] = ContextVar(
    "yeto_sandbox_handle_callback", default=None
)
DURABLE_AGENT_MODE: ContextVar[bool] = ContextVar("yeto_durable_agent_mode", default=False)


@dataclass(frozen=True)
class SandboxHandle:
    """Provider-neutral, JSON-serializable handle to a live sandbox."""

    provider: str
    sandbox_id: str
    run_label: str
    shard: str
    incarnation: str
    trajectory_id: str
    endpoint: str | None = None
    compose_project: str | None = None
    workdir: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)
    created_at: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or self.provider not in SUPPORTED_HANDLE_PROVIDERS:
            raise ValueError(
                f"unsupported sandbox handle provider {self.provider!r} "
                f"(expected one of {sorted(SUPPORTED_HANDLE_PROVIDERS)})"
            )
        if not isinstance(self.sandbox_id, str) or not self.sandbox_id.strip():
            raise ValueError(f"sandbox handle requires a non-empty sandbox_id, got {self.sandbox_id!r}")
        if not isinstance(self.extra, Mapping):
            raise TypeError(f"sandbox handle extra must be a mapping, got {type(self.extra).__name__}")
        # Copy into a plain dict so caller mutations do not affect the handle.
        object.__setattr__(self, "extra", dict(self.extra))
        object.__setattr__(self, "created_at", float(self.created_at))

    def matches_owner(self, run_label: str, shard: str) -> bool:
        """Whether this handle belongs to ``run_label`` and ``shard``."""
        return bool(run_label) and bool(shard) and self.run_label == run_label and self.shard == shard

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "sandbox_id": self.sandbox_id,
            "run_label": self.run_label,
            "shard": self.shard,
            "incarnation": self.incarnation,
            "trajectory_id": self.trajectory_id,
            "endpoint": self.endpoint,
            "compose_project": self.compose_project,
            "workdir": self.workdir,
            "extra": dict(self.extra),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SandboxHandle:
        if not isinstance(data, Mapping):
            raise ValueError(f"sandbox handle payload must be a mapping, got {type(data).__name__}")
        for required in ("provider", "sandbox_id"):
            if not isinstance(data.get(required), str) or not str(data.get(required)).strip():
                raise ValueError(f"sandbox handle missing required non-empty string field {required!r}")
        extra = data.get("extra")
        if extra is None:
            extra = {}
        elif not isinstance(extra, Mapping):
            raise ValueError("sandbox handle 'extra' must be a mapping")
        raw_created = data.get("created_at", 0.0)
        if isinstance(raw_created, bool) or not isinstance(raw_created, (int, float)):
            raise ValueError(f"sandbox handle 'created_at' must be a number, got {raw_created!r}")
        return cls(
            provider=str(data["provider"]),
            sandbox_id=str(data["sandbox_id"]),
            run_label=str(data.get("run_label") or ""),
            shard=str(data.get("shard") or ""),
            incarnation=str(data.get("incarnation") or ""),
            trajectory_id=str(data.get("trajectory_id") or ""),
            endpoint=None if data.get("endpoint") is None else str(data["endpoint"]),
            compose_project=None if data.get("compose_project") is None else str(data["compose_project"]),
            workdir=None if data.get("workdir") is None else str(data["workdir"]),
            extra=dict(extra),
            created_at=float(raw_created),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> SandboxHandle:
        payload = json.loads(raw)
        if not isinstance(payload, Mapping):
            raise ValueError("sandbox handle JSON must decode to an object")
        return cls.from_dict(payload)


@dataclass(frozen=True)
class ProbeResult:
    """Result of probing a persisted :class:`SandboxHandle`."""

    alive: bool
    reason: str = ""
    state: str = ""
    owner_matched: bool = True
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "alive": self.alive,
            "reason": self.reason,
            "state": self.state,
            "owner_matched": self.owner_matched,
            "detail": self.detail,
        }


@runtime_checkable
class ReattachableSandbox(Protocol):
    """Unified sandbox handle capture, liveness probe, reattach, and idempotent teardown."""

    def capture_handle(self) -> SandboxHandle | None: ...

    @classmethod
    async def probe(cls, handle: SandboxHandle, *, timeout_s: float = 15.0) -> ProbeResult: ...

    @classmethod
    async def reattach(cls, handle: SandboxHandle, **kwargs: Any) -> ReattachableSandbox: ...

    @classmethod
    async def teardown_handle(cls, handle: SandboxHandle) -> None: ...


# -- detached agent sentinel (durable mode only) ------------------------------------------


@dataclass(frozen=True)
class SentinelStatus:
    """Status of a detached agent process inside a sandbox."""

    state: str  # "running" | "exited" | "lost" | "missing"
    pid: int | None = None
    exit_code: int | None = None

    @property
    def is_running(self) -> bool:
        return self.state == "running"

    @property
    def is_finished(self) -> bool:
        return self.state in ("exited", "lost")


@dataclass(frozen=True)
class DetachedAgentSentinel:
    """Wrapper and probe commands for running an agent detached inside a sandbox.

    The launched process lives in its own session (``setsid`` when available, else
    ``nohup``), writes its PID atomically to ``<log_dir>/.yeto_agent.pid``, and
    atomically writes its exit status to ``<log_dir>/.yeto_agent.exit`` upon exit.
    Host crashes or exec disconnects therefore leave the in-sandbox agent running.
    """

    log_dir: str = DEFAULT_AGENT_LOG_DIR

    @property
    def _root(self) -> str:
        return self.log_dir.rstrip("/") or "/"

    @property
    def pid_path(self) -> str:
        return f"{self._root}/{SENTINEL_PID_FILE}"

    @property
    def pid_tmp_path(self) -> str:
        return f"{self.pid_path}.tmp"

    @property
    def exit_path(self) -> str:
        return f"{self._root}/{SENTINEL_EXIT_FILE}"

    @property
    def exit_tmp_path(self) -> str:
        return f"{self.exit_path}.tmp"

    @property
    def stdout_path(self) -> str:
        return f"{self._root}/{SENTINEL_STDOUT_FILE}"

    def wrap_command(self, command: str) -> str:
        """Return a POSIX shell snippet that launches ``command`` detached and writes
        PID and atomic exit sentinels under :attr:`log_dir`."""
        log_dir = shlex.quote(self._root)
        pid_file = shlex.quote(self.pid_path)
        pid_tmp = shlex.quote(self.pid_tmp_path)
        exit_file = shlex.quote(self.exit_path)
        exit_tmp = shlex.quote(self.exit_tmp_path)
        stdout_file = shlex.quote(self.stdout_path)
        inner = (
            f"sh -c {shlex.quote(command)}; "
            f"rc=$?; "
            f"printf '%s\\n' \"$rc\" > {exit_tmp} && mv -f {exit_tmp} {exit_file}; "
            f"exit \"$rc\""
        )
        inner_q = shlex.quote(inner)
        return (
            f"mkdir -p {log_dir} && rm -f {exit_file} {exit_tmp} {pid_file} {pid_tmp} && "
            f"(if command -v setsid >/dev/null 2>&1; then "
            f"nohup setsid sh -c {inner_q} >{stdout_file} 2>&1 </dev/null & "
            f"else "
            f"nohup sh -c {inner_q} >{stdout_file} 2>&1 </dev/null & "
            f"fi; "
            f"pid=$!; "
            f"printf '%s\\n' \"$pid\" > {pid_tmp} && mv -f {pid_tmp} {pid_file}; "
            f"printf '%s\\n' \"$pid\")"
        )

    def probe_command(self) -> str:
        """Return a POSIX shell snippet that prints one status line:
        ``EXITED <rc> [pid]``, ``RUNNING <pid>``, ``LOST <pid>``, or ``MISSING``."""
        pid_file = shlex.quote(self.pid_path)
        exit_file = shlex.quote(self.exit_path)
        return (
            f"if [ -f {exit_file} ]; then "
            f"rc=$(cat {exit_file} 2>/dev/null); pid=$(cat {pid_file} 2>/dev/null || true); "
            f"printf 'EXITED %s %s\\n' \"$rc\" \"$pid\"; "
            f"elif [ -f {pid_file} ]; then "
            f"pid=$(cat {pid_file} 2>/dev/null); "
            f"if [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null; then "
            f"printf 'RUNNING %s\\n' \"$pid\"; "
            f"elif [ -f {exit_file} ]; then "
            f"rc=$(cat {exit_file} 2>/dev/null); "
            f"printf 'EXITED %s %s\\n' \"$rc\" \"$pid\"; "
            f"else "
            f"printf 'LOST %s\\n' \"$pid\"; "
            f"fi; "
            f"else "
            f"printf 'MISSING\\n'; "
            f"fi"
        )

    def terminate_command(self, signal_name: str = "TERM") -> str:
        """Return a POSIX shell snippet that signals the detached agent process group."""
        sig = shlex.quote(signal_name.lstrip("-"))
        pid_file = shlex.quote(self.pid_path)
        return (
            f"if [ -f {pid_file} ]; then "
            f"pid=$(cat {pid_file} 2>/dev/null); "
            f"if [ -n \"$pid\" ]; then "
            f"kill -s {sig} -- \"-$pid\" 2>/dev/null || kill -s {sig} \"$pid\" 2>/dev/null || true; "
            f"fi; "
            f"fi"
        )

    @staticmethod
    def parse_probe_output(stdout: str) -> SentinelStatus:
        """Parse the output of :meth:`probe_command`."""
        lines = [line.strip() for line in (stdout or "").splitlines() if line.strip()]
        if not lines:
            return SentinelStatus(state="missing")
        parts = lines[-1].split()
        tag = parts[0].upper()
        if tag == "EXITED":
            code = _maybe_int(parts[1] if len(parts) > 1 else None)
            pid = _maybe_int(parts[2] if len(parts) > 2 else None)
            return SentinelStatus(state="exited", pid=pid, exit_code=code)
        if tag == "RUNNING":
            return SentinelStatus(state="running", pid=_maybe_int(parts[1] if len(parts) > 1 else None))
        if tag == "LOST":
            return SentinelStatus(state="lost", pid=_maybe_int(parts[1] if len(parts) > 1 else None))
        return SentinelStatus(state="missing")


def maybe_wrap_agent_command(command: str, *, durable: bool,
                             sentinel: DetachedAgentSentinel | None = None) -> str:
    """Wrap ``command`` with :class:`DetachedAgentSentinel` only when ``durable`` is true.

    When ``durable`` is false, ``command`` is returned verbatim so non-durable
    trials keep their exact existing direct-exec behaviour.
    """
    if not durable:
        return command
    return (sentinel or DetachedAgentSentinel()).wrap_command(command)


def sentinel_from_exit_path(exit_path: str | None) -> DetachedAgentSentinel:
    """Build a :class:`DetachedAgentSentinel` from a persisted ``agent_sentinel_path``."""
    if not exit_path:
        return DetachedAgentSentinel()
    text = str(exit_path).rstrip("/")
    suffix = f"/{SENTINEL_EXIT_FILE}"
    if text.endswith(suffix):
        return DetachedAgentSentinel(log_dir=text[:-len(suffix)] or "/")
    return DetachedAgentSentinel(log_dir=text)


async def poll_detached_agent(
    exec_fn: Callable[[str], Any],
    sentinel: DetachedAgentSentinel,
    *,
    poll_s: float = 1.0,
    timeout_s: float | None = None,
    missing_grace: int = 3,
    clock: Callable[[], float] = time.monotonic,
) -> SentinelStatus:
    """Poll a detached agent inside a sandbox until it exits, is lost, or times out.

    ``exec_fn(command)`` is an async callable returning an object with ``stdout``
    (e.g. Harbor ``ExecResult``) or a raw ``str``.
    """
    deadline = None if timeout_s is None else clock() + float(timeout_s)
    missing_seen = 0
    while True:
        res = await exec_fn(sentinel.probe_command())
        stdout = res if isinstance(res, str) else str(getattr(res, "stdout", "") or "")
        status = sentinel.parse_probe_output(stdout)
        if status.is_finished:
            return status
        if status.state == "missing":
            missing_seen += 1
            if missing_seen >= max(1, int(missing_grace)):
                return status
        else:
            missing_seen = 0
        if deadline is not None and clock() >= deadline:
            raise asyncio.TimeoutError(f"detached agent did not exit within {timeout_s}s")
        sleep_s = float(poll_s)
        if deadline is not None:
            sleep_s = min(sleep_s, max(0.0, deadline - clock()))
        await asyncio.sleep(sleep_s)


def _maybe_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


# -- remote-docker Harbor-free handle operations ------------------------------------------


def is_not_found_error(exc: BaseException) -> bool:
    """Whether an exception indicates a sandbox/container no longer exists (HTTP 404)."""
    status = getattr(exc, "status", None)
    if status == 404:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 404:
        return True
    text = str(exc).lower()
    return ("404" in text or "not found" in text or "no such container" in text
            or "does not exist" in text or "already deleted" in text)


def capture_docker_handle(
    docker: Any,
    *,
    compose_project: str,
    trajectory_id: str = "",
    endpoint: str | None = None,
    workdir: str | None = None,
    container_id: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> SandboxHandle | None:
    """Build a :class:`SandboxHandle` for a ``remote-docker`` compose trial."""
    labels = trial_labels(compose_project, environ=environ)
    cid = (container_id or "").strip()
    if not cid and docker is not None and compose_project:
        service_key = "com.docker.compose.service"
        rows = docker.labelled_containers(
            (*OWNER_KEYS, service_key),
            f"label={PROJECT_KEY}={compose_project}",
            all_=True,
        )
        chosen = next((r for r in rows if r["labels"].get(service_key) == "main"), None)
        if chosen is None and rows:
            chosen = rows[0]
        if chosen is not None:
            cid = str(chosen["id"])
            for key in (RUN_KEY, SHARD_KEY, INC_KEY):
                if key not in labels and chosen["labels"].get(key):
                    labels[key] = chosen["labels"][key]
    if not cid:
        return None
    return SandboxHandle(
        provider="remote-docker",
        sandbox_id=cid,
        run_label=labels.get(RUN_KEY, ""),
        shard=labels.get(SHARD_KEY, ""),
        incarnation=labels.get(INC_KEY, ""),
        trajectory_id=trajectory_id or compose_project,
        endpoint=endpoint or getattr(docker, "docker_host", None),
        compose_project=compose_project or None,
        workdir=workdir,
        extra={"service": "main"},
        created_at=time.time(),
    )


async def probe_docker_handle(
    handle: SandboxHandle,
    *,
    docker: Any = None,
    timeout_s: float = 15.0,
) -> ProbeResult:
    """Inspect a ``remote-docker`` handle, verifying liveness and run/shard ownership."""
    if handle.provider != "remote-docker":
        return ProbeResult(alive=False, reason="provider_mismatch", state="invalid",
                           owner_matched=False, detail=f"expected remote-docker, got {handle.provider!r}")
    if docker is None:
        if not handle.endpoint:
            return ProbeResult(alive=False, reason="missing_endpoint", state="unknown", owner_matched=False)
        docker = DockerHost(handle.endpoint)
    try:
        info = await asyncio.wait_for(asyncio.to_thread(docker.inspect, handle.sandbox_id), timeout=timeout_s)
    except asyncio.TimeoutError:
        return ProbeResult(alive=False, reason="timeout", state="unknown", owner_matched=False)
    except Exception as exc:  # noqa: BLE001
        if is_not_found_error(exc):
            return ProbeResult(alive=False, reason="not_found", state="missing", owner_matched=False)
        return ProbeResult(alive=False, reason="error", state="unknown", owner_matched=False,
                           detail=f"{type(exc).__name__}: {exc}")
    if not isinstance(info, Mapping):
        return ProbeResult(alive=False, reason="not_found", state="missing", owner_matched=False)
    labels = ((info.get("Config") or {}).get("Labels") or {}) if isinstance(info.get("Config"), Mapping) else {}
    state_doc = info.get("State") if isinstance(info.get("State"), Mapping) else {}
    running = bool(state_doc.get("Running"))
    status = str(state_doc.get("Status") or ("running" if running else "stopped"))
    if handle.run_label and str(labels.get(RUN_KEY) or "") != handle.run_label:
        return ProbeResult(
            alive=False, reason="owner_mismatch", state=status, owner_matched=False,
            detail=f"run label mismatch: got {labels.get(RUN_KEY)!r}, want {handle.run_label!r}",
        )
    if handle.shard and str(labels.get(SHARD_KEY) or "") != handle.shard:
        return ProbeResult(
            alive=False, reason="owner_mismatch", state=status, owner_matched=False,
            detail=f"shard label mismatch: got {labels.get(SHARD_KEY)!r}, want {handle.shard!r}",
        )
    if handle.compose_project and labels.get(PROJECT_KEY) and str(labels.get(PROJECT_KEY)) != handle.compose_project:
        return ProbeResult(
            alive=False, reason="owner_mismatch", state=status, owner_matched=False,
            detail=f"compose project mismatch: got {labels.get(PROJECT_KEY)!r}, want {handle.compose_project!r}",
        )
    if not running:
        return ProbeResult(alive=False, reason="stopped", state=status, owner_matched=True)
    return ProbeResult(alive=True, reason="running", state=status, owner_matched=True)


async def teardown_docker_handle(handle: SandboxHandle, *, docker: Any = None) -> None:
    """Idempotently remove a ``remote-docker`` sandbox's container(s) and compose networks.

    Refuses to delete a container whose run/shard ownership labels conflict with
    ``handle``; a container that is already gone (404 / No such container) is
    treated as success.
    """
    if handle.provider != "remote-docker":
        raise ValueError(f"teardown_docker_handle expects remote-docker, got {handle.provider!r}")
    if docker is None:
        if not handle.endpoint:
            return
        docker = DockerHost(handle.endpoint)

    def _teardown() -> None:
        info = None
        try:
            info = docker.inspect(handle.sandbox_id)
        except Exception as exc:  # noqa: BLE001
            if not is_not_found_error(exc):
                raise
        ids_to_remove: list[str] = []
        if isinstance(info, Mapping):
            labels = ((info.get("Config") or {}).get("Labels") or {}) if isinstance(info.get("Config"), Mapping) else {}
            run_ok = not handle.run_label or str(labels.get(RUN_KEY) or "") == handle.run_label
            shard_ok = not handle.shard or str(labels.get(SHARD_KEY) or "") == handle.shard
            if run_ok and shard_ok:
                ids_to_remove.append(handle.sandbox_id)
        if handle.compose_project and hasattr(docker, "labelled_containers"):
            rows = docker.labelled_containers(OWNER_KEYS, f"label={PROJECT_KEY}={handle.compose_project}", all_=True)
            for row in rows:
                rlabels = row.get("labels") or {}
                if handle.run_label and str(rlabels.get(RUN_KEY) or "") != handle.run_label:
                    continue
                if handle.shard and str(rlabels.get(SHARD_KEY) or "") != handle.shard:
                    continue
                rid = str(row["id"])
                if rid not in ids_to_remove:
                    ids_to_remove.append(rid)
        if ids_to_remove:
            if hasattr(docker, "docker"):
                docker.docker("rm", "-f", *ids_to_remove, check=False)
            else:
                try:
                    docker.remove(ids_to_remove)
                except Exception as exc:  # noqa: BLE001
                    if not is_not_found_error(exc):
                        raise
        if handle.compose_project and hasattr(docker, "remove_networks"):
            docker.remove_networks(f"label={PROJECT_KEY}={handle.compose_project}")

    await asyncio.to_thread(_teardown)
