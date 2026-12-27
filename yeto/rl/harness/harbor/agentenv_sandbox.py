"""One task microVM on AgentENV; no Harbor import.

An AgentENV sandbox is a firecracker microVM whose rootfs is the task image
(E2B semantics: the sandbox *is* the execution environment).  So, unlike
:class:`~.boat_sandbox.BoatSandbox` (a VM that then runs Docker), this class
has no ``docker run`` / ``docker exec`` / ``docker cp`` layer: it

1. creates the microVM from the task template/image (quota slot + create,
   cancel-safe so a create that returns after a cancel is still deleted),
2. runs every exec directly in the guest through the client's background
   command API (polled; a cancelled or timed-out exec is stopped remotely),
3. moves files straight into / out of the guest filesystem (a directory
   travels as one tar archive so modes, symlinks and empty dirs survive),
4. deletes the microVM in :meth:`close` (idempotent, also on a failed start),
   so a failed or cancelled trial leaves no sandbox.

A started microVM can be reused for the next task (:meth:`recycle` then
:meth:`reuse`, driven by :class:`~.agentenv_pool.AgentenvSandboxPool`).  Because
there is no container to throw away, :meth:`recycle` wipes the work and staging
directories and checks them empty; a microVM that will not come back clean is
deleted instead of reused.  Strong cross-task isolation on reuse is better
served by AgentENV's snapshot ``/fork`` (a fresh clone of a clean microVM) than
by an in-place wipe -- see :class:`~.agentenv_pool.AgentenvSandboxPool`.

The client is synchronous; calls run in a worker thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import re
import shlex
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from yeto.sandbox.handle import ProbeResult, SandboxHandle, is_not_found_error

from .agentenv_client import (
    DEFAULT_TTL_S,
    MAX_EXTRA_DRIVES,
    AgentenvClient,
    AgentenvError,
    AgentenvQuota,
)
from .boat_sandbox import extract_dir, pack_dir  # generic tar helpers, no Harbor dep

logger = logging.getLogger(__name__)
T = TypeVar("T")

# The guest paths the task owns; recycle wipes these and checks them empty.
STAGING_DIR = "/tmp/yeto-xfer"
DEFAULT_WORKDIR = "/home/user"

# Compose guest plumbing (mirrors aenv's crates/aenv/src/commands/compose/guest.rs).
# Commands run with a clean environment so sandbox/envd variables cannot steer
# Compose interpolation or its COMPOSE_* settings.
_DOCKER = "/usr/local/bin/docker"
_SNAPSHOTTER = "/usr/local/bin/plain-snapshotter"
_CLEAN_ENV = ("-i", "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
              "HOME=/root", "COMPOSE_ANSI=never")
_DOCKER_POLL_INTERVAL_S = 0.2
# `docker compose up --wait` reports its own timeout; the guest exec gets a grace
# window to deliver that report before we give up on the transport.
_COMPOSE_PROCESS_GRACE_S = 5.0
_COMPOSE_DOWN_TIMEOUT_S = 60.0
# close() against a gateway that does not answer (a black hole): every step has a bound
# that holds even when a client call blocks in its thread (the thread is left behind).
# The down gets its command timeout plus this grace; the delete phase (usage read and the
# delete attempts) at most CLOSE_DELETE_TIMEOUT_S, after which the microVM is recorded for
# the retry (undeleted_ids / retry_undeleted / the sweeper) and the delete goes on in the
# background. close() returns within about _COMPOSE_DOWN_TIMEOUT_S + CLOSE_DOWN_GRACE_S +
# CLOSE_DELETE_TIMEOUT_S (close_bound_s).
CLOSE_DOWN_GRACE_S = 15.0
CLOSE_DELETE_TIMEOUT_S = 90.0
USAGE_READ_TIMEOUT_S = 15.0  # the billable-seconds read before a delete (a metric)
DELETE_CALL_TIMEOUT_S = 30.0  # one delete call
STOP_COMMAND_TIMEOUT_S = 10.0  # killing a guest command after a timeout or a cancel
_PREFLIGHT_TIMEOUT_S = 30.0
# MMDS v2 needs a PUT for the token; the drive's image config drives registration.
_READ_IMAGE_CONFIGS = (
    "token=$(curl -fsS -X PUT -H 'X-metadata-token-ttl-seconds: 60' "
    "http://169.254.169.254/latest/api/token) && "
    "curl -fsS -H 'Accept: application/json' -H \"X-metadata-token: $token\" "
    "http://169.254.169.254/imageConfigs")
# What the guest's dockerd needs from the node kernel, checked on the task's own VM
# once Docker answers (dockerd creates docker0 during its init, before it serves
# ``docker info``; checking earlier races that).  The compose guest image runs
# Docker with iptables-legacy (images/compose/Dockerfile), so netfilter shows up
# as the legacy tables Docker just created.
_BRIDGE_CHECK = (
    'test -d /sys/module/bridge && exit 0; '
    'test -d /sys/class/net && for i in /sys/class/net/*; do case "${i##*/}" in '
    'lo) ;; *) [ -d "$i/bridge" ] && exit 0 ;; esac; done; exit 1')
_NETFILTER_CHECK = "test -s /proc/net/ip_tables_names || iptables -L -n >/dev/null 2>&1"
_KERNEL_CHECKS = (
    ("ipv4 bridge support (/sys/module/bridge or a bridge in /sys/class/net)", _BRIDGE_CHECK),
    ("netfilter (/proc/net/ip_tables_names or iptables -L)", _NETFILTER_CHECK),
)


def _clean_command(*args: str) -> str:
    """Quote ``args`` under ``env -i`` with the fixed guest PATH/HOME."""
    return shlex.join(["/usr/bin/env", *_CLEAN_ENV, *args])


def _compose_command(project: str, subcommand: Sequence[str]) -> str:
    """The guest's ``docker compose`` invocation for the planned project's one file."""
    mod = compose_constants()
    return _clean_command(_DOCKER, "compose", "--project-name", project,
                          "--env-file", "/dev/null", "--file", mod.GUEST_COMPOSE_PATH,
                          *subcommand)


# ``compose up --wait`` naming a service of the task's project as failed: its
# healthcheck reported unhealthy, its container exited, or a one-shot dependency failed.
_SERVICE_FAILED_RE = re.compile(r"\bis unhealthy\b|\bexited \(-?\d+\)|didn't complete successfully",
                                re.IGNORECASE)
# ``--wait-timeout`` ran out (Compose: "application not healthy after 1m0s").
_WAIT_TIMEOUT_RE = re.compile(r"application not healthy after|timeout waiting", re.IGNORECASE)
# ``compose ps`` showing a service still failing its healthcheck, or gone.
_PS_SERVICE_BAD_RE = re.compile(r"\(unhealthy\)|\(health: starting\)|\bexited \(-?\d+\)", re.IGNORECASE)


def _compose_service_failed(output: str, diagnostics: str) -> bool:
    """A failed ``up --wait`` is the task's project (a service unhealthy or exited),
    not the infrastructure: from Compose's own error, or a wait timeout whose
    ``ps`` shows a service still unhealthy, starting its healthcheck, or exited."""
    if _SERVICE_FAILED_RE.search(output):
        return True
    return bool(_WAIT_TIMEOUT_RE.search(output)) and bool(_PS_SERVICE_BAD_RE.search(diagnostics))


def compose_constants() -> Any:
    """The shared compose module (it defines the guest paths and error types).

    Imported lazily so a checkout without it can still run the single-image path.
    """
    from . import agentenv_compose

    return agentenv_compose


# A delete that fails (the gateway is down for a moment) is tried again with a backoff;
# one still failing is remembered and retried by the process sweeper and at pool close,
# never only logged: before, such a microVM ran until its TTL (wall clock + margin).
DELETE_ATTEMPTS = 4
DELETE_BACKOFF_S = 2.0       # doubled after each failed attempt
DELETE_BACKOFF_MAX_S = 15.0
SWEEP_INTERVAL_ENV = "YETO_AGENTENV_SWEEP_INTERVAL_S"  # 0 turns the process sweeper off
SWEEP_GRACE_ENV = "YETO_AGENTENV_SWEEP_GRACE_S"
SWEEP_INTERVAL_S = 120.0
SWEEP_GRACE_S = 900.0  # an untracked microVM younger than this is never swept (create races)


class _Tracker:
    """What this process holds on AgentENV, for the untracked sweep and the delete retries:
    the ids of live microVMs (created or adopted, not yet deleted), the names whose create
    is in flight (no id yet), and the ids whose delete kept failing (with their client)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.live: set[str] = set()
        self.creating: dict[str, int] = {}
        self.undeleted: dict[str, object] = {}
        self.sweeper: threading.Thread | None = None

    def begin_create(self, name: str) -> None:
        with self.lock:
            self.creating[name] = self.creating.get(name, 0) + 1

    def end_create(self, name: str, sandbox_id: str | None) -> None:
        with self.lock:
            if sandbox_id:
                self.live.add(sandbox_id)
            left = self.creating.get(name, 0) - 1
            if left > 0:
                self.creating[name] = left
            else:
                self.creating.pop(name, None)

    def add_live(self, sandbox_id: str) -> None:
        with self.lock:
            self.live.add(sandbox_id)

    def deleted(self, sandbox_id: str) -> None:
        with self.lock:
            self.live.discard(sandbox_id)
            self.undeleted.pop(sandbox_id, None)

    def failed(self, sandbox_id: str, client: object) -> None:
        with self.lock:
            self.live.discard(sandbox_id)
            self.undeleted[sandbox_id] = client

    def snapshot(self) -> tuple[set[str], set[str], dict[str, object]]:
        with self.lock:
            return set(self.live) | set(self.undeleted), set(self.creating), dict(self.undeleted)


_TRACKER = _Tracker()


def _retrieve(future: asyncio.Future) -> None:
    """Done callback of a background step: take its error (logged where it happened)."""
    if not future.cancelled():
        future.exception()


def close_bound_s() -> float:
    """The longest :meth:`AgentenvSandbox.close` takes, whatever the gateway does."""
    return _COMPOSE_DOWN_TIMEOUT_S + CLOSE_DOWN_GRACE_S + CLOSE_DELETE_TIMEOUT_S


def held_count() -> int:
    """The microVMs this process holds on AgentENV now: live (created or adopted, pooled
    ones included), being created, and failed deletes not yet retried (they still run).
    The sandbox gate's per-sampler room on a gateway (:mod:`yeto.sandbox.gate`)."""
    with _TRACKER.lock:
        return len(_TRACKER.live | set(_TRACKER.undeleted)) + sum(_TRACKER.creating.values())


def undeleted_ids() -> list[str]:
    """The microVMs whose delete failed and that no retry has deleted yet."""
    return sorted(_TRACKER.snapshot()[2])


def retry_undeleted() -> list[str]:
    """Try once more to delete every microVM whose delete failed; returns the ids deleted.
    A 404 counts as deleted (the clients treat it so)."""
    done = []
    for sandbox_id, client in _TRACKER.snapshot()[2].items():
        try:
            client.delete(sandbox_id)  # type: ignore[attr-defined]
        except Exception as error:  # noqa: BLE001 - the next sweep tries again
            logger.warning("agentenv sandbox %s delete retry failed (%s)", sandbox_id, type(error).__name__)
            continue
        _TRACKER.deleted(sandbox_id)
        done.append(sandbox_id)
        logger.info("agentenv sandbox %s deleted on retry", sandbox_id)
    return done


def flush_undeleted() -> list[str]:
    """The last try at a pool's close: retry the failed deletes once and list, at CRITICAL,
    the microVMs still undeleted (they run until their TTL); returns those ids."""
    retry_undeleted()
    left = undeleted_ids()
    if left:
        logger.critical("agentenv: %d microVM(s) could not be deleted and run until their TTL: %s",
                        len(left), ", ".join(left))
    return left


def sweep_once(client: object, *, now: float | None = None, grace_s: float | None = None,
               environ: Mapping[str, str] | None = None) -> list[str]:
    """One pass of the process sweeper: retry the failed deletes, then delete this
    incarnation's microVMs no trial or pool of this process holds and older than the
    grace (:func:`.agentenv_labels.sweep_untracked`, only this run / shard / incarnation).
    Returns the ids deleted; never raises."""
    from .agentenv_labels import owner_from_env, sweep_untracked  # noqa: PLC0415

    deleted = retry_undeleted()
    env = os.environ if environ is None else environ
    if grace_s is None:
        grace_s = float(env.get(SWEEP_GRACE_ENV, "") or SWEEP_GRACE_S)
    tracked, creating, _ = _TRACKER.snapshot()
    try:
        deleted += sweep_untracked(client, owner_from_env(env), tracked_ids=tracked, creating_names=creating,
                                   grace_s=grace_s, now=time.time() if now is None else now)
    except Exception as error:  # noqa: BLE001 - best effort
        logger.warning("agentenv untracked sweep failed (%s)", type(error).__name__)
    return deleted


def _ensure_sweeper(client: object) -> None:
    """Start the process sweeper (a daemon thread, one per process) once a microVM of an
    owned sampler exists; ``YETO_AGENTENV_SWEEP_INTERVAL_S=0`` turns it off."""
    from .agentenv_labels import owner_from_env  # noqa: PLC0415

    interval = float(os.environ.get(SWEEP_INTERVAL_ENV, "") or SWEEP_INTERVAL_S)
    if interval <= 0 or owner_from_env() is None:
        return
    with _TRACKER.lock:
        if _TRACKER.sweeper is not None and _TRACKER.sweeper.is_alive():
            return

        def run() -> None:
            while True:
                time.sleep(interval)
                sweep_once(client)

        _TRACKER.sweeper = threading.Thread(target=run, name="agentenv-sweeper", daemon=True)
        _TRACKER.sweeper.start()


@dataclass(frozen=True)
class SandboxSpec:
    """What a task needs from its microVM.

    ``template`` is the snapshot alias or OCI image the microVM boots from.
    ``prebaked`` distinguishes explicit templates from images with simple names.
    """

    template: str
    workdir: str | None = None
    cpus: int | None = None
    memory_mb: int | None = None
    disk_size_mb: int | None = None
    env: Mapping[str, str] | None = None
    # compose service image drives (``{"driveID", "readOnly", "mountPath", "source"}``),
    # one per service; empty for a single-image task.
    drives: tuple[dict[str, Any], ...] = ()
    prebaked: bool | None = None  # None keeps auto-detection for legacy callers


@dataclass(frozen=True)
class ExecOutput:
    stdout: str
    stderr: str
    return_code: int


class AgentenvSandbox:
    def __init__(self, client: AgentenvClient, quota: AgentenvQuota, *, name: str,
                 template: str | None = None, ttl_s: int = DEFAULT_TTL_S,
                 poll_interval_s: float = 1.0, sleep: Callable[[float], object] = asyncio.sleep) -> None:
        self._client = client
        self._quota = quota
        self._name = name
        self._ttl_s = ttl_s
        self._poll_s = poll_interval_s
        self._sleep = sleep
        self._holds_slot = False
        self._workdir = DEFAULT_WORKDIR
        self._command_shell: list[str] | None = None
        # The compose project once ``up`` has been tried: :meth:`close` brings it
        # down before the delete, whoever closes (a failed start, a failed re-up in
        # the environment, or :meth:`stop_compose`).
        self._compose_project: str | None = None
        self.sandbox_id: str | None = None
        self.usage_seconds: float | None = None
        # ``template`` labels the current/last microVM image for pool pairing.
        self.template: str | None = template
        self.prebaked: bool | None = None
        self.image: str | None = template  # pool uses ``image`` for same-image preference
        self.timings: dict[str, float] = {}
        self.reuse_count = 0
        self.forked = False  # a pristine snapshot clone; the pool kills it rather than recycling
        self._reattached = False

    @property
    def name(self) -> str:
        return self._name

    # -- lifecycle -----------------------------------------------------------

    async def start(self, spec: SandboxSpec) -> None:
        await self._start(spec, run=True)

    async def start_vm(self, spec: SandboxSpec | None = None) -> None:
        """Create the microVM without preparing a task workdir (pool prewarm)."""
        await self._start(spec, run=False)

    async def _start(self, spec: SandboxSpec | None, *, run: bool) -> None:
        if self._holds_slot:
            raise AgentenvError("agentenv sandbox already started")
        if spec is not None and spec.drives:
            # A plain start would boot without them: drives exist only for a compose
            # guest, whose start is :meth:`start_compose`.
            raise AgentenvError("agentenv sandbox spec with image drives needs start_compose, not start")
        self.timings = {}
        await self._quota.acquire()
        self._holds_slot = True
        try:
            started = time.monotonic()
            template = spec.template if spec is not None else (self.template or "")
            if not template:
                raise AgentenvError("agentenv sandbox needs a template/image to create a microVM")
            await self._create(template, spec)
            self.timings["create_s"] = time.monotonic() - started
            logger.info("agentenv sandbox %s created for %s (%s)", self.sandbox_id, self._name, template)
            self.template = self.image = template
            self.prebaked = spec.prebaked if spec else None
            if run:
                assert spec is not None
                await self._prepare_workdir(spec)
        except BaseException:
            await self.close()
            raise

    async def _create(self, template: str, spec: SandboxSpec | None, *,
                      drives: Sequence[dict[str, Any]] | None = None,
                      cpus: int | None = None, memory_mb: int | None = None,
                      disk_size_mb: int | None = None) -> None:
        # The create runs in a thread a cancellation cannot stop.  On cancel,
        # wait for it so the sandbox id is known and close() deletes the microVM;
        # otherwise it would run unseen until its TTL.
        env = dict(spec.env) if spec is not None and spec.env else None
        name = self._name
        _TRACKER.begin_create(name)  # before the create: the sweep never takes it meanwhile
        extra: dict[str, Any] = {}
        if spec is not None and spec.prebaked is not None:
            extra["prebaked"] = spec.prebaked
        if drives:
            extra["drives"] = list(drives)
        for key, value in (("cpus", cpus), ("memory_mb", memory_mb), ("disk_size_mb", disk_size_mb)):
            if value is not None:
                extra[key] = value
        create = asyncio.ensure_future(asyncio.to_thread(
            self._client.create, template=template, ttl_seconds=self._ttl_s,
            metadata=self._metadata(), env=env,
            idempotency_key=f"yeto-{self._name}-{uuid.uuid4().hex}", **extra))
        try:
            self.sandbox_id = await asyncio.shield(create)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                self.sandbox_id = await create
            raise
        finally:
            _TRACKER.end_create(name, self.sandbox_id)
        _ensure_sweeper(self._client)

    def _metadata(self) -> dict[str, str] | None:
        """The trial name and the owner (run / shard / incarnation,
        :mod:`.agentenv_labels`): a later incarnation of the same shard deletes what
        a killed one left (:func:`.agentenv_labels.sweep_stale`)."""
        from .agentenv_labels import owner_metadata

        return {"yeto_name": self._name, **owner_metadata()}

    def capture_handle(self, *, trajectory_id: str = "", endpoint: str | None = None,
                       environ: Mapping[str, str] | None = None) -> SandboxHandle | None:
        """Export a serializable :class:`SandboxHandle` for this live microVM (None if not started)."""
        if self.sandbox_id is None:
            return None
        from .agentenv_labels import owner_from_env

        env = os.environ if environ is None else environ
        owner = owner_from_env(env)
        ep = (endpoint or getattr(self._client, "_api_url", None)
              or str(env.get("AGENTENV_API_URL") or env.get("E2B_API_URL") or "").strip() or None)
        mode = "compose" if self._compose_project else "single"
        extra: dict[str, Any] = {
            "mode": mode,
            "template": self.template or "",
            "name": self._name,
        }
        if self._command_shell:
            extra["command_shell"] = list(self._command_shell)
        return SandboxHandle(
            provider="agentenv",
            sandbox_id=self.sandbox_id,
            run_label=owner.run if owner is not None else "",
            shard=owner.shard if owner is not None else "",
            incarnation=owner.inc if owner is not None else "",
            trajectory_id=trajectory_id or self._name,
            endpoint=ep,
            compose_project=self._compose_project,
            workdir=self._workdir,
            extra=extra,
            created_at=time.time(),
        )

    @classmethod
    async def probe_handle(cls, handle: SandboxHandle, *, timeout_s: float = 15.0,
                           client: Any = None) -> ProbeResult:
        """Query the AgentENV gateway to confirm ``handle`` is running and matches run/shard ownership."""
        if handle.provider != "agentenv":
            return ProbeResult(alive=False, reason="provider_mismatch", state="invalid",
                               owner_matched=False, detail=f"expected agentenv, got {handle.provider!r}")
        from .agentenv_client import process_client
        from .agentenv_labels import RUN_KEY, SHARD_KEY

        active_client = client if client is not None else process_client()

        def _lookup() -> Any:
            getter = getattr(active_client, "get_sandbox", None)
            if callable(getter):
                return getter(handle.sandbox_id)
            lister = getattr(active_client, "list_sandboxes", None)
            if callable(lister):
                rows = lister({})
                for row in rows:
                    if getattr(row, "sandbox_id", None) == handle.sandbox_id:
                        return row
                if handle.run_label or handle.shard:
                    query = {k: v for k, v in ((RUN_KEY, handle.run_label), (SHARD_KEY, handle.shard)) if v}
                    for row in lister(query):
                        if getattr(row, "sandbox_id", None) == handle.sandbox_id:
                            return row
                return None
            raise AgentenvError("agentenv client supports neither get_sandbox nor list_sandboxes")

        try:
            row = await asyncio.wait_for(asyncio.to_thread(_lookup), timeout=timeout_s)
        except asyncio.TimeoutError:
            return ProbeResult(alive=False, reason="timeout", state="unknown", owner_matched=False)
        except Exception as exc:  # noqa: BLE001
            if is_not_found_error(exc):
                return ProbeResult(alive=False, reason="not_found", state="missing", owner_matched=False)
            return ProbeResult(alive=False, reason="error", state="unknown", owner_matched=False,
                               detail=f"{type(exc).__name__}: {exc}")
        if row is None:
            return ProbeResult(alive=False, reason="not_found", state="missing", owner_matched=False)
        meta = getattr(row, "metadata", None)
        meta_map = meta if isinstance(meta, Mapping) else {}
        state = str(getattr(row, "state", "") or "").strip().lower()
        if handle.run_label and str(meta_map.get(RUN_KEY) or "") != handle.run_label:
            return ProbeResult(
                alive=False, reason="owner_mismatch", state=state or "unknown", owner_matched=False,
                detail=f"yeto_run mismatch: got {meta_map.get(RUN_KEY)!r}, want {handle.run_label!r}",
            )
        if handle.shard and str(meta_map.get(SHARD_KEY) or "") != handle.shard:
            return ProbeResult(
                alive=False, reason="owner_mismatch", state=state or "unknown", owner_matched=False,
                detail=f"yeto_shard mismatch: got {meta_map.get(SHARD_KEY)!r}, want {handle.shard!r}",
            )
        if state and state not in ("running", "ready", "idle"):
            return ProbeResult(alive=False, reason="stopped", state=state, owner_matched=True)
        return ProbeResult(alive=True, reason="running", state=state or "running", owner_matched=True)

    @classmethod
    async def reattach_handle(cls, handle: SandboxHandle, *, client: Any = None,
                              quota: AgentenvQuota | None = None, verify: bool = True,
                              timeout_s: float = 15.0, **kwargs: Any) -> AgentenvSandbox:
        """Reattach to a live AgentENV microVM (single-image or compose) and re-register it
        with :data:`_TRACKER` so ``held_count()`` and orphan sweeps stay accurate."""
        if handle.provider != "agentenv":
            raise ValueError(f"AgentenvSandbox.reattach expects agentenv, got {handle.provider!r}")
        from .agentenv_client import process_client, process_quota

        active_client = client if client is not None else process_client()
        active_quota = quota if quota is not None else process_quota()
        if verify:
            result = await cls.probe_handle(handle, timeout_s=timeout_s, client=active_client)
            if not result.alive:
                raise AgentenvError(f"cannot reattach agentenv sandbox {handle.sandbox_id}: {result.reason}")
        await active_quota.acquire()
        try:
            name = str(handle.extra.get("name") or handle.trajectory_id or handle.sandbox_id)
            template = str(handle.extra.get("template") or "") or None
            box = cls(active_client, active_quota, name=name, template=template, **kwargs)
            box._holds_slot = True
            box.sandbox_id = handle.sandbox_id
            box._workdir = handle.workdir or DEFAULT_WORKDIR
            box._compose_project = handle.compose_project
            box.forked = True
            box._reattached = True
            shell = handle.extra.get("command_shell")
            if isinstance(shell, (list, tuple)) and shell:
                box._command_shell = [str(part) for part in shell]
            elif handle.compose_project or handle.extra.get("mode") == "compose":
                box._command_shell = ["/bin/sh", "-c"]
            _TRACKER.add_live(handle.sandbox_id)
            if callable(getattr(active_client, "list_sandboxes", None)):
                _ensure_sweeper(active_client)
            return box
        except BaseException:
            active_quota.release()
            raise

    @classmethod
    async def teardown_handle(cls, handle: SandboxHandle, *, client: Any = None) -> None:
        """Idempotently delete ``handle``'s microVM; HTTP 404 / not-found is treated as success."""
        if handle.provider != "agentenv":
            raise ValueError(f"AgentenvSandbox.teardown_handle expects agentenv, got {handle.provider!r}")
        from .agentenv_client import process_client

        active_client = client if client is not None else process_client()
        try:
            await asyncio.to_thread(active_client.delete, handle.sandbox_id)
        except Exception as exc:  # noqa: BLE001
            if not is_not_found_error(exc):
                raise
        _TRACKER.deleted(handle.sandbox_id)

    probe = probe_handle
    reattach = reattach_handle

    async def adopt(self, sandbox_id: str, spec: SandboxSpec, *, name: str) -> None:
        """Take over an already-created microVM (a snapshot ``/fork`` clone) for ``name``.

        The clone is a pristine copy of a clean source, so no recycle is needed;
        it holds its own quota slot (it is a live sandbox) and only its workdir
        is prepared.  On failure it is deleted, as in :meth:`start`.
        """
        if self._holds_slot:
            raise AgentenvError("agentenv sandbox already started")
        await self._quota.acquire()
        self._holds_slot = True
        self.sandbox_id = sandbox_id
        _TRACKER.add_live(sandbox_id)
        self.forked = True
        self._name = name
        self.template = self.image = spec.template
        self.prebaked = spec.prebaked
        self.timings = {"create_s": 0.0, "fork_s": 0.0}
        try:
            await self._prepare_workdir(spec)
        except BaseException:
            await self.close()
            raise

    async def _prepare_workdir(self, spec: SandboxSpec) -> None:
        self._workdir = spec.workdir or DEFAULT_WORKDIR
        await self._checked(f"mkdir -p {shlex.quote(self._workdir)} {STAGING_DIR}", "prepare workdir")

    # -- compose -------------------------------------------------------------

    async def preflight_guest(self) -> None:
        """Check what the inner Docker daemon needs from the node kernel.

        Run on the task's own compose VM after :meth:`_wait_for_docker`: dockerd
        sets up its bridge and iptables during init, so only then is a missing
        bridge or netfilter a fact rather than a race.  Every missing item is
        named; each is a node condition, so the failure is
        :class:`ComposeInfraError` (retryable on another node).
        """
        missing = await self._missing_kernel_features()
        if missing:
            raise compose_constants().ComposeInfraError(
                "compose guest preflight failed (the node kernel lacks DinD requirements): "
                + "; ".join(missing))

    async def _missing_kernel_features(self) -> list[str]:
        self._require_started()
        missing = []
        for what, command in _KERNEL_CHECKS:
            try:
                result = await self.vm_exec(command, timeout_s=_PREFLIGHT_TIMEOUT_S)
            except RuntimeError as exc:  # the probe itself timed out
                missing.append(f"{what}: {exc}")
                continue
            if result.return_code != 0:
                detail = (result.stderr or result.stdout).strip()[-300:]
                missing.append(f"{what}: {detail}" if detail else what)
        return missing

    @staticmethod
    def _check_drive_slots(drives: Sequence[dict[str, Any]]) -> None:
        """Refuse, before any VM exists, a project the microVM cannot attach."""
        mod = compose_constants()
        if not drives:
            raise mod.ComposeDefinitionError("a compose start needs at least one service image drive")
        if len(drives) > MAX_EXTRA_DRIVES:
            raise mod.ComposeDefinitionError(
                f"{len(drives)} compose services exceed the {MAX_EXTRA_DRIVES} image drives a microVM can attach")

    async def start_compose(self, plan: Any, spec: SandboxSpec, guest_image: str, *,
                            env: Mapping[str, str] | None = None,
                            startup_timeout_s: float = 300.0) -> None:
        """Boot a compose guest, register every service image and bring the project up.

        ``plan.services`` order is the planner's; each gets its writable drive so
        services that share an image never share a filesystem.  ``startup_timeout_s``
        bounds the whole start from this call on -- create, upload, the Docker wait,
        registration and ``up --wait`` together (what is left goes to
        ``--wait-timeout``, so Compose reports its own timeout before the caller's
        bound on the start fires).  Any
        failure deletes the microVM (after a ``down`` once ``up`` was tried)
        before re-raising.
        """
        if self._holds_slot:
            raise AgentenvError("agentenv sandbox already started")
        # One writable drive per service, in plan order; the image references
        # come from the plan (the caller need not pre-fill ``spec.drives``).
        drives = list(spec.drives) or [
            {"driveID": service.drive_id, "readOnly": False,
             "mountPath": service.mount_path, "source": {"image": service.image}}
            for service in plan.services]
        self._check_drive_slots(drives)
        # The compose guest is a small image with ``/bin/sh`` and no bash. The
        # SDK's default shell is bash, so every guest command would fail at exec.
        self._command_shell = ["/bin/sh", "-c"]
        mod = compose_constants()
        self.timings = {}
        await self._quota.acquire()
        self._holds_slot = True
        try:
            started = time.monotonic()
            if env is not None:
                spec = dataclasses.replace(spec, env=env)
            await self._create(guest_image, spec, drives=drives, cpus=spec.cpus,
                               memory_mb=spec.memory_mb, disk_size_mb=spec.disk_size_mb)
            self.timings["create_s"] = time.monotonic() - started
            logger.info("agentenv compose sandbox %s created for %s (%s, %d services)",
                        self.sandbox_id, self._name, guest_image, len(drives))
            self.template = self.image = guest_image
            await self._prepare_workdir(spec)
            await self._checked(f"mkdir -p {shlex.quote(mod.GUEST_PROJECT_DIR)}", "mkdir compose dir")
            await self.upload_bytes(json.dumps(plan.compose).encode(), mod.GUEST_COMPOSE_PATH)
            deadline = started + startup_timeout_s  # from this call on (the caller's budget)
            await self._wait_for_docker(max(1.0, deadline - time.monotonic()))
            await self.preflight_guest()
            await self._register_service_images(plan, deadline)
            remaining = max(1, int(deadline - time.monotonic()))
            up_started = time.monotonic()
            self._compose_project = plan.project_name
            await self._compose_up(plan, remaining)
            self.timings["compose_up_s"] = time.monotonic() - up_started
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError):
                self._compose_project = None  # a cancelled trial deletes at once, no down
            await self.close()
            raise

    async def _wait_for_docker(self, budget_s: float) -> None:
        """Poll until the guest daemon answers with the plain snapshotter."""
        mod = compose_constants()
        deadline = time.monotonic() + budget_s
        while True:
            result = await self.vm_exec(
                _clean_command(_DOCKER, "info", "--format", "{{.Driver}}"), timeout_s=60.0)
            if result.return_code == 0:
                driver = result.stdout.strip()
                if driver != "plain":
                    raise mod.ComposeInfraError(
                        f"compose guest Docker must use the plain snapshotter, got {driver!r}")
                return
            if time.monotonic() + _DOCKER_POLL_INTERVAL_S >= deadline:
                # dockerd refuses to start without a bridge or netfilter: name those
                # too, so a kernel gap is not reported as a slow daemon.
                try:
                    missing = await self._missing_kernel_features()
                except Exception:  # noqa: BLE001  the diagnosis is best effort
                    missing = []
                kernel = f"; the node kernel also lacks: {'; '.join(missing)}" if missing else ""
                raise mod.ComposeInfraError(
                    "Docker did not become ready in the guest (see /var/log/agentenv-compose): "
                    f"{(result.stderr or result.stdout).strip()[-500:]}{kernel}")
            await self._sleep(_DOCKER_POLL_INTERVAL_S)

    async def _budgeted(self, command: str, what: str, deadline: float) -> ExecOutput:
        """``vm_exec`` bounded by what is left of the startup budget; every failure,
        a timeout included, is :class:`ComposeInfraError` (a guest condition)."""
        mod = compose_constants()
        left = deadline - time.monotonic()
        if left <= 0:
            raise mod.ComposeInfraError(f"{what}: the compose startup budget ran out")
        try:
            return await self.vm_exec(command, timeout_s=left)
        except RuntimeError as exc:
            raise mod.ComposeInfraError(f"{what}: {exc} (the compose startup budget)") from None

    async def _register_service_images(self, plan: Any, deadline: float) -> None:
        """Read the MMDS image configs and register each service's drive image.

        Registration mutates the snapshotter's shared mapping, so it stays serial.
        """
        mod = compose_constants()
        what = "read image configurations from instance metadata"
        result = await self._budgeted(_clean_command("/bin/sh", "-c", _READ_IMAGE_CONFIGS), what, deadline)
        if result.return_code != 0:
            raise mod.ComposeInfraError(f"{what}: {(result.stderr or result.stdout).strip()[-500:]}")
        try:
            entries = json.loads(result.stdout or "")
        except ValueError as exc:
            raise mod.ComposeInfraError(f"invalid image configurations: {exc}") from None
        if not isinstance(entries, list):
            raise mod.ComposeInfraError("invalid image configurations: not a list")
        configs = {entry["driveId"]: entry["config"] for entry in entries
                   if isinstance(entry, dict) and entry.get("driveId")}
        for service in plan.services:
            config = configs.get(service.drive_id)
            if config is None:
                raise mod.ComposeInfraError(f"service {service.name} image config is missing")
            await self._register_image(service, config, deadline)

    async def _register_image(self, service: Any, config: Any, deadline: float) -> None:
        mod = compose_constants()
        what = f"register service {service.name} image"
        # The agentenv client has no stdin channel; stage the config and read it by path.
        metadata = f"{mod.GUEST_PROJECT_DIR}/config-{service.drive_id}.json"
        try:
            await self.upload_bytes(json.dumps(config).encode(), metadata)
        except AgentenvError as exc:
            raise mod.ComposeInfraError(f"{what}: {exc}") from None
        result = await self._budgeted(
            _clean_command(_SNAPSHOTTER, "register", "--image-metadata", metadata,
                           service.local_image, service.mount_path), what, deadline)
        if result.return_code != 0:
            raise mod.ComposeInfraError(f"{what} failed ({result.return_code}): "
                                        f"{(result.stderr or result.stdout)[-2000:]}")

    async def _compose_up(self, plan: Any, wait_timeout_s: int) -> None:
        """``docker compose up --wait``; a failure is classified for the trial.

        A service that Compose reports unhealthy or exited (or still failing its
        healthcheck when ``--wait-timeout`` ran out) is the task's own project:
        :class:`ComposeDefinitionError`, never retried nor counted as infrastructure.
        A gateway or transport error running the command, or any other non-zero
        exit, is :class:`ComposeInfraError`.
        """
        mod = compose_constants()
        try:
            result = await self.vm_exec(
                _compose_command(plan.project_name, ["up", "--detach", "--no-build",
                                                     "--pull", "never", "--wait",
                                                     "--wait-timeout", str(wait_timeout_s)]),
                timeout_s=wait_timeout_s + _COMPOSE_PROCESS_GRACE_S)
        except (AgentenvError, RuntimeError) as exc:  # gateway / HTTP, or the exec outlived its grace
            raise mod.ComposeInfraError(f"docker compose up did not run to completion: {exc}") from exc
        if result.return_code == 0:
            return
        output = (result.stderr or result.stdout)[-2000:]
        diagnostics = await self._compose_diagnostics(plan)
        message = f"docker compose up failed ({result.return_code}): {output}\n{diagnostics}"
        if _compose_service_failed(output, diagnostics):
            raise mod.ComposeDefinitionError(message)
        raise mod.ComposeInfraError(message)

    async def _compose_diagnostics(self, plan: Any) -> str:
        """Best-effort ``ps``/``logs`` so a failed ``up`` says which service broke."""
        reports = []
        for subcommand in (["ps", "-a"], ["logs", "--tail", "80"]):
            try:
                result = await self.vm_exec(_compose_command(plan.project_name, subcommand),
                                            timeout_s=20.0)
            except Exception:
                continue
            output = (result.stdout or result.stderr or "").strip()
            if output:
                reports.append(f"docker compose {' '.join(subcommand)}:\n{output[-8000:]}")
        return "\n".join(reports)

    async def stop_compose(self, plan: Any) -> None:
        """Bring the project down, then delete the microVM.

        A failed ``down`` only logs and a cancelled one still deletes (:meth:`close`
        does both): the TTL backstops a lost delete, but a skipped one keeps
        billing for nothing.
        """
        if self.sandbox_id is not None:
            self._compose_project = plan.project_name
        await self.close()

    async def _compose_down(self, project: str) -> None:
        """``docker compose down`` in the guest; a failure only logs (the delete follows)."""
        try:
            result = await self.vm_exec(
                _compose_command(project, ["down", "--remove-orphans", "-t", "10"]),
                timeout_s=_COMPOSE_DOWN_TIMEOUT_S)
            if result.return_code != 0:
                logger.warning("agentenv compose down failed on %s (%s): %s; deleting anyway",
                               self.sandbox_id, result.return_code,
                               (result.stderr or result.stdout).strip()[-300:])
        except Exception:
            logger.warning("agentenv compose down failed on %s; deleting anyway",
                           self.sandbox_id, exc_info=True)

    # -- reuse ---------------------------------------------------------------

    async def recycle(self) -> None:
        """Wipe every trace of the task from the microVM and check it is clean.

        Removes the work and staging directories' contents; keeps the booted
        microVM.  Raises :class:`AgentenvError` when a directory is not empty
        afterwards, so the caller deletes the microVM instead of reusing it.

        TODO(verify on hardware): an in-place wipe cannot guarantee that a
        background process the previous task started is gone.  For strong
        isolation the pool should instead hand out a snapshot ``/fork`` of a
        clean microVM; this wipe is the cold fallback when fork is unavailable.
        """
        self._require_started()
        work = shlex.quote(self._workdir)
        await self._checked(
            f"rm -rf {work} {STAGING_DIR} && mkdir -p {work} {STAGING_DIR}", "recycle", timeout_s=120.0)
        await self._verify_clean()

    async def _verify_clean(self) -> None:
        work = shlex.quote(self._workdir)
        result = await self.vm_exec(
            f"echo w=$(ls -A {work} 2>/dev/null | wc -l) s=$(ls -A {STAGING_DIR} 2>/dev/null | wc -l)",
            timeout_s=60.0)
        if result.return_code != 0 or result.stdout.split() != ["w=0", "s=0"]:
            raise AgentenvError(f"agentenv sandbox {self.sandbox_id} not clean after recycle: "
                                f"{(result.stdout or result.stderr)[-500:]!r}")

    async def reuse(self, spec: SandboxSpec, *, name: str) -> None:
        """Prepare this (recycled) microVM for the next task ``name``.

        The microVM must have passed :meth:`recycle`.  On failure it is deleted,
        as in :meth:`start`.
        """
        self._require_started()
        self._name = name
        self.timings = {"create_s": 0.0}
        try:
            await self._verify_clean()
            await self._prepare_workdir(spec)
        except BaseException:
            await self.close()
            raise
        self.reuse_count += 1

    @property
    def ttl_s(self) -> int:
        return self._ttl_s

    async def set_ttl(self, ttl_s: int) -> None:
        """Move the microVM's auto-stop deadline to now + ``ttl_s`` (no-op without one)."""
        if self.sandbox_id is not None:
            await asyncio.to_thread(self._client.set_ttl, self.sandbox_id, ttl_s)

    def delete_now(self) -> None:
        """Delete the microVM from a synchronous context (process exit); errors are logged."""
        sandbox_id, self.sandbox_id = self.sandbox_id, None
        if sandbox_id is None:
            return
        try:
            self._client.delete(sandbox_id)
        except Exception:
            _TRACKER.failed(sandbox_id, self._client)
            logger.exception("agentenv sandbox %s delete at exit failed; its TTL stops it", sandbox_id)
        else:
            _TRACKER.deleted(sandbox_id)

    async def close(self) -> None:
        """Delete the microVM (idempotent).  Errors are logged: the caller is often unwinding.

        A compose project that was brought up goes ``down`` first; the delete runs
        even when that ``down`` fails, is cancelled or times out. Bounded (module
        constants, :func:`close_bound_s`) even when the gateway does not answer: a
        delete not done by then is recorded for the retry and goes on in the background.
        """
        project, self._compose_project = self._compose_project, None
        try:
            if project is not None and self.sandbox_id is not None:
                try:
                    await asyncio.wait_for(self._compose_down(project),
                                           _COMPOSE_DOWN_TIMEOUT_S + CLOSE_DOWN_GRACE_S)
                except asyncio.TimeoutError:
                    logger.warning("agentenv compose down on %s did not return in %.0f s; deleting anyway",
                                   self.sandbox_id, _COMPOSE_DOWN_TIMEOUT_S + CLOSE_DOWN_GRACE_S)
        finally:
            sandbox_id, self.sandbox_id = self.sandbox_id, None
            try:
                if sandbox_id is not None:
                    delete = asyncio.ensure_future(self._read_usage_and_delete(sandbox_id))
                    delete.add_done_callback(_retrieve)
                    try:
                        await asyncio.wait_for(asyncio.shield(delete), CLOSE_DELETE_TIMEOUT_S)
                    except asyncio.TimeoutError:
                        _TRACKER.failed(sandbox_id, self._client)  # the background delete may still win
                        logger.error("agentenv sandbox %s delete did not finish in %.0f s (gateway not "
                                     "answering?); recorded for the retry", sandbox_id, CLOSE_DELETE_TIMEOUT_S)
            except Exception:
                _TRACKER.failed(sandbox_id, self._client)  # retried by the sweeper and at pool close
                logger.exception("agentenv sandbox %s delete failed after %d attempts; retried later",
                                 sandbox_id, DELETE_ATTEMPTS)
            finally:
                if self._holds_slot:
                    self._holds_slot = False
                    self._quota.release()

    async def _read_usage_and_delete(self, sandbox_id: str) -> None:
        try:
            self.usage_seconds = await asyncio.wait_for(
                asyncio.to_thread(self._client.usage_seconds, sandbox_id), USAGE_READ_TIMEOUT_S)
        except Exception:  # usage is a metric; never block the delete (a timeout included)
            logger.warning("agentenv usage read failed for %s", sandbox_id)
        delay = DELETE_BACKOFF_S
        for attempt in range(1, DELETE_ATTEMPTS + 1):
            try:
                await asyncio.wait_for(asyncio.to_thread(self._client.delete, sandbox_id), DELETE_CALL_TIMEOUT_S)
                break
            except Exception as error:
                if attempt >= DELETE_ATTEMPTS:
                    raise
                logger.warning("agentenv sandbox %s delete failed (%s); attempt %d/%d in %.0f s", sandbox_id,
                               type(error).__name__, attempt + 1, DELETE_ATTEMPTS, delay)
                await self._sleep(delay)
                delay = min(DELETE_BACKOFF_MAX_S, delay * 2)
        _TRACKER.deleted(sandbox_id)
        logger.info("agentenv sandbox %s deleted (%s billable s)", sandbox_id, self.usage_seconds)

    # -- exec ----------------------------------------------------------------

    async def vm_exec(self, command: str, *, timeout_s: float | None, cwd: str | None = None,
                      env: Mapping[str, str] | None = None, user: str | int | None = None) -> ExecOutput:
        """Run ``command`` in the guest; past ``timeout_s`` it is stopped and RuntimeError raised.

        A cancel (trial abort) stops the remote command too.
        """
        sandbox_id = self._require_started()
        env_dict = dict(env) if env else None
        # ``shell`` goes only for a compose guest: a single-image exec calls the
        # client exactly as it always did.
        extra: dict[str, Any] = {"shell": list(self._command_shell)} if self._command_shell else {}
        loop = asyncio.get_running_loop()
        deadline = None if timeout_s is None else loop.time() + timeout_s
        start = asyncio.ensure_future(asyncio.to_thread(
            self._client.start_command, sandbox_id, command, cwd=cwd, env=env_dict, user=user, **extra))
        try:
            process_id = await asyncio.wait_for(asyncio.shield(start), timeout_s)
        except (asyncio.CancelledError, asyncio.TimeoutError) as exc:
            # A start that returns soon is stopped before this exec ends (the caller's close or
            # delete comes after it); one the gateway does not answer is stopped once it returns,
            # without waiting for it here.
            if not await self._stop_started(sandbox_id, start):
                self._stop_when_started(sandbox_id, start)
            if isinstance(exc, asyncio.TimeoutError):
                raise RuntimeError(f"Command timed out after {timeout_s} seconds (it did not start)") from None
            raise
        try:
            while True:
                # The client's status call may block until the command ends (the SDK's wait):
                # bounded by what is left of timeout_s, so the timeout holds.
                left = None if deadline is None else max(0.0, deadline - loop.time())
                try:
                    status = await asyncio.wait_for(
                        asyncio.to_thread(self._client.command_status, sandbox_id, process_id), left)
                except asyncio.TimeoutError:
                    await self._stop_command(sandbox_id, process_id)
                    raise RuntimeError(f"Command timed out after {timeout_s} seconds") from None
                if not status.running:
                    code = status.exit_code if status.exit_code is not None else -1
                    return ExecOutput(stdout=status.stdout, stderr=status.stderr, return_code=code)
                if deadline is not None and loop.time() > deadline:
                    await self._stop_command(sandbox_id, process_id)
                    raise RuntimeError(f"Command timed out after {timeout_s} seconds")
                await self._sleep(self._poll_s)
        except asyncio.CancelledError:
            await asyncio.shield(self._stop_command(sandbox_id, process_id))
            raise

    async def _stop_command(self, sandbox_id: str, process_id: int) -> None:
        try:
            await asyncio.wait_for(asyncio.to_thread(self._client.stop_command, sandbox_id, process_id),
                                   STOP_COMMAND_TIMEOUT_S)
        except Exception:  # a timeout included: the microVM's delete ends the command anyway
            logger.warning("agentenv stop_command %s/%s failed", sandbox_id, process_id)

    async def _stop_started(self, sandbox_id: str, start: asyncio.Future) -> bool:
        """Wait up to :data:`STOP_COMMAND_TIMEOUT_S` for ``start`` (a start_command call) and
        stop its command; False when it did not return by then (or failed to start)."""
        try:
            process_id = await asyncio.wait_for(asyncio.shield(start), STOP_COMMAND_TIMEOUT_S)
        except asyncio.TimeoutError:
            return False
        except asyncio.CancelledError:  # cancelled again while waiting: the callback stops it
            return False
        except Exception:  # noqa: BLE001 - nothing started, nothing to stop
            return True
        await asyncio.shield(self._stop_command(sandbox_id, process_id))
        return True

    def _stop_when_started(self, sandbox_id: str, start: asyncio.Future) -> None:
        """Stop the command of ``start`` (a start_command call) once it returns, without
        waiting for it here: a cancelled or timed-out exec never blocks on the gateway."""
        loop = asyncio.get_running_loop()

        def started(done: asyncio.Future) -> None:
            if done.cancelled() or done.exception() is not None:
                return
            task = loop.create_task(self._stop_command(sandbox_id, done.result()))
            task.add_done_callback(_retrieve)

        start.add_done_callback(started)

    async def exec(self, command: str, *, cwd: str | None = None, env: Mapping[str, str] | None = None,
                   timeout_s: float | None = None, user: str | int | None = None) -> ExecOutput:
        """Run ``command`` with bash in the guest (directly, no container)."""
        return await self.vm_exec(wrap_bash(command), timeout_s=timeout_s, cwd=cwd, env=env, user=user)

    # -- files ---------------------------------------------------------------

    def _staging(self) -> str:
        return f"{STAGING_DIR}/{uuid.uuid4().hex}"

    async def _checked(self, command: str, what: str, timeout_s: float = 600.0) -> None:
        result = await self.vm_exec(command, timeout_s=timeout_s)
        if result.return_code != 0:
            raise AgentenvError(f"{what} failed ({result.return_code}): "
                                f"{(result.stderr or result.stdout)[-2000:]}")

    async def upload_bytes(self, data: bytes, target_path: str) -> None:
        sandbox_id = self._require_started()
        parent = shlex.quote(str(Path(target_path).parent))
        await self._checked(f"mkdir -p {parent}", f"mkdir for {target_path}")
        await asyncio.to_thread(self._client.put_file, sandbox_id, target_path, data, user=None)

    async def upload_dir(self, source_dir: Path, target_dir: str) -> None:
        sandbox_id = self._require_started()
        archive = await asyncio.to_thread(pack_dir, source_dir)
        staged = f"{self._staging()}.tar.gz"
        await self._checked(f"mkdir -p {STAGING_DIR}", "mkdir staging")
        await asyncio.to_thread(self._client.put_file, sandbox_id, staged, archive, user=None)
        s, t = shlex.quote(staged), shlex.quote(target_dir)
        await self._checked(f"mkdir -p {t} && tar -xzf {s} -C {t}; rc=$?; rm -f {s}; exit $rc",
                            f"upload dir to {target_dir}")

    async def download_bytes(self, source_path: str) -> bytes:
        sandbox_id = self._require_started()
        return await asyncio.to_thread(self._client.get_file, sandbox_id, source_path, user=None)

    async def download_dir(self, source_dir: str, target_dir: Path) -> None:
        sandbox_id = self._require_started()
        staged = f"{self._staging()}.tar.gz"
        src = shlex.quote(source_dir.rstrip("/") or "/")
        s = shlex.quote(staged)
        await self._checked(
            f"mkdir -p {STAGING_DIR} && tar -czf {s} -C {src} .", f"pack dir {source_dir}")
        archive = await self._then_clean(
            asyncio.to_thread(self._client.get_file, sandbox_id, staged, user=None),
            f"rm -f {s}")
        await asyncio.to_thread(extract_dir, archive, target_dir)

    async def _then_clean(self, work: Awaitable[T], cleanup: str) -> T:
        """Await ``work``, then run the guest ``cleanup`` command.

        When ``work`` raises, a failing cleanup is logged and the original error
        propagates (a ``finally`` would replace it with the cleanup's).
        """
        try:
            result = await work
        except BaseException:
            try:
                await self.vm_exec(cleanup, timeout_s=60)
            except Exception:  # the work's error is the one to report
                logger.warning("agentenv staging cleanup failed after an error: %s", cleanup, exc_info=True)
            raise
        await self.vm_exec(cleanup, timeout_s=60)
        return result

    def _require_started(self) -> str:
        if self.sandbox_id is None:
            raise AgentenvError("agentenv sandbox is not started (or already deleted)")
        return self.sandbox_id


def wrap_bash(command: str) -> str:
    """Run ``command`` under ``bash -c`` in the guest (matches boat's exec shell)."""
    return f"bash -c {shlex.quote(command)}"
