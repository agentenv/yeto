"""``yeto sandbox`` on an AgentENV gateway: prepare, validate, status (``--gateway``).

* ``prepare`` (:func:`prepare_gateway`): under the store lock (one prepare or
  validate per store), every catalog task not yet prepared at its catalog
  commit is fetched into ``<stage_root>/<task id>``, checked against the
  task-side items of the standard (:mod:`.agentenv_standard`; a task with an
  error stops there: nothing is discovered, built or published), its images
  discovered, published on the gateway and written into the staged copy
  (:mod:`.agentenv_stage`). Each task is written to the readiness manifest as
  soon as it is done (host key ``agentenv:<gateway>``), so a killed run resumes
  where it stopped. A task definition error is recorded as ``error``
  (``"[A7] ..."``, not retried); an infrastructure failure as ``infra_error``
  (retried by the next run). One task's failure never stops the others.
  Each task's line says where its time went -- ``fetch`` and ``publish``, and
  within publish the gateway publisher's own steps and the time they queued for
  ``archive_parallel`` / ``import_parallel`` / ``build_parallel``
  (:meth:`.agentenv_publish.Publisher.took`) -- and the summary repeats them under
  ``timings`` per task, so a slow prepare shows which step and which limit it was.
  A task recorded unqualified at its catalog commit is skipped by the next run
  (``skipped_unqualified``: nothing is fetched again) until the catalog moves it
  to another commit, or ``recheck`` asks. A separate verifier that reads agent
  files ``[[artifacts]]`` does not declare (A12) is an error like any other:
  nothing of the task is published (``allow_undeclared_artifacts`` takes it as a
  warning, for debugging a task).
  Before each task starts, the gateway's free disk is checked against its
  ``min_free_gb`` (:mod:`.agentenv_disk`): below it no further task is published
  (those running finish). Each further task is still fetched (into a scratch copy
  under the work root, removed after) and statically checked, which takes no
  gateway disk -- only this machine's catalog cache (git mirror and LFS archives,
  about 0.3 GB a task; on the gateway's own machine that is its disk) -- so a task
  the checks make unqualified is recorded as such; the others are listed as
  ``disk_low`` (not written per task: their entries and staged copies stay as
  they were) and the gateway's ``disk_stop`` record in the manifest says why, for
  ``status``.
* ``validate`` (:func:`validate_gateway`): oracle (must score 1) and nop (must
  score 0) through the ``agentenv`` provider on the staged copy, no model
  endpoint; the verdict logic is :func:`.ops.judge`, the docker hosts' own.
* ``status`` (:func:`status_gateway`): ready / unqualified (grouped by item id)
  / undetermined / unprocessed, with the task ids.

The other modules of the warm-up (catalog, standard, images, publish, stage,
lock) are taken lazily, and every one is injectable (tests).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import socket
import threading
import time
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any

from . import ready as ready_mod
from .agentenv_types import (
    IMAGE_CONFIGS_KEY,
    STAGED_MARKER,
    CatalogEntry,
    Finding,
    TaskDefinitionError,
    TaskWarmup,
    WarmupInfraError,
    gateway_host_key,
)
from .envs import EnvsError

logger = logging.getLogger(__name__)

#: Trial function of an AgentENV task: ``(task_dir, gateway, trials_dir, agent) ->
#: (reward | None, error | None, definition_error)``.
AgentenvTrialFn = Callable[[Path, Any, Path, str], "tuple[float | None, str | None, bool]"]
LOCK_LEASE_S = 600.0
ITEM_RE = re.compile(r"^\s*\[([A-Z]\d+)\]")
# Exception names (Harbor records ``type(exc).__name__``) that mean the task itself is wrong
# (a missing binary or a code bug is not the task's fault: no FileNotFoundError / TypeError)
DEFINITION_EXCEPTIONS = frozenset({"ComposeDefinitionError", "TaskDefinitionError", "ValueError",
                                   "HarnessConfigError", "TrustViolation"})
NO_MODEL_ENDPOINT = "http://127.0.0.1:9/v1"  # oracle / nop never call it


class GatewayLockedError(RuntimeError):
    """Another prepare / validate holds the store lock."""


class GatewayKeyMissing(EnvsError):
    """No AgentENV key for the gateway (:func:`.agentenv_disk.gateway_key`): a setup error of
    the whole run, raised before any task is judged (the CLI exits 2)."""


def find_gateway(cfg: Any, name: str) -> Any:
    """The ``agentenv_gateways`` entry ``name`` of ``cfg`` (EnvsError when there is none)."""
    for gw in getattr(cfg, "gateways", None) or []:
        if gw.name == name:
            return gw
    known = [gw.name for gw in getattr(cfg, "gateways", None) or []]
    raise EnvsError(f"no agentenv gateway {name!r} in agentic.envs.agentenv_gateways (have {known})")


def item_of(text: str | None) -> str | None:
    """The standard item id a recorded error names (``"[A7] ..."`` -> ``"A7"``)."""
    m = ITEM_RE.match(str(text or ""))
    return m.group(1) if m else None


# ------------------------------------------------------------------ manifest


def _host_entry(doc: Mapping[str, Any] | None, host_key: str, task_id: str) -> dict[str, Any]:
    return dict((((doc or {}).get("tasks") or {}).get(task_id) or {}).get("hosts", {}).get(host_key) or {})


# ---------------------------------------------------------------------- lock


def _boot_id() -> str | None:
    """This process's machine and PID namespace (Linux: the kernel's boot id and the pid
    namespace inode), so two containers or VMs that share a host name are told apart;
    None where neither is readable (then the holder is ``host:pid`` as before)."""
    parts = []
    try:
        parts.append(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    except OSError:
        pass
    try:
        parts.append(os.readlink("/proc/self/ns/pid").replace(":", "").replace("[", "").replace("]", ""))
    except OSError:
        pass
    return "-".join(p for p in parts if p) or None


def _holder() -> str:
    boot = _boot_id()
    return f"{socket.gethostname()}:{os.getpid()}" + (f":{boot}" if boot else "")


def holder_dead(record: Mapping[str, Any]) -> bool:
    """Whether the lock's holder is a process of this host that no longer runs (a killed
    prepare need not keep the store locked for a whole lease). A holder that names its
    boot id (``host:pid:boot``) is judged only from the same machine and PID namespace;
    from another one (a container or VM with the same host name) it is not dead: its
    lease runs out instead."""
    parts = str(record.get("holder") or "").split(":")
    if len(parts) not in (2, 3):
        return False
    host, pid = parts[0], parts[1]
    if host != socket.gethostname() or not pid.isdigit():
        return False
    if len(parts) == 3 and parts[2] != (_boot_id() or ""):
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return True
    except OSError:  # alive, owned by someone else
        return False
    return False


def _default_lock(objects: Any, key: str, holder: str) -> Any:
    from .store_lock import StoreLock  # noqa: PLC0415

    return StoreLock(objects, key, holder=holder, lease_s=LOCK_LEASE_S, clock=time.time, dead=holder_dead)


def _lock_holder(lock: Any) -> str:
    try:
        record = lock.current()
    except Exception:  # noqa: BLE001 - only for the message
        return "unknown"
    return str((record or {}).get("holder") or "unknown")[:200]


class _Held:
    """The store lock held for a ``with`` block, renewed every third of its lease."""

    def __init__(self, cfg: Any, objects: Any, lock: Callable[[Any, str, str], Any] | None, what: str) -> None:
        self.key = f"{cfg.ready_key}.lock"
        self.objects = objects
        self.lock = (lock or _default_lock)(objects, self.key, _holder())
        self.what = what
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.lost = threading.Event()  # renew found a later holder: no manifest write from here on

    def check(self) -> None:
        """Before a manifest write: refuse it once the lock went to another holder (it
        writes the manifest now; two writers would interleave their merges)."""
        if self.lost.is_set():
            raise GatewayLockedError(
                f"{self.what}: the store lock {self.key} was taken over by {_lock_holder(self.lock)} while this "
                "run held it (its lease ran out); stopped before writing the readiness manifest again")

    def __enter__(self) -> _Held:
        if not self.lock.acquire():
            raise GatewayLockedError(
                f"{self.what}: the store lock {self.key} is held by {_lock_holder(self.lock)}; "
                "another yeto sandbox prepare/validate is running on this store (wait for it, or for its "
                f"lease of {LOCK_LEASE_S:.0f} s to expire if it died)")
        lease = float(getattr(self.lock, "lease_s", LOCK_LEASE_S) or LOCK_LEASE_S)

        def renew() -> None:
            while not self._stop.wait(max(1.0, lease / 3)):
                try:
                    renewed = self.lock.renew()
                except Exception as error:  # noqa: BLE001 - retried at the next tick
                    logger.warning("sandbox %s: lock renew failed: %r", self.what, error)
                    continue
                if renewed is False:
                    self.lost.set()
                    logger.error("sandbox %s: the store lock %s went to %s; no further manifest write",
                                 self.what, self.key, _lock_holder(self.lock))
                    return

        self._thread = threading.Thread(target=renew, name="yeto-sandbox-lock", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        try:
            self.lock.release()
        except Exception as error:  # noqa: BLE001 - the lease expires on its own
            logger.warning("sandbox %s: lock release failed: %r", self.what, error)


# ------------------------------------------------------------------- prepare


def _catalog(cfg: Any, catalog: str | Path | Sequence[CatalogEntry] | None,
             load: Callable[[Path], list[CatalogEntry]] | None) -> list[CatalogEntry] | None:
    if catalog is not None and not isinstance(catalog, (str, Path)):
        return list(catalog)
    path = catalog if catalog is not None else getattr(cfg, "catalog", None)
    if path is None:
        return None
    if load is None:
        from .catalog import load_catalog as load  # noqa: PLC0415
    return list(load(Path(path).expanduser()))


def image_digests(task_dir: Path) -> dict[str, str]:
    """task.toml's ``image_digest`` pins, by need key (``environment/main``, ``tests/main``)."""
    try:
        doc = tomllib.loads((task_dir / "task.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    out = {}
    for key, table in (("environment/main", doc.get("environment")),
                       ("tests/main", (doc.get("verifier") or {}).get("environment"))):
        digest = table.get("image_digest") if isinstance(table, Mapping) else None
        if isinstance(digest, str) and digest.startswith("sha256:"):
            out[key] = digest
    return out


UNDECLARED_ARTIFACTS_ITEM = "A12"
ALLOWED_NOTE = " (allowed by --allow-undeclared-artifacts)"


def _relax_artifacts(findings: Iterable[Finding]) -> list[Finding]:
    """A12 errors as warnings (``prepare --allow-undeclared-artifacts``)."""
    return [Finding(f.item, "warning", f.message + ALLOWED_NOTE, f.fix)
            if f.item == UNDECLARED_ARTIFACTS_ITEM and f.level == "error" else f for f in findings]


def _skip_reason(old: Mapping[str, Any], commit: str, *, recheck: bool, allow_undeclared: bool) -> str | None:
    """Why ``prepare`` leaves a task alone at catalog ``commit`` (None: it is prepared again).

    ``prepared``: published without error at this commit -- unless an A12 warning an
    earlier yeto recorded (it took A12 as one) would now stop it and its validate could
    not reach a verdict (``passed`` null, e.g. a healthcheck that never passes): such a
    task is checked again and ends unqualified instead of being validated again and
    again. ``unqualified``: its definition error at this commit stands (the task files
    cannot have changed), unless ``recheck`` or, for an A12 error, ``allow_undeclared``, or
    it is a failed build an earlier yeto recorded as ``B2``/``B3`` that is the gateway's
    failure by today's rules (:func:`.agentenv_publish.build_infra_error`)."""
    if old.get("commit") != commit or recheck:
        return None
    error = old.get("error")
    if error:
        if allow_undeclared and item_of(error) == UNDECLARED_ARTIFACTS_ITEM:
            return None
        if _build_infra_error(error):  # a gateway failure an earlier yeto took as the task's
            return None
        return "unqualified"
    if not old.get("prepared") or old.get("infra_error"):
        return None
    verdict = old.get("validation")
    if (not allow_undeclared and isinstance(verdict, Mapping) and verdict.get("passed") is None
            and any(earlier_a12_warning(w) for w in old.get("warnings") or [])):
        return None
    return "prepared"


def _build_infra_error(error: Any) -> bool:
    from .agentenv_publish import build_infra_error  # noqa: PLC0415

    return build_infra_error(error)


def earlier_a12_warning(text: Any) -> bool:
    """A recorded A12 warning that an earlier yeto wrote (not one ``--allow-undeclared-artifacts`` let pass)."""
    return item_of(text) == UNDECLARED_ARTIFACTS_ITEM and ALLOWED_NOTE not in str(text)


#: where ``prepare`` fetches a task to check it while the gateway disk is low (under its work root)
DISK_PRECHECK_DIR = ".disk-precheck"


class _DiskLow(Exception):
    """Internal: a task checked while the gateway disk is low passed its static checks."""


def _blocking(findings: Iterable[Finding]) -> Finding | None:
    return next((f for f in findings if f.level == "error"), None)


def _raise_blocking(findings: Iterable[Finding]) -> None:
    bad = _blocking(findings)
    if bad is not None:
        raise TaskDefinitionError(bad.item, bad.message + (f" (fix: {bad.fix})" if bad.fix else ""))


def _mark(staged: Path, task_id: str, host_key: str, digest: Any, commit: Any = None,
          image_configs: Mapping[str, Any] | None = None) -> None:
    """The staged copy's marker: the images it runs and the task commit it holds
    (:data:`.agentenv_types.STAGED_MARKER`; the sampler's gate compares both), and what
    is known of each image's config by its ``aenv/...`` name
    (:data:`.agentenv_types.IMAGE_CONFIGS_KEY`; the provider starts an ENTRYPOINT from it)."""
    marker: dict[str, Any] = {"task_id": task_id, "host": host_key, "digest": digest, "commit": commit}
    if image_configs:
        marker[IMAGE_CONFIGS_KEY] = dict(image_configs)
    (staged / STAGED_MARKER).write_text(json.dumps(marker, sort_keys=True))


def _marker_commit_missing(staged: Path) -> bool:
    """The staged copy's marker is absent or was written before markers kept the commit."""
    try:
        marker = json.loads((staged / STAGED_MARKER).read_text())
    except (OSError, ValueError):
        return True
    return not isinstance(marker, dict) or "commit" not in marker


_STEP_ORDER = ("fetch_s", "publish_s", "unpack_s", "unpack_wait_s", "import_s", "import_wait_s",
               "build_s", "build_wait_s")


def steps_brief(took: Mapping[str, float]) -> str:
    """``" [fetch 9.3 s, publish 46.1 s, unpack 31.0 s, unpack wait 20.4 s]"`` for a task's
    progress line: each ``<step>_s`` of :func:`prepare_gateway`'s ``timings`` as
    ``<step> <seconds> s``, the task's own steps first and the publisher's after. ``fetch``
    and ``publish`` are always shown; a step under 0.05 s is left out (a task with no
    archive does no unpacking at all). Empty when nothing was measured."""
    keys = [k for k in _STEP_ORDER if k in took] + [k for k in sorted(took) if k not in _STEP_ORDER]
    parts = [f"{k[:-2].replace('_', ' ') if k.endswith('_s') else k} {took[k]:.1f} s" for k in keys
             if k in ("fetch_s", "publish_s") or took[k] >= 0.05]
    return f" [{', '.join(parts)}]" if parts else ""


def prepare_gateway(cfg: Any, gateway: Any, objects: Any, *, stage_root: str | Path,
                    only: Sequence[str] | None = None, catalog: str | Path | Sequence[CatalogEntry] | None = None,
                    cache_root: str | Path | None = None, work_root: str | Path | None = None,
                    check: Callable[..., list[Finding]] | None = None,
                    fetch: Callable[..., Path] | None = None,
                    discover: Callable[[Path], tuple[list[Any], list[Finding]]] | None = None,
                    publisher: Any = None, rewrite: Callable[[Path, Mapping[str, Any]], None] | None = None,
                    load: Callable[[Path], list[CatalogEntry]] | None = None,
                    entry: Callable[[TaskWarmup], dict[str, Any]] | None = None,
                    merge: Callable[..., None] | None = None,
                    lock: Callable[[Any, str, str], Any] | None = None,
                    disk: Callable[[Any], Any] | None = None, progress: Callable[[str], None] | None = None,
                    progress_every_s: float | None = None, recheck: bool = False,
                    allow_undeclared_artifacts: bool = False) -> dict[str, Any]:
    """Prepare the catalog's tasks on ``gateway`` (module doc). Returns the summary;
    ``timings`` holds the seconds each task it did not skip spent per step
    (:func:`steps_brief`, also on its progress line); ``skipped_unqualified`` lists the
    tasks left alone because they are recorded unqualified at their catalog commit
    (``task_id``, ``item``, ``error``; also counted in ``skipped``); ``recheck`` fetches
    and checks them again (a newer yeto may judge them otherwise).
    ``allow_undeclared_artifacts`` takes A12 as a warning;
    ``disk`` reads the gateway's free space (:func:`.agentenv_disk.read_gateway_disk`).
    ``progress`` (default: the log) gets a line as each task starts and ends (its time,
    ``[k/n]`` of the catalog's tasks, skipped ones counted) and, every ``progress_every_s``
    (default :data:`VALIDATE_PROGRESS_EVERY_S`), the tasks still running. With the real
    publisher (no ``publisher``) and neither a key nor any stored aenv login
    (:func:`.agentenv_disk.prepare_key_check`), :class:`GatewayKeyMissing` is raised first."""
    from .agentenv_disk import DiskGuard, prepare_key_check  # noqa: PLC0415

    entries = _catalog(cfg, catalog, load)
    if entries is None:
        raise EnvsError("no task catalog: set agentic.envs.catalog or pass --catalog")
    if publisher is None:  # the real aenv CLI: without any key every build would only be infra
        key_error, key_warning = prepare_key_check(gateway)
        if key_error:
            raise GatewayKeyMissing(key_error)
        if key_warning:
            (progress or (lambda line: logger.warning("%s", line)))(f"WARNING {key_warning}")
    if only:
        wanted = set(only)
        entries = [e for e in entries if e.task_id in wanted]
    if check is None:
        from .agentenv_standard import check_task as check  # noqa: PLC0415
    if fetch is None:
        from .catalog import fetch_task as fetch  # noqa: PLC0415
    if discover is None:
        from .agentenv_images import discover  # noqa: PLC0415
    if rewrite is None:
        from .agentenv_stage import rewrite_stage as rewrite  # noqa: PLC0415
    entry = entry or ready_mod.warmup_entry
    merge = merge or ready_mod.merge_task
    stage = Path(stage_root).expanduser()
    cache = Path(cache_root).expanduser() if cache_root else stage.parent / "catalog-cache"
    work = Path(work_root).expanduser() if work_root else stage.parent / "work"
    host_key = gateway_host_key(gateway.name)
    with _Held(cfg, objects, lock, "prepare") as held:
        if publisher is None:
            from .agentenv_publish import Publisher  # noqa: PLC0415

            # archive_parallel (default 1) caps the unpacking of image archives, which is
            # this machine's CPU and disk IO, not the gateway's (:mod:`.envs`).
            publisher = Publisher(gateway, archive_parallel=int(getattr(gateway, "archive_parallel", 1) or 1))
        if gateway.staging_registry:
            logger.warning("gateway %s: staging_registry is no longer used; image archives are imported "
                           "from this machine", gateway.name)
        previous = ready_mod.read_manifest(objects, cfg.ready_key)
        write_lock = threading.Lock()  # merge is read-modify-write: one task at a time
        out: dict[str, Any] = {"gateway": gateway.name, "host": host_key, "total": len(entries), "prepared": [],
                               "skipped": [], "skipped_unqualified": [], "unqualified": [], "infra": [],
                               "disk_low": [], "timings": {}}
        guard = DiskGuard(gateway, read=disk)
        say = progress or (lambda line: logger.info("%s", line))
        running: dict[str, float] = {}  # task -> monotonic start, for the progress lines
        done_n = [0]
        every_s = VALIDATE_PROGRESS_EVERY_S if progress_every_s is None else float(progress_every_s)

        def ended(tid: str) -> str:
            """``[k/n]`` once ``tid`` is done (write_lock held)."""
            running.pop(tid, None)
            done_n[0] += 1
            return f"[{done_n[0]}/{len(entries)}]"

        def one(e: CatalogEntry) -> None:
            old = _host_entry(previous, host_key, e.task_id)
            skip = _skip_reason(old, e.commit, recheck=recheck, allow_undeclared=allow_undeclared_artifacts)
            if skip == "unqualified":  # the same task files: the same verdict; nothing fetched or published
                with write_lock:
                    out["skipped"].append(e.task_id)
                    out["skipped_unqualified"].append({"task_id": e.task_id, "item": item_of(old["error"]),
                                                       "error": old["error"]})
                    ended(e.task_id)
                return
            if skip == "prepared":
                staged = Path(str(old.get("staged") or stage / e.task_id))
                if staged.is_dir() and _marker_commit_missing(staged):  # staged before markers (or commits)
                    _mark(staged, e.task_id, host_key, old.get("digest"), e.commit,
                          ready_mod.marker_image_configs(old))
                with write_lock:
                    out["skipped"].append(e.task_id)
                    ended(e.task_id)  # counted, not printed: a rerun of a prepared catalog stays quiet
                return
            # Gateway disk below min_free_gb: the task is still fetched and checked (only this
            # machine's catalog cache and a scratch copy are used), so one its static checks make
            # unqualified is recorded as such (and listed by ``problems``); nothing is discovered,
            # built or published, and a task that passes them is not started: its staged copy and
            # its entry stay as they were.
            room = guard.allow(e.task_id, record=False)
            started = time.monotonic()
            with write_lock:
                running[e.task_id] = started
            say(f"sandbox prepare {host_key}/{e.task_id}: "
                + ("started" if room else "checking only (gateway disk below min_free_gb)"))
            w = TaskWarmup(task_id=e.task_id)
            took: dict[str, float] = {}

            def timed(step: str, call: Callable[[], Any]) -> Any:
                """``call()``, charging its seconds to ``step`` of this task (raise or not)."""
                at = time.monotonic()
                try:
                    return call()
                finally:
                    took[step] = took.get(step, 0.0) + time.monotonic() - at

            try:
                w.staged = Path(timed("fetch_s", lambda: fetch(
                    e, stage if room else work / DISK_PRECHECK_DIR, cache_root=cache)))
                w.findings = list(check(w.staged))
                if allow_undeclared_artifacts:
                    w.findings = _relax_artifacts(w.findings)
                _raise_blocking(w.findings)  # an unqualified task goes no further: nothing is built or published
                if not room:
                    raise _DiskLow(e.task_id)
                w.needs, found = discover(w.staged)
                # discovery re-notices what the check already warned about (e.g. a stray compose file)
                warned = {f.item for f in w.findings if f.level == "warning"}
                w.findings += [f for f in found if f.level != "warning" or f.item not in warned]
                _raise_blocking(found)
                workdir = work / e.task_id
                workdir.mkdir(parents=True, exist_ok=True)
                w.published = dict(timed("publish_s", lambda: publisher.publish(
                    e.task_id, w.staged, list(w.needs), workdir, expected_digests=image_digests(w.staged))))
                rewrite(w.staged, w.published)
            except _DiskLow:
                pass
            except TaskDefinitionError as exc:
                w.error = str(exc)[:2000]
            except WarmupInfraError as exc:
                w.infra_error = f"{exc}"[:2000]
            except Exception as exc:  # noqa: BLE001 - one task's failure is recorded, the rest go on
                w.infra_error = f"{type(exc).__name__}: {exc}"[:2000]
            steps = getattr(publisher, "took", None)
            if callable(steps):  # the real Publisher: where its publish went, and what it queued for
                took.update(steps(e.task_id))
            took = {k: round(v, 1) for k, v in took.items()}
            if not room:
                if w.staged is not None:  # the scratch copy: the staged one was not touched
                    shutil.rmtree(w.staged, ignore_errors=True)
                    w.staged = None
                if not w.error:  # passed its checks (or could not be checked): not started, entry as it was
                    guard.not_started_task(e.task_id)
                    with write_lock:
                        out["disk_low"].append(e.task_id)
                        out["timings"][e.task_id] = took
                        k = ended(e.task_id)
                    say(f"sandbox prepare {host_key}/{e.task_id}: not started (gateway disk below min_free_gb"
                        + (f"; the check could not run: {w.infra_error}"[:200] if w.infra_error
                           else "; its static checks passed") + f") {k}")
                    return
            fields = dict(entry(w))
            fields.setdefault("prepared", w.ok)
            fields["commit"] = e.commit
            fields["staged"] = str(w.staged) if w.staged is not None else None
            if old.get("digest") != fields.get("digest") or old.get("commit") != e.commit:
                fields["validation"] = None  # new images, or new task files on the same images: check again
            elif ready_mod.image_entrypoints(old) != ready_mod.image_entrypoints(fields):
                # The same images, but another ENTRYPOINT is started (an entry an earlier
                # yeto prepared records none): what runs changed, so check again.
                fields["validation"] = None
            if w.error or w.infra_error:
                logger.warning("sandbox prepare %s/%s: %s", host_key, e.task_id, w.error or w.infra_error)
            if w.ok and w.staged is not None:
                _mark(w.staged, e.task_id, host_key, fields.get("digest"), e.commit,
                      ready_mod.marker_image_configs(fields))
            with write_lock:
                held.check()
                merge(objects, cfg.ready_key, cfg.run, host_key, e.task_id, fields)
                if w.error:
                    out["unqualified"].append({"task_id": e.task_id, "error": w.error})
                elif w.infra_error:
                    out["infra"].append({"task_id": e.task_id, "error": w.infra_error})
                else:
                    out["prepared"].append(e.task_id)
                out["timings"][e.task_id] = took
                k = ended(e.task_id)
            verdict = "unqualified" if w.error else "infra" if w.infra_error else "prepared"
            images = len(w.published or {})
            say(f"sandbox prepare {host_key}/{e.task_id}: {verdict} in {time.monotonic() - started:.0f} s"
                + (f" ({images} image{'s' if images != 1 else ''})" if w.ok else "")
                + steps_brief(took) + f" {k}"
                + (f" {w.error or w.infra_error}"[:300] if not w.ok else ""))

        def report_running() -> None:
            with write_lock:
                now, rows = time.monotonic(), sorted(running.items(), key=lambda kv: kv[1])
                n = done_n[0]
            if rows:
                say(f"sandbox prepare {host_key}: {n}/{len(entries)} done; running: "
                    + ", ".join(f"{t} {(now - t0) / 60:.0f} min" for t, t0 in rows[:10])
                    + (" ..." if len(rows) > 10 else ""))

        with ThreadPoolExecutor(max_workers=max(1, int(getattr(gateway, "import_parallel", 4) or 1))) as pool:
            futures = [pool.submit(one, e) for e in entries]
            next_report = time.monotonic() + every_s
            for future in futures:
                while True:
                    try:
                        future.result(timeout=max(0.05, min(0.5, every_s)))
                        break
                    except FuturesTimeout:
                        if time.monotonic() >= next_report:
                            next_report = time.monotonic() + every_s
                            report_running()
        if guard.enabled:
            previous_stop = (((previous or {}).get("hosts") or {}).get(host_key) or {}).get("disk_stop")
            record = guard.manifest_record()
            if record is not None or previous_stop is not None:
                held.check()
                ready_mod.merge_host(objects, cfg.ready_key, cfg.run, host_key, {"disk_stop": record})
    for k in ("prepared", "skipped", "disk_low"):
        out[k].sort()
    for k in ("unqualified", "infra", "skipped_unqualified"):
        out[k].sort(key=lambda r: r["task_id"])
    out["disk"] = guard.report()
    out["ok"] = not out["unqualified"] and not out["infra"] and not out["disk_low"] and not guard.stopped.is_set()
    return out


# ------------------------------------------------------------------ validate


_env_lock = threading.Lock()


def gateway_environ(gateway: Any, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The AgentENV client's environment variables for ``gateway`` (:mod:`agentenv_client`
    reads ``AGENTENV_API_URL`` / ``AGENTENV_SANDBOX_URL`` / ``AGENTENV_API_KEY``)."""
    env = os.environ if environ is None else environ
    out = {"AGENTENV_API_URL": str(gateway.api_url)}
    if getattr(gateway, "sandbox_url", None):
        out["AGENTENV_SANDBOX_URL"] = str(gateway.sandbox_url)
    from .agentenv_disk import gateway_key  # noqa: PLC0415

    key = gateway_key(gateway, env)  # its api_key_env, else the aenv login stored for its api_url
    if key:
        out["AGENTENV_API_KEY"] = key
    return out


def agentenv_trial(task_dir: str | Path, gateway: Any, trials_dir: str | Path, agent: str, *,
                   harness: Callable[[Any], Any] | None = None) -> tuple[float | None, str | None, bool]:
    """One oracle / nop trial of the staged task ``task_dir`` through the ``agentenv``
    provider on ``gateway``; no model endpoint. ``(reward, error, definition_error)``:
    a task definition error (bad compose project, unresolvable image, refused mount)
    is ``(None, reason, True)``, any other failure ``(None, reason, False)``."""
    from yeto.rl.agentic import AgentTask  # noqa: PLC0415
    from yeto.rl.harness.harbor import HarborHarness, HarborSettings, build_trial_config  # noqa: PLC0415
    from yeto.rl.harness.harbor.capacity import SandboxLimits  # noqa: PLC0415

    task_dir = Path(task_dir).expanduser()
    env = gateway_environ(gateway)
    if "AGENTENV_API_KEY" not in env:  # validate_gateway checks this before any task
        from .agentenv_disk import missing_key_message  # noqa: PLC0415

        return None, missing_key_message(gateway), False
    with _env_lock:  # the provider's process client reads the gateway from the environment
        os.environ.update(env)
    settings = HarborSettings(tasks_dir=task_dir.parent, trials_dir=Path(trials_dir).expanduser())
    if harness is None:
        def harness(s: Any) -> Any:
            return HarborHarness(lambda t, ep: build_trial_config(t, ep, s), limits=SandboxLimits({"agentenv": 1}))
    item = AgentTask.from_mapping({"task_id": task_dir.name, "agent": agent, "provider": "agentenv",
                                   "model_name": "none", "wall_clock_s": 3600.0})
    try:
        verdict = asyncio.run(_cancellable(harness(settings).run(item, endpoint=NO_MODEL_ENDPOINT)))
    except Exception as exc:  # noqa: BLE001 - classified below
        name = type(exc).__name__
        return None, f"{name}: {str(exc)[-500:]}", name in DEFINITION_EXCEPTIONS
    if verdict.rewards is None:
        name = verdict.exception_type
        return None, f"{name}: {str(verdict.exception_message or '')[-500:]}", name in DEFINITION_EXCEPTIONS
    values = list(verdict.rewards.values())
    return float(verdict.rewards.get("reward", values[0] if values else 0.0)), None, False


# validate's bound on one task (its oracle and nop trials together); a trial still running
# then is cancelled (its microVM deleted by the trial, else by the owner release) and the task
# recorded as infra. 600 s: on the 12-07 gateway run (256 tasks) a sound task's oracle took
# 49 s at the median, 126 s at p90 and 209 s at most, its nop 34 s at the median, so about
# three times the longest oracle leaves room for both trials and a slower gateway, while a
# stuck task (rembg: an oracle of 1816 s) holds a validate slot for 10 minutes, not 30.
# A task whose own healthcheck may take longer (:func:`healthcheck_budget_s`) gets that much
# plus :data:`HEALTHCHECK_MARGIN_S`, so a healthcheck that never passes is seen as one
# (judged at once, :func:`definite_trial_failure`) instead of as a timeout retried forever.
# An explicit ``task_timeout_s`` (``--task-timeout-s``) is the limit for every task as given.
DEFAULT_VALIDATE_TASK_TIMEOUT_S = 600.0
HEALTHCHECK_MARGIN_S = 300.0
#: after a validate run, how long its timed-out (cancelled) trials may take to unwind
TIMED_OUT_UNWIND_S = 60.0
TASK_TIMEOUT_REASON = "task_timeout"
#: while validate runs, the tasks still running (and for how long) are reported this often
VALIDATE_PROGRESS_EVERY_S = 300.0
#: the exception Harbor raises when a task's ``[environment.healthcheck]`` never passed
HEALTHCHECK_ERROR = "HealthcheckError"
VALIDATE_SHARD_PREFIX = "validate-"  # the owner shard of validate's microVMs: validate-<gateway>


class _Stopped(BaseException):
    """A validate trial not started: the run was interrupted (internal; a BaseException so
    ``ops.judge`` does not record it as an infra verdict)."""


class ValidateInterrupted(BaseException):
    """SIGTERM / SIGINT reached ``validate``: its microVMs were released, nothing more runs."""

    def __init__(self, signum: int, released: Any = None) -> None:
        super().__init__(f"validate interrupted by signal {signum}")
        self.signum, self.released = int(signum), released


def validate_owner(cfg: Any, gateway: Any) -> tuple[str, str, str]:
    """``(run, shard, incarnation)`` the microVMs of one validate run carry
    (:mod:`yeto.rl.harness.harbor.agentenv_labels`: ``yeto_run`` / ``yeto_shard`` /
    ``yeto_inc``): the envs run, ``validate-<gateway>``, and an id of this process.
    No sampler shard is named ``validate-*``, so no sampler sweep takes them."""
    import uuid  # noqa: PLC0415

    return (str(cfg.run), f"{VALIDATE_SHARD_PREFIX}{gateway.name}", f"v{os.getpid()}-{uuid.uuid4().hex[:8]}")


def release_validate_sandboxes(gateway: Any, run: str, shard: str, inc: str) -> Any:
    """Delete the microVMs of one validate run (by its owner labels, every row checked
    again: :func:`~yeto.rl.harness.harbor.agentenv_labels.release_incarnations`);
    ``(deleted ids, found)`` or None when the gateway could not list."""
    from yeto.rl.harness.harbor.agentenv_client import process_client  # noqa: PLC0415
    from yeto.rl.harness.harbor.agentenv_labels import release_incarnations  # noqa: PLC0415

    with _env_lock:
        os.environ.update(gateway_environ(gateway))
    try:
        return release_incarnations(process_client(), run, shard, [inc])
    except Exception as error:  # noqa: BLE001 - their TTL is the backstop
        logger.warning("sandbox validate: release of %s/%s/%s failed: %r", run, shard, inc, error)
        return None


def deterministic_healthcheck(errors: Mapping[str, str | None]) -> str | None:
    """The healthcheck failure the oracle and the nop trial of one task both hit, the
    same way (``HealthcheckError`` with the same message), or None. Each trial is a
    fresh microVM from the same images: a healthcheck that fails identically twice is
    the task's (its check waits for something its services never provide), not the
    infrastructure's."""
    seen = [" ".join(str(errors.get(agent) or "").split()) for agent in ("oracle", "nop")]
    if all(e.startswith(f"{HEALTHCHECK_ERROR}:") for e in seen) and seen[0] == seen[1]:
        return seen[0]
    return None


#: Harbor's words for a healthcheck that ran out of retries (``environments/base.py``)
_HEALTHCHECK_RAN_OUT_RE = re.compile(r"^HealthcheckError: Healthcheck failed after \d+ consecutive retries")


def definite_trial_failure(error: str | None) -> str | None:
    """Why the failure ``error`` of one trial (the oracle's) is the task's for certain, so
    the nop trial -- a fresh microVM of the same images, set up the same way -- would only
    fail the same way and is not run; None when it may be the infrastructure's.

    * a healthcheck that ran all its retries and never passed (the services never
      provide what the task's ``[environment.healthcheck]`` waits for: 907 spent ~11
      minutes on it in each trial);
    * a compose build whose failure is the task's by the rules of ``prepare``
      (:func:`.agentenv_publish.classify`: a Dockerfile step that exited non-zero, a
      missing FROM image, ...; a gateway or network failure is not).
    """
    text = " ".join(str(error or "").split())
    if _HEALTHCHECK_RAN_OUT_RE.match(text):
        return (f"the oracle trial's healthcheck never passed (a task problem, not retried; the nop trial "
                f"was not run): {text}. Hint: the task's [environment.healthcheck] waits for something its "
                f"services never provide (e.g. a route or file the probe expects); fix the task")
    if "`aenv compose build` failed" in text:
        from .agentenv_publish import classify  # noqa: PLC0415

        if isinstance(classify(text, "C1"), TaskDefinitionError):
            return (f"the oracle trial's compose build failed in the task's own definition (not retried; the "
                    f"nop trial was not run): {text}")
    return None


def healthcheck_budget_s(task_dir: str | Path) -> float:
    """How long the healthchecks the staged task declares (``[environment.healthcheck]``,
    and its separate verifier's) may run before Harbor gives up: start period plus each
    retry's interval and about a second for the probe, with Harbor's defaults (interval
    5 s, start period 0, 3 retries); 0 when there is none or task.toml is unreadable."""
    try:
        doc = tomllib.loads((Path(task_dir) / "task.toml").read_text())
    except (OSError, ValueError):
        return 0.0
    total = 0.0
    envs = [doc.get("environment"), (doc.get("verifier") or {}).get("environment")]
    for env in envs:
        hc = env.get("healthcheck") if isinstance(env, Mapping) else None
        if not isinstance(hc, Mapping):
            continue
        try:
            start = float(hc.get("start_period_sec", 0.0) or 0.0)
            interval = float(hc.get("interval_sec", 5.0) or 0.0)
            retries = int(hc.get("retries", 3) or 0)
        except (TypeError, ValueError):
            continue
        total += max(0.0, start) + max(0, retries) * (max(0.0, interval) + 1.0)
    return total


def task_limit_s(task_dir: str | Path, task_timeout_s: float | None) -> float:
    """The limit of one task's trials: ``task_timeout_s`` when given, else the default
    (:data:`DEFAULT_VALIDATE_TASK_TIMEOUT_S`) or the task's healthcheck budget plus
    :data:`HEALTHCHECK_MARGIN_S`, whichever is longer."""
    if task_timeout_s is not None:
        return float(task_timeout_s)
    budget = healthcheck_budget_s(task_dir)
    return max(DEFAULT_VALIDATE_TASK_TIMEOUT_S, budget + HEALTHCHECK_MARGIN_S if budget else 0.0)


# The event loop and task of each running ``agentenv_trial`` (by thread), so validate can
# cancel a trial past its limit while the interpreter still runs: the trial's own teardown
# deletes its microVM then, instead of in the interpreter's shutdown (where it could only
# print ``cannot schedule new futures after interpreter shutdown`` and a "delete failed").
_TRIALS: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = {}
_TRIALS_LOCK = threading.Lock()


async def _cancellable(coro: Any) -> Any:
    task = asyncio.current_task()
    ident = threading.get_ident()
    if task is not None:
        with _TRIALS_LOCK:
            _TRIALS[ident] = (asyncio.get_running_loop(), task)
    try:
        return await coro
    finally:
        with _TRIALS_LOCK:
            _TRIALS.pop(ident, None)


def _cancel_trial(thread: threading.Thread) -> bool:
    """Cancel the trial running in ``thread`` (False: none registered, or its loop closed)."""
    with _TRIALS_LOCK:
        got = _TRIALS.get(thread.ident or -1)
    if got is None:
        return False
    loop, task = got
    try:
        loop.call_soon_threadsafe(task.cancel)
    except RuntimeError:  # the loop closed meanwhile: the trial ended on its own
        return False
    return True


def _bounded(call: Callable[[], Any], timeout_s: float, agent: str, limit_s: float = 0.0,
             abandoned: list[threading.Thread] | None = None) -> Any:
    """``call()`` (one trial) in a daemon thread, at most ``timeout_s``; past it the
    trial is cancelled (:func:`_cancel_trial`: its teardown deletes its microVM; the
    owner release is the backstop), its thread (when it could be cancelled) put on
    ``abandoned`` for the caller to wait for before it returns, and the result is an infra failure with reason
    :data:`TASK_TIMEOUT_REASON`."""
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - judged by the caller like a raising trial
            box["error"] = exc

    worker = threading.Thread(target=run, name=f"validate-{agent}", daemon=True)
    worker.start()
    worker.join(max(0.0, timeout_s))
    if worker.is_alive():
        if _cancel_trial(worker) and abandoned is not None:  # one not cancelled would not unwind anyway
            abandoned.append(worker)
        return (None, f"{TASK_TIMEOUT_REASON}: the {agent} trial was still running when validate's per-task "
                      f"limit ran out (--task-timeout-s {limit_s:g} s)", False)
    if "error" in box:
        raise box["error"]
    return box["value"]


def _join_abandoned(threads: Sequence[threading.Thread], within_s: float) -> int:
    """Wait (``within_s`` in all) for the threads of cancelled trials; the number still alive."""
    end = time.monotonic() + max(0.0, within_s)
    for thread in threads:
        thread.join(max(0.0, end - time.monotonic()))
    return sum(1 for thread in threads if thread.is_alive())


def validate_gateway(cfg: Any, gateway: Any, objects: Any, *, trials_dir: str | Path = "/tmp/yeto_sandbox_trials",
                     trial: AgentenvTrialFn | None = None, only: Sequence[str] | None = None, force: bool = False,
                     merge: Callable[..., None] | None = None,
                     lock: Callable[[Any, str, str], Any] | None = None,
                     catalog: str | Path | Sequence[CatalogEntry] | None = None,
                     load: Callable[[Path], list[CatalogEntry]] | None = None, all_manifest: bool = False,
                     task_timeout_s: float | None = None,
                     release: Callable[[str, str, str], Any] | None = None,
                     handle_signals: bool = True, progress: Callable[[str], None] | None = None,
                     progress_every_s: float = VALIDATE_PROGRESS_EVERY_S) -> dict[str, Any]:
    """Oracle / nop of every task prepared on ``gateway`` and not validated at its current
    digest and commit (all prepared tasks with ``force``); each verdict is written back as
    it lands. A task skipped because its verdict is current keeps that verdict: it is
    logged with it (passed or failed, and the failure's item code) and listed in
    ``skipped_cached`` (``task_id``, ``passed``, ``reason``, ``item``), so a task still
    unqualified is never skipped silently.

    Scope (``scope`` in the report): ``only`` (``--task``) names the tasks; else the
    tasks of the catalog (``catalog``, else ``agentic.envs.catalog``), the manifest's
    other tasks counted in ``scope.outside_catalog`` and not checked; ``all_manifest``
    (``--all-manifest``), or no catalog at all, checks every task of the manifest.

    Each task gets ``task_timeout_s`` for its trials together (None: :func:`task_limit_s`,
    600 s or longer for a task whose healthcheck may take longer): past it the trial is
    cancelled, the task is infra (``passed`` None, reason ``infra: task_timeout: ...``,
    ``timed_out``) and the rest go on; the run waits up to :data:`TIMED_OUT_UNWIND_S`
    for the cancelled trials to unwind before it returns. An oracle trial that fails
    for certain in the task's own definition (:func:`definite_trial_failure`: a
    healthcheck that ran out of retries, a compose build the task breaks) makes the
    task unqualified (``[C1]``) at once, without a nop trial; a task whose oracle and
    nop trials both fail the same healthcheck (:func:`deterministic_healthcheck`) is
    unqualified too, not infra: running it again would only fail again. Each result carries ``elapsed_s`` (the task) and
    ``trial_s`` (each trial); ``progress`` (default: the log) gets a line as each task
    starts and ends and, every ``progress_every_s``, the tasks still running.
    Every microVM carries this run's owner labels (:func:`validate_owner`);
    the run releases them when it ends, and on SIGTERM / SIGINT (``handle_signals``, main
    thread only) releases them at once and raises :class:`ValidateInterrupted`.
    With the real provider (no ``trial``) and no key for the gateway
    (:func:`.agentenv_disk.gateway_key`), :class:`GatewayKeyMissing` is raised before
    anything is read or written."""
    from yeto.rl.harness.harbor import agentenv_labels as labels  # noqa: PLC0415

    from .ops import judge  # noqa: PLC0415

    if trial is None:  # the real provider: without a key every task would only be recorded infra
        from .agentenv_disk import gateway_key, missing_key_message  # noqa: PLC0415

        if not gateway_key(gateway):
            raise GatewayKeyMissing(missing_key_message(gateway))
    trial = trial or agentenv_trial
    merge = merge or ready_mod.merge_task
    host_key = gateway_host_key(gateway.name)
    wanted = set(only) if only else None
    entries = None if wanted is not None or all_manifest else _catalog(cfg, catalog, load)
    in_catalog = None if entries is None else {e.task_id for e in entries}
    scope: dict[str, Any] = {"kind": "task" if wanted is not None else
                             "manifest" if in_catalog is None else "catalog",
                             "all_manifest": bool(all_manifest), "outside_catalog": []}
    run, shard, inc = validate_owner(cfg, gateway)
    if release is None:  # only the real provider creates microVMs (an injected trial creates none)
        release = ((lambda r, sh, i: release_validate_sandboxes(gateway, r, sh, i)) if trial is agentenv_trial
                   else (lambda r, sh, i: None))
    owner_env = {labels.RUN_LABEL_ENV: run, labels.SHARD_ENV: shard, labels.INCARNATION_ENV: inc}
    with _Held(cfg, objects, lock, "validate") as held:
        doc = ready_mod.read_manifest(objects, cfg.ready_key) or ready_mod.empty(cfg.run)
        jobs: list[tuple[str, dict[str, Any]]] = []
        cached: list[dict[str, Any]] = []
        for tid in sorted(doc.get("tasks") or {}):
            e = _host_entry(doc, host_key, tid)
            if not e or (wanted is not None and tid not in wanted):
                continue
            if in_catalog is not None and tid not in in_catalog:
                scope["outside_catalog"].append(tid)
                continue
            if not e.get("prepared") or e.get("error") or e.get("infra_error") or not e.get("staged"):
                continue
            v = e.get("validation") or {}
            if (not force and v.get("passed") in (True, False) and v.get("digest") == e.get("digest")
                    and v.get("commit") == e.get("commit")):  # judged these images and this commit
                kept = {"task_id": tid, "passed": v.get("passed"), "reason": v.get("reason"),
                        "item": item_of(v.get("reason"))}
                cached.append(kept)
                logger.warning("sandbox validate %s/%s: skipped, verdict current for this digest and commit "
                               "(--force checks again): passed=%s%s", host_key, tid, kept["passed"],
                               "" if kept["passed"] else f" [{kept['item'] or 'other'}] {kept['reason'] or ''}")
                continue
            jobs.append((tid, e))
        if scope["outside_catalog"]:
            logger.warning("sandbox validate %s: %d manifest task(s) outside the catalog not checked "
                           "(--all-manifest checks them): %s", host_key, len(scope["outside_catalog"]),
                           " ".join(scope["outside_catalog"][:20]))
        scope["tasks"] = len(jobs) + len(cached)
        write_lock = threading.Lock()
        results: list[dict[str, Any]] = []

        stopped = threading.Event()  # set on SIGTERM / SIGINT: no trial starts after it
        abandoned: list[threading.Thread] = []  # trials cancelled past their task's limit
        say = progress or (lambda line: logger.info("%s", line))
        running: dict[str, float] = {}  # task -> monotonic start, for the progress lines
        done_n = [0]

        def one(job: tuple[str, dict[str, Any]]) -> None:
            tid, e = job
            staged = Path(str(e["staged"]))
            started = time.monotonic()
            limit_s = task_limit_s(staged, task_timeout_s)
            deadline = started + limit_s
            timed_out: list[str] = []
            definite: list[str] = []
            errors: dict[str, str | None] = {}
            trial_s: dict[str, float] = {}

            def run_agent(agent: str) -> Any:
                if stopped.is_set():  # interrupted between this task's trials: no new microVM
                    raise _Stopped(tid)
                t0 = time.monotonic()
                if timed_out:  # the oracle used the task's whole limit: no nop microVM is started
                    return None, f"{TASK_TIMEOUT_REASON}: no time left for the {agent} trial", False
                try:
                    got = _bounded(lambda: trial(staged, gateway, Path(trials_dir), agent),
                                   deadline - t0, agent, limit_s, abandoned)
                finally:
                    trial_s[agent] = round(time.monotonic() - t0, 1)
                if isinstance(got, tuple) and len(got) > 1:
                    errors[agent] = got[1]
                    if str(got[1] or "").startswith(TASK_TIMEOUT_REASON):
                        timed_out.append(agent)
                    elif agent == "oracle" and got[0] is None and not (len(got) > 2 and got[2]):
                        why = definite_trial_failure(got[1])
                        if why is not None:  # the nop trial would fail the same way: not run
                            definite.append(why)
                            return None, got[1], True
                return got

            with write_lock:
                running[tid] = started
            say(f"sandbox validate {host_key}/{tid}: started")
            try:
                res = judge(run_agent, items=True)
            except _Stopped:
                with write_lock:
                    running.pop(tid, None)
                return
            check = deterministic_healthcheck(errors) if res.get("passed") is None else None
            if definite:
                res.update(passed=False, reason=f"[C1] {definite[0]}"[:1000])
            elif check is not None:
                res.update(passed=False, reason=(
                    f"[C1] the oracle and the nop trial failed the same healthcheck (a task problem, not "
                    f"retried): {check}. Hint: the task's [environment.healthcheck] waits for something its "
                    f"services never provide (e.g. a route or file the probe expects); fix the task")[:1000])
            res["elapsed_s"] = round(time.monotonic() - started, 1)
            res["trial_s"] = dict(trial_s)
            if timed_out:
                res["timed_out"] = True
                logger.warning("sandbox validate %s/%s: the %s trial ran past the per-task limit %g s; recorded as "
                               "infra (checked again by the next validate)", host_key, tid, timed_out[0], limit_s)
            res["digest"] = e.get("digest")
            res["commit"] = e.get("commit")  # the task files it judged (ready.validation_current)
            with write_lock:
                held.check()
                merge(objects, cfg.ready_key, cfg.run, host_key, tid, {"validation": res})
                results.append({"task_id": tid, "host": host_key, **res})
                running.pop(tid, None)
                done_n[0] += 1
                n = done_n[0]
            say(f"sandbox validate {host_key}/{tid}: passed={res.get('passed')} in {res['elapsed_s']:.0f} s "
                f"(oracle {trial_s.get('oracle', 0):.0f} s, nop {trial_s.get('nop', 0):.0f} s) [{n}/{len(jobs)}]"
                + ("" if res.get("passed") else f" {res.get('reason') or ''}"[:300]))

        def report_running() -> None:
            with write_lock:
                now, rows = time.monotonic(), sorted(running.items(), key=lambda kv: kv[1])
                n = done_n[0]
            if rows:
                say(f"sandbox validate {host_key}: {n}/{len(jobs)} done; running: "
                    + ", ".join(f"{t} {(now - t0) / 60:.0f} min" for t, t0 in rows[:10])
                    + (" ..." if len(rows) > 10 else ""))

        previous_env = {k: os.environ.get(k) for k in owner_env}
        handlers: dict[int, Any] = {}

        def interrupted(signum: int, _frame: Any) -> None:
            raise ValidateInterrupted(signum)

        if handle_signals and threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT):
                handlers[signum] = signal.signal(signum, interrupted)
        with _env_lock:  # the provider's sandboxes read their owner from the environment at create
            os.environ.update(owner_env)
        pool = ThreadPoolExecutor(max_workers=max(1, int(getattr(gateway, "validate_parallel", 4) or 1)))
        try:
            futures = [pool.submit(one, job) for job in jobs]
            next_report = time.monotonic() + progress_every_s
            for future in futures:
                while True:
                    try:
                        future.result(timeout=0.5)  # short waits: a signal is handled between them
                        break
                    except FuturesTimeout:
                        if time.monotonic() >= next_report:
                            next_report = time.monotonic() + progress_every_s
                            report_running()
                        continue
        except ValidateInterrupted as stop:
            stopped.set()
            pool.shutdown(wait=False, cancel_futures=True)
            stop.released = release(run, shard, inc)
            logger.error("sandbox validate %s: interrupted by signal %d; released this run's microVMs: %s",
                         host_key, stop.signum, stop.released)
            raise
        else:
            pool.shutdown(wait=True)
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
            with _env_lock:
                for key, value in previous_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
        released = release(run, shard, inc) if jobs else None  # what a timed-out trial left behind
        unwinding = _join_abandoned(abandoned, TIMED_OUT_UNWIND_S)
        if unwinding:
            logger.warning("sandbox validate %s: %d timed-out trial(s) still unwinding after %.0f s; their microVMs "
                           "were released by this run's owner labels", host_key, unwinding, TIMED_OUT_UNWIND_S)
    results.sort(key=lambda r: r["task_id"])
    doc = ready_mod.read_manifest(objects, cfg.ready_key) or ready_mod.empty(cfg.run)
    passed = sorted(tid for tid in doc.get("tasks") or {}
                    if (_host_entry(doc, host_key, tid).get("validation") or {}).get("passed") is True
                    and ready_mod.validation_current(_host_entry(doc, host_key, tid)))
    return {"gateway": gateway.name, "host": host_key, "checked": len(results), "results": results, "passed": passed,
            "skipped_cached": cached, "skipped_cached_failed": sum(1 for c in cached if c["passed"] is not True),
            "scope": scope, "owner": {"run": run, "shard": shard, "inc": inc},
            "timed_out": sorted(r["task_id"] for r in results if r.get("timed_out")),
            "released": None if released is None else {"deleted": list(released[0]), "found": released[1]}
            if isinstance(released, tuple) else released}


# -------------------------------------------------------------------- status


def status_gateway(cfg: Any, gateway: Any, objects: Any, *,
                   catalog: str | Path | Sequence[CatalogEntry] | None = None,
                   load: Callable[[Path], list[CatalogEntry]] | None = None,
                   ready: Callable[..., bool] | None = None) -> dict[str, Any]:
    """Ready / unqualified (by item id) / undetermined / unprocessed tasks on ``gateway``.
    Without a catalog the manifest's tasks are the universe (nothing is unprocessed).
    ``tasks`` maps each task to the ``commit`` and ``digest`` prepared on the gateway and
    the ``validated_commit`` its verdict judged."""
    if ready is None:
        from .gate import ready_rule  # noqa: PLC0415

        ready = ready_rule()
    host_key = gateway_host_key(gateway.name)
    doc = ready_mod.read_manifest(objects, cfg.ready_key) or ready_mod.empty(cfg.run)
    entries = _catalog(cfg, catalog, load)
    ids = sorted({e.task_id for e in entries} if entries is not None
                 else {t for t in doc.get("tasks") or {} if _host_entry(doc, host_key, t)})
    out: dict[str, Any] = {"gateway": gateway.name, "host": host_key, "total": len(ids), "ready": [],
                           "unqualified": {}, "undetermined": [], "unprocessed": [], "warnings": {}}
    out["tasks"] = {}
    for tid in ids:
        e = _host_entry(doc, host_key, tid)
        v = e.get("validation") or {}
        # the task commit prepared here and the one its verdict judged (a mismatch: checked again)
        out["tasks"][tid] = {"commit": e.get("commit"), "digest": e.get("digest"),
                             "validated_commit": v.get("commit") if v else None}
        for item in dict.fromkeys(item_of(w) or "other" for w in e.get("warnings") or []):
            out["warnings"].setdefault(item, []).append(tid)
        v = e.get("validation") or {}
        if not e:
            out["unprocessed"].append(tid)
        elif e.get("error") and not _build_infra_error(e["error"]):
            out["unqualified"].setdefault(item_of(e["error"]) or "other", []).append(tid)
        elif v.get("passed") is False and ready_mod.validation_current(e):
            out["unqualified"].setdefault(item_of(v.get("reason")) or "other", []).append(tid)
        elif ready(doc, host_key, tid):
            out["ready"].append(tid)
        else:  # infra error, check not run yet or failed on infrastructure, or stale digest
            out["undetermined"].append(tid)
    out["counts"] = {"ready": len(out["ready"]), "unqualified": sum(len(v) for v in out["unqualified"].values()),
                     "undetermined": len(out["undetermined"]), "unprocessed": len(out["unprocessed"])}
    stop = ((doc.get("hosts") or {}).get(host_key) or {}).get("disk_stop")
    if isinstance(stop, Mapping):  # the last prepare stopped on the gateway's min_free_gb
        pending = set(out["unprocessed"]) | set(out["undetermined"])
        out["disk_low"] = {k: v for k, v in stop.items() if k != "tasks"}
        out["disk_low"]["tasks"] = sorted(t for t in stop.get("tasks") or [] if t in pending)
    out["unqualified"] = dict(sorted(out["unqualified"].items()))
    out["warnings"] = dict(sorted(out["warnings"].items()))
    return out
