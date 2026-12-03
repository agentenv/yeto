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
import socket
import threading
import time
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import ready as ready_mod
from .agentenv_types import (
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


def _blocking(findings: Iterable[Finding]) -> Finding | None:
    return next((f for f in findings if f.level == "error"), None)


def _raise_blocking(findings: Iterable[Finding]) -> None:
    bad = _blocking(findings)
    if bad is not None:
        raise TaskDefinitionError(bad.item, bad.message + (f" (fix: {bad.fix})" if bad.fix else ""))


def _mark(staged: Path, task_id: str, host_key: str, digest: Any, commit: Any = None) -> None:
    """The staged copy's marker: the images it runs and the task commit it holds
    (:data:`.agentenv_types.STAGED_MARKER`; the sampler's gate compares both)."""
    (staged / STAGED_MARKER).write_text(json.dumps({"task_id": task_id, "host": host_key, "digest": digest,
                                                    "commit": commit}, sort_keys=True))


def _marker_commit_missing(staged: Path) -> bool:
    """The staged copy's marker is absent or was written before markers kept the commit."""
    try:
        marker = json.loads((staged / STAGED_MARKER).read_text())
    except (OSError, ValueError):
        return True
    return not isinstance(marker, dict) or "commit" not in marker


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
                    lock: Callable[[Any, str, str], Any] | None = None) -> dict[str, Any]:
    """Prepare the catalog's tasks on ``gateway`` (module doc). Returns the summary."""
    entries = _catalog(cfg, catalog, load)
    if entries is None:
        raise EnvsError("no task catalog: set agentic.envs.catalog or pass --catalog")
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

            publisher = Publisher(gateway)
        if gateway.staging_registry:
            logger.warning("gateway %s: staging_registry is no longer used; image archives are imported "
                           "from this machine", gateway.name)
        previous = ready_mod.read_manifest(objects, cfg.ready_key)
        write_lock = threading.Lock()  # merge is read-modify-write: one task at a time
        out: dict[str, Any] = {"gateway": gateway.name, "host": host_key, "total": len(entries), "prepared": [],
                               "skipped": [], "unqualified": [], "infra": []}

        def one(e: CatalogEntry) -> None:
            old = _host_entry(previous, host_key, e.task_id)
            if (old.get("prepared") and not old.get("error") and not old.get("infra_error")
                    and old.get("commit") == e.commit):
                staged = Path(str(old.get("staged") or stage / e.task_id))
                if staged.is_dir() and _marker_commit_missing(staged):  # staged before markers (or commits)
                    _mark(staged, e.task_id, host_key, old.get("digest"), e.commit)
                with write_lock:
                    out["skipped"].append(e.task_id)
                return
            w = TaskWarmup(task_id=e.task_id)
            try:
                w.staged = Path(fetch(e, stage, cache_root=cache))
                w.findings = list(check(w.staged))
                _raise_blocking(w.findings)  # an unqualified task goes no further: nothing is built or published
                w.needs, found = discover(w.staged)
                # discovery re-notices what the check already warned about (e.g. a stray compose file)
                warned = {f.item for f in w.findings if f.level == "warning"}
                w.findings += [f for f in found if f.level != "warning" or f.item not in warned]
                _raise_blocking(found)
                workdir = work / e.task_id
                workdir.mkdir(parents=True, exist_ok=True)
                w.published = dict(publisher.publish(e.task_id, w.staged, list(w.needs), workdir,
                                                     expected_digests=image_digests(w.staged)))
                rewrite(w.staged, w.published)
            except TaskDefinitionError as exc:
                w.error = str(exc)[:2000]
            except WarmupInfraError as exc:
                w.infra_error = f"{exc}"[:2000]
            except Exception as exc:  # noqa: BLE001 - one task's failure is recorded, the rest go on
                w.infra_error = f"{type(exc).__name__}: {exc}"[:2000]
            fields = dict(entry(w))
            fields.setdefault("prepared", w.ok)
            fields["commit"] = e.commit
            fields["staged"] = str(w.staged) if w.staged is not None else None
            if old.get("digest") != fields.get("digest") or old.get("commit") != e.commit:
                fields["validation"] = None  # new images, or new task files on the same images: check again
            if w.error or w.infra_error:
                logger.warning("sandbox prepare %s/%s: %s", host_key, e.task_id, w.error or w.infra_error)
            if w.ok and w.staged is not None:
                _mark(w.staged, e.task_id, host_key, fields.get("digest"), e.commit)
            with write_lock:
                held.check()
                merge(objects, cfg.ready_key, cfg.run, host_key, e.task_id, fields)
                if w.error:
                    out["unqualified"].append({"task_id": e.task_id, "error": w.error})
                elif w.infra_error:
                    out["infra"].append({"task_id": e.task_id, "error": w.infra_error})
                else:
                    out["prepared"].append(e.task_id)

        with ThreadPoolExecutor(max_workers=max(1, int(getattr(gateway, "import_parallel", 4) or 1))) as pool:
            list(pool.map(one, entries))
    for k in ("prepared", "skipped"):
        out[k].sort()
    for k in ("unqualified", "infra"):
        out[k].sort(key=lambda r: r["task_id"])
    out["ok"] = not out["unqualified"] and not out["infra"]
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
    key_env = str(getattr(gateway, "api_key_env", None) or "AGENTENV_API_KEY")
    key = env.get(key_env)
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
    key_env = str(getattr(gateway, "api_key_env", None) or "AGENTENV_API_KEY")
    if "AGENTENV_API_KEY" not in env:
        return None, f"no AgentENV key: {key_env} is not set", False
    with _env_lock:  # the provider's process client reads the gateway from the environment
        os.environ.update(env)
    settings = HarborSettings(tasks_dir=task_dir.parent, trials_dir=Path(trials_dir).expanduser())
    if harness is None:
        def harness(s: Any) -> Any:
            return HarborHarness(lambda t, ep: build_trial_config(t, ep, s), limits=SandboxLimits({"agentenv": 1}))
    item = AgentTask.from_mapping({"task_id": task_dir.name, "agent": agent, "provider": "agentenv",
                                   "model_name": "none", "wall_clock_s": 3600.0})
    try:
        verdict = asyncio.run(harness(settings).run(item, endpoint=NO_MODEL_ENDPOINT))
    except Exception as exc:  # noqa: BLE001 - classified below
        name = type(exc).__name__
        return None, f"{name}: {str(exc)[-500:]}", name in DEFINITION_EXCEPTIONS
    if verdict.rewards is None:
        name = verdict.exception_type
        return None, f"{name}: {str(verdict.exception_message or '')[-500:]}", name in DEFINITION_EXCEPTIONS
    values = list(verdict.rewards.values())
    return float(verdict.rewards.get("reward", values[0] if values else 0.0)), None, False


def validate_gateway(cfg: Any, gateway: Any, objects: Any, *, trials_dir: str | Path = "/tmp/yeto_sandbox_trials",
                     trial: AgentenvTrialFn | None = None, only: Sequence[str] | None = None, force: bool = False,
                     merge: Callable[..., None] | None = None,
                     lock: Callable[[Any, str, str], Any] | None = None) -> dict[str, Any]:
    """Oracle / nop of every task prepared on ``gateway`` and not validated at its current
    digest and commit (all prepared tasks with ``force``); each verdict is written back as
    it lands. A task skipped because its verdict is current keeps that verdict: it is
    logged with it (passed or failed, and the failure's item code) and listed in
    ``skipped_cached`` (``task_id``, ``passed``, ``reason``, ``item``), so a task still
    unqualified is never skipped silently."""
    from .ops import judge  # noqa: PLC0415

    trial = trial or agentenv_trial
    merge = merge or ready_mod.merge_task
    host_key = gateway_host_key(gateway.name)
    wanted = set(only) if only else None
    with _Held(cfg, objects, lock, "validate") as held:
        doc = ready_mod.read_manifest(objects, cfg.ready_key) or ready_mod.empty(cfg.run)
        jobs: list[tuple[str, dict[str, Any]]] = []
        cached: list[dict[str, Any]] = []
        for tid in sorted(doc.get("tasks") or {}):
            e = _host_entry(doc, host_key, tid)
            if not e or (wanted is not None and tid not in wanted):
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
        write_lock = threading.Lock()
        results: list[dict[str, Any]] = []

        def one(job: tuple[str, dict[str, Any]]) -> None:
            tid, e = job
            staged = Path(str(e["staged"]))
            res = judge(lambda agent: trial(staged, gateway, Path(trials_dir), agent), items=True)
            res["digest"] = e.get("digest")
            res["commit"] = e.get("commit")  # the task files it judged (ready.validation_current)
            with write_lock:
                held.check()
                merge(objects, cfg.ready_key, cfg.run, host_key, tid, {"validation": res})
                results.append({"task_id": tid, "host": host_key, **res})

        with ThreadPoolExecutor(max_workers=max(1, int(getattr(gateway, "validate_parallel", 4) or 1))) as pool:
            list(pool.map(one, jobs))
    results.sort(key=lambda r: r["task_id"])
    doc = ready_mod.read_manifest(objects, cfg.ready_key) or ready_mod.empty(cfg.run)
    passed = sorted(tid for tid in doc.get("tasks") or {}
                    if (_host_entry(doc, host_key, tid).get("validation") or {}).get("passed") is True
                    and ready_mod.validation_current(_host_entry(doc, host_key, tid)))
    return {"gateway": gateway.name, "host": host_key, "checked": len(results), "results": results, "passed": passed,
            "skipped_cached": cached, "skipped_cached_failed": sum(1 for c in cached if c["passed"] is not True)}


# -------------------------------------------------------------------- status


def status_gateway(cfg: Any, gateway: Any, objects: Any, *,
                   catalog: str | Path | Sequence[CatalogEntry] | None = None,
                   load: Callable[[Path], list[CatalogEntry]] | None = None,
                   ready: Callable[..., bool] | None = None) -> dict[str, Any]:
    """Ready / unqualified (by item id) / undetermined / unprocessed tasks on ``gateway``.
    Without a catalog the manifest's tasks are the universe (nothing is unprocessed)."""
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
    for tid in ids:
        e = _host_entry(doc, host_key, tid)
        for item in dict.fromkeys(item_of(w) or "other" for w in e.get("warnings") or []):
            out["warnings"].setdefault(item, []).append(tid)
        v = e.get("validation") or {}
        if not e:
            out["unprocessed"].append(tid)
        elif e.get("error"):
            out["unqualified"].setdefault(item_of(e["error"]) or "other", []).append(tid)
        elif v.get("passed") is False and ready_mod.validation_current(e):
            out["unqualified"].setdefault(item_of(v.get("reason")) or "other", []).append(tid)
        elif ready(doc, host_key, tid):
            out["ready"].append(tid)
        else:  # infra error, check not run yet or failed on infrastructure, or stale digest
            out["undetermined"].append(tid)
    out["counts"] = {"ready": len(out["ready"]), "unqualified": sum(len(v) for v in out["unqualified"].values()),
                     "undetermined": len(out["undetermined"]), "unprocessed": len(out["unprocessed"])}
    out["unqualified"] = dict(sorted(out["unqualified"].items()))
    out["warnings"] = dict(sorted(out["warnings"].items()))
    return out
