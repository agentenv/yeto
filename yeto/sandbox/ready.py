"""The readiness manifest (``sandbox/ready.json`` in the run store) and its view.

Written by ``yeto sandbox prepare`` / ``validate`` (read, merge, write), read by
every sampler's dispenser at each ledger scan. It is a runtime filter: it is
not part of the dispenser plan, so samplers agree on the plan whatever the
manifest says and a task that becomes ready later is dispensed then::

    {"schema": "yeto.sandbox-ready/v1", "run": "<label>", "updated": <unix s>,
     "hosts": {"<host>": {"docker_host": "...", "bridge_ip": "...", "data_root": "...", "probed_at": t}},
     "tasks": {"<task id>": {"portable": bool, "hosts": {"<host>": {
         "prepared": bool, "image": "...", "digest": "sha256:...", "sidecars": {"<name>": {...}},
         "prepared_at": t, "error": null | "...",
         "validation": null | {"passed": true | false | null, "oracle": r, "nop": r, "reason": "...", "at": t}}}}}}

``validation.passed``: true (oracle 1, nop 0), false (the task is broken: the
dispenser settles it ``dropped`` with the reason), null (the check itself
failed on infrastructure: retried by the next ``validate``).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "yeto.sandbox-ready/v1"


def empty(run: str) -> dict[str, Any]:
    return {"schema": SCHEMA, "run": run, "updated": None, "hosts": {}, "tasks": {}}


def read_manifest(objects: Any, key: str) -> dict[str, Any] | None:
    raw = objects.read(key)
    if not raw:
        return None
    try:
        doc = json.loads(raw)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) and doc.get("schema") == SCHEMA else None


def merge_write(objects: Any, key: str, run: str, *, hosts: Mapping[str, Any] | None = None,
                tasks: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Read, merge (host facts replace; per-task per-host entries update field-wise), write."""
    doc = read_manifest(objects, key) or empty(run)
    doc["run"] = run
    for name, facts in (hosts or {}).items():
        doc["hosts"][name] = dict(facts)
    for tid, entry in (tasks or {}).items():
        cur = doc["tasks"].setdefault(tid, {"hosts": {}})
        for k, v in entry.items():
            if k != "hosts":
                cur[k] = v
        for h, fields in (entry.get("hosts") or {}).items():
            cur["hosts"].setdefault(h, {}).update(fields)
    doc["updated"] = time.time()
    objects.write(key, json.dumps(doc, sort_keys=True, indent=1).encode())
    return doc


@dataclass
class ReadyView:
    """Which tasks a sampler on ``host`` may take (module doc)."""

    doc: Mapping[str, Any] | None
    host: str | None = None
    require_validation: bool = True
    affinity: str = "strict"
    _cache: dict[str, tuple[str, str | None, bool]] = field(default_factory=dict)

    def _host_ready(self, entry: Mapping[str, Any]) -> bool:
        if not entry.get("prepared") or entry.get("error"):
            return False
        if not self.require_validation:
            return True
        return bool((entry.get("validation") or {}).get("passed") is True)

    def classify(self, task_id: str | None) -> tuple[str, str | None, bool]:
        """``(state, reason, own_host)``; state ``ready`` / ``pending`` / ``failed``."""
        if task_id is None:
            return "pending", None, False
        hit = self._cache.get(task_id)
        if hit is not None:
            return hit
        task = ((self.doc or {}).get("tasks") or {}).get(task_id)
        result: tuple[str, str | None, bool]
        if not task:
            result = ("pending", None, False)
        else:
            hosts = task.get("hosts") or {}
            vals = [(h, e.get("validation") or {}) for h, e in hosts.items()]
            if any(v.get("passed") is True for _, v in vals):
                broken = None
            else:
                fails = [f"{h}:{v.get('reason') or 'failed'}" for h, v in vals if v.get("passed") is False]
                broken = "validate_failed: " + "; ".join(sorted(fails)) if fails else None
            if broken:
                result = ("failed", broken, False)
            else:
                ready_on = {h for h, e in hosts.items() if self._host_ready(e)}
                own = self.host is not None and self.host in ready_on
                if self.host is None:
                    ok = bool(ready_on)
                elif self.affinity == "strict" or not task.get("portable"):
                    ok = own
                else:
                    ok = bool(ready_on)
                result = ("ready" if ok else "pending", None, own)
        self._cache[task_id] = result
        return result


# ------------------------------------------------------------- AgentENV gateways
#
# A gateway is a host keyed ``agentenv:<name>`` (``agentenv_types.gateway_host_key``).
# Its per-task entry carries, besides ``prepared`` / ``error`` / ``validation``::
#
#     "infra_error": null | "...",          # retried by the next prepare
#     "sources": {"<scope>/<service>": {"kind": "...", "ref": "..." | null, "source_digest": "..."}},
#     "aenv_images": {"<scope>/<service>": "aenv/..."},
#     "image_configs": {"<scope>/<service>": {"entrypoint": [...] | null, "user": "...", "workdir": "..."}},
#                                           # what is known of each image's OCI config (agentenv_image_config)
#     "digest": "<16 hex>" | null,          # of every source_digest: a change voids "validation"
#     "warnings": ["[A12] ..."]
#
# and its host facts ``hosts["agentenv:<name>"]`` carry ``disk_stop``: null, or what the
# last prepare that stopped on the gateway's ``min_free_gb`` left unstarted and why
# (``agentenv_disk.DiskGuard.manifest_record``; cleared by a prepare that did not stop).


def sources_digest(sources: Mapping[str, Mapping[str, Any]]) -> str | None:
    """The combined digest of every ``source_digest`` (keys sorted); None without sources."""
    if not sources:
        return None
    text = "\n".join(f"{key}={sources[key].get('source_digest')}" for key in sorted(sources))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def warmup_entry(w: Any) -> dict[str, Any]:
    """The per-gateway entry of one ``agentenv_types.TaskWarmup``."""
    refs: dict[str, str | None] = {}
    for need in w.needs:
        ref = need.ref
        if ref is None and need.context is not None:
            context = Path(need.context)
            try:
                ref = context.relative_to(w.staged).as_posix() if w.staged is not None else str(context)
            except ValueError:
                ref = str(context)
        refs[f"{need.scope}/{need.service}"] = ref
    sources = {key: {"kind": p.kind, "ref": refs.get(key), "source_digest": p.source_digest}
               for key, p in sorted(w.published.items())}
    return {
        "prepared": bool(w.ok),
        "error": w.error,
        "infra_error": w.infra_error,
        "sources": sources,
        "aenv_images": {key: p.aenv_ref for key, p in sorted(w.published.items())},
        "image_configs": {key: dict(p.config) for key, p in sorted(w.published.items()) if p.config is not None},
        "digest": sources_digest(sources),
        "prepared_at": time.time(),
        "warnings": [f"[{f.item}] {f.message}" for f in w.findings if f.level == "warning"],
    }


def image_entrypoints(entry: Mapping[str, Any]) -> dict[str, list[str]]:
    """``{aenv_ref: ENTRYPOINT}`` of the images of a gateway entry that have one (what
    the single-image provider starts, so a change in it is a change in what runs)."""
    refs = entry.get("aenv_images") or {}
    out: dict[str, list[str]] = {}
    for key, config in (entry.get("image_configs") or {}).items():
        entrypoint = (config or {}).get("entrypoint") if isinstance(config, Mapping) else None
        if entrypoint and key in refs:
            out[str(refs[key])] = list(entrypoint)
    return out


def marker_image_configs(entry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """``{aenv_ref: config}`` of a gateway entry, as the staged marker carries it."""
    refs = entry.get("aenv_images") or {}
    return {str(refs[key]): dict(config) for key, config in sorted((entry.get("image_configs") or {}).items())
            if key in refs and isinstance(config, Mapping)}


def merge_task(objects: Any, key: str, run: str, host_key: str, task_id: str,
               fields: Mapping[str, Any]) -> dict[str, Any]:
    """Merge one task's entry on one host and write the manifest at once (field-wise,
    as :func:`merge_write`). A ``digest`` or a ``commit`` that differs from the recorded
    one voids the recorded ``validation`` (unless ``fields`` brings its own): the task
    now runs other images, or other task files on the same images. Callers serialize
    writers (``store_lock.StoreLock``)."""
    doc = read_manifest(objects, key) or empty(run)
    doc["run"] = run
    cur = doc["tasks"].setdefault(task_id, {"hosts": {}})
    entry = cur.setdefault("hosts", {}).setdefault(host_key, {})
    update = dict(fields)
    if "validation" not in update and entry.get("validation") is not None and any(
            name in update and entry.get(name) != update[name] for name in ("digest", "commit")):
        update["validation"] = None
    entry.update(update)
    doc["updated"] = time.time()
    objects.write(key, json.dumps(doc, sort_keys=True, indent=1).encode())
    return doc


def merge_host(objects: Any, key: str, run: str, host_key: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``fields`` into the manifest's host facts of ``host_key`` (field-wise) and
    write it; a gateway keeps its ``disk_stop`` there (:mod:`.agentenv_disk`)."""
    doc = read_manifest(objects, key) or empty(run)
    doc["run"] = run
    doc.setdefault("hosts", {}).setdefault(host_key, {}).update(fields)
    doc["updated"] = time.time()
    objects.write(key, json.dumps(doc, sort_keys=True, indent=1).encode())
    return doc


def validation_current(entry: Mapping[str, Any]) -> bool:
    """Whether a host entry's ``validation`` judged what the entry now holds: the same
    images (``digest``; a verdict without one is taken as current, as before) and the
    same task commit (``commit``; a verdict recorded before commits were kept has none
    and is current only for an entry without a commit). A task whose files changed at
    the same image digest is checked again before it is dispensed."""
    v = entry.get("validation") or {}
    if v.get("digest") is not None and v.get("digest") != entry.get("digest"):
        return False
    return v.get("commit") == entry.get("commit")


def ready_for_dispatch(manifest: Mapping[str, Any] | None, host_key: str, task_id: str,
                       staged_digest: str | None = None, staged_commit: str | None = None) -> bool:
    """Whether ``task_id`` may be dispensed on ``host_key``: prepared without error,
    validated (``passed`` true) for its current images and commit
    (:func:`validation_current`) and, given ``staged_digest`` / ``staged_commit`` (the
    sampler's staged copy), on the same images and commit."""
    task = ((manifest or {}).get("tasks") or {}).get(task_id) or {}
    entry = (task.get("hosts") or {}).get(host_key) or {}
    if not entry.get("prepared") or entry.get("error") or entry.get("infra_error"):
        return False
    if (entry.get("validation") or {}).get("passed") is not True or not validation_current(entry):
        return False
    if staged_commit is not None and entry.get("commit") != staged_commit:
        return False
    return staged_digest is None or entry.get("digest") == staged_digest
