"""Opt-in, append-only SWE task assignments for a shared POSIX store.

The original task plan and the shuffled passes never change. Harbor and each
worker observe the same atomic harness map. Only approved SWE task IDs cross
the publication boundary. No command, prompt, or template override is read
from the map.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from .task_dispense import DispenseMismatch


@lru_cache(maxsize=1)
def _catalog_spec():
    """Pin the deployment's catalog separately from the mutable task map."""
    path = Path(os.environ.get("YETO_SWE_CATALOG", Path(__file__).with_name("swe_catalog.json")))
    try:
        doc = json.loads(path.read_bytes())
        if not isinstance(doc["dataset"], str) or not doc["dataset"]:
            raise ValueError
        for key in ("base", "approved"):
            source = doc[key]
            digest = source["sha256"]
            if not Path(source["path"]).is_absolute() or not isinstance(digest, str) or len(digest) != 64:
                raise ValueError
            bytes.fromhex(digest)
        return doc
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise DispenseMismatch("SWE additions require a pinned base and approved catalog in YETO_SWE_CATALOG") from error


def catalog():
    spec = _catalog_spec()

    def read(key):
        data = Path(spec[key]["path"]).read_bytes()
        digest = spec[key]["sha256"]
        if hashlib.sha256(data).hexdigest() != digest:
            raise DispenseMismatch("SWE catalog changed, review the new snapshot before use")
        return [json.loads(line) for line in data.splitlines() if line.strip()]

    original = {item["metadata"]["instance_id"] for item in read("base")}
    approved = {}
    for item in read("approved"):
        meta = item["metadata"]
        key = meta["instance_id"]
        if key in original:
            continue
        if (meta["dataset_name"] != spec["dataset"] or meta["split"] != "train"
                or meta["backend"] != "agentenv" or meta.get("in_exploitgym")
                or meta.get("task_id", key) != key or key in approved):
            raise DispenseMismatch("Unexpected SWE catalog entry")
        approved[key] = item
    return approved


def identity(ids, fingerprint, slots):
    return dict(version=1, base_sha256=fingerprint, base_slots=slots, catalog_sha256=_catalog_spec()["approved"]["sha256"],
                ids_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest())


def assignments(doc, original, fingerprint, slots):
    mapping = doc["tasks"]
    if not isinstance(mapping, dict) or not all(str(i) in mapping for i in range(len(mapping))):
        raise DispenseMismatch("SWE assignment rows must be contiguous")
    ordered = [mapping[str(i)] for i in range(len(mapping))]
    if ordered[:len(original)] != original or len(set(ordered)) != len(ordered):
        raise DispenseMismatch("SWE base rows changed or task IDs repeated")
    extras = ordered[len(original):]
    if extras or "swe_append" in doc:
        if doc.get("swe_append") != identity(extras, fingerprint, slots):
            raise DispenseMismatch("SWE assignment digest or base plan mismatch")
    return extras


def effective_slots(raw, plan, base_slots):
    """Count each appended task once, even for a multi-pass base ledger."""
    doc = json.loads(raw)
    rows = int(plan["rows"])
    if "swe_append" not in doc and len(doc.get("tasks", {})) == rows:
        return base_slots
    # The status reader has the base fingerprint and count, not the prompt file.
    # Workers independently check the original IDs, holdouts and approved catalog.
    original = [doc["tasks"][str(i)] for i in range(rows)]
    return base_slots + len(assignments(doc, original, plan["fingerprint"], base_slots))


class Additions:
    def __init__(self, path, prompts, holdout):
        self.path = path
        self.prompts = prompts
        self.holdout = holdout
        self.base_slots = prompts.slots.size
        self.base_ids = [row["metadata"]["instance_id"] for row in prompts.rows]
        self.ids = []
        self._catalog = None
        self._revision = None
        self._announced = False

    def refresh(self):
        p = self.prompts
        st = self.path.stat()
        revision = st.st_ino, st.st_mtime_ns, st.st_size
        if revision != self._revision:
            try:
                ids = assignments(json.loads(self.path.read_bytes()), self.base_ids,
                                  p.ledger.fingerprint.hex(), self.base_slots)
                if ids[:len(self.ids)] != self.ids or self.holdout.intersection(ids):
                    raise DispenseMismatch("SWE additions changed earlier rows or include holdouts")
                if len(ids) > len(self.ids):
                    if self._catalog is None:
                        self._catalog = catalog()
                    rows = [self._catalog[k] for k in ids[len(self.ids):]]
                    if any(p.input_key not in r or p.task_key != "metadata" for r in rows):
                        raise DispenseMismatch("SWE addition requires agentic metadata and prompt")
                    with p._lock:
                        p.rows.extend(rows)
                        if p.ledger._leases is not None:
                            p.ledger._leases.extend([None] * len(rows))
                        p.slots.extra_rows = len(ids)
                        p.ledger.limit = p.ledger.settled.limit = self.base_slots + len(ids)
                        p._row_tasks = p._task_slots = None
                        self.ids = ids
                    self._announced = False
                self._revision = revision
            except (KeyError, ValueError, TypeError) as error:
                raise DispenseMismatch("Invalid SWE additions or unapproved task ID") from error
        if p.emit is not None and not self._announced:
            p._emit("rl_swe_additions", base_slots=self.base_slots, added=len(self.ids),
                    total_slots=p.ledger.limit)
            self._announced = True
