"""``yeto sandbox problems --gateway``: the tasks not ready because of their own definition.

Read from the readiness manifest (and the catalog, for each task's repository,
commit and path); no gateway is contacted. A task is a *task problem* when:

* ``prepare`` recorded it unqualified (``error``: a static ``A*`` item, or a
  ``B*`` item such as a missing commit or a build that pulls an archive alias);
* ``validate`` judged it at its current images and commit and it failed
  (``C1``-``C4``: the oracle short of 1, the nop above 0, ...);
* it is not ready and a warning recorded by an earlier yeto names an item that
  now disqualifies a task (:data:`BLOCKING_WARNINGS`: A12; one that
  ``--allow-undeclared-artifacts`` let pass does not count).

Infrastructure failures (``infra_error``, a verdict that could not be reached)
are listed apart and are not the authors' to fix. Tasks prepared at another commit
than the catalog's (``stale``) are checked again by the next ``prepare`` and are
not listed. The report goes to ``<prefix>.md`` (for the task authors) and
``<prefix>.json`` (:data:`SCHEMA`).
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import ready as ready_mod
from .agentenv_types import CatalogEntry, gateway_host_key

SCHEMA = "yeto.sandbox-problems/v1"
#: Items an earlier yeto recorded as warnings that now disqualify a task.
BLOCKING_WARNINGS = frozenset({"A12"})
_FIX_RE = re.compile(r"\s*\(fix: (?P<fix>.*)\)\s*$", re.DOTALL)
_STAGES = {"A": "static", "B": "prepare", "C": "validate"}
# What the authors do about a failed validate item (the verdict carries no fix of its own).
_VALIDATE_FIX = {
    "C1": ("the services never became healthy: check that [environment.healthcheck] waits for something the "
           "services actually provide (a route, a file the probe expects) and that they start within the "
           "startup timeout"),
    "C2": ("the reference solution (solution/solve.sh) does not score 1 on the gateway: run the oracle the way "
           "the gateway does (with a separate verifier only the [[artifacts]] files reach tests/) and fix the "
           "solution or the tests"),
    "C3": ("the empty solution (nop) scores above 0: some check gives credit without any work by the agent; "
           "make every check depend on what the agent produced"),
    "C4": "a microVM was left behind after the trial: make every service exit when the trial ends",
}


ALLOWED_NOTE = "(allowed by --allow-undeclared-artifacts)"


def _item_of(text: str | None) -> str | None:
    from .agentenv_ops import item_of  # noqa: PLC0415

    return item_of(text)


def _split_fix(text: str) -> tuple[str, str]:
    """``"[A7] message (fix: hint)"`` -> (``"[A7] message"``, ``"hint"``)."""
    match = _FIX_RE.search(text)
    return (text[:match.start()], match["fix"]) if match else (text, "")


def _undeclared(texts: Sequence[str]) -> list[str]:
    from .agentenv_standard import undeclared_paths  # noqa: PLC0415

    out: list[str] = []
    for text in texts:
        if _item_of(text) == "A12":
            out += [p for p in undeclared_paths(text) if p not in out]
    return out


def _a12_fix(paths: Sequence[str]) -> str:
    from .agentenv_standard import undeclared_artifacts_fix  # noqa: PLC0415

    return undeclared_artifacts_fix(paths or ["<file>"])


def _repo_name(repo: str | None) -> str:
    if not repo:
        return ""
    name = re.sub(r"^(?:https?://|ssh://)?(?:[^@/]+@)?github\.com[:/]", "", repo)
    return name[:-4] if name.endswith(".git") else name


def _infra_text(e: Mapping[str, Any]) -> str | None:
    if e.get("infra_error"):
        return f"prepare: {e['infra_error']}"
    v = e.get("validation") or {}
    if v and v.get("passed") is None and v.get("reason"):
        return f"validate: {v['reason']}"
    return None


def classify(e: Mapping[str, Any], host_key: str, task_id: str, doc: Mapping[str, Any],
             catalog_commit: str | None) -> tuple[str, dict[str, Any]]:
    """``(kind, record)``; kind ``problem`` / ``infra`` / ``ready`` / ``pending`` / ``stale`` /
    ``unprocessed``. A problem record has ``item``, ``stage``, ``reason``, ``fix`` and ``data``."""
    if not e:
        return "unprocessed", {}
    if catalog_commit is not None and e.get("commit") not in (None, catalog_commit):
        return "stale", {"prepared_commit": e.get("commit")}
    warnings = [str(w) for w in e.get("warnings") or []]
    v = e.get("validation") or {}
    data: dict[str, Any] = {}
    if v.get("oracle") is not None or v.get("nop") is not None:
        data.update(oracle=v.get("oracle"), nop=v.get("nop"))
    undeclared = _undeclared(warnings + ([str(e["error"])] if e.get("error") else []))
    if undeclared:
        data["undeclared_files"] = undeclared
    if warnings:
        data["warnings"] = warnings
    if e.get("error"):
        reason, fix = _split_fix(str(e["error"]))
        item = _item_of(reason) or "other"
        if item == "A12" and not fix:
            fix = _a12_fix(undeclared)
        return "problem", {"item": item, "stage": _STAGES.get(item[:1], "prepare"), "reason": reason,
                           "fix": fix, "data": data}
    if v.get("passed") is False and ready_mod.validation_current(e):
        reason = str(v.get("reason") or "validate failed")
        item = _item_of(reason) or "other"
        fix = _VALIDATE_FIX.get(item, "")
        if undeclared:
            fix = (f"likely cause: tests/ read {', '.join(undeclared)}, which a separate verifier never receives "
                   f"(A12): {_a12_fix(undeclared)}")
        return "problem", {"item": item, "stage": "validate", "reason": reason, "fix": fix, "data": data}
    if ready_mod.ready_for_dispatch(doc, host_key, task_id):
        return "ready", {}
    blocking = [w for w in warnings if _item_of(w) in BLOCKING_WARNINGS and ALLOWED_NOTE not in w]
    infra = _infra_text(e)
    if blocking:
        item = _item_of(blocking[0]) or "other"
        if infra:
            data["infra"] = infra
        return "problem", {"item": item, "stage": _STAGES.get(item[:1], "prepare"), "reason": blocking[0],
                           "fix": _a12_fix(undeclared) if item == "A12" else "", "data": data,
                           "note": "recorded as a warning by an earlier yeto, which published the task; "
                                   "this yeto stops such a task before publishing"}
    if infra:
        return "infra", {"reason": infra, "stage": infra.split(":", 1)[0]}
    return "pending", {}


def problems_gateway(cfg: Any, gateway: Any, objects: Any, *,
                     catalog: str | Path | Sequence[CatalogEntry] | None = None,
                     load: Callable[[Path], list[CatalogEntry]] | None = None) -> dict[str, Any]:
    """The task-problem list of ``gateway`` (module doc). Without a catalog the
    manifest's tasks on the gateway are the universe."""
    from .agentenv_ops import _catalog, _host_entry  # noqa: PLC0415
    from .agentenv_standard import ITEMS  # noqa: PLC0415

    host_key = gateway_host_key(gateway.name)
    doc = ready_mod.read_manifest(objects, cfg.ready_key) or ready_mod.empty(cfg.run)
    entries = _catalog(cfg, catalog, load)
    by_id = {e.task_id: e for e in entries} if entries is not None else {}
    ids = sorted(by_id) if entries is not None else sorted(
        t for t in doc.get("tasks") or {} if _host_entry(doc, host_key, t))
    out: dict[str, Any] = {"schema": SCHEMA, "gateway": gateway.name, "host": host_key, "run": cfg.run,
                           "generated_at": time.time(), "manifest_updated": doc.get("updated"),
                           "catalog": entries is not None, "total": len(ids), "problems": [], "infra": [],
                           "ready": [], "pending": [], "stale": [], "unprocessed": []}
    for tid in ids:
        e = _host_entry(doc, host_key, tid)
        c = by_id.get(tid)
        where = {"task_id": tid, "repo": c.repo if c else None, "commit": (c.commit if c else None) or e.get("commit"),
                 "path": c.path if c else None}
        kind, record = classify(e, host_key, tid, doc, c.commit if c else None)
        if kind in ("problem", "infra"):
            out["problems" if kind == "problem" else "infra"].append({**where, **record})
        elif kind == "stale":
            out["stale"].append({**where, **record})
        else:
            out[kind].append(tid)
    by_item: dict[str, int] = {}
    for p in out["problems"]:
        by_item[p["item"]] = by_item.get(p["item"], 0) + 1
    order = {item: k for k, item in enumerate(ITEMS)}
    by_item = dict(sorted(by_item.items(), key=lambda kv: (order.get(kv[0], len(order)), kv[0])))
    with_a12 = sum(1 for r in out["problems"] + out["infra"]
                   if r.get("item") == "A12" or (r.get("data") or {}).get("undeclared_files"))
    out["counts"] = {"task_problems": len(out["problems"]), "by_item": by_item, "infra": len(out["infra"]),
                     "ready": len(out["ready"]), "pending": len(out["pending"]), "stale": len(out["stale"]),
                     "unprocessed": len(out["unprocessed"]),
                     "related": {"with_undeclared_artifacts_A12": with_a12} if with_a12 else {}}
    out["items"] = {item: ITEMS[item][1] for item in by_item if item in ITEMS}
    return out


# ------------------------------------------------------------------ rendering


def _cell(text: Any, limit: int = 0) -> str:
    s = " ".join(str(text if text is not None else "").split()).replace("|", "\\|")
    return s if not limit or len(s) <= limit else s[:limit - 3] + "..."


def _key_data(data: Mapping[str, Any]) -> str:
    parts = []
    if "oracle" in data or "nop" in data:
        parts.append(f"oracle {data.get('oracle')}, nop {data.get('nop')}")
    if data.get("undeclared_files"):
        parts.append("undeclared: " + ", ".join(f"`{p}`" for p in data["undeclared_files"]))
    if data.get("infra"):
        parts.append("also failed on infrastructure")
    return "; ".join(parts) or "-"


def render_markdown(report: Mapping[str, Any]) -> str:
    c = report["counts"]
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(report["generated_at"]))
    lines = [f"# Task definition problems: gateway `{report['gateway']}`, run `{report['run']}`", "",
             f"Generated {stamp} by `yeto sandbox problems` from the readiness manifest"
             + (" and the task catalog." if report.get("catalog") else "."),
             "These tasks are not dispensed for training until their definition is fixed. A task listed here is "
             "skipped by `yeto sandbox prepare` / `validate` at the same commit; a new commit in the catalog "
             "gets it checked again.", "",
             "| | Tasks |", "|---|---|",
             f"| Task definition problems | {c['task_problems']} |"]
    lines += [f"| &nbsp;&nbsp;[{item}] {_cell(report['items'].get(item, ''), 90)} | {n} |"
              for item, n in c["by_item"].items()]
    lines += [f"| Infrastructure failures (not a task problem) | {c['infra']} |",
              f"| Ready | {c['ready']} |", f"| Prepared, not validated yet | {c['pending']} |",
              f"| Prepared at another commit (checked again by the next prepare) | {c['stale']} |",
              f"| Not processed yet | {c['unprocessed']} |", ""]
    for name, n in (c.get("related") or {}).items():
        if name == "with_undeclared_artifacts_A12":
            lines += [f"{n} of the tasks above have a separate verifier that reads files the agent writes but "
                      "task.toml does not declare in `[[artifacts]]` (A12), whatever their main item.", ""]
    for item in c["by_item"]:
        rows = [p for p in report["problems"] if p["item"] == item]
        lines += [f"## [{item}] {report['items'].get(item, '')} ({len(rows)})", "",
                  "| Task | Repository | Commit | Path | Key data |", "|---|---|---|---|---|"]
        lines += [f"| `{p['task_id']}` | {_cell(_repo_name(p.get('repo')))} | `{str(p.get('commit') or '')[:12]}` | "
                  f"{_cell(p.get('path'))} | {_cell(_key_data(p.get('data') or {}))} |" for p in rows]
        lines += ["", "Reason and fix:", ""]
        for p in rows:
            line = f"- `{p['task_id']}` ({p['stage']}): {_cell(p['reason'])}"
            if p.get("note"):
                line += f" ({_cell(p['note'])})"
            if (p.get("data") or {}).get("infra"):
                line += f" Last attempt: {_cell(p['data']['infra'], 300)}"
            lines.append(line)
            if p.get("fix"):
                lines.append(f"  - Fix: {_cell(p['fix'])}")
        lines.append("")
    if report["infra"]:
        lines += ["## Infrastructure failures (not task problems)", "",
                  "Retried by the next `prepare` / `validate`; listed for completeness.", "",
                  "| Task | Repository | Commit | Stage | Error |", "|---|---|---|---|---|"]
        lines += [f"| `{r['task_id']}` | {_cell(_repo_name(r.get('repo')))} | `{str(r.get('commit') or '')[:12]}` | "
                  f"{r['stage']} | {_cell(r['reason'], 300)} |" for r in report["infra"]]
        lines.append("")
    return "\n".join(lines)


def write_report(report: Mapping[str, Any], prefix: str | Path) -> tuple[Path, Path]:
    """Write ``<prefix>.md`` and ``<prefix>.json``; returns their paths."""
    base = Path(prefix).expanduser()
    base.parent.mkdir(parents=True, exist_ok=True)
    md, js = base.with_name(base.name + ".md"), base.with_name(base.name + ".json")
    md.write_text(render_markdown(report) + "\n")
    js.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    return md, js
