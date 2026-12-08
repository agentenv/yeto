"""``yeto sandbox doctor --gateway NAME``: can every worker node behind an AgentENV
gateway start a published image?

AgentENV (0.2.5) runs one scheduler / gateway in front of several worker nodes. An
image ``yeto sandbox prepare`` publishes (``aenv build --image``) is written to the
snapshot repository of the node that built it, and the scheduler (``round_robin`` /
``random``) places a cold start without looking where images are. Unless every node
uses the same repository (``[snapshot] repository_backend = "oss"`` with one
``[backend.oss]`` bucket, or ``posix_fs`` with ``[backend.posix_fs] snapshot_store`` on a
shared file system; :data:`~yeto.rl.harness.harbor.agentenv_client.SHARED_REPOSITORY_FIX`),
a create that lands on another node is refused ``HTTP 400: image tag '<name:tag>' was not
found`` (``published OverlayBD image 'sha256:...' was not found`` by digest), and
validate / rollouts fail on about half the trials (measured 12-07 on two nodes).

The check (:func:`run_doctor`): read ``GET /nodes``; with more than one node, start
``per_node`` x nodes microVMs of one published image at once, hold them until every
create answered (so a least-loaded scheduler spreads them too), then delete them. It
passes when every create succeeded. Each microVM carries owner labels
(``yeto_run`` / ``yeto_shard`` = ``doctor-<gateway>`` / ``yeto_inc``) and a short TTL;
whatever a timed-out create leaves is deleted once it answers and by a labelled sweep
at the end. A single-node gateway has nothing to check.

Where the microVMs landed (``spread``) is read from the gateway's per-node
``sandboxCount`` before and after, because AgentENV (0.2.5) answers no node for a
sandbox: ``clientID`` is deprecated and always empty, and ``GET /nodes`` gives counts
only. Those counts are every workload's total on that node, as of the node's last
report to the gateway (seconds old), so their increment is the doctor's own creates
only while nothing else on the gateway creates or deletes microVMs. The doctor reads
``/nodes`` again while its microVMs are held, up to :data:`SPREAD_SETTLE_READS` times,
until the increments add up to its own creates (:func:`_spread_accounts_for`,
``spread_trusted``); only then does ``warning`` say the microVMs landed on one node.
When they never add up the per-node numbers are advisory (``spread_note``) and no
warning is raised: measured 12-07, a concurrent e2e run creating and deleting
sandboxes made a passing two-node check claim ``w2:2 / w3:0``.

``validate --gateway`` runs it first (:func:`preflight`) when the gateway has more than
one node and a published image is known, and stops when it fails; ``prepare --gateway``
runs it too but only warns (prepare is how images get into a newly shared repository);
``--no-doctor`` skips it. A single node or an unknown node count changes nothing.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from typing import Any

logger = logging.getLogger(__name__)

DOCTOR_SHARD_PREFIX = "doctor-"  # owner shard of the doctor's microVMs: doctor-<gateway>
DEFAULT_PER_NODE = 2
DEFAULT_TIMEOUT_S = 300.0
DOCTOR_TTL_S = 600  # the gateway deletes a microVM the doctor could not
MAX_PARALLEL = 8
#: ``GET /nodes`` reads taken while the microVMs are held, until the per-node counts add up
SPREAD_SETTLE_READS = 6
#: between those reads (an AgentENV node reports its counts every 5 s by default)
SPREAD_SETTLE_SLEEP_S = 2.0
#: ``yeto sandbox doctor`` / the preflight of prepare and validate: the check failed
DOCTOR_FAIL_EXIT = 4

NodesReader = Callable[[Any], "tuple[list[Any] | None, str | None]"]
ClientFactory = Callable[[Any], Any]


def read_nodes(gateway: Any, environ: Mapping[str, str] | None = None) -> tuple[list[Any] | None, str | None]:
    """``GET /nodes`` of ``gateway`` (:func:`.agentenv_disk.fetch_nodes`)."""
    from .agentenv_disk import _no_proxy_http, fetch_nodes

    return fetch_nodes(gateway, os.environ if environ is None else environ, _no_proxy_http)


def gateway_client(gateway: Any, environ: Mapping[str, str] | None = None) -> Any:
    """An AgentENV client of ``gateway`` with its own key (no process environment change)."""
    from yeto.rl.harness.harbor.agentenv_client import SdkAgentenvClient

    from .agentenv_disk import _stored_key

    env = os.environ if environ is None else environ
    key_env = str(getattr(gateway, "api_key_env", None) or "AGENTENV_API_KEY")
    key = env.get(key_env) or _stored_key(str(gateway.api_url), env)
    if not key:
        raise ValueError(f"gateway {gateway.name}: no key ({key_env} unset, no aenv login for {gateway.api_url})")
    return SdkAgentenvClient(api_key=key, api_url=str(gateway.api_url),
                             sandbox_url=getattr(gateway, "sandbox_url", None) or None)


def pick_image(doc: Mapping[str, Any] | None, host_key: str) -> tuple[str | None, str | None]:
    """``(aenv reference, task id)`` of one image published on the gateway ``host_key``
    by ``prepare`` (readiness manifest): a single-image task first (it boots as a trial
    does), a validated one first; ``(None, None)`` when there is none."""
    rows: list[tuple[int, int, str, str]] = []
    for tid, task in sorted(((doc or {}).get("tasks") or {}).items()):
        entry = ((task or {}).get("hosts") or {}).get(host_key) or {}
        refs = [str(r) for r in (entry.get("aenv_images") or {}).values() if r]
        if not entry.get("prepared") or entry.get("error") or not refs:
            continue
        passed = (entry.get("validation") or {}).get("passed") is True
        rows.append((0 if len(refs) == 1 else 1, 0 if passed else 1, tid, min(refs)))
    if not rows:
        return None, None
    _, _, tid, ref = min(rows)
    return ref, tid


def _node_rows(nodes: Sequence[Any] | None) -> list[dict[str, Any]]:
    out = []
    for node in nodes or ():
        if isinstance(node, Mapping):
            out.append({"id": str(node.get("id") or "?"), "status": node.get("status"),
                        "sandboxCount": node.get("sandboxCount")})
    return out


def _spread(before: list[dict[str, Any]], held: list[dict[str, Any]]) -> dict[str, int] | None:
    """``{node: sandboxes added}`` between two ``/nodes`` reads; None when a count is missing."""
    was = {r["id"]: r.get("sandboxCount") for r in before}
    out: dict[str, int] = {}
    for r in held:
        now, then = r.get("sandboxCount"), was.get(r["id"], 0)
        if not isinstance(now, int) or not isinstance(then, int):
            return None
        out[r["id"]] = now - then
    return out


def _spread_accounts_for(before: Sequence[Mapping[str, Any]], held: Sequence[Mapping[str, Any]],
                         spread: Mapping[str, int] | None, created: int) -> bool:
    """Does the increment between the two ``/nodes`` reads account for exactly the ``created``
    microVMs the doctor started itself?

    ``sandboxCount`` is the node's total for every workload as of its last report to the
    gateway, not a list of whose sandboxes they are (module doc), so the increment is the
    doctor's own creates only when the two reads see the same nodes, no node lost sandboxes
    and the increments sum to ``created``. Another run creating or deleting microVMs on the
    same gateway, or a node whose counts have not caught up, breaks one of the three, and the
    spread then says nothing about where the doctor's own microVMs landed.
    """
    if spread is None or created <= 0:
        return False
    if {str(r["id"]) for r in before} != {str(r["id"]) for r in held}:
        return False
    return not any(v < 0 for v in spread.values()) and sum(spread.values()) == created


def _read_spread(reader: NodesReader, gateway: Any, before: list[dict[str, Any]], created: int, *,
                 sleep: Callable[[float], None], reads: int = SPREAD_SETTLE_READS,
                 sleep_s: float = SPREAD_SETTLE_SLEEP_S
                 ) -> tuple[list[dict[str, Any]], dict[str, int] | None, int]:
    """``(held rows, spread, reads taken)`` while every microVM is still held: ``GET /nodes``
    again until the per-node increments account for the doctor's own creates
    (:func:`_spread_accounts_for`; a node reports its counts to the gateway every few seconds,
    so the first read often misses some of them), at most ``reads`` times. The most recent
    read is kept when they never add up. A read that answers nothing keeps the one before it."""
    held_rows: list[dict[str, Any]] = []
    spread: dict[str, int] | None = None
    taken = 0
    for attempt in range(max(1, int(reads))):
        if attempt:
            sleep(float(sleep_s))
        rows = _node_rows(reader(gateway)[0])
        taken += 1
        if not rows:
            continue
        held_rows, spread = rows, _spread(before, rows)
        if _spread_accounts_for(before, held_rows, spread, created):
            break
    return held_rows, spread, taken


def run_doctor(gateway: Any, *, image: str | None, run: str, per_node: int = DEFAULT_PER_NODE,
               timeout_s: float = DEFAULT_TIMEOUT_S, image_task: str | None = None,
               nodes_reader: NodesReader | None = None, client_factory: ClientFactory | None = None,
               release: Callable[[Any, str, str, Sequence[str]], Any] | None = None,
               sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """The multi-node check of ``gateway`` (module doc). The report's ``status``:

    * ``passed``: every create of ``image`` succeeded;
    * ``failed``: a create failed (``missing_image`` counts the refusals that name a
      missing image: the nodes do not share a repository, ``message`` says what to set);
    * ``single_node``: one node, nothing to check (``ok`` True);
    * ``unknown``: ``/nodes`` did not answer, or no image to start (``ok`` None).

    Where they landed: ``spread`` is the per-node increment of the gateway's sandbox counts,
    ``spread_total`` its sum, ``spread_reads`` how many ``/nodes`` reads it took, and
    ``spread_trusted`` whether that increment accounts for exactly this doctor's creates
    (None when no read answered). ``warning`` says the microVMs landed on one node only when
    it does; when it does not, ``spread_note`` says the numbers are advisory (module doc).
    A check with a failed create reads once and does not wait for the counts: that report says
    the gateway refused a create, not where the microVMs went.
    """
    from yeto.rl.harness.harbor.agentenv_client import (
        SHARED_REPOSITORY_FIX,
        AgentenvImageNotOnNode,
        text_names_any_missing_image,
    )

    reader = nodes_reader or read_nodes
    nodes, error = reader(gateway)
    report: dict[str, Any] = {"gateway": gateway.name, "image": image, "image_task": image_task,
                              "nodes": None if nodes is None else len(nodes), "node_rows": _node_rows(nodes)}
    if nodes is None:
        return {**report, "ok": None, "status": "unknown",
                "message": f"cannot tell how many worker nodes the gateway has: {error}"}
    if len(nodes) <= 1:
        return {**report, "ok": True, "status": "single_node",
                "message": "the gateway has one worker node: images need no shared repository"}
    if not image:
        return {**report, "ok": None, "status": "unknown",
                "message": (f"the gateway has {len(nodes)} worker nodes and no published image is known to start "
                            "(pass --image aenv/<name>:<tag>, or prepare a task first)")}
    count = max(1, int(per_node)) * len(nodes)
    shard = f"{DOCTOR_SHARD_PREFIX}{gateway.name}"
    inc = f"d{os.getpid()}-{uuid.uuid4().hex[:8]}"
    metadata = {"yeto_run": str(run), "yeto_shard": shard, "yeto_inc": inc}
    client = (client_factory or gateway_client)(gateway)
    created: dict[int, str] = {}
    failures: list[dict[str, Any]] = []

    def one(i: int) -> str:
        return str(client.create(template=image, ttl_seconds=DOCTOR_TTL_S, metadata=dict(metadata), env=None,
                                 idempotency_key=f"{inc}-{i}"))

    pool = ThreadPoolExecutor(max_workers=min(count, MAX_PARALLEL), thread_name_prefix="yeto-doctor")
    futures = {pool.submit(one, i): i for i in range(count)}
    deleted: list[str] = []
    delete_failed: list[dict[str, str]] = []
    late: list[str] = []
    held_rows: list[dict[str, Any]] = []
    spread: dict[str, int] | None = None
    spread_reads = 0

    def delete(sid: str) -> None:
        try:
            client.delete(sid)
            deleted.append(sid)
        except Exception as exc:  # noqa: BLE001 - the TTL and the sweep are the backstop
            delete_failed.append({"sandbox": sid, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})

    try:
        done, pending = wait_futures(futures, timeout=float(timeout_s))
        for future in done:
            i = futures[future]
            exc = future.exception()
            if exc is None:
                created[i] = future.result()
                continue
            text = f"{getattr(exc, 'gateway_text', '') or ''} {exc}"
            failures.append({"create": i, "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                             "missing_image": isinstance(exc, AgentenvImageNotOnNode)
                             or text_names_any_missing_image(text)})
        for future in pending:
            failures.append({"create": futures[future], "error": f"no answer within {float(timeout_s):g} s",
                             "missing_image": False, "timed_out": True})
        if created:
            # while they are all held: where did they land. Read again until the counts add up,
            # but only when every create passed: the one-node warning is raised on a pass alone
            held_rows, spread, spread_reads = _read_spread(reader, gateway, report["node_rows"],
                                                           len(created), sleep=sleep,
                                                           reads=SPREAD_SETTLE_READS if not failures else 1)
    finally:
        for sid in created.values():
            delete(sid)
        pool.shutdown(wait=True)  # a create still running ends within the client's request timeout
        for future, i in futures.items():
            if i not in created and future.done() and future.exception() is None:
                late.append(future.result())  # answered after the deadline: deleted too
                delete(late[-1])
        swept = None
        try:
            if release is not None:
                swept = release(client, str(run), shard, [inc])
            else:
                from yeto.rl.harness.harbor.agentenv_labels import release_incarnations

                swept = release_incarnations(client, str(run), shard, [inc])
        except Exception as exc:  # noqa: BLE001 - the TTL is the backstop
            logger.warning("sandbox doctor: labelled sweep of %s/%s/%s failed: %r", run, shard, inc, exc)
    missing = sum(1 for f in failures if f["missing_image"])
    trusted = _spread_accounts_for(report["node_rows"], held_rows, spread, len(created))
    out = {**report, "count": count, "created": len(created), "failures": failures, "missing_image": missing,
           "deleted": len(deleted), "delete_failed": delete_failed, "late": late,
           "owner": {"run": str(run), "shard": shard, "inc": inc}, "held_rows": held_rows, "spread": spread,
           "spread_total": None if spread is None else sum(spread.values()),
           "spread_trusted": None if spread is None else trusted, "spread_reads": spread_reads,
           "swept": None if swept is None else {"deleted": list(swept[0]), "found": swept[1]}
           if isinstance(swept, tuple) else swept}
    if spread is not None and not trusted:
        out["spread_note"] = (f"the gateway's per-node sandbox counts changed by {sum(spread.values()):+d} over "
                              f"{spread_reads} read(s) while this check started {len(created)} microVM(s): other "
                              "load on the gateway (another run creating or deleting microVMs), a node whose counts "
                              "have not caught up, or a changed node set. The per-node numbers are advisory and do "
                              "not say where this check's own microVMs landed, so they are not read as one node")
    if not failures:
        out.update(ok=True, status="passed",
                   message=f"{count} microVMs of {image} started on a gateway of {len(nodes)} worker nodes")
        if trusted and spread is not None and sum(1 for n in spread.values() if n > 0) < 2:
            out["warning"] = ("the gateway's sandbox counts show the microVMs on one node only (they account for "
                              f"all {len(created)} this check started): the check says nothing about the other "
                              "nodes (scheduler policy?)")
        return out
    if missing:
        message = (f"{missing} of {count} creates of {image} were refused as image not found on a gateway of "
                   f"{len(nodes)} worker nodes: {SHARED_REPOSITORY_FIX}")
    else:
        message = (f"{len(failures)} of {count} creates of {image} failed on a gateway of {len(nodes)} worker "
                   f"nodes (first: {failures[0]['error'][:300]})")
    out.update(ok=False, status="failed", message=message)
    return out


def brief(report: Mapping[str, Any]) -> str:
    """The doctor report as a few lines for a terminal."""
    lines = [f"gateway {report['gateway']}: {str(report['status']).upper()}: {report['message']}"]
    rows = report.get("held_rows") or report.get("node_rows") or []
    if rows:
        lines.append("  nodes: " + ", ".join(f"{r['id']} ({r.get('status')}, sandboxes {r.get('sandboxCount')})"
                                             for r in rows))
    if report.get("spread"):
        lines.append("  added per node: " + ", ".join(f"{k} {v:+d}" for k, v in sorted(report["spread"].items()))
                     + ("" if report.get("spread_trusted") is not False else " (advisory)"))
    if report.get("spread_note"):
        lines.append(f"  note: {report['spread_note']}")
    for f in (report.get("failures") or [])[:5]:
        lines.append(f"  FAILED create {f['create']}: {f['error'][:300]}")
    if report.get("warning"):
        lines.append(f"  WARNING {report['warning']}")
    if report.get("delete_failed"):
        lines.append(f"  WARNING {len(report['delete_failed'])} microVM(s) not deleted (TTL {DOCTOR_TTL_S} s "
                     "deletes them): " + " ".join(d["sandbox"] for d in report["delete_failed"]))
    return "\n".join(lines)


def preflight(cfg: Any, gateway: Any, objects: Any, *, say: Callable[[str], None],
              nodes_reader: NodesReader | None = None, client_factory: ClientFactory | None = None,
              doctor: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """The doctor before ``prepare`` / ``validate --gateway``: None (go on) unless the gateway
    has more than one node, a published image is known, and the check failed; then the
    failed report (the command stops). A single node, an unknown node count, no image or a
    doctor that could not run at all only say so and go on (the trials report a missing
    image themselves, :class:`~yeto.rl.harness.harbor.agentenv_client.AgentenvImageNotOnNode`)."""
    from . import ready as ready_mod
    from .agentenv_types import gateway_host_key

    reader = nodes_reader or read_nodes
    nodes, error = reader(gateway)
    if nodes is None or len(nodes) <= 1:
        if nodes is None:
            logger.info("sandbox doctor %s: node count unknown (%s); multi-node check skipped", gateway.name, error)
        return None
    host_key = gateway_host_key(gateway.name)
    try:
        doc = ready_mod.read_manifest(objects, cfg.ready_key)
    except Exception as exc:  # noqa: BLE001 - no manifest: no image to start
        doc = None
        logger.warning("sandbox doctor %s: readiness manifest unreadable: %r", gateway.name, exc)
    image, tid = pick_image(doc, host_key)
    if image is None:
        say(f"sandbox doctor {gateway.name}: the gateway has {len(nodes)} worker nodes; no published image yet to "
            "check that they share one snapshot repository (run `yeto sandbox doctor --gateway "
            f"{gateway.name}` after the first task is prepared)")
        return None
    say(f"sandbox doctor {gateway.name}: {len(nodes)} worker nodes; starting {DEFAULT_PER_NODE * len(nodes)} "
        f"microVMs of {image} (task {tid}) to check they share one snapshot repository (--no-doctor skips)")
    try:
        report = (doctor or run_doctor)(gateway, image=image, image_task=tid, run=str(cfg.run),
                                        nodes_reader=reader, client_factory=client_factory)
    except Exception as exc:  # noqa: BLE001 - the check itself could not run: the command goes on
        say(f"sandbox doctor {gateway.name}: could not run ({type(exc).__name__}: {str(exc)[:300]}); going on")
        return None
    say(brief(report))
    return report if report.get("ok") is False else None
