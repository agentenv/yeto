"""``yeto sandbox {prepare,status,validate,problems,doctor,teardown,assign,check}`` (see :mod:`yeto.sandbox.ops`;
with ``--gateway``, an AgentENV gateway: :mod:`yeto.sandbox.agentenv_ops`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Any


def add_parser(sub: Any) -> None:
    p = sub.add_parser("sandbox", help="task environments on sandbox hosts (agentic.envs): "
                       "prepare / status / validate / teardown")
    ssub = p.add_subparsers(dest="sandbox_command",
                            metavar="{prepare,status,validate,problems,doctor,teardown,assign,check}")
    ssub.required = True

    def common(q: argparse.ArgumentParser) -> None:
        q.add_argument("--envs", required=True, help="sampler spec JSON (its agentic.envs) or a standalone envs JSON")
        q.add_argument("--store", required=True,
                       help="the run store (directory or s3:// URI) that holds the readiness manifest")
        q.add_argument("--run", default=None, help="run label (overrides agentic.envs.run)")
        q.add_argument("--host", action="append", default=None, help="only this host (repeatable)")
        q.add_argument("--json", action="store_true", help="print JSON")

    def gateway(q: argparse.ArgumentParser) -> None:
        q.add_argument("--gateway", default=None, metavar="NAME",
                       help="an AgentENV gateway of agentic.envs.agentenv_gateways instead of the docker hosts "
                       "(not with --host)")
        q.add_argument("--catalog", default=None, metavar="PATH",
                       help="task catalog (yeto-task-catalog/1) for --gateway (overrides agentic.envs.catalog)")

    def no_doctor(q: argparse.ArgumentParser) -> None:
        q.add_argument("--no-doctor", action="store_true",
                       help="with --gateway: skip the multi-node check run first when the gateway has more than one "
                            "worker node (see `yeto sandbox doctor`)")

    pr = ssub.add_parser("prepare", help="pull/build images, bake the agent runtime, start sidecars (idempotent)",
                         epilog="with --gateway: no task is published once the gateway's free disk is below its "
                                "min_free_gb (default 50 GiB; tasks running finish); the rest are still fetched "
                                "and statically checked on this machine (its catalog cache, ~0.3 GB a task), so "
                                "the ones the checks reject are recorded unqualified; exit 3 then, the unstarted "
                                "tasks listed as DISK_LOW and in `yeto sandbox status`; exit 2 before any task "
                                "when there is no AgentENV key at all (neither the gateway's api_key_env nor a "
                                "stored `aenv auth login`)")
    common(pr)
    pr.add_argument("--task", action="append", default=None, help="only this task id (repeatable)")
    pr.add_argument("--stage-dir", default=None, help="rendered per-host task directories "
                    "(default ~/.yeto/sandbox/<run>/stage; with --gateway ~/.yeto/sandbox/<run>/agentenv/<name>/stage)")
    pr.add_argument("--recheck", action="store_true",
                    help="with --gateway: fetch and check again the tasks recorded unqualified at their catalog "
                         "commit (skipped otherwise until the catalog names another commit)")
    pr.add_argument("--allow-undeclared-artifacts", action="store_true",
                    help="with --gateway: take A12 (a separate verifier reads agent files [[artifacts]] does not "
                         "declare) as a warning and publish the task anyway; for debugging a task, off by default")
    gateway(pr)
    no_doctor(pr)
    st = ssub.add_parser("status", help="containers, disk, image readiness, sidecar health per host")
    common(st)
    gateway(st)
    va = ssub.add_parser("validate", help="oracle must score 1, nop 0; writes the result to the manifest",
                         epilog="exit 0 when every task checked passed, 1 when any failed or was infra (the "
                                "summary's `this run` line counts passed / failed / infra / skipped_cached, the "
                                "`ready in the manifest` line below it is the whole list), 2 on a setup error "
                                "written before any verdict (e.g. with --gateway no AgentENV key: neither the "
                                "gateway's api_key_env nor an `aenv auth login` stored for its api_url)")
    common(va)
    va.add_argument("--task", action="append", default=None)
    va.add_argument("--force", action="store_true", help="check tasks already validated again")
    va.add_argument("--trials-dir", default="/tmp/yeto_sandbox_trials")
    va.add_argument("--out", default=None, help="write the ready list here, one task id per line: every task of "
                                                "the manifest with a passing verdict, not only this run's")
    va.add_argument("--all-manifest", action="store_true",
                    help="with --gateway: check every task of the manifest, not only the catalog's")
    va.add_argument("--task-timeout-s", type=float, default=None, metavar="S",
                    help="with --gateway: the longest one task's oracle and nop trials may take together; past it "
                         "the task is recorded as infra (task_timeout) and the others go on (default 600, or "
                         "the task's declared healthcheck time + 300 when longer)")
    gateway(va)
    no_doctor(va)
    pb = ssub.add_parser("problems", help="with --gateway: the tasks not ready because of their own definition "
                         "(static A*/B* errors, validate C1-C4), for the task authors; infrastructure failures "
                         "listed apart",
                         epilog="writes <prefix>.md (for the task authors) and <prefix>.json "
                                "(schema yeto.sandbox-problems/v1); reads only the readiness manifest and the "
                                "catalog, no gateway is contacted")
    common(pb)
    pb.add_argument("--out", required=True, metavar="PREFIX", help="write PREFIX.md and PREFIX.json")
    gateway(pb)
    dr = ssub.add_parser("doctor", help="with --gateway: check that every worker node behind an AgentENV gateway "
                         "starts a published image (the nodes share one snapshot repository)",
                         epilog="reads GET /nodes; with more than one node starts --per-node x nodes microVMs of one "
                                "published image at once, then deletes them (owner labels, short TTL, a labelled "
                                "sweep at the end). Exit 0: passed or a single node; 4: a create failed (the "
                                "message says what to configure); 2: node count unknown or no image")
    dr.add_argument("--envs", required=True, help="sampler spec JSON (its agentic.envs) or a standalone envs JSON")
    dr.add_argument("--gateway", required=True, metavar="NAME",
                    help="an AgentENV gateway of agentic.envs.agentenv_gateways")
    dr.add_argument("--store", default=None,
                    help="the run store with the readiness manifest: an image prepared there is started "
                         "(not needed with --image)")
    dr.add_argument("--image", default=None, metavar="REF",
                    help="the published image to start (aenv/<name>:<tag>; default: one from the manifest)")
    dr.add_argument("--run", default=None, help="run label (overrides agentic.envs.run)")
    dr.add_argument("--per-node", type=int, default=2, metavar="N", help="microVMs per worker node (default 2)")
    dr.add_argument("--timeout-s", type=float, default=300.0, metavar="S",
                    help="the longest the creates may take together (default 300)")
    dr.add_argument("--json", action="store_true", help="print JSON")
    td = ssub.add_parser("teardown", help="remove this run's labelled sidecars and trial containers (and their networks); nothing else")
    common(td)
    td.add_argument("--images", action="store_true", help="also remove images this run built")
    td.add_argument("--dry-run", action="store_true")
    asg = ssub.add_parser("assign", help="which sandbox host each sampler drives (sandbox.docker_host \"envs\") "
                          "and whether every host has room; no host is contacted")
    asg.add_argument("--envs", required=True, help="sampler spec JSON (its agentic.envs) or a standalone envs JSON")
    asg.add_argument("--run", default=None, help="run label (overrides agentic.envs.run)")
    asg.add_argument("--islands", type=int, required=True, help="sampler shards 0 .. N-1")
    asg.add_argument("--shard-base", default="smp", help="sampler id prefix (<base>-<k>; the pool's shard_base)")
    asg.add_argument("--per-sampler", type=int, default=None,
                     help="trial containers one sampler runs at once (its HARBOR_MAX_SANDBOXES)")
    asg.add_argument("--json", action="store_true", help="print JSON")
    ck = ssub.add_parser("check", help="check task directories against the task-side items of the AgentENV task "
                         "standard (no gateway, credentials or docker needed)",
                         epilog=_items_epilog(), formatter_class=argparse.RawDescriptionHelpFormatter)
    ck.add_argument("task_dirs", nargs="+", metavar="TASK_DIR", help="a Harbor task directory (repeatable)")
    ck.add_argument("--repo-root", default=None,
                    help="the task bank repository holding the tasks; its environment/ is searched for image "
                         "manifests and archives (default: <task>/.repo-environment, else the nearest parent "
                         "with .git or environment/**/manifest.md)")
    ck.add_argument("--json", action="store_true", help="print JSON")


def _items_epilog() -> str:
    try:
        from .agentenv_standard import format_items_help  # noqa: PLC0415

        return "items of the standard:\n" + format_items_help()
    except Exception as exc:  # noqa: BLE001 - the rest of the CLI must keep working
        return f"(the list of standard items is unavailable: {type(exc).__name__}: {exc})"


def _check_task() -> Any:
    from .agentenv_standard import check_task  # noqa: PLC0415

    return check_task


def check_main(args: argparse.Namespace) -> int:
    """``yeto sandbox check``: exit 1 when any task directory has an error finding."""
    from pathlib import Path  # noqa: PLC0415

    try:
        check = _check_task()
    except ImportError as exc:
        print(f"[yeto sandbox] check is unavailable: {exc}", file=sys.stderr)
        return 2
    rows = []
    for d in args.task_dirs:
        root = Path(args.repo_root).expanduser() if args.repo_root else None
        findings = list(check(Path(d).expanduser(), repo_root=root))
        rows.append({"dir": str(d), "ok": not any(f.level == "error" for f in findings),
                     "findings": [{"item": f.item, "level": f.level, "message": f.message, "fix": f.fix}
                                  for f in findings]})
    if args.json:
        print(json.dumps({"tasks": rows, "ok": all(r["ok"] for r in rows)}, indent=1, sort_keys=True))
    else:
        lines = []
        for r in rows:
            errors = sum(1 for f in r["findings"] if f["level"] == "error")
            warnings = len(r["findings"]) - errors
            lines.append(f"{r['dir']}: " + ("OK" if r["ok"] else "NOT QUALIFIED")
                         + (f" ({errors} errors, {warnings} warnings)" if r["findings"] else ""))
            for f in r["findings"]:
                lines.append(f"  {f['level'].upper()} [{f['item']}] {f['message']}")
                if f["fix"]:
                    lines.append(f"    fix: {f['fix']}")
        print("\n".join(lines))
    return 0 if all(r["ok"] for r in rows) else 1


def _objects(store: str) -> Any:
    from yeto.rl.engine.store_dispense import _objects_for  # noqa: PLC0415

    return _objects_for(store)


def _gateway_objects(store: str) -> Any:
    """The full object API of the store (the gateway path's store lock lists keys)."""
    if store.startswith(("s3://", "r2://")):
        from yeto.cloud.s3_store import head_objects  # noqa: PLC0415

        return head_objects(store.replace("r2://", "s3://", 1))
    from yeto.rl.engine.object_store import DirectoryObjectStore  # noqa: PLC0415

    return DirectoryObjectStore(store)


def main(args: argparse.Namespace) -> int:
    from pathlib import Path  # noqa: PLC0415

    if args.sandbox_command == "check":
        return check_main(args)
    from . import ops, state_root  # noqa: PLC0415
    from .envs import EnvsError, load_envs  # noqa: PLC0415

    try:
        cfg = load_envs(args.envs, run=args.run)
    except (EnvsError, OSError, ValueError) as exc:
        print(f"[yeto sandbox] {exc}", file=sys.stderr)
        return 2
    cmd = args.sandbox_command
    if cmd == "doctor":
        return doctor_main(args, cfg)
    if cmd == "assign":
        from .envs import assignment_report  # noqa: PLC0415

        try:
            report = assignment_report(cfg, [f"{args.shard_base}-{k}" for k in range(int(args.islands))],
                                       per_sampler=args.per_sampler)
        except EnvsError as exc:
            print(f"[yeto sandbox] {exc}", file=sys.stderr)
            return 2
        print(json.dumps(report, indent=1, sort_keys=True) if args.json else _brief(cmd, report))
        return 1 if any("> max_sandboxes" in w for w in report["warnings"]) else 0
    if getattr(args, "gateway", None):
        return gateway_main(args, cfg)
    if cmd == "problems":
        print("[yeto sandbox] problems needs --gateway", file=sys.stderr)
        return 2
    if getattr(args, "catalog", None):
        print("[yeto sandbox] --catalog needs --gateway", file=sys.stderr)
        return 2
    objects = _objects(args.store)
    try:
        if cmd == "prepare":
            stage = args.stage_dir or str(state_root() / cfg.run / "stage")
            report = ops.prepare(cfg, objects, hosts=args.host, ids=args.task, stage_dir=stage)
            code = 0 if report["ok"] else 1
        elif cmd == "status":
            report, code = ops.status(cfg, objects, hosts=args.host), 0
        elif cmd == "validate":
            report = ops.validate(cfg, objects, trial=ops.harbor_trial(args.trials_dir), hosts=args.host,
                                  ids=args.task, force=args.force)
            if args.out:
                Path(args.out).write_text("".join(f"{t}\n" for t in report["passed"]))
            code = 0 if all(r.get("passed") is True for r in report["results"]) else 1
        else:
            report = ops.teardown(cfg, objects, hosts=args.host, images=args.images, dry_run=args.dry_run)
            code = 1 if any(r.get("error") for r in report.values()) else 0  # a host left as it was
    except EnvsError as exc:
        print(f"[yeto sandbox] {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1, sort_keys=True, default=str) if args.json else _brief(cmd, report))
    return code


def _brief(cmd: str, report: dict[str, Any]) -> str:
    lines = []
    if cmd == "prepare":
        for h, c in report["hosts"].items():
            facts = report["host_facts"].get(h, {})
            lines += [f"  WARNING {w}" for w in (facts.get("room") or {}).get("warnings") or []]
            images = facts.get("images") or {}
            if images:
                lines.append(f"  images: {images['images']} needed, {images['missing']} were missing "
                             f"(about {images['missing_gib_est']} GiB)")
                if images.get("warning"):
                    lines.append(f"  WARNING {images['warning']}")
            lines.append(f"{h}: prepared {c['prepared']} failed {c['failed']} bridge={facts.get('bridge_ip')} "
                         f"data_root={facts.get('data_root')}" + (f" ERROR {facts['error']}" if facts.get("error") else ""))
        lines += [f"  FAILED {f['host']}/{f['task_id']}: {f['error']}" for f in report["failed"]]
    elif cmd == "status":
        for h, r in report["hosts"].items():
            disk = r.get("disk") or {}
            free = f"{disk['free_kb'] / 2**20:.0f}G free" if disk else "disk ?"
            lines.append(f"{h}: running {r.get('containers_running')}/{r.get('max_sandboxes') or '-'} "
                         f"ours {r.get('containers_ours')} {free} images {r.get('images_ready')} "
                         f"sidecars {r.get('sidecars_running')} dispense {r.get('dispense')}"
                         + (f" ERROR {r['error']}" if r.get("error") else ""))
            running, cap = r.get("containers_running"), r.get("max_sandboxes")
            if isinstance(running, int) and cap and running >= 0.9 * cap:
                lines.append(f"  WARNING {h} is at {running}/{cap} trial containers: samplers on it wait for room "
                             "(add a host to agentic.envs.hosts for new samplers, or lower HARBOR_MAX_SANDBOXES)")
            if r.get("images_missing"):
                lines.append(f"  missing images ({len(r['images_missing'])}): {' '.join(r['images_missing'][:5])}"
                             " -> yeto sandbox prepare pulls them")
            room = r.get("room") or {}
            lines += [f"  WARNING {w}" for w in room.get("warnings") or []]
            if room.get("effective") is not None:
                lines.append(f"  room {room['effective']} trial containers ({room.get('limits')})")
            lines += [f"  unhealthy {k}" for k in r.get("sidecars_unhealthy") or []]
    elif cmd == "validate":
        for r in report["results"]:
            lines.append(f"{r['host']}/{r['task_id']}: passed={r.get('passed')} oracle={r.get('oracle')} "
                         f"nop={r.get('nop')} {r.get('reason') or ''}".rstrip())
        lines += _validate_summary(report)
    elif cmd == "assign":
        for h, r in report["hosts"].items():
            lines.append(f"{h}: {len(r['samplers'])} samplers, containers {r['containers_needed'] or '?'}"
                         f"/{r['max_sandboxes'] or '-'}: {' '.join(r['samplers'])}")
        lines += [f"  WARNING {w}" for w in report["warnings"]]
    else:
        for h, r in report.items():
            if r.get("error"):
                lines.append(f"{h}: ERROR {r['error']} (nothing removed there)")
                continue
            lines.append(f"{h}: removed {len(r['containers'])} containers, {len(r['images'])} images"
                         + (" (dry run)" if r["dry_run"] else ""))
    return "\n".join(lines)


def _progress_line(line: str) -> None:
    """A prepare / validate progress line: stderr, flushed (stdout keeps the summary)."""
    print(f"[yeto sandbox] {line}", file=sys.stderr, flush=True)


def doctor_main(args: argparse.Namespace, cfg: Any) -> int:
    """``yeto sandbox doctor --gateway NAME`` (:mod:`.agentenv_doctor`)."""
    from . import agentenv_doctor, agentenv_ops, ready  # noqa: PLC0415
    from .agentenv_types import gateway_host_key  # noqa: PLC0415
    from .envs import EnvsError  # noqa: PLC0415

    try:
        gw = agentenv_ops.find_gateway(cfg, args.gateway)
        image, tid = args.image, None
        if not image and args.store:
            image, tid = agentenv_doctor.pick_image(ready.read_manifest(_gateway_objects(args.store), cfg.ready_key),
                                                    gateway_host_key(gw.name))
        report = agentenv_doctor.run_doctor(gw, image=image, image_task=tid, run=str(cfg.run),
                                            per_node=args.per_node, timeout_s=args.timeout_s)
    except (EnvsError, ValueError) as exc:
        print(f"[yeto sandbox] {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1, sort_keys=True, default=str) if args.json else agentenv_doctor.brief(report))
    return {True: 0, False: agentenv_doctor.DOCTOR_FAIL_EXIT}.get(report.get("ok"), 2)


def _gateway_preflight(args: argparse.Namespace, cfg: Any, gw: Any, objects: Any) -> int | None:
    """The multi-node check before ``prepare`` / ``validate --gateway`` (:func:`.agentenv_doctor.preflight`):
    the exit status when it failed, else None."""
    if getattr(args, "no_doctor", False) or args.sandbox_command not in ("prepare", "validate"):
        return None
    from . import agentenv_doctor  # noqa: PLC0415

    failed = agentenv_doctor.preflight(cfg, gw, objects, say=_progress_line)
    if failed is None:
        return None
    if args.sandbox_command == "prepare":
        # prepare goes on: it is also how images are published again into a repository the
        # nodes now share (an image recorded earlier may sit in one node's old repository)
        _progress_line(f"WARNING multi-node check failed; prepare goes on (after the nodes share one repository, "
                       f"`prepare --recheck` publishes every task into it): {failed['message']}")
        return None
    print(json.dumps({"doctor": failed}, indent=1, sort_keys=True, default=str) if args.json
          else f"STOPPED BY THE MULTI-NODE CHECK (exit {agentenv_doctor.DOCTOR_FAIL_EXIT}; --no-doctor skips it): "
               f"{failed['message']}")
    return agentenv_doctor.DOCTOR_FAIL_EXIT


def gateway_main(args: argparse.Namespace, cfg: Any) -> int:
    """``prepare / validate / status --gateway NAME`` (:mod:`.agentenv_ops`)."""
    from pathlib import Path  # noqa: PLC0415

    from . import agentenv_ops, state_root  # noqa: PLC0415
    from .envs import EnvsError  # noqa: PLC0415

    cmd = args.sandbox_command
    if args.host:
        print("[yeto sandbox] --gateway and --host are exclusive (an AgentENV gateway or docker hosts)",
              file=sys.stderr)
        return 2
    try:
        gw = agentenv_ops.find_gateway(cfg, args.gateway)
        objects = _gateway_objects(args.store)
        catalog = Path(args.catalog).expanduser() if args.catalog else None
        stopped = _gateway_preflight(args, cfg, gw, objects)
        if stopped is not None:
            return stopped
        if cmd == "prepare":
            base = state_root() / cfg.run / "agentenv" / gw.name
            report = agentenv_ops.prepare_gateway(cfg, gw, objects, stage_root=args.stage_dir or base / "stage",
                                                  only=args.task, catalog=catalog,
                                                  cache_root=state_root() / "catalog-cache", work_root=base / "work",
                                                  progress=_progress_line, recheck=args.recheck,
                                                  allow_undeclared_artifacts=args.allow_undeclared_artifacts)
            code = 0 if report["ok"] else 1
            if (report.get("disk") or {}).get("stopped"):
                from .agentenv_disk import DISK_STOP_EXIT  # noqa: PLC0415

                code = DISK_STOP_EXIT  # stopped on the gateway's min_free_gb: not a task failure
        elif cmd == "validate":
            timeout = None if args.task_timeout_s is None else float(args.task_timeout_s)
            try:
                report = agentenv_ops.validate_gateway(cfg, gw, objects, trials_dir=args.trials_dir, only=args.task,
                                                       force=args.force, catalog=catalog,
                                                       all_manifest=args.all_manifest, task_timeout_s=timeout,
                                                       progress=_progress_line)
            except agentenv_ops.ValidateInterrupted as stop:
                print(f"[yeto sandbox] validate interrupted by signal {stop.signum}; released this run's "
                      f"microVMs: {stop.released}", file=sys.stderr, flush=True)
                sys.stdout.flush()
                # trials still running in worker threads would hold the exit until they end
                os._exit(128 + stop.signum)
            if args.out:
                Path(args.out).write_text("".join(f"{t}\n" for t in report["passed"]))
            code = 0 if all(r.get("passed") is True for r in report["results"]) else 1
        elif cmd == "problems":
            from . import agentenv_problems  # noqa: PLC0415

            report = agentenv_problems.problems_gateway(cfg, gw, objects, catalog=catalog)
            md, js = agentenv_problems.write_report(report, args.out)
            report["written"] = [str(md), str(js)]
            code = 0
        else:
            report, code = agentenv_ops.status_gateway(cfg, gw, objects, catalog=catalog), 0
    except agentenv_ops.GatewayLockedError as exc:
        print(f"[yeto sandbox] {exc}", file=sys.stderr)
        return 2
    except (EnvsError, ValueError) as exc:  # CatalogError is a ValueError
        print(f"[yeto sandbox] {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1, sort_keys=True, default=str) if args.json else _brief_gateway(cmd, report))
    return code


def _validate_summary(report: dict[str, Any]) -> list[str]:
    """The closing lines of ``validate``: this run's verdicts first (its infra ids, their most
    common reason and the verdicts it skipped indented under that count), then the standing
    ready list of the whole manifest, which this run's scope does not bound. The two counts
    carry different labels on purpose: "passed 39" of a one-task run read as this run's result
    (``--json`` keeps the field names, this is the line a human reads)."""
    results = report.get("results") or []
    infra = [r for r in results if r.get("passed") is None]
    cached = report.get("skipped_cached") or []
    lines = [f"this run: passed {sum(1 for r in results if r.get('passed') is True)}, "
             f"failed {sum(1 for r in results if r.get('passed') is False)} (unqualified), infra {len(infra)}, "
             f"skipped_cached {len(cached)}"]
    if infra:
        ids = [r["task_id"] for r in infra]
        reasons = Counter(str(r.get("reason") or "?")[:300] for r in infra)
        reason, n = reasons.most_common(1)[0]
        lines.append(f"  INFRA {len(ids)} (checked again by the next validate): {' '.join(ids[:20])}"
                     + (" ..." if len(ids) > 20 else ""))
        lines.append(f"  most common infra reason ({n}/{len(ids)}): {reason}")
    if cached:
        lines.append(f"  skipped_cached: {len(cached)}, of them failed {report.get('skipped_cached_failed', 0)}")
    lines.append(f"ready in the manifest: {len(report['passed'])} task(s) with a passing verdict "
                 "(the whole list, not this run)")
    return lines


def _brief_gateway(cmd: str, report: dict[str, Any]) -> str:
    host = report["host"]
    if cmd == "prepare":
        lines = [(f"{host}: prepared {len(report['prepared'])} skipped {len(report['skipped'])} "
                  f"unqualified {len(report['unqualified'])} infra {len(report['infra'])} of {report['total']}")]
        lines += [f"  UNQUALIFIED {r['task_id']}: {r['error']}" for r in report["unqualified"]]
        known = report.get("skipped_unqualified") or []
        if known:
            by_item: dict[str, list[str]] = {}
            for r in known:
                by_item.setdefault(r.get("item") or "other", []).append(r["task_id"])
            lines.append(f"  skipped {len(known)} unqualified at the same commit (--recheck checks them again): "
                         + "; ".join(f"[{item}] {len(ids)}: {' '.join(ids[:10])}" + (" ..." if len(ids) > 10 else "")
                                     for item, ids in sorted(by_item.items())))
        lines += [f"  INFRA {r['task_id']}: {r['error']} (retried by the next prepare)" for r in report["infra"]]
        disk = report.get("disk") or {}
        low = report.get("disk_low") or []
        if disk.get("stopped"):
            lines.insert(0, f"STOPPED ON GATEWAY DISK (exit 3): {disk.get('message')}")
            lines.append(f"  DISK_LOW not started {len(low)}: {' '.join(low[:20])}" + (" ..." if len(low) > 20 else ""))
        elif disk.get("unknown_warning"):
            lines.append(f"  WARNING disk: {disk['unknown_warning']}")
        elif disk.get("enabled") and disk.get("last"):
            last = disk["last"]
            lines.append(f"  disk: {last.get('free_gb', 0):.1f} GiB free on {last.get('mount') or '?'} "
                         f"({last.get('source')}), min_free_gb {disk.get('min_free_gb'):g}")
    elif cmd == "problems":
        c = report["counts"]
        lines = [f"{host}: {c['task_problems']} task(s) with definition problems, {c['infra']} infra, "
                 f"{c['ready']} ready, {c['pending']} pending, {c['stale']} stale, {c['unprocessed']} unprocessed "
                 f"of {report['total']}"]
        lines += [f"  [{item}] {n}" for item, n in c["by_item"].items()]
        lines += [f"  {name} {n}" for name, n in (c.get("related") or {}).items()]
        lines += [f"  wrote {p}" for p in report.get("written") or []]
    elif cmd == "validate":
        lines = [f"{host}/{r['task_id']}: passed={r.get('passed')} oracle={r.get('oracle')} "
                 f"nop={r.get('nop')}" + (f" {r['elapsed_s']:.0f}s" if r.get("elapsed_s") is not None else "")
                 + f" {r.get('reason') or ''}".rstrip() for r in report["results"]]
        cached = report.get("skipped_cached") or []
        lines += [f"{host}/{c['task_id']}: skipped (verdict current; --force checks again) passed={c['passed']}"
                  + ("" if c["passed"] is True else f" [{c.get('item') or 'other'}] {c.get('reason') or ''}".rstrip())
                  for c in cached]
        scope = report.get("scope") or {}
        outside = scope.get("outside_catalog") or []
        if scope:
            lines.append(f"scope: {scope.get('kind')} ({scope.get('tasks', 0)} task(s))"
                         + (f"; {len(outside)} manifest task(s) outside the catalog not checked (--all-manifest "
                            f"checks them): {' '.join(outside[:20])}" + (" ..." if len(outside) > 20 else "")
                            if outside else ""))
        if report.get("timed_out"):
            lines.append(f"timed out (infra, task_timeout): {' '.join(report['timed_out'])}")
        lines += _validate_summary(report)
    else:
        c = report["counts"]
        lines = [(f"{host}: ready {c['ready']} unqualified {c['unqualified']} undetermined {c['undetermined']} "
                  f"unprocessed {c['unprocessed']} of {report['total']}")]
        for item, ids in report["unqualified"].items():
            lines.append(f"  unqualified [{item}] {len(ids)}: {' '.join(ids[:20])}" + (" ..." if len(ids) > 20 else ""))
        for name in ("undetermined", "unprocessed"):
            ids = report[name]
            if ids:
                lines.append(f"  {name} {len(ids)}: {' '.join(ids[:20])}" + (" ..." if len(ids) > 20 else ""))
        stop = report.get("disk_low")
        if stop:
            ids = stop.get("tasks") or []
            free = stop.get("free_gb")
            lines.append(f"  disk_low {len(ids)} (left unstarted by the last prepare: "
                         + (f"gateway {free:.1f} GiB free < min_free_gb {stop.get('min_free_gb'):g}"
                            if stop.get("reason") == "disk_low" and free is not None
                            else "gateway free space unknown, disk_unknown: stop")
                         + f"): {' '.join(ids[:20])}" + (" ..." if len(ids) > 20 else ""))
        commits = {tid: t.get("commit") for tid, t in (report.get("tasks") or {}).items() if t.get("commit")}
        if commits:
            shown = [f"{tid}@{str(c)[:12]}" for tid, c in sorted(commits.items())]
            lines.append(f"  commits {len(shown)}: {' '.join(shown[:20])}" + (" ..." if len(shown) > 20 else ""))
        stale = sorted(tid for tid, t in (report.get("tasks") or {}).items()
                       if t.get("validated_commit") is not None and t.get("validated_commit") != t.get("commit"))
        if stale:
            lines.append(f"  verdict of another commit {len(stale)}: {' '.join(stale[:20])}")
        for item, ids in report["warnings"].items():
            lines.append(f"  warning [{item}] {len(ids)}: {' '.join(ids[:20])}" + (" ..." if len(ids) > 20 else ""))
    return "\n".join(lines)
