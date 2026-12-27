"""The run manifest and the dashboard fleet log."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .topology import rl_island_placement_records
from .island_tasks import data_split_plan, island_task_plan


def _island_tasks_manifest(args) -> dict:
    """``island_tasks`` for the run manifest (rl-per-island-tasks); absent without the flag."""

    plan = island_task_plan(args)
    if plan is None:
        return {}
    return {"island_tasks": {str(island): data.record() for island, data in sorted(plan.items())}}


def _data_split_manifest(args) -> dict:
    """``data_split`` for the run manifest when several training islands read
    ``--data`` without task lists (split by row or shared); absent otherwise."""

    plan = data_split_plan(args)
    return {"data_split": plan.record()} if plan.several_islands else {}


def _code_identity_manifest(args) -> dict:
    """Dual write: ``semantic_sha256`` of the prepared
    algorithm spec and ``code_pack_digest`` (transition: the source tree hash).
    ``semantic_sha256`` is absent when no spec was prepared."""

    from ..rl.engine.algorithm import AlgorithmSpec
    from ..provenance import CODE_PACK_MODE_SOURCE_TREE

    pack = getattr(args, "code_pack", None)
    if pack is not None:  # The run code pack replaces the transition value
        out = {"code_pack_digest": pack.digest, "code_pack_mode": pack.mode,
               "code_pack": pack.record()}
    else:
        out = {"code_pack_digest": getattr(args, "source_sha256", None),
               "code_pack_mode": CODE_PACK_MODE_SOURCE_TREE}
    raw = getattr(args, "rl_algorithm_spec_json", None)
    if raw:
        out["semantic_sha256"] = AlgorithmSpec.from_dict(json.loads(raw)).semantic_sha256()
    return out


def _write_run_manifest(args) -> dict | None:
    """Record the engine pins actually used (launch.log + <run dir>/run_manifest.json)."""

    if getattr(args, "training_mode", "sft") != "rl":
        return None
    from .. import rl as _rl
    from .. import runs

    from ..rl.engine import backends

    pins = backends.module("pins", "miles")
    miles_commit = pins.launch_miles_commit(args) or _rl.MILES_NEXT_COMMIT

    manifest = {
        "rl_engine": "ports",
        "rl_image": getattr(args, "rl_image", None),
        # the commit the island checks out: the image's own when it ships another (0f6ebd51)
        "miles_commit": miles_commit,
        "sglang_commit": pins.SGLANG_DSV41_COMMIT if miles_commit == pins.MILES_DSV41_COMMIT else _rl.SGLANG_NEXT_COMMIT,
        "source_sha256": getattr(args, "source_sha256", None),
        **_code_identity_manifest(args),
        "cluster_prefix": args.cluster_prefix,
        **_island_tasks_manifest(args),
        **_data_split_manifest(args),
        # launch-preflight-guards: preflight readings, negative_test, island_overrides
        **(getattr(args, "_launch_preflight_manifest", None) or {}),
        "island_placements": rl_island_placement_records(args),
        **_island_engine_manifest(args),
        # Correction group per island
        **({"offpolicy_correction": args._offpolicy_correction_manifest}
           if getattr(args, "_offpolicy_correction_manifest", None) else {}),
        "written_unix": time.time(),
    }
    print(f"[launcher] RL image {manifest['rl_image']}, "
          f"miles {manifest['miles_commit']}, sglang {manifest['sglang_commit']}", flush=True)
    try:
        path = runs.run_dir(args.cluster_prefix) / "run_manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as e:
        print(f"[launcher] could not write the run manifest: {e}", file=sys.stderr)
    return manifest


def _fleet_learner(args):
    """``(learner id, learners)`` of a fleet island launch, else None (never raises)."""
    try:
        from ..rl.engine import sample_roles

        return sample_roles.fleet_learner(args)
    except Exception:  # noqa: BLE001 - the fleet log falls back to the launch's island index
        return None


def _dashboard_fleet_log(args, tasks, results, objects=None):
    """fleet-dashboard 2.3: the run's ``fleet.jsonl`` writer, or None if it
    cannot be built (never blocks a launch). An island launch of a fleet launched
    island by island names its island by its fleet learner id. ``objects``: the run
    store's object API when the launch keeps its island records there; the file is
    then also copied into the store in chunks (``dashboard.fleet_store``)."""
    member = _fleet_learner(args)
    try:
        from .. import runs
        from ..dashboard.fleet import from_env

        learner_ids = None if member is None else {name: member[0] for name in results}
        log = from_env(runs.run_dir(args.cluster_prefix) / "fleet.jsonl",
                       {name: tasks[name] for name in results}, learner_ids=learner_ids)
    except Exception as e:  # noqa: BLE001
        print(f"[launcher] fleet.jsonl disabled: {e}", file=sys.stderr)
        return None
    try:  # the store copy is observation only: it never fails the launch
        from ..dashboard.fleet_store import copy_off, copy_start, run_identity, start_uploader

        store = getattr(args, "rl_checkpoint_store", None)
        run = run_identity(args.cluster_prefix)
        if objects is not None and store:
            learner = None if member is None else member[0]
            # a reused run directory: only this run's lines go to its store (fleet_store.copy_start)
            log.uploader = start_uploader(objects, log.path, learner_id=learner,
                                          offset=copy_start(log.path, str(store), learner_id=learner, run=run))
        if log.uploader is None:  # no copy: a record an earlier launch left names no store from here on
            copy_off(log.path, run=run)
    except Exception as e:  # noqa: BLE001
        print(f"[launcher] WARN: fleet.jsonl store copy disabled: {type(e).__name__}: {e}"[:300], file=sys.stderr)
    return log


def _no_sync_events_dir(args) -> Path:
    """``<run dir>/events`` (yeto run registry), for --rl-single-island-no-sync."""

    from .. import runs

    return runs.run_dir(args.cluster_prefix) / "events"


def _record_trainer_start(args, events_dir) -> dict | None:
    """Copy each island's ``trainer_start_summary``
    from the settled tapes into ``run_manifest.json`` (``trainer_start``), where the
    scheduler reads ``T_s`` of the last run.  Never fails the run."""

    return _record_trainer_start_from(args, sorted(Path(events_dir).glob("*.jsonl")))


def _record_sky_trainer_start(args, clusters, diag_root: str | None = None) -> dict | None:
    """``trainer_start`` for sky islands whose tape is not echoed to the launcher:
    read the island tapes (``rl-island-*.jsonl``) that the pre-teardown diagnostics
    fetched into ``<diag_root>/<cluster>/``.  Never fails the run."""

    from .teardown import TEARDOWN_DIAG_DIR

    root = Path(diag_root or TEARDOWN_DIAG_DIR).expanduser()
    tapes = [p for c in clusters for p in sorted((root / c).glob("rl-island-*.jsonl"))]
    return _record_trainer_start_from(args, tapes) if tapes else None


def _record_trainer_start_from(args, tapes) -> dict | None:
    from .. import runs
    from ..rl.engine import start_phases

    try:
        summaries = start_phases.summaries_from_events(start_phases.read_tape_records(tapes))
        path = runs.run_dir(args.cluster_prefix) / "run_manifest.json"
        if start_phases.write_manifest_summary(path, summaries):
            return summaries
    except (OSError, ValueError) as e:
        print(f"[launcher] could not record trainer start phases: {e}", file=sys.stderr)
    return None


def _island_engine_manifest(args) -> dict:
    """hetero-1114 A22: ``island_engines`` rows of ``--rl-island-engine`` ({} without it,
    so a run without the flag keeps its manifest)."""
    from ..rl.engine import island_engine
    from .topology import rl_island_count

    if not island_engine.requested(args):
        return {}
    return {"island_engines": island_engine.records(args, rl_island_count(args))}

