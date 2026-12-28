"""Trainer scheduler loop on the head.

Both ``s1`` and ``resident`` run :class:`~yeto.rl.engine.trainer_loop.TrainerLoop`
on its own thread next to the fleet controller's poll loop. Resident mode starts
immediately and keeps the trainer through gaps between batches. Off (the default), the
launcher behaves as before: :func:`run_with_trainer_loop` only calls ``run``.

Inputs and outputs of the loop on the head:

* journal: ``<run dir>/trainer-loop/journal.jsonl`` (``yeto.rl.engine.journal``).
  A head restart with the same ``--cluster-prefix`` reopens it and continues;
* ``T_s``: the configured ``--rl-trainer-start-seconds`` until a start-phase
  summary event is available (``start_events`` of the cloud binding);
* ``A_hard``: ``--rl-max-policy-age``;
* the trainer island itself: a :class:`CloudTrainerBinding` from
  :data:`binding_factory`. It acquires a trainer island per incarnation and
  releases it, and gives the sample buffer and the cut log of the run.

The launcher holds back the island ``--rl-trainer-island`` (index into ``--gpu``):
the fleet controller does not start it; the binding starts one per incarnation
(``yeto.launch.trainer_island``): a Modal island or a sky island (not Verda). The
head reads the cuts and the buffer and writes the trainer commands in the
``--rl-checkpoint-store``, so the store is one the head reads by API
(``modal-volume://``, ``s3://`` or ``oss://``) that the trainer island and every
sampler island reach (``storage.store_unreachable_reason``). :func:`check` refuses anything
else before any launch.

A convertible pool (every island declared ``--rl-node-class islandM=convertible``)
turns the loop on by the declaration alone: no island is
held back, a convertible node becomes the trainer (``yeto.launch.convertible_pool``),
and ``T_s`` defaults to the conversion time
(:data:`~.convertible_pool.DEFAULT_CONVERT_START_SECONDS`) until one is measured.
"""

from __future__ import annotations

import dataclasses
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from yeto.rl.engine.convertible import NodeSpec, parse_node_spec, validate_nodes
from yeto.rl.engine.journal import Journal
from yeto.rl.engine.trainer_loop import (
    DEFAULT_MAX_CONSECUTIVE_FAILURES,
    TrainerLoop,
    TrainerLoopGaveUp,
    TrainerLoopThread,
    next_incarnation,
)
from yeto.rl.engine.trainer_scheduler import S1Config, S1Scheduler

from . import island_lifecycle
from .trainer_island import CloudTrainerBinding, TrainerIsland

OFF = "off"
BACKLOG = "s1"
RESIDENT = "resident"
MODES = (OFF, BACKLOG, RESIDENT)
DEFAULT_INTERVAL_S = 30.0
DEFAULT_START_SECONDS = 600.0
DEFAULT_DRAIN_SECONDS = 3600.0
DEFAULT_READY_SECONDS = 1800.0
TRAINER_PRECISION = "bf16"  # the trainer's precision; a convertible node must match it
JOURNAL_DIR = "trainer-loop"

T = TypeVar("T")


def default_binding(args, island: TrainerIsland | None) -> CloudTrainerBinding:
    if island is None:
        raise SystemExit("--rl-trainer-scheduler: no trainer island was held back")
    from .trainer_island import modal_binding, sky_binding

    if island.cloud == "ssh":
        from .ssh_trainer_island import ssh_binding

        return ssh_binding(args, island, journal_dir=journal_dir(args))
    if island.cloud == "together":
        from .trainer_island import together_binding

        return together_binding(args, island, journal_dir=journal_dir(args))
    binding = modal_binding if island.cloud == "modal" else sky_binding
    return binding(args, island, journal_dir=journal_dir(args))


# (args, held-back trainer island) -> CloudTrainerBinding
binding_factory: Callable[[Any, TrainerIsland | None], CloudTrainerBinding] | None = default_binding


def add_arguments(group) -> None:
    group.add_argument(
        "--rl-trainer-scheduler", choices=MODES, default=OFF,
        help="s1 starts and stops the trainer island based on backlog. resident starts it immediately "
        "and keeps it allocated between batches. off (default) leaves the trainer to the fleet.")
    group.add_argument(
        "--rl-trainer-scheduler-interval", type=float, default=DEFAULT_INTERVAL_S,
        help="seconds between two scheduler decisions on the head")
    group.add_argument(
        "--rl-trainer-island", type=int, default=None, metavar="M",
        help="with --rl-trainer-scheduler: the island (index into --gpu) the scheduler starts "
        "and stops; the fleet does not start it. Every island must reach the "
        "--rl-checkpoint-store: modal-volume:// or s3:// on Modal islands, s3://, weka:// or oss:// "
        "on sky islands (except Verda) and Together")
    group.add_argument(
        "--rl-together-config", metavar="PATH",
        help="JSON Together provider options for a together: trainer island (cluster_id, image, WekaFS paths)")
    group.add_argument(
        "--rl-ssh-trainer-workdir", default=None, metavar="PATH",
        help="with an ssh: trainer island: the yeto checkout on the inventory's trainer nodes "
        "(inside the container on runtime: docker nodes); the island's run script runs there. "
        "Not needed when the run code pack is in an s3:// --rl-checkpoint-store (every node "
        "downloads it) or with --rl-code-pack release")
    group.add_argument(
        "--rl-ssh-trainer-activate", action="append", default=None, metavar="SCRIPT",
        help="with an ssh: trainer island on runtime: rootfs nodes: a script the job sources before the "
        "trainer, e.g. a venv's bin/activate or CANN's set_env.sh (repeat it; sourced in order; a missing "
        "script fails the job). Unset: an Ascend (npu) node sources CANN's ascend-toolkit and ATB "
        "set_env.sh when it has them")
    group.add_argument(
        "--rl-trainer-command-poll-seconds", type=float, default=None,
        help="seconds between two reads of the command file on the trainer island and of "
        "the island events on the head (default 5)")
    group.add_argument(
        "--rl-trainer-drain-seconds", type=float, default=DEFAULT_DRAIN_SECONDS,
        help="after the fleet (the samplers) ended: max seconds the scheduler keeps the "
        "trainer to consume the rest of the buffer before it stops it (default 3600)")
    group.add_argument(
        "--rl-trainer-ready-seconds", type=float, default=DEFAULT_READY_SECONDS,
        help="max seconds from a trainer start to the island's ready event (provisioning, "
        "start, cut restore) before the start counts as failed (default "
        f"{DEFAULT_READY_SECONDS:.0f})")
    group.add_argument(
        "--rl-trainer-max-failures", type=int, default=DEFAULT_MAX_CONSECUTIVE_FAILURES,
        help="trainer incarnations that may fail in a row (no trained round between them) "
        "before the scheduler stops, releases the trainer and fails the run (default "
        f"{DEFAULT_MAX_CONSECUTIVE_FAILURES}); a trained round resets the count")
    group.add_argument(
        "--rl-trainer-start-seconds", type=float, default=None,
        help="configured trainer start time T_s (seconds); a measured start replaces it "
        f"(default {DEFAULT_START_SECONDS:g}; a convertible pool: the conversion time, "
        "60 s until one is measured)")
    group.add_argument(
        "--rl-trainer-start-seconds-fixed", action="store_true",
        help="keep --rl-trainer-start-seconds as T_s after a start was measured (an override "
        "for check runs; the measured start is still journaled)")
    group.add_argument(
        "--rl-node-class", action="append", default=[], metavar="NAME=CLASS[:spot][:PRECISION]",
        help="node class of one node (rollout, trainer, convertible). "
        "A node without ':spot' follows --spot/--on-demand. A convertible node must be "
        f"on-demand and at the trainer precision ({TRAINER_PRECISION}). Repeat per node. "
        "Declaring every --gpu island convertible (NAME islandM) runs a convertible pool: "
        "the trainer scheduler converts the best node to trainer and back, no other switch")


def node_specs(args) -> list[NodeSpec]:
    """``--rl-node-class`` entries; a node is spot if it says so or the run is spot."""
    run_spot = bool(getattr(args, "spot", True))
    specs = []
    for text in getattr(args, "rl_node_class", None) or ():
        spec = parse_node_spec(text)
        if run_spot and not spec.spot:
            spec = NodeSpec(spec.name, spec.node_class, spot=True,
                            precision=spec.precision, capacity=spec.capacity)
        specs.append(spec)
    return specs


def check_node_classes(args) -> list[NodeSpec]:
    """Refuse a launch whose node classes break the class rule."""
    try:
        specs = node_specs(args)
        validate_nodes(specs, trainer_precision=TRAINER_PRECISION)
    except ValueError as exc:  # NodeClassError, or a bad capacity number
        raise SystemExit(f"--rl-node-class: {exc}") from None
    return specs


def convertible_pool(args) -> bool:
    from . import convertible_pool as pool

    return pool.enabled(args)


def enabled(args) -> bool:
    """The trainer loop runs: ``--rl-trainer-scheduler`` or a convertible pool."""
    return (getattr(args, "rl_trainer_scheduler", OFF) or OFF) != OFF or convertible_pool(args)


def scheduler_mode(args) -> str:
    """A convertible pool defaults to the backlog scheduler."""
    mode = getattr(args, "rl_trainer_scheduler", OFF) or OFF
    return BACKLOG if mode == OFF and convertible_pool(args) else mode


def start_seconds(args) -> float:
    """Configured ``T_s``: the flag, else the conversion time of a convertible pool,
    else the cold-start default."""
    value = getattr(args, "rl_trainer_start_seconds", None)
    if value is not None:
        return float(value)
    if convertible_pool(args):
        from .convertible_pool import DEFAULT_CONVERT_START_SECONDS

        return DEFAULT_CONVERT_START_SECONDS
    return DEFAULT_START_SECONDS


def journal_dir(args) -> Path:
    from yeto import runs

    return runs.run_dir(args.cluster_prefix) / JOURNAL_DIR


def held_island(args) -> int | None:
    """Index (into ``--gpu``) of the island the scheduler owns; None with the switch off
    and for a convertible pool (a node converts; nothing is held back)."""
    return args.rl_trainer_island if enabled(args) and not convertible_pool(args) else None


def check(args) -> None:
    """Refuse bad node classes, and the switch without a trainer island binding
    (before any launch)."""
    check_node_classes(args)
    if not enabled(args):
        return
    if convertible_pool(args):
        from . import convertible_pool as pool

        pool.check(args)
    elif binding_factory is None:
        raise SystemExit(f"--rl-trainer-scheduler {args.rl_trainer_scheduler}: no trainer "
                         "island binding to the cloud layer")
    if args.rl_trainer_scheduler_interval <= 0:
        raise SystemExit("--rl-trainer-scheduler-interval must be positive")
    if getattr(args, "rl_trainer_drain_seconds", DEFAULT_DRAIN_SECONDS) < 0:
        raise SystemExit("--rl-trainer-drain-seconds must be >= 0")
    if max_failures(args) < 1:
        raise SystemExit("--rl-trainer-max-failures must be >= 1")
    if getattr(args, "rl_trainer_ready_seconds", DEFAULT_READY_SECONDS) <= 0:
        raise SystemExit("--rl-trainer-ready-seconds must be positive")
    if binding_factory is default_binding and not convertible_pool(args):
        _check_trainer_island(args)


def _check_trainer_island(args) -> None:
    from yeto.gpu_spec import parse_gpu_spec

    m = getattr(args, "rl_trainer_island", None)
    if m is None:
        raise SystemExit("--rl-trainer-scheduler needs --rl-trainer-island M (the island it "
                         "starts and stops)")
    specs = parse_gpu_spec(args.gpu)
    if not 0 <= m < len(specs):
        raise SystemExit(f"--rl-trainer-island {m}: --gpu has {len(specs)} island(s)")
    cloud = specs[m].cloud
    if cloud == "together":
        from .trainer_island import together_options

        try:
            options = together_options(args)
            if options.get("gpus_per_node", specs[m].gpus_per_node) != specs[m].gpus_per_node:
                raise ValueError("Together gpus_per_node must match the trainer GPU spec")
            for key in ("cluster_id", "image"):
                if not isinstance(options[key], str) or not options[key].strip():
                    raise ValueError(f"Together trainer requires {key}")
        except (OSError, TypeError, ValueError) as error:
            raise SystemExit(f"--rl-trainer-island {m}: --rl-together-config: {error}") from None
    if cloud == "ssh":
        from .sky_ops import learner_cluster_names
        from .ssh_trainer_island import SshIslandError, inventory_trainer_nodes, trainer_leases

        try:  # inventory lease_store: the nodes the island's leases pick (None: the check as before)
            leases = trainer_leases(args)
            inventory_trainer_nodes(args, specs[m], leases=leases, name=None if leases is None else
                                    learner_cluster_names(args.cluster_prefix, specs)[m])
        except SshIslandError as error:
            raise SystemExit(f"--rl-trainer-island {m}: {error}") from None
        from .ssh_trainer_island import code_source

        if code_source(args) is None:
            raise SystemExit(f"--rl-trainer-island {m} is an ssh: island: its nodes need the run's code: a run "
                             "code pack in an s3:// --rl-checkpoint-store, --rl-code-pack release, or "
                             "--rl-ssh-trainer-workdir")
    if cloud == "verda":
        raise SystemExit(f"--rl-trainer-island {m} is a Verda island; the scheduler launches "
                         "a cluster per trainer start, which the Verda launch path does not do")
    from .storage import HEAD_READABLE_STORE_SCHEMES, store_unreachable_reason

    store = str(getattr(args, "rl_checkpoint_store", None) or "")
    if store.partition("://")[0] not in HEAD_READABLE_STORE_SCHEMES or "://" not in store:
        raise SystemExit(f"--rl-trainer-scheduler needs a --rl-checkpoint-store the head reads "
                         f"({', '.join(s + '://' for s in HEAD_READABLE_STORE_SCHEMES)}): the head "
                         f"reads the cuts and the sample buffer there and writes the trainer "
                         f"commands there (got {store or 'none'!r})")
    from yeto.rl.engine.sample_roles import SAMPLER, island_roles

    samplers = [i for i, role in island_roles(args, len(specs)).items() if role == SAMPLER]
    for i in [m, *sorted(samplers)]:
        reason = store_unreachable_reason(store, specs[i].cloud)
        if reason is not None:
            role = "trainer island" if i == m else "sampler island"
            raise SystemExit(f"--rl-trainer-scheduler: {role} {i} ({specs[i].cloud}) does not reach "
                             f"--rl-checkpoint-store {store}: {reason}")


def max_failures(args) -> int:
    """``launch.trainer_failures``: failed trainer incarnations in a row before the scheduler
    gives up (``--rl-trainer-max-failures``)."""
    return int(getattr(args, "rl_trainer_max_failures", DEFAULT_MAX_CONSECUTIVE_FAILURES))


def _loop_classifier(args):
    """The decision table's classifier of the loop's failed incarnations, with
    ``launch.deterministic_stop`` as the launch has it (``yeto.launch.fleet.deterministic_stop``)."""
    import functools  # noqa: PLC0415

    from .fleet import deterministic_stop  # noqa: PLC0415

    return functools.partial(island_lifecycle.loop_classifier, deterministic=deterministic_stop(args)[0])


class _LaunchTrainerLoop(TrainerLoop):
    target_version: int | None = None

    def backlog(self):
        # Check on the scheduler thread at a round boundary, including after restore.
        if self.target_version is not None and self.current_version() >= self.target_version:
            from yeto.rl.engine.trainer_lifecycle import BacklogStats

            return BacklogStats(samples=0, batches=0, data_ended=True)
        return super().backlog()


def build(args, binding: CloudTrainerBinding, journal: Journal, *,
          record: Callable[..., Any] | None = None) -> TrainerLoop:
    """Backlog scheduler + lifecycle + loop over ``journal``; restored from its records.
    ``record``: the journal writer (default ``journal.append``; with the island lifecycle
    on, :func:`island_recorder` wraps it to keep the island's state record too), and the
    loop then takes its failures through the unified decision table."""
    records = journal.records
    append = journal.append if record is None else record
    scheduler = S1Scheduler(
        S1Config(a_hard=int(getattr(args, "rl_max_policy_age", 0) or 0),
                 start_seconds=start_seconds(args),
                 resident=scheduler_mode(args) == RESIDENT,
                 fixed_start_seconds=bool(getattr(args, "rl_trainer_start_seconds_fixed", False))),
        start_events=binding.start_events, record=append)
    if binding.wrap_scheduler is not None:
        scheduler = binding.wrap_scheduler(scheduler, append)
    loop = _LaunchTrainerLoop(
        scheduler=scheduler, lifecycle=binding.lifecycle(next_incarnation(records)),
        buffer=binding.buffer, cuts=binding.cuts, record=append,
        classify_stop=None if record is None else _loop_classifier(args),
        data_ended=binding.data_ended, release_orphan=binding.release_orphan,
        spec=binding.spec, needs_first_policy=binding.needs_first_policy,
        ready_timeout_s=float(getattr(args, "rl_trainer_ready_seconds", DEFAULT_READY_SECONDS)),
        max_consecutive_failures=max_failures(args))
    if loop.restore(records):
        print(f"[launcher] trainer scheduler continues from {journal.dir}", flush=True)
    if binding.after_restore is not None:
        binding.after_restore()
    return loop


def island_recorder(args, journal: Journal, island: TrainerIsland | None, *,
                    states: Any = None) -> Any:
    """With the island lifecycle on (``--island-lifecycle on``: s1 runs one trainer island,
    which takes no new path by default), the journal writer that also keeps the held
    island's record (``fleet/trainers/<k>/state.json``), after a one-time read-only import
    of a journal written before; None otherwise (nothing changes). ``states``: the
    launcher's island records (:class:`~yeto.launch.island_lifecycle.IslandStateStore`,
    fenced by the run store's single-writer lock it claimed); s1 opens no store of its own,
    so a launcher that lost the lock writes nothing. None: no records."""
    if not island_lifecycle.loop_enabled(args) or states is None:
        return None
    k = held_island(args)
    k = 0 if k is None else int(k)
    entries = [g.strip() for g in str(getattr(args, "gpu", "") or "").split(",") if g.strip()]
    entry = entries[k] if k < len(entries) else ""
    source = "modal" if entry.startswith("modal:") else "ssh" if entry.startswith("ssh:") else \
        str(getattr(island, "cloud", None) or "sky")
    recorder = island_lifecycle.LoopRecorder(journal.append, states, k, source=source,
                                             name=getattr(island, "name", None))
    if recorder.import_journal(journal.records) is not None:
        print(f"[launcher] trainer scheduler: island {k}'s record imported from {journal.dir} (read only, once)",
              flush=True)
    elif not recorder._known:  # noqa: SLF001
        print(f"[launcher] trainer scheduler: island {k}'s record did not read; its journal is imported once it "
              "does (no record is written before)", file=sys.stderr, flush=True)
    return recorder


def run_with_trainer_loop(args, run: Callable[[], T] | None, *, island: TrainerIsland | None = None,
                          factory: Callable[[Any, TrainerIsland | None], CloudTrainerBinding]
                          | None = None,
                          abort: Callable[[BaseException], None] | None = None,
                          states: Any = None, rollout: Any = None) -> T | None:
    """With no fleet callback the scheduler owns the run until its terminal condition.
    Otherwise call ``run()`` (the fleet controller); with the switch on, the trainer loop ticks
    on its own thread meanwhile. ``island``: the held-back trainer island
    (:func:`held_island`). ``states``: the launcher's island records (fenced; the
    launcher closes them), for :func:`island_recorder`.

    When ``run`` returns, the fleet (the samplers) has ended: the data ended. The
    loop keeps ticking up to ``--rl-trainer-drain-seconds`` so the trainer consumes
    the rest of the buffer and the loop finishes (backlog under one batch); then
    the trainer is stopped. When ``run`` raises, the trainer is stopped at once.

    ``abort(error)`` forwards any terminal scheduler failure to the fleet."""
    if not enabled(args):
        if run is None:
            raise ValueError("a scheduler-owned run needs a trainer scheduler")
        return run()

    def check_owner():
        handed_off = getattr(states, "_handed_off", None)
        if (handed_off and handed_off()) or getattr(states, "fenced", None) is not None:
            raise island_lifecycle.IslandRecordsFenced(str(getattr(states, "fenced", None) or "trainer handed off"))
        guard = getattr(states, "guard_order", None)
        if guard is not None:
            guard("trainer scheduler")

    check_owner()
    if factory is None and convertible_pool(args):
        from . import convertible_pool as pool

        def factory(a: Any, _island: TrainerIsland | None) -> CloudTrainerBinding:
            return pool.binding(a, journal_dir=journal_dir(a), nodes=node_specs(a),
                                precision=TRAINER_PRECISION)
    factory = binding_factory if factory is None else factory
    if factory is None:
        check(args)  # raises
    binding = factory(args, island)
    fleet_ended = threading.Event()
    cloud_data_ended = binding.data_ended
    binding = dataclasses.replace(
        binding, data_ended=lambda: fleet_ended.is_set() or bool(cloud_data_ended()))
    from .fleet import OWNERSHIP_ERRORS, RunStopRequested, managed_rollout
    from yeto import runs

    stop_flag = runs.stop_flag_path(args.cluster_prefix) if run is None else None
    if stop_flag is not None and stop_flag.exists():
        raise RunStopRequested(f"STOP flag {stop_flag}")
    runner = handoff = None

    def ownership_lost():
        # A STOP or rollout failure can race a handoff. Keep its exception in flight
        # while both the trainer and the rollout context detach from the new owner.
        nonlocal handoff
        if handoff is None:
            if runner is not None and isinstance(runner.error, OWNERSHIP_ERRORS):
                handoff = runner.error
            else:
                try:
                    check_owner()
                except OWNERSHIP_ERRORS as error:
                    handoff = error
        return handoff is not None

    check_owner()
    with Journal(journal_dir(args)) as journal, managed_rollout(rollout, ownership_lost=ownership_lost):
        recorder = island_recorder(args, journal, island, states=states)
        loop = build(args, binding, journal) if recorder is None else build(args, binding, journal, record=recorder)
        check_owner()
        if run is None:
            loop.target_version = getattr(args, "total_steps", None)
        runner = TrainerLoopThread(loop, args.rl_trainer_scheduler_interval, on_error=abort,
                                   on_finished=binding.on_finished).start()
        try:
            if run is None:
                while not runner.join(1.0):
                    check_owner()
                    if stop_flag.exists():
                        raise RunStopRequested(f"STOP flag {stop_flag}")
                    if rollout is not None and (problem := rollout.check()):
                        raise RuntimeError(problem)
                check_owner()
                result = None
            else:
                result = run()
                fleet_ended.set()
                drain_s = float(getattr(args, "rl_trainer_drain_seconds", DEFAULT_DRAIN_SECONDS))
                if not runner.join(drain_s):
                    print(f"[launcher] trainer scheduler: buffer not drained after {drain_s:.0f} s "
                          "since the fleet ended; stopping the trainer", file=sys.stderr, flush=True)
            if runner.error is not None:
                raise runner.error
            return result
        except OWNERSHIP_ERRORS as error:
            handoff = error
            raise
        finally:
            if ownership_lost():
                transfer = getattr(loop.lifecycle, "handoff", None)
                if transfer is not None:
                    transfer(handoff)
                runner.stop(close_reason=None, timeout=0 if transfer is None else None)
            else:
                runner.stop()
                if binding.on_finished is not None and not runner.loop.finished and not ownership_lost():
                    binding.on_finished()  # the run ended early: end the nodes too
            if sys.exc_info()[1] is None:
                if handoff is not None:
                    raise handoff
                if runner.error is not None:
                    raise runner.error
