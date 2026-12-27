"""Same-shape trainer rebuild + full cut restore (failure paths for 4.5).

Only the trainer subprocesses are rebuilt (Miles ``rebuild_training_models``:
``miles.ray.trainer_rebuild`` on k31/b4+, the ports-v1 fork's
``placement_group`` before; with the startup sizes, i.e. same TP/PP/CP/EP/DP); learner, driver, bridge,
rollout manager and engines stay alive. The actor handle is shared by the
trainer, policy-state and publisher ports (and the eval dispatcher), so it is
held in a :class:`SwappableActor`: the driver keeps its port objects and only
the handle behind them changes (no ``rebind``, no second
``initialize``/``after_local_train``).

Preconditions checked before anything is disposed (4.1 audit, review H1):

* ``args.requested_load is None``. NOT ``args.load``: Miles parse sets
  ``requested_load = load`` and then, in bridge mode, overwrites ``args.load``
  with ``--ref-load`` and ``start_rollout_id`` with 0
  (``arguments.py:3426``, ``megatron_config.py:366``), so ``args.load`` is
  never None on the ports path;
* the run is not fault-tolerant / indep-DP / externally deployed (fork asserts
  the same).

``create_training_models`` calls ``rollout_executor.load(start_rollout_id-1)``
in the rollout process (``rollout_executor.py:304-310``: data source load plus
``generate_rollout.load``/``eval_generate_rollout.load``; stock rollout
functions are no-ops, the data source reads the rollout process' own
``args.load``, i.e. ``--ref-load`` in bridge mode, and returns when no dataset
state file exists there). Whatever a (custom) load does, the data cursor is
read through ``data_cursor()`` (``RolloutPool.data_cursor``)
before disposal and after the rebuild: any difference -> RECOVERY_REQUIRED.
yeto's ports engine never reads ``args.start_rollout_id`` (review L3: only other
runtimes do).

Failure semantics (fork ``TrainerRebuildError``: no automatic rollback):

* ``cleanup_error`` set -> workers may still hold bundles -> ``RECOVERY_REQUIRED``;
* otherwise rebuild again once more with a new attempt (same shape; the
  previous view when it was not restored) and restore the SAME cut
  (``REBUILD_OLD``); a second failure -> ``RECOVERY_REQUIRED``;
* once a new handle is swapped in, ANY exception (restore, layout read-back,
  cursor read) -> ``RECOVERY_REQUIRED``; training never resumes on it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, Literal, Protocol

from yeto.rl.engine.errors import RecoveryRequired  # noqa: F401 - re-exported (moved to the core, decoupling 2.1)

Outcome = Literal["RESTORED", "REBUILD_OLD", "RECOVERY_REQUIRED"]


class SwappableActor:
    """Forwarding proxy over the upstream actor ``TrainGroup`` handle."""

    def __init__(self, target: Any) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "generation", 0)

    @property
    def target(self) -> Any:
        return self._target

    def swap(self, new_target: Any) -> int:
        if not callable(getattr(new_target, "run_plugin", None)):
            raise RuntimeError("rebuilt actor group exposes no run_plugin")
        object.__setattr__(self, "_target", new_target)
        object.__setattr__(self, "generation", self.generation + 1)
        return self.generation

    async def dispose(self) -> None:
        """Resolve the CURRENT target at call time (review H3).

        Miles ``Disposer.add`` binds ``item.dispose`` when the item is added;
        through ``__getattr__`` that would be the startup target's method.
        """
        dispose = getattr(self._target, "dispose", None)
        if dispose is not None:
            result = dispose()
            if hasattr(result, "__await__"):
                await result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._target, name, value)


def _old_handles(trainer_id: str, actor: SwappableActor, critic: "SwappableActor | None",
                 critic_trainer_id: str) -> dict[str, Any]:
    handles = {trainer_id: actor.target}
    if critic is not None:
        handles[critic_trainer_id] = critic.target
    return handles


def swap_critic(critic: "SwappableActor | None", new_critic: Any) -> None:
    """rl-algo-critic-family 3.1: a rebuilt trainer's critic replaces the critic
    handle; a critic without a handle (or the reverse) is a contract break."""

    if new_critic is None and critic is None:
        return
    if critic is None:
        raise RuntimeError("rebuilt trainer has a critic but this run passed no critic handle")
    if new_critic is None:
        raise RuntimeError("rebuilt trainer has no critic but this run trains one")
    critic.swap(new_critic)


def live_cursor(rollout: Any, when: str) -> dict[str, int]:
    """The rollout data cursor, read live (``data_cursor()`` is None
    when it cannot be read). Unknown -> fail closed, never compared."""
    cursor = rollout.data_cursor()
    if cursor is None:
        raise RuntimeError(f"rollout data cursor unknown {when} (live read failed); refusing to compare")
    return dict(cursor)


def confirm_resumed_cursor(trainer: Any, cursor: Mapping[str, int]) -> None:
    """Hand the data cursor the rebuilt trainer continues from to its resume
    assertions (compared with the cut's data watermark)."""
    confirm = getattr(trainer, "confirm_resumed_data_cursor", None)
    if callable(confirm):
        confirm(cursor)


def rebuild_preconditions(args: Any) -> list[str]:
    from .pins import current_miles_commit, pin_has

    out = []
    commit = current_miles_commit(args)
    if not (pin_has("trainer_rebuild", commit) or pin_has("elastic_m1_m6", commit)):
        out.append(f"Miles {commit[:9]} does not support trainer rebuild")
    if getattr(args, "requested_load", None) is not None:
        out.append("--load was requested: create_training_models would resume trainer/data state from it")
    for flag in ("use_fault_tolerance", "indep_dp"):
        if getattr(args, flag, False):
            out.append(f"--{flag.replace('_', '-')} is not a same-shape rebuild path")
    if getattr(args, "trainer_controller_addrs", None) is not None:
        out.append("an independently deployed trainer is not rebuilt from here")
    return out


class DataCursorSource(Protocol):
    """Placeholder for ``RolloutPool.data_cursor()``."""

    def data_cursor(self) -> Mapping[str, int]: ...


@dataclass
class RebuildResult:
    outcome: Outcome
    generation: int
    manifest: Any
    attempts: list[dict[str, Any]] = field(default_factory=list)


def rebuild_module(args: Any = None) -> Any:
    """The Miles module holding ``rebuild_training_models`` (and the
    ``create_training_models`` it calls by its module-global name):
    ``miles.ray.trainer_rebuild`` on a pin with the ``trainer_rebuild`` feature
    (k31/b4+; placement_group does not re-export it, that would be an import
    cycle), else the ports-v1 fork's ``miles.ray.placement_group``."""
    from .pins import current_miles_commit, pin_has

    if pin_has("trainer_rebuild", current_miles_commit(args)):
        from miles.ray import trainer_rebuild

        return trainer_rebuild
    from miles.ray import placement_group

    return placement_group


def _default_rebuild(args: Any = None) -> Callable[..., Awaitable[tuple[Any, Any]]]:
    from . import cut_injection

    module = rebuild_module(args)
    failures = cut_injection.rebuild_fail_count()
    if not failures:
        return module.rebuild_training_models
    return inject_rebuild_failures(module.rebuild_training_models, module, failures)


def inject_rebuild_failures(rebuild: Callable[..., Awaitable[Any]], module: Any,
                            failures: int) -> Callable[..., Awaitable[Any]]:
    """Test-only: the first ``failures`` calls fail INSIDE the fork at its
    ``create_training_models`` stage, so the fork's own cleanup and
    ``TrainerRebuildError`` path runs (not a yeto-side stand-in)."""
    remaining = [int(failures)]

    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        if remaining[0] <= 0:
            return await rebuild(*args, **kwargs)
        remaining[0] -= 1
        original = module.create_training_models

        async def failing(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("yeto test injection: create_training_models failed")

        module.create_training_models = failing
        try:
            return await rebuild(*args, **kwargs)
        finally:
            module.create_training_models = original

    return wrapped


def _inject_cursor_shift(args: Any, cursor: Mapping[str, int], rollout: Any = None) -> str | None:
    from . import cut_injection

    groups = cut_injection.cursor_shift()
    if groups is None:
        return None
    # The row only means something when the cursor is read LIVE after the
    # rebuild (MilesRolloutPool.live_data_cursor); a cached last-batch cursor
    # would let the rewind pass unseen -> refuse instead of passing vacuously.
    live = getattr(rollout, "live_data_cursor", None)
    if not callable(live) or live()[0] is None:
        raise cut_injection.InjectionConfigError(
            f"{cut_injection.CURSOR_SHIFT_ENV}: the rollout data cursor is not readable live")
    return cut_injection.write_shifted_dataset_state(args, cursor, groups)


def _default_worker_manager() -> Any:
    from miles.utils.workers.ray_worker_manager import RayWorkerManager

    return RayWorkerManager.get_handle()


def _is_rebuild_error(error: BaseException) -> bool:
    return type(error).__name__ == "TrainerRebuildError" and hasattr(error, "stage")


def rebuild_same_shape(
    trainer: Any,
    *,
    args: Any,
    rollout_executor: Any,
    actor: SwappableActor,
    run: Callable[[Awaitable[Any]], Any],
    restore: Callable[[], Any],
    rollout: DataCursorSource,
    trainer_id: str = "actor",
    worker_manager: Any = None,
    rebuild: Callable[..., Awaitable[tuple[Any, Any]]] | None = None,
    max_attempts: int = 2,
    critic: SwappableActor | None = None,
    critic_trainer_id: str = "critic",
    resumed_cursor: Mapping[str, int] | None = None,
) -> RebuildResult:
    """Dispose + rebuild the trainer (same shape) and restore the cut via ``restore()``.

    ``resumed_cursor`` is the data position the next batch starts from, compared
    with the cut's data watermark after the restore; default: the
    live data cursor read after the rebuild. Only a caller that replays a batch
    drawn at the cut (the cut-equivalence harness) passes the cut's cursor.

    ``trainer`` is the :class:`~.trainer.MilesTrainerGroup`; its layout is
    read back from the running ranks before and after. ``restore`` calls
    ``trainer.restore_cut(...)`` for the cut taken before this call.
    """
    problems = rebuild_preconditions(args)
    if problems:
        raise RuntimeError("same-shape trainer rebuild refused: " + "; ".join(problems))
    layout = trainer.actual_layout()
    cursor = live_cursor(rollout, 'before the rebuild')
    rebuild = rebuild or _default_rebuild(args)
    manager = worker_manager if worker_manager is not None else _default_worker_manager()
    attempts: list[dict[str, Any]] = []
    shifted = _inject_cursor_shift(args, cursor, rollout)
    if shifted is not None:
        attempts.append({"attempt": -1, "stage": "test_inject_cursor_shift", "path": shifted})
    view = None
    for attempt in range(max_attempts):
        try:
            new_actor, new_critic = run(
                rebuild(
                    args,
                    rollout_executor,
                    old_handles=_old_handles(trainer_id, actor, critic, critic_trainer_id),
                    worker_manager=manager,
                    trainer_pg_view=view,
                )
            )
        except Exception as error:  # noqa: BLE001
            if not _is_rebuild_error(error):
                attempts.append({"attempt": attempt, "stage": "unknown", "error": repr(error)})
                raise RecoveryRequired(f"trainer rebuild failed outside the fork contract: {error!r}",
                                       attempts=attempts) from error
            attempts.append({"attempt": attempt, "stage": error.stage, "error": repr(error.__cause__ or error),
                             "cleanup_error": repr(error.cleanup_error) if error.cleanup_error else None})
            if error.cleanup_error is not None:
                raise RecoveryRequired("trainer pools could not be stopped after a failed rebuild",
                                       attempts=attempts) from error
            if error.previous_view is not None and not error.view_restored:
                view = error.previous_view
            continue
        # From here on a new trainer exists: every failure is RECOVERY_REQUIRED (review M1).
        try:
            swap_critic(critic, new_critic)
            generation = actor.swap(new_actor)
            after = live_cursor(rollout, 'after the rebuild')
            if after != cursor:
                raise RuntimeError(f"data cursor changed across the trainer rebuild: {cursor} -> {after}")
            now = trainer.actual_layout()
            if now != layout:
                raise RuntimeError(f"layout changed across a same-shape rebuild: {layout} -> {now}")
            manifest = restore()
            confirm_resumed_cursor(trainer, after if resumed_cursor is None else resumed_cursor)
        except Exception as error:  # noqa: BLE001
            attempts.append({"attempt": attempt, "stage": "after_rebuild", "error": repr(error)})
            raise RecoveryRequired(f"trainer unusable after rebuild: {error}", attempts=attempts) from error
        outcome: Outcome = "RESTORED" if attempt == 0 else "REBUILD_OLD"
        attempts.append({"attempt": attempt, "stage": "done", "generation": generation})
        return RebuildResult(outcome, generation, manifest, attempts)
    raise RecoveryRequired(f"trainer rebuild failed {max_attempts} times", attempts=attempts)


# --------------------------------------------------------------------------
# Rebuild at another DP size / bundle set (fork-M6)
# --------------------------------------------------------------------------


def resized_args(args: Any, trainer_gpus: int) -> Any:
    """A copy of the Miles args with the trainer on ``trainer_gpus`` GPUs of one node (TP/PP/CP/EP untouched)."""
    import copy

    if int(getattr(args, "actor_num_nodes", 1) or 1) != 1:
        raise RuntimeError("trainer DP change is implemented for a single-node trainer only")
    new = copy.copy(args)
    new.actor_num_gpus_per_node = int(trainer_gpus)
    new.world_size = int(trainer_gpus)  # parse derives it (arguments.py:2850); the ranks reset it from dist
    return new


def trainer_view(startup_view: Any, bundle_positions: tuple[int, ...]) -> Any:
    """Slice of the startup placement group used as the trainer ("actor") view (M1 bundle map).

    Uses Miles' public ``placement_group.slice_pg_info`` (ports-v1 fork
    2f23a0fc+, k31/b4+; the private ``_slice_pg_info`` of older fork commits is
    no longer read): positions index the startup view's reordered bundle list.
    """
    from miles.ray import placement_group

    fn = check_slice_pg_info(getattr(placement_group, "slice_pg_info", None))
    return fn(startup_view, tuple(bundle_positions))


def check_slice_pg_info(fn: Any) -> Callable[..., Any]:
    """Fail loudly (not silently) if Miles renames/changes ``slice_pg_info(info, indices)``."""
    import inspect

    if not callable(fn):
        raise RuntimeError("miles.ray.placement_group.slice_pg_info is missing")
    params = list(inspect.signature(fn).parameters)
    if params != ["info", "indices"]:
        raise RuntimeError(f"slice_pg_info signature changed: {params} (expected ['info', 'indices'])")
    return fn


def rebuild_resharded(
    trainer: Any,
    *,
    old_args: Any,
    new_args: Any,
    rollout_executor: Any,
    actor: SwappableActor,
    run: Callable[[Awaitable[Any]], Any],
    restore_new: Callable[[], Any],
    restore_old: Callable[[], Any],
    rollout: DataCursorSource,
    new_layout: Mapping[str, int],
    old_layout: Mapping[str, int],
    new_view: Any = None,
    old_view: Any = None,
    trainer_id: str = "actor",
    worker_manager: Any = None,
    rebuild: Callable[..., Awaitable[tuple[Any, Any]]] | None = None,
    critic: SwappableActor | None = None,
    critic_trainer_id: str = "critic",
) -> RebuildResult:
    """Dispose the trainer, rebuild it with ``new_args`` on ``new_view`` and restore the cut resharded.

    The cut taken before this call stays authoritative, so any failure of
    the new trainer (rebuild error without cleanup error, wrong layout,
    refused or failed resharded restore) falls back ONCE to the old shape:
    rebuild with ``old_args`` on ``old_view`` (or the fork's
    ``previous_view``) and ``restore_old()`` (exact, same-shape) ->
    ``REBUILD_OLD``. A cleanup error, a data-cursor change or a failed
    fallback -> ``RECOVERY_REQUIRED``. ``trainer.rebind_args`` follows the
    args of the handle that is actually running.
    """
    for args in (old_args, new_args):
        problems = rebuild_preconditions(args)
        if problems:
            raise RuntimeError("trainer rebuild refused: " + "; ".join(problems))
    cursor = live_cursor(rollout, 'before the rebuild')
    rebuild = rebuild or _default_rebuild(new_args)
    manager = worker_manager if worker_manager is not None else _default_worker_manager()
    attempts: list[dict[str, Any]] = []

    def _attempt(stage: str, args: Any, view: Any, layout: Mapping[str, int], restore: Callable[[], Any]):
        new_actor, new_critic = run(rebuild(
            args, rollout_executor,
            old_handles=_old_handles(trainer_id, actor, critic, critic_trainer_id),
            worker_manager=manager, trainer_pg_view=view))
        try:
            swap_critic(critic, new_critic)
        except RuntimeError as error:
            raise RecoveryRequired(str(error), attempts=attempts) from error
        generation = actor.swap(new_actor)
        trainer.rebind_args(args)
        after = live_cursor(rollout, 'after the rebuild')
        if after != cursor:
            raise RecoveryRequired(f"data cursor changed across the trainer rebuild: {cursor} -> {after}",
                                   attempts=attempts)
        now = trainer.actual_layout()
        if now != dict(layout):
            raise RuntimeError(f"{stage}: running layout {now} != expected {dict(layout)}")
        restored = restore()
        confirm_resumed_cursor(trainer, after)
        return generation, restored

    fallback_view = old_view
    try:
        generation, manifest = _attempt("new", new_args, new_view, new_layout, restore_new)
        attempts.append({"attempt": 0, "stage": "done", "generation": generation, "layout": dict(new_layout)})
        return RebuildResult("RESTORED", generation, manifest, attempts)
    except RecoveryRequired:
        raise
    except Exception as error:  # noqa: BLE001
        entry: dict[str, Any] = {"attempt": 0, "stage": "new", "error": repr(error)}
        if _is_rebuild_error(error):
            entry.update(stage=error.stage, error=repr(error.__cause__ or error),
                         cleanup_error=repr(error.cleanup_error) if error.cleanup_error else None)
            if error.cleanup_error is not None:
                attempts.append(entry)
                raise RecoveryRequired("trainer pools could not be stopped after a failed rebuild",
                                       attempts=attempts) from error
            if fallback_view is None and error.previous_view is not None and not error.view_restored:
                fallback_view = error.previous_view
        attempts.append(entry)
    try:
        generation, manifest = _attempt("old", old_args, fallback_view, old_layout, restore_old)
    except RecoveryRequired:
        raise
    except Exception as error:  # noqa: BLE001
        attempts.append({"attempt": 1, "stage": "old", "error": repr(error)})
        raise RecoveryRequired(f"rebuilding the old trainer shape failed: {error!r}", attempts=attempts) from error
    attempts.append({"attempt": 1, "stage": "done", "generation": generation, "layout": dict(old_layout)})
    return RebuildResult("REBUILD_OLD", generation, manifest, attempts)
