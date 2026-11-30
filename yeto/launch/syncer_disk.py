"""Disk the strict syncer's checkpoints need on the syncer host.

The syncer (``syncer/src/state.rs``, ``CheckpointSnapshot::write_to``) writes, per
trainable role, every synced parameter twice in f32 (params + outer momentum: 8 bytes
per parameter), plus one more f32 accumulator per parameter with the Delayed Nesterov
outer optimizer. A checkpoint is written atomically: streamed into ``<path>.tmp``,
fsynced and renamed over ``<path>`` (``CheckpointSnapshot::persist``), so while the
next checkpoint is written the previous one and the temporary both sit on the disk:
two full copies. Evaluation checkpoints (``--rl-sync-checkpoint-at-steps``) are kept as
``<path>.step-<t>``, one full copy each.

:func:`estimate` sizes it from the model (the same synced-parameter count as the
downlink estimate, :mod:`yeto.launch.downlink_demand`); :func:`check` compares it with
the free space of the checkpoint's filesystem (the on-site syncer service, before it
starts its syncer); :func:`requirement_line` is the dry-run's line for a syncer host the
control machine cannot look at.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Sequence

GIB = float(1 << 30)
F32_BYTES = 4
# headroom over the two copies of an atomic write (tape, logs, a sidecar): a warning only
WARN_MARGIN = 0.5


CHECK_ENV = "YETO_SYNCER_DISK_CHECK"  # "off": the on-site syncer service skips the check


def enabled(environ: Any = None) -> bool:
    return (os.environ if environ is None else environ).get(CHECK_ENV, "").strip().lower() != "off"


def estimate(args: Any) -> dict[str, Any] | None:
    """The syncer checkpoint record of a synced RL launch, or None when no syncer runs
    or the model's size is unknown here. ``ckpt_bytes``: one checkpoint of every role;
    ``eval_bytes``: the evaluation checkpoints kept; ``peak_bytes``: the most the
    checkpoints hold on the disk at once (two copies during a write, plus the eval ones)."""
    from .downlink_demand import downlink_demand
    from .syncer import outer_delayed_nesterov_period, rl_role_syncers

    try:
        rec = downlink_demand(args)
    except Exception:  # noqa: BLE001 - an estimate only
        return None
    if not rec or not rec.get("estimated"):
        return None
    try:
        roles = len(rl_role_syncers(args)) or 1
    except Exception:  # noqa: BLE001 - a launch without RL roles: the actor's
        roles = 1
    try:
        nesterov = outer_delayed_nesterov_period(args) is not None
    except ValueError:
        nesterov = False
    per_param = F32_BYTES * (3 if nesterov else 2)
    params = int(rec["synced_params"])
    ckpt = params * per_param * roles
    try:
        from .syncer import _syncer_checkpoint_at_steps

        evals = len(_syncer_checkpoint_at_steps(args) or ())
    except Exception:  # noqa: BLE001 - none listed
        evals = 0
    return {"synced": rec.get("synced"), "synced_params": params, "roles": roles,
            "bytes_per_param": per_param, "ckpt_bytes": ckpt, "eval_checkpoints": evals,
            "eval_bytes": ckpt * evals, "peak_bytes": 2 * ckpt + ckpt * evals}


def _gib(n: float) -> str:
    return f"{n / GIB:.1f} GiB"


def _what(est: dict[str, Any]) -> str:
    roles = f" x {est['roles']} roles" if est["roles"] > 1 else ""
    evals = (f", plus {est['eval_checkpoints']} evaluation checkpoint(s) kept ({_gib(est['eval_bytes'])})"
             if est["eval_checkpoints"] else "")
    return (f"one syncer checkpoint is ~{_gib(est['ckpt_bytes'])} ({est['synced_params'] / 1e9:.2f}B "
            f"{est['synced']} params x {est['bytes_per_param']} bytes f32{roles}); an atomic write keeps the "
            f"previous checkpoint and the new temporary on disk together (2 copies){evals}")


def requirement_line(args: Any, host: str) -> str | None:
    """The dry-run line for an on-site syncer service's host (None: no estimate)."""
    est = estimate(args)
    if est is None:
        return None
    return (f"fleet: syncer disk: needs at least {_gib(est['peak_bytes'])} free on {host} for "
            f"~/yeto-output (the service's workdir home): {_what(est)}. The service refuses to start with less; "
            "check it there (`df -h`), this dry run cannot")


def _existing_bytes(paths: Sequence[str]) -> int:
    total = 0
    for path in paths:
        try:
            total += Path(path).stat().st_size
        except OSError:
            pass
    return total


def _free_bytes(directory: str, statvfs: Callable[[str], Any]) -> int:
    here = Path(directory)
    while not here.exists() and here != here.parent:  # the checkpoint's directory is made by the syncer
        here = here.parent
    st = statvfs(str(here))
    return int(st.f_bavail) * int(st.f_frsize)


def check(args: Any, checkpoints: Sequence[str], *, statvfs: Callable[[str], Any] = os.statvfs,
          est: dict[str, Any] | None = None) -> tuple[str | None, str | None]:
    """``(refusal, warning)`` for the syncer's checkpoints at ``checkpoints`` (absolute
    paths). The checkpoints already there are counted as space the next write reuses
    (the previous copy is on the disk already). Refused when the free space is below
    what the checkpoints still need at their peak; a warning within :data:`WARN_MARGIN`
    of one checkpoint above it. ``(None, None)``: no estimate, or room enough."""
    est = est if est is not None else estimate(args)
    if est is None or not checkpoints:
        return None, None
    existing = _existing_bytes(checkpoints)
    need = max(0, est["peak_bytes"] - existing)
    directory = str(Path(checkpoints[0]).parent)
    try:
        free = _free_bytes(directory, statvfs)
    except OSError as error:
        return None, f"cannot read the free space of {directory} ({error}); syncer checkpoint disk not checked"
    head = (f"{_what(est)}; ~{_gib(existing)} of checkpoints are there already, so the checkpoints need "
            f"~{_gib(need)} more, and {directory} has {_gib(free)} free")
    if free < need:
        return (f"syncer disk: {head}. The syncer would fail its next checkpoint with 'No space left on device' "
                f"(the islands' leases then run out and each catches up again). Free or add at least "
                f"{_gib(need - free)} on that filesystem (grow the root disk, or run the service with a "
                "WorkingDirectory on a larger volume), then start the service again"), None
    if free < need + WARN_MARGIN * est["ckpt_bytes"]:
        return None, (f"syncer disk: {head}: less than {WARN_MARGIN:g} checkpoint of headroom for the tape and "
                      "logs; consider a larger volume")
    return None, None


def vm_disk_warning(args: Any) -> str | None:
    """A syncer VM ordered with ``--syncer-disk-gib`` below the checkpoints' peak (None:
    unset, the cloud's default disk, or room enough)."""
    gib = getattr(args, "syncer_disk_gib", None)
    if gib is None:
        return None
    est = estimate(args)
    if est is None or int(gib) * GIB >= est["peak_bytes"] + WARN_MARGIN * est["ckpt_bytes"]:
        return None
    return (f"[preflight] WARNING: --syncer-disk-gib {int(gib)}: {_what(est)}: the syncer VM's disk needs at least "
            f"{_gib(est['peak_bytes'] + WARN_MARGIN * est['ckpt_bytes'])} (the OS takes some of it too)")
