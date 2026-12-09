"""Owner labels on Harbor trial containers and the stale-incarnation sweep.

A sampler process that is killed (exit 137, an in-place restart after a stall)
runs no teardown, so the trial containers it started on a remote sandbox host
(``provider: remote-docker``) keep running. The host's free room
(:class:`yeto.sandbox.gate.SandboxGate`) counts every running container, so
those orphans starve the next incarnation of the same shard.

Every trial container therefore carries its owner (``remote_docker_env``):

* ``ai.yeto.run``: the run (``YETO_SANDBOX_RUN_LABEL``);
* ``ai.yeto.shard``: the sampler id (``YETO_SANDBOX_SHARD``, set by the sampler);
* ``ai.yeto.inc``: the sampler process incarnation (``YETO_SAMPLER_INCARNATION``);
* ``ai.yeto.trial``: the trial's compose project (one per trial attempt).

:func:`sweep_stale` removes the containers (and their compose networks) whose
run and shard equal ours and whose incarnation is set and differs from ours.
A container of another run, another shard, without an incarnation label, or of
the current incarnation is never touched.

A replacement node continues a fenced shard in a new shard id (an NC pool:
``continues_shard``), so no later incarnation of the fenced shard ever starts.
:func:`sweep_shard` removes every container of such a predecessor shard; the
replacement sampler calls it once the predecessor left or was fenced.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

RUN_LABEL_ENV = "YETO_SANDBOX_RUN_LABEL"
SHARD_ENV = "YETO_SANDBOX_SHARD"
INCARNATION_ENV = "YETO_SAMPLER_INCARNATION"  # task_dispense.SAMPLER_INCARNATION_ENV

RUN_KEY = "ai.yeto.run"
SHARD_KEY = "ai.yeto.shard"
INC_KEY = "ai.yeto.inc"
TRIAL_KEY = "ai.yeto.trial"
PROJECT_KEY = "com.docker.compose.project"
OWNER_KEYS = (RUN_KEY, SHARD_KEY, INC_KEY, PROJECT_KEY)


@dataclass(frozen=True)
class Owner:
    run: str
    shard: str
    inc: str

    def is_stale(self, labels: Mapping[str, str]) -> bool:
        """``labels`` are a container of this run and shard, of another incarnation."""
        inc = str(labels.get(INC_KEY) or "")
        return (bool(self.run) and bool(self.shard) and labels.get(RUN_KEY) == self.run
                and labels.get(SHARD_KEY) == self.shard and bool(inc) and inc != self.inc)


def owner_from_env(environ: Mapping[str, str] | None = None) -> Owner | None:
    env = os.environ if environ is None else environ
    run = str(env.get(RUN_LABEL_ENV, "") or "").strip()
    shard = str(env.get(SHARD_ENV, "") or "").strip()
    if not run or not shard:
        return None
    return Owner(run=run, shard=shard, inc=str(env.get(INCARNATION_ENV, "") or "").strip())


def trial_labels(session: str | None = None, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The labels of one trial container (empty without a run label)."""
    env = os.environ if environ is None else environ
    run = str(env.get(RUN_LABEL_ENV, "") or "").strip()
    if not run:
        return {}
    labels = {RUN_KEY: run}
    for key, name in ((SHARD_KEY, SHARD_ENV), (INC_KEY, INCARNATION_ENV)):
        value = str(env.get(name, "") or "").strip()
        if value:
            labels[key] = value
    if session:
        labels[TRIAL_KEY] = str(session)
    return labels


def _remove(docker: Any, rows: list[dict[str, Any]]) -> int:
    docker.remove([r["id"] for r in rows])
    projects = sorted({r["labels"].get(PROJECT_KEY) for r in rows} - {None, ""})
    for project in projects:
        docker.remove_networks(f"label={PROJECT_KEY}={project}")
    return len(rows)


def sweep_shard(docker: Any, run: str, shard: str) -> int:
    """Remove every trial container (any incarnation) of ``run``'s ``shard`` and
    their compose networks: the orphans of a predecessor shard that left or was
    fenced (module doc); the number of containers removed."""
    run, shard = str(run or "").strip(), str(shard or "").strip()
    if not run or not shard:
        return 0
    rows = docker.labelled_containers(OWNER_KEYS, f"label={RUN_KEY}={run}", f"label={SHARD_KEY}={shard}",
                                      all_=True)
    rows = [r for r in rows if r["labels"].get(RUN_KEY) == run and r["labels"].get(SHARD_KEY) == shard]
    if not rows:
        return 0
    n = _remove(docker, rows)
    logger.warning("sandbox: removed %d trial container(s) of run %s predecessor shard %s", n, run, shard)
    return n


def run_trial_containers(docker: Any, run: str) -> list[dict[str, Any]]:
    """Every trial container of ``run`` (any shard and incarnation, stopped ones
    too), each label checked again after the filter."""
    run = str(run or "").strip()
    if not run:
        return []
    rows = docker.labelled_containers(OWNER_KEYS, f"label={RUN_KEY}={run}", all_=True)
    return [r for r in rows if r["labels"].get(RUN_KEY) == run]


def sweep_run(docker: Any, run: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Remove every trial container of ``run`` and the compose networks of their
    trials (``yeto sandbox teardown`` / ``yeto rl down``): a pool stop kills the
    samplers, which run no teardown, so their trial containers and networks stay.
    Containers of another run or without the run label are never touched.
    Returns ``{"containers": ids, "networks": compose projects}``."""
    rows = run_trial_containers(docker, run)
    projects = sorted({r["labels"].get(PROJECT_KEY) for r in rows} - {None, ""})
    if rows and not dry_run:
        _remove(docker, rows)
        logger.warning("sandbox: removed %d trial container(s) of run %s", len(rows), run)
    return {"containers": [r["id"] for r in rows], "networks": projects}


def _id_excluded(container_id: str, excluded_ids: set[str]) -> bool:
    if not excluded_ids or not container_id:
        return False
    if container_id in excluded_ids:
        return True
    for eid in excluded_ids:
        if len(eid) >= 12 and (container_id.startswith(eid) or eid.startswith(container_id)):
            return True
    return False


def sweep_stale(docker: Any, owner: Owner | None, *,
                exclude_ids: Collection[str] = (),
                exclude_projects: Collection[str] = ()) -> int:
    """Remove ``owner``'s shard's containers of other incarnations and their
    compose networks; the number of containers removed.

    Containers whose id is in ``exclude_ids`` or whose compose project is in
    ``exclude_projects`` are preserved (used during durable restart recovery to
    protect live sandboxes before reattach).
    """
    if owner is None or not owner.inc:
        return 0
    rows = docker.labelled_containers(OWNER_KEYS, f"label={RUN_KEY}={owner.run}",
                                      f"label={SHARD_KEY}={owner.shard}", all_=True)
    excluded_ids = {str(x).strip() for x in exclude_ids if str(x).strip()}
    excluded_projects = {str(x).strip() for x in exclude_projects if str(x).strip()}
    stale = [
        r for r in rows
        if owner.is_stale(r["labels"])
        and not _id_excluded(str(r.get("id") or ""), excluded_ids)
        and str(r["labels"].get(PROJECT_KEY) or "") not in excluded_projects
    ]
    if not stale:
        return 0
    _remove(docker, stale)
    logger.warning("sandbox: removed %d trial container(s) of run %s shard %s from earlier incarnations %s",
                   len(stale), owner.run, owner.shard, sorted({r["labels"].get(INC_KEY) for r in stale}))
    return len(stale)
