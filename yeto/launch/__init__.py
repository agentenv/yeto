"""Launcher internals, split by responsibility.

``yeto.launcher`` keeps the entry points (``run``, ``dry_run_plan``) and the
orchestration; the modules here build what it launches. Dependencies point one
way: nothing in this package imports ``yeto.launcher``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _trainer_on_ssh(args) -> bool:
    """The launch's trainer runs on ``ssh:`` nodes: a trainer node in the inventory, or a
    non-sampler ``--gpu`` island on the ``ssh`` cloud."""
    nodes = [n for n in getattr(args, "rl_node_inventory_nodes", None) or ()
             if not getattr(n, "roles", None) or "trainer" in n.roles]
    if nodes:
        return True
    gpu = getattr(args, "gpu", None)
    if not isinstance(gpu, str) or not gpu:
        return False
    try:
        from ..gpu_spec import parse_gpu_spec
        from ..rl.engine import sample_roles

        specs = parse_gpu_spec(gpu)
        samplers = set(sample_roles.sampler_islands(args, len(specs)))
    except Exception:  # noqa: BLE001 - a malformed spec is refused by the launch's own parse
        return False
    return any(spec.cloud == "ssh" for m, spec in enumerate(specs) if m not in samplers)


def island_env_view(args, keys: Iterable[str] | None = None, *,
                    environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment a launch's trainer gets, as far as the launch options say. An
    ``ssh:`` trainer (:func:`_trainer_on_ssh`) gets the inventory's node ``env`` (a key every
    trainer node sets to the same value), then ``--island-env`` -- not this process's
    environment (the ssh island forwards only the island task's own variables) and not
    ``--modal-env`` (a Modal island's alone). Any other trainer: this process's environment
    (``environ``; None: ``os.environ``), then ``--island-env``, then ``--modal-env`` (a Modal
    island's own, applied after the island task env). A later source wins, as on the island
    (``ssh_resident``'s env_order: inventory node env < ``--island-env``). ``keys``: only those
    names. A malformed ``KEY=VALUE`` item is skipped here (the launch's own parse,
    ``modal_islands.parse_modal_env``, refuses it with its message). Read by every launch
    check that must see what the trainer sees (``k31_checks``, ``sample_roles.k31_release_lag``)."""
    wanted = None if keys is None else set(keys)
    ssh = _trainer_on_ssh(args)
    base = {} if ssh else (os.environ if environ is None else environ)
    env = {k: v for k, v in base.items() if wanted is None or k in wanted}
    nodes = [n for n in getattr(args, "rl_node_inventory_nodes", None) or ()
             if not getattr(n, "roles", None) or "trainer" in n.roles]
    if nodes:
        shared = dict(getattr(nodes[0], "env", None) or {})
        for node in nodes[1:]:
            other = getattr(node, "env", None) or {}
            shared = {k: v for k, v in shared.items() if other.get(k) == v}
        env.update({str(k): str(v) for k, v in shared.items() if wanted is None or k in wanted})
    for flag in ("island_env",) if ssh else ("island_env", "modal_env"):
        for item in getattr(args, flag, None) or ():
            key, sep, value = str(item).partition("=")
            if sep and key and (wanted is None or key in wanted):
                env[key] = value
    return env
