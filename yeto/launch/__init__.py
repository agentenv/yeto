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


def island_env_view(args, keys: Iterable[str] | None = None, *,
                    environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment a launch's trainer gets, as far as the launch options say: this
    process's environment (``environ``; None: ``os.environ``), then the inventory's node
    ``env`` (an ``ssh:`` trainer: a key every trainer node sets to the same value), then
    ``--island-env`` (every island, the bare-metal form), then ``--modal-env`` (a Modal
    island's own, applied after the island task env) — a later source wins, as on the
    island (``ssh_resident``'s env_order: inventory node env < ``--island-env``). ``keys``:
    only those names. A malformed ``KEY=VALUE`` item is skipped here (the launch's own
    parse, ``modal_islands.parse_modal_env``, refuses it with its message). Read by the
    launch checks that must see what the trainer sees (``k31_checks``)."""
    wanted = None if keys is None else set(keys)
    base = os.environ if environ is None else environ
    env = {k: v for k, v in base.items() if wanted is None or k in wanted}
    nodes = [n for n in getattr(args, "rl_node_inventory_nodes", None) or ()
             if not getattr(n, "roles", None) or "trainer" in n.roles]
    if nodes:
        shared = dict(getattr(nodes[0], "env", None) or {})
        for node in nodes[1:]:
            other = getattr(node, "env", None) or {}
            shared = {k: v for k, v in shared.items() if other.get(k) == v}
        env.update({str(k): str(v) for k, v in shared.items() if wanted is None or k in wanted})
    for flag in ("island_env", "modal_env"):
        for item in getattr(args, flag, None) or ():
            key, sep, value = str(item).partition("=")
            if sep and key and (wanted is None or key in wanted):
                env[key] = value
    return env
