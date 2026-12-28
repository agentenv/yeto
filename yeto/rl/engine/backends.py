"""Training-backend registry.

One table maps a backend name to the adapter modules the neutral code needs.
The core, the launcher and the CLI look modules up here by *role* and load
them with ``importlib`` -- they never ``import`` an adapter statically, which
is what the boundary check (``tests/test_import_boundaries.py``) enforces.

Which backend is active:

* the launcher / CLI pass ``--rl-backend`` (default ``miles``);
* processes the adapter starts (rollout Ray actors, codex subprocesses) read
  the environment variable ``YETO_RL_BACKEND``; when it is unset the backend is
  ``miles``, exactly today's behaviour (revisit once verl is complete:
  requiring an explicit backend may be better then).

A name that is not in the table raises :class:`UnknownBackend` ("not registered").
``verl`` is registered since rl-verl-backend group 1.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from types import ModuleType
from typing import Mapping

BACKEND_ENV = "YETO_RL_BACKEND"
DEFAULT_BACKEND = "miles"
# Names the CLI accepts; a known-but-unregistered name fails with "not registered"
# at launch instead of argparse's generic "invalid choice".
KNOWN_BACKENDS = ("miles", "verl")


class UnknownBackend(RuntimeError):
    """The requested training backend has no registered adapter."""


@dataclass(frozen=True)
class BackendEntry:
    name: str
    package: str
    # role -> module path inside the adapter.  Roles used by neutral code:
    #   rollout_meta  policy token / round counters in the rollout process (4.11)
    #   entry         island entry, capabilities, Ray connect (launcher, stage W)
    #   placement     placement request type (launcher)
    #   elastic_hook  --rl-elastic recommend flags (CLI, launcher)
    #   rollout       rollout pool (test-only fault injection env names)
    #   publish       publisher (test-only fault injection env names)
    #   algorithm_flags  AlgorithmSpec -> backend argv (critic warmup)
    #   selection_argv   facts read from pass-through backend argv (--rl-engine matrix)
    #   launch_flags  island-entry flag spellings of the neutral layout (launcher)
    #   run_config_rules  backend-only checks of resolve_rl_run_config (ref-load format, divisibility)
    #   nemotron_h_recipe  check_provider / model_flags of a Nemotron-H (hybrid Mamba) provider
    #   binding       neutral name -> backend binding check (4.4a)
    #   identity      BackendIdentity of this adapter (phase 5)
    #   image         Modal-built engine image recipe (verl: ``verl-build:<commit>``)
    #   policy_age    SUPPORT: PolicyAgeSupport (agentic-rollout-utilization 2.1/6.3)
    #   offpolicy_correction  correction_mapping(spec) + FORBIDDEN (rl-offpolicy-correction
    #                 -passthrough; neutral side: yeto.rl.engine.offpolicy_correction)
    #   expert_selection  ExpertSelection (partial-expert selection files; init_from_release)
    #   pins          the pinned engine source and image_miles_commit (launcher, run manifest)
    #   kimi_k31_model  Kimi-K3.1 shape constants (launch checks, memory / cut estimates)
    #   kimi_k31_layout  offline full-parameter layout of a Kimi-K3.1 synced island (--fragments check)
    roles: Mapping[str, str] = field(default_factory=dict)


_MILES = "yeto.rl.adapters.miles"
_VERL = "yeto.rl.adapters.verl"
_REGISTRY: dict[str, BackendEntry] = {
    "miles": BackendEntry("miles", _MILES, {
        "rollout_meta": f"{_MILES}.rollout_meta_hook",
        "entry": f"{_MILES}.entry",
        "placement": f"{_MILES}.placement",
        "elastic_hook": f"{_MILES}.elastic_hook",
        "rollout": f"{_MILES}.rollout",
        "publish": f"{_MILES}.publish",
        "algorithm_flags": f"{_MILES}.algorithm_flags",
        "selection_argv": f"{_MILES}.selection_argv",
        "launch_flags": f"{_MILES}.launch_flags",
        "run_flags": f"{_MILES}.run_flags",
        "run_config_rules": f"{_MILES}.run_config_rules",
        "nemotron_h_recipe": f"{_MILES}.models.nemotron_h",
        "binding": f"{_MILES}.binding",
        "identity": f"{_MILES}.identity",
        "policy_age": f"{_MILES}.policy_age",
        "swe_session": f"{_MILES}.swe_session",
        "offpolicy_correction": f"{_MILES}.offpolicy_correction",
        "expert_selection": f"{_MILES}.models.partial_experts.selection",
        "pins": f"{_MILES}.pins",
        "kimi_k31_model": f"{_MILES}.models.kimi_k31.model",
        "kimi_k31_layout": f"{_MILES}.models.kimi_k31.layout",
    }),
    # rl-verl-backend: FSDP2 + vLLM islands, and the Megatron engine
    # island (EP/TP/PP); codex/elastic-pool roles are not provided yet and
    # fail with "does not provide" when asked for.
    "verl": BackendEntry("verl", _VERL, {
        "rollout_meta": f"{_VERL}.rollout_meta_hook",
        "entry": f"{_VERL}.entry",
        "elastic_hook": f"{_VERL}.elastic_hook",
        "launch_flags": f"{_VERL}.launch_flags",
        "run_config_rules": f"{_VERL}.run_config_rules",
        "binding": f"{_VERL}.binding",
        "identity": f"{_VERL}.identity",
        "image": f"{_VERL}.image",
        "pins": f"{_VERL}.pins",
        "policy_age": f"{_VERL}.policy_age",
        "offpolicy_correction": f"{_VERL}.offpolicy_correction",
        # the Megatron engine island's roles
        "nemotron_h_recipe": f"{_VERL}.nemotron_h",
        "placement": f"{_VERL}.placement",
        "rollout": f"{_VERL}.rollout",
        "publish": f"{_VERL}.publish_role",
    }),
}


def registered() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def active_name(name: str | None = None) -> str:
    """``name`` if given, else ``$YETO_RL_BACKEND``, else ``miles``."""

    return name or os.environ.get(BACKEND_ENV) or DEFAULT_BACKEND


def get(name: str | None = None) -> BackendEntry:
    resolved = active_name(name)
    try:
        return _REGISTRY[resolved]
    except KeyError:
        raise UnknownBackend(
            f"training backend {resolved!r} is not registered (registered: "
            f"{', '.join(registered())}); see yeto/rl/engine/backends.py") from None


def module(role: str, name: str | None = None) -> ModuleType:
    """Import the adapter module that plays ``role`` for backend ``name``."""

    entry = get(name)
    try:
        path = entry.roles[role]
    except KeyError:
        raise UnknownBackend(f"training backend {entry.name!r} does not provide {role!r}") from None
    return importlib.import_module(path)


def capabilities(name: str | None = None) -> frozenset[str]:
    """The capabilities backend ``name`` declares (its ``identity`` module's
    ``CAPABILITIES``; constants in :mod:`yeto.rl.engine.backend_identity`); empty
    for a backend that declares none."""

    if "identity" not in get(name).roles:  # raises UnknownBackend for a name not registered
        return frozenset()
    return frozenset(getattr(module("identity", name), "CAPABILITIES", ()))


def register(entry: BackendEntry) -> None:
    """Add a backend (tests; a new adapter adds its row to ``_REGISTRY``)."""

    _REGISTRY[entry.name] = entry


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)
