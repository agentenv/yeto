"""Common eviction settings used by run configs, providers and session hosts."""

from collections.abc import Mapping
from typing import Any

ALIASES = ("evictable", "spot", "use_spot")


def eviction_choice(options: Mapping[str, Any], where: str) -> bool | None:
    """Return the explicit choice, preserving an omitted setting for provider defaults."""
    choices = {key: options[key] for key in ALIASES if key in options}
    for key, value in choices.items():
        if not isinstance(value, bool):
            raise ValueError(f"{where}.{key} must be true or false")
    if "gpu_pool" in options:
        if options["gpu_pool"] not in ("preemptible", "on_demand"):
            raise ValueError(f"{where}.gpu_pool must be preemptible or on_demand")
        choices["gpu_pool"] = options["gpu_pool"] == "preemptible"
    if len(set(choices.values())) > 1:
        raise ValueError(f"{where} has conflicting eviction settings ({', '.join(choices)})")
    return next(iter(choices.values()), None)
