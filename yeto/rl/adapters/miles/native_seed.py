"""Opt-in assertions for the SWE trainer's native optimizer seed."""

from __future__ import annotations

import os
import re

SEED_ENV = "YETO_SWE_NATIVE_SEED"


def native_seed() -> tuple[int, int] | None:
    """Expected optimizer updates and scheduled samples, set on the trainer island."""
    value = os.environ.get(SEED_ENV)
    if value is None:
        return None
    if not re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", value):
        raise ValueError(f"{SEED_ENV} must be positive Adam steps and scheduler samples, e.g. 18:2304")
    step, samples = map(int, value.split(":"))
    if samples % step:
        raise ValueError(f"{SEED_ENV} scheduler samples must be a multiple of Adam steps")
    return step, samples
