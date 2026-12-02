"""Sandbox sizes for AgentENV compose tasks.

A compose trial runs an inner dockerd (containerd + the plain snapshotter) and
then one container per service, so the microVM needs room for the daemon plus
every service on top of what the task declares.  The size is the larger of the
decoration and that floor -- published compose files were written for a shared
docker host and routinely declare nothing.  It only grows: a task that asks for
more than the floor keeps its number.

The ceiling is what one AgentENV microVM may be handed; above it the task is
rejected before a sandbox is paid for (:class:`ComposeDefinitionError`, a task
error, not a retryable infra one).

The planner's per-service constants live in :mod:`.agentenv_compose`; they are
imported lazily so this module imports while that one is still landing.
"""

from __future__ import annotations

import math

MAX_CPUS = 32
MAX_MEMORY_MB = 65536


def compose_sizes(*, declared_cpus: float | None, declared_memory_mb: int | None,
                  service_count: int) -> tuple[int, int]:
    """``(cpus, memory_mb)`` for a compose microVM with ``service_count`` services."""
    from .agentenv_compose import (
        CPUS_PER_SERVICE,
        MEMORY_MB_PER_SERVICE,
        MIN_COMPOSE_CPUS,
        MIN_COMPOSE_MEMORY_MB,
        ComposeDefinitionError,
    )

    if service_count < 1:
        raise ComposeDefinitionError("a compose project needs at least one service")
    extra = service_count - 1
    # ceil: a fractional declaration must not come back smaller than it asked for.
    cpus = max(math.ceil(float(declared_cpus or 0)), MIN_COMPOSE_CPUS + CPUS_PER_SERVICE * extra)
    memory_mb = max(int(declared_memory_mb or 0), MIN_COMPOSE_MEMORY_MB + MEMORY_MB_PER_SERVICE * extra)
    if cpus > MAX_CPUS:
        raise ComposeDefinitionError(
            f"{service_count} compose services need {cpus} vCPU, above the {MAX_CPUS} a microVM can be "
            "given; lower [environment].cpus or split the project")
    if memory_mb > MAX_MEMORY_MB:
        raise ComposeDefinitionError(
            f"{service_count} compose services need {memory_mb} MiB, above the {MAX_MEMORY_MB} MiB a "
            "microVM can be given; lower [environment].memory_mb or split the project")
    return cpus, memory_mb
