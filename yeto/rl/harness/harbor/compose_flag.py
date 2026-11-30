"""Per-trial FLAG for Harbor compose interpolation, without ``os.environ``.

Harbor's ``DockerEnvironment._compose_env_vars`` builds the ``docker compose``
process environment from ``os.environ`` plus the task and persistent env.
``BaseEnvironment`` drops unknown constructor kwargs, so
``compose_interpolation_env`` never reaches the plain ``docker`` provider.
A sampler runs many trials in one process, so a process-wide ``FLAG`` is wrong.

:func:`compose_flag` publishes the trial's literal on a :class:`contextvars.ContextVar`
for the create/run of that trial. :func:`install_docker_compose_flag_hook` merges
that mapping into the dict ``_compose_env_vars`` returns. The dict is a copy:
``os.environ`` and the main-container startup env stay unchanged.
``RemoteDockerEnvironment`` still reads ``compose_interpolation_env`` itself
and applies it after this hook.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

_COMPOSE_FLAG: contextvars.ContextVar[Mapping[str, str] | None] = contextvars.ContextVar(
    "yeto_harbor_compose_flag", default=None,
)


def current_compose_flag() -> Mapping[str, str] | None:
    """The compose-only env for this task, or ``None`` outside :func:`compose_flag`."""
    return _COMPOSE_FLAG.get()


def install_docker_compose_flag_hook() -> None:
    """Merge :func:`current_compose_flag` into ``DockerEnvironment._compose_env_vars``."""
    from harbor.environments.docker.docker import DockerEnvironment

    current = DockerEnvironment._compose_env_vars
    if getattr(current, "_yeto_compose_flag", False):
        return
    original = current

    def _compose_env_vars(self: object, include_os_env: bool = True) -> dict[str, str]:
        # Copy: the original dict must not be ``os.environ``, and FLAG stays out of it.
        env = dict(original(self, include_os_env=include_os_env))
        extra = _COMPOSE_FLAG.get()
        if extra:
            env.update(extra)
        return env

    _compose_env_vars._yeto_compose_flag = True  # type: ignore[attr-defined]
    DockerEnvironment._compose_env_vars = _compose_env_vars  # type: ignore[method-assign]


@contextmanager
def compose_flag(flag: str | None) -> Iterator[None]:
    """Publish ``FLAG`` for compose interpolation on this task only."""
    if not flag:
        yield
        return
    install_docker_compose_flag_hook()
    token = _COMPOSE_FLAG.set({"FLAG": flag})
    try:
        yield
    finally:
        _COMPOSE_FLAG.reset(token)
