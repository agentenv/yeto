"""Harbor's docker environment on a docker daemon of another host.

Harbor's ``DockerEnvironment`` declares ``mounted=True``: the trial's log
directories (``/logs/agent``, ``/logs/verifier``) are bind mounts of the trial
directory on the host that runs the trial, and the verifier's reward is read
from there. With ``DOCKER_HOST=ssh://user@host`` the docker CLI talks to the
remote daemon, but a bind mount then names a directory on the *remote* host:
the reward never reaches the trial process and every trial ends without a
verifier result.

:class:`RemoteDockerEnvironment` is the same environment with these changes:
``capabilities.mounted`` is false, so Harbor's ``Trial`` downloads the agent
and verifier directories (``docker compose cp``, through ``DOCKER_HOST``), as
for its cloud providers; the mount targets are created inside the container
without a bind volume; and per-trial compose interpolation vars (below) are
injected into the compose CLI environment only. Everything else (build,
compose, exec, upload, teardown) is Harbor's code.

The daemon comes from the process environment (``DOCKER_HOST``); every docker
CLI call of Harbor inherits it, so one trial process drives one sandbox host.
The trial host needs the docker CLI with the compose plugin; for ``ssh://`` a
non-interactive SSH login to the sandbox host (an ``ssh_config`` entry with
``ControlMaster`` keeps one connection for the many CLI calls).

``provider: remote-docker`` (:data:`.trial.CUSTOM_PROVIDERS`).

Per-trial ``FLAG`` (compose ``${FLAG}``) arrives as
``compose_interpolation_env`` (:data:`.trial.COMPOSE_INTERPOLATION_ENV`).
Harbor's ``_compose_env_vars`` otherwise has only ``os.environ`` and the
persistent env, and the persistent env is written onto the main service.
The kwarg is merged into the compose CLI environment and nowhere else, so
concurrent trials in one sampler process do not share a process-wide
``FLAG`` and the agent container does not see it. Harbor's plain ``docker``
provider drops the kwarg in ``BaseEnvironment.__init__``.
:func:`.compose_flag.install_docker_compose_flag_hook` covers that provider
from a per-task :class:`contextvars.ContextVar`; this override still applies
the kwarg on top, so remote-docker does not depend on the hook.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from harbor.environments.docker import write_mounts_compose_file
from harbor.environments.docker.docker import DockerEnvironment

from yeto.rl.agentic import HarnessConfigError
from yeto.rl.harness.harbor.trial import COMPOSE_INTERPOLATION_ENV
from yeto.sandbox.docker import DockerHost
from yeto.sandbox.handle import (
    ProbeResult,
    SandboxHandle,
    capture_docker_handle,
    probe_docker_handle,
    teardown_docker_handle,
)

DOCKER_HOST_ENV = "DOCKER_HOST"
# A run label on every sandbox container (``docker ps --filter label=ai.yeto.run=<run>``):
# teardown on a shared sandbox host removes only the containers of its own run.
RUN_LABEL_ENV = "YETO_SANDBOX_RUN_LABEL"
RUN_LABEL_KEY = "ai.yeto.run"


class RemoteDockerEnvironment(DockerEnvironment):
    """``DockerEnvironment`` without host bind mounts (module doc)."""

    def __init__(self, *args: Any, docker_host: str | None = None,
                 compose_interpolation_env: Mapping[str, str] | None = None, **kwargs: Any) -> None:
        # Compose-file interpolation only. Do not fold this into persistent env:
        # ``_write_env_compose_file`` copies that onto the main container.
        if compose_interpolation_env is not None and not isinstance(compose_interpolation_env, Mapping):
            raise HarnessConfigError(f"{COMPOSE_INTERPOLATION_ENV} must be a mapping")
        self._compose_interpolation_env = {
            str(key): str(value) for key, value in (compose_interpolation_env or {}).items()
        }
        # provider_kwargs {"docker_host": ...} (yeto sandbox validate, HARBOR_ENV_KWARGS): the docker CLI
        # reads DOCKER_HOST from the process environment, so a process drives one sandbox host
        if docker_host and not os.environ.get(DOCKER_HOST_ENV, "").strip():
            os.environ[DOCKER_HOST_ENV] = docker_host
        elif docker_host and os.environ[DOCKER_HOST_ENV].strip() != docker_host:
            raise HarnessConfigError(f"docker_host {docker_host} differs from {DOCKER_HOST_ENV}="
                                     f"{os.environ[DOCKER_HOST_ENV]}: one process drives one sandbox host")
        if not os.environ.get(DOCKER_HOST_ENV, "").strip():
            raise HarnessConfigError(f"provider remote-docker needs {DOCKER_HOST_ENV} (e.g. ssh://sbxdock@sandbox-host: a non-root user with rootless docker)")
        super().__init__(*args, **kwargs)
        self._reattached = False
        self._captured_container_id: str | None = None

    def _compose_env_vars(self, include_os_env: bool = True) -> dict[str, str]:
        """Compose CLI env, including per-trial interpolation vars.

        The returned dict is the environment of the ``docker compose`` process
        (where ``${FLAG}`` is substituted). It is not ``_startup_env`` and not
        ``_persistent_env``, which Harbor writes into the main container.
        Values here override a process-level ``FLAG`` and the ContextVar hook
        on ``DockerEnvironment`` so one sampler can run many trials at once.
        Plain ``docker`` never sees this kwarg; it reads the ContextVar only.
        """
        env = super()._compose_env_vars(include_os_env=include_os_env)
        env.update(self._compose_interpolation_env)
        return env

    @property
    def capabilities(self) -> Any:
        return super().capabilities.model_copy(update={"mounted": False})

    def _write_mounts_compose_file(self) -> Path:
        # The targets stay in self._mounts (start() creates them in the container); no volume binds them.
        self._cleanup_mounts_compose_file()
        import tempfile

        self._mounts_compose_temp_dir = tempfile.TemporaryDirectory()
        path = Path(self._mounts_compose_temp_dir.name) / "docker-compose-mounts.json"
        write_mounts_compose_file(path, [])
        # run / shard / incarnation / trial (yeto.sandbox.trial_labels): a later incarnation of
        # the same shard removes what a killed one left (sweep_stale)
        from yeto.sandbox.trial_labels import trial_labels  # noqa: PLC0415

        labels = trial_labels(getattr(self, "session_id", None))
        if labels:
            import json

            doc = json.loads(path.read_text())
            doc["services"]["main"]["labels"] = labels
            path.write_text(json.dumps(doc, indent=2))
        return path

    async def start(self, force_build: bool) -> None:
        if self._reattached:
            return
        await super().start(force_build)

    def capture_handle(self, *, trajectory_id: str = "", docker: Any = None) -> SandboxHandle | None:
        """Capture a serializable :class:`SandboxHandle` for this running trial container."""
        endpoint = os.environ.get(DOCKER_HOST_ENV, "").strip() or None
        host = docker if docker is not None else (DockerHost(endpoint) if endpoint else None)
        handle = capture_docker_handle(
            host,
            compose_project=str(getattr(self, "session_id", "") or ""),
            trajectory_id=trajectory_id or str(getattr(self, "session_id", "") or ""),
            endpoint=endpoint,
            workdir=getattr(getattr(self, "task_env_config", None), "workdir", None),
            container_id=self._captured_container_id,
        )
        if handle is not None:
            self._captured_container_id = handle.sandbox_id
        return handle

    @classmethod
    async def probe(cls, handle: SandboxHandle, *, timeout_s: float = 15.0,
                    docker: Any = None) -> ProbeResult:
        """Verify the container exists, is running, and matches run/shard/project ownership."""
        return await probe_docker_handle(handle, docker=docker, timeout_s=timeout_s)

    @classmethod
    async def reattach(cls, handle: SandboxHandle, *, verify: bool = True, timeout_s: float = 15.0,
                       docker: Any = None, **kwargs: Any) -> RemoteDockerEnvironment:
        """Reattach to an existing ``remote-docker`` trial container without running ``compose up``."""
        if handle.provider != "remote-docker":
            raise ValueError(f"RemoteDockerEnvironment.reattach expects remote-docker, got {handle.provider!r}")
        if verify:
            result = await cls.probe(handle, timeout_s=timeout_s, docker=docker)
            if not result.alive:
                raise RuntimeError(f"cannot reattach remote-docker sandbox {handle.sandbox_id}: {result.reason}")
        if handle.compose_project and "session_id" not in kwargs:
            kwargs["session_id"] = handle.compose_project
        if handle.endpoint and "docker_host" not in kwargs:
            kwargs["docker_host"] = handle.endpoint
        env = cls(**kwargs)
        env._reattached = True
        env._captured_container_id = handle.sandbox_id
        return env

    @classmethod
    async def teardown_handle(cls, handle: SandboxHandle, *, docker: Any = None) -> None:
        """Idempotently remove the trial container(s) and compose networks for ``handle``."""
        await teardown_docker_handle(handle, docker=docker)

    async def prepare_logs_for_host(self) -> None:
        """Nothing to chown: the trial host has no view of the container's files."""
