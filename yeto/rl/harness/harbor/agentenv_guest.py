"""Per-service Compose operations on an agentenv compose sandbox.

Harbor's :class:`DinDComposeOps` already carries every container-level
operation (compose exec, two-hop copies, per-service download, stop).  Here we
only supply its primitives: guest commands go straight through
``AgentenvSandbox.vm_exec`` and file transfers through its direct upload /
download, because the microVM *is* the DinD host.

Main-service execs match :class:`SbxCompose`: a non-login bash, an explicit
``umask 022``, the task workdir and the resolved user/persistent env; sidecar
execs run POSIX ``sh`` with nothing from main.
"""

from __future__ import annotations

import asyncio
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, override

from harbor.constants import MAIN_SERVICE_NAME
from harbor.environments.base import ExecResult
from harbor.environments.dind_compose import DinDComposeOps

if TYPE_CHECKING:
    from .agentenv_env import AgentenvEnvironment
    from .agentenv_sandbox import AgentenvSandbox


class ComposeGuest(DinDComposeOps):
    """A compose project's per-service surface inside one agentenv microVM."""

    _MAIN_LOGIN_SHELL: ClassVar[bool] = False

    def __init__(self, environment: AgentenvEnvironment, sandbox: AgentenvSandbox,
                 *, project_name: str) -> None:
        self._env = environment
        self._sandbox = sandbox
        self._project = project_name

    # -- primitives ----------------------------------------------------------

    def _compose_command(self, subcommand: list[str]) -> list[str]:
        from .agentenv_compose import GUEST_COMPOSE_PATH

        # Clean env: the guest envd environment must not steer Compose.
        return ["/usr/bin/env", "-i",
                "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "HOME=/root", "COMPOSE_ANSI=never",
                "/usr/local/bin/docker", "compose", "--project-name", self._project,
                "--env-file", "/dev/null", "--file", GUEST_COMPOSE_PATH, *subcommand]

    @override
    async def _compose_exec(self, subcommand: list[str],
                            timeout_sec: int | None = None) -> ExecResult:
        return await self._guest_command(shlex.join(self._compose_command(subcommand)),
                                         timeout_sec)

    @override
    async def _host_exec(self, command: str, timeout_sec: int | None = None) -> ExecResult:
        return await self._guest_command(command, timeout_sec)

    async def _guest_command(self, command: str, timeout_sec: int | None = None) -> ExecResult:
        out = await self._sandbox.vm_exec(command, timeout_s=timeout_sec)
        return ExecResult(stdout=out.stdout, stderr=out.stderr, return_code=out.return_code)

    @override
    async def _stage_file_to_host(self, source_path: Path | str, host_path: str) -> None:
        await self._sandbox.upload_bytes(Path(source_path).read_bytes(), host_path)

    @override
    async def _stage_dir_to_host(self, source_dir: Path | str, host_dir: str) -> None:
        await self._sandbox.upload_dir(Path(source_dir), host_dir)

    @override
    async def _fetch_file_from_host(self, host_path: str, target_path: Path | str) -> None:
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(await self._sandbox.download_bytes(host_path))

    @override
    async def _fetch_dir_from_host(self, host_dir: str, target_dir: Path | str) -> None:
        # The directory may not exist yet (compose cp creates it on the copy).
        await asyncio.to_thread(Path(target_dir).mkdir, parents=True, exist_ok=True)
        await self._sandbox.download_dir(host_dir, Path(target_dir))

    # -- main exec defaults --------------------------------------------------

    @override
    async def exec(self, command: str, cwd: str | None = None,
                   env: dict[str, str] | None = None, timeout_sec: int | None = None,
                   user: str | int | None = None, *,
                   service: str | None = None) -> ExecResult:
        if service is None or service == MAIN_SERVICE_NAME:
            cwd = cwd or self._env.task_env_config.workdir
            env = self._env._merge_env(env)
            user = self._env._resolve_user(user)
            # Docker exec inherits a permissive umask; a non-login shell keeps
            # the image's PATH but must re-establish the login default itself.
            command = f"umask 022; {command}"
        return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec,
                                  user=user, service=service)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ComposeGuest(project={self._project!r}, sandbox={self._sandbox.sandbox_id!r})"
