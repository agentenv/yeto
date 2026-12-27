"""Harbor's pi agent pointed at yeto's records proxy; see :mod:`.pi_config`."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.installed.node_install import nvm_node_install_snippet
from harbor.agents.installed.pi import Pi

from yeto.sandbox.handle import DURABLE_AGENT_MODE, DetachedAgentSentinel, poll_detached_agent

from .pi_config import DEFAULT_HTTP_IDLE_TIMEOUT_S, DEFAULT_MAX_RETRIES, UNBOUNDED_CONTEXT_WINDOW, setup_command
from .pins import PI_PACKAGE, PI_VERSION


class YetoPi(Pi):
    """Harbor's ``Pi`` with two changes.

    * ``install``: the package pi is published under now (Harbor's agent
      installs ``@mariozechner/pi-coding-agent``, deprecated upstream in favour
      of :data:`~.pins.PI_PACKAGE`), at the pinned version by default.
    * ``run``: writes pi's ``models.json`` / ``settings.json`` first, then runs
      Harbor's command unchanged (or detached under :class:`DetachedAgentSentinel`
      when durable mode is enabled). The model name must be ``yeto/<model>``, so
      Harbor's ``--provider`` selects the ``yeto`` provider and copies no host
      API key into the sandbox.
    """

    def __init__(self, *args: Any, max_tokens: int, context_window: int = UNBOUNDED_CONTEXT_WINDOW,
                 http_idle_timeout_s: int = DEFAULT_HTTP_IDLE_TIMEOUT_S, max_retries: int = DEFAULT_MAX_RETRIES,
                 durable: bool = False, sentinel_poll_s: float = 1.5, reasoning: bool = True,
                 offline: bool = False, no_network: bool = False, tarball: str | None = None,
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._reasoning = reasoning
        self._tarball = tarball or self._get_env("HARBOR_PI_TARBALL")
        # Trial injects PI_OFFLINE into extra_env to suppress runtime update checks.
        self._offline = (offline or no_network or bool(self._tarball)
                         or os.environ.get("HARBOR_PI_OFFLINE") == "1" or os.environ.get("PI_OFFLINE") == "1")
        self._max_tokens = int(max_tokens)
        self._context_window = int(context_window)
        self._http_idle_timeout_s = int(http_idle_timeout_s)
        self._max_retries = int(max_retries)
        self._durable = bool(durable)
        self._sentinel_poll_s = float(sentinel_poll_s)

    def _select_pi(self) -> str:
        """Find the same runnable pair for both installation checks and Harbor's command."""
        version = self._version or PI_VERSION
        if not re.fullmatch(r"[a-zA-Z0-9.+_-]+", version):
            raise ValueError("invalid pi version")
        return (
            'pi_path=$PATH; pi_found=0; '
            'for bin in "$HOME/.local/yeto-pi/bin" "$HOME/.local/yeto-pi" "" '
            '"${NVM_DIR:-$HOME/.nvm}"/versions/node/*/bin; do '
            'export PATH="${bin:+$bin:}$pi_path"; '
            'if node --version >/dev/null 2>&1 && command -v pi >/dev/null && '
            f'[ "$(PI_OFFLINE=1 pi --version 2>/dev/null | tail -n1)" = "{version}" ]; '
            'then pi_found=1; break; fi; done; [ "$pi_found" = 1 ]'
        )

    def preinstalled_command(self) -> str:
        return self._select_pi()

    def get_version_command(self) -> str:
        return self._select_pi() + " && pi --version"

    async def exec_as_agent(self, environment: Any, command: str, **kwargs: Any) -> Any:
        # Harbor's pinned run command unconditionally sources nvm, even on a PATH-only image.
        prefix = ". ~/.nvm/nvm.sh; "
        execute = super().exec_as_agent
        if not command.startswith(prefix):
            return await execute(environment, command=command, **kwargs)
        command = self._select_pi() + " && " + command[len(prefix):]
        if not (self._durable or DURABLE_AGENT_MODE.get()):
            return await execute(environment, command=command, **kwargs)
        sentinel = DetachedAgentSentinel()
        launched = await execute(environment, command=sentinel.wrap_command(command), **kwargs)
        status = await poll_detached_agent(
            # A transient probe failure is interpreted by the sentinel's missing-grace logic.
            lambda cmd: environment.exec(command=cmd, env=kwargs.get("env")),
            sentinel,
            poll_s=self._sentinel_poll_s,
        )
        rc = status.exit_code if status.state == "exited" and status.exit_code is not None else 1
        result = type(launched)(stdout=launched.stdout, stderr=launched.stderr, return_code=rc)
        if rc != 0:
            classify = getattr(self, "_classify_exec_error", None)
            if classify is not None:
                raise classify(command, result)
            raise NonZeroAgentExitCodeError(f"Detached pi {status.state} (exit {rc}): {command}")
        return result

    async def install(self, environment: Any) -> None:
        # environment.exec defaults to Harbor's task user, just like exec_as_agent.
        check = await environment.exec(command=self.preinstalled_command())
        if check.return_code == 0:
            return
        if self._tarball:
            bundle = Path(self._tarball).expanduser()
            if not bundle.is_file():
                raise RuntimeError(f"offline pi bundle does not exist: {bundle}")
            remote = f"/tmp/yeto-pi-{uuid.uuid4().hex}.tar"
            root = getattr(self, "exec_as_root", None)
            cleanup = f"rm -f {remote} 2>/dev/null || true"
            try:
                await environment.upload_file(bundle, remote)
                if root is not None:
                    await root(environment, command=f"chmod 0644 {remote}")
                await self.exec_as_agent(environment, command=(
                    f"set -e; trap '{cleanup}' EXIT; "
                    'mkdir -p "$HOME/.local/yeto-pi"; '
                    f'tar -xf {remote} -C "$HOME/.local/yeto-pi"; '
                    + self.preinstalled_command()))
            except Exception as error:
                raise RuntimeError(f"offline pi installation failed for {bundle}: {error}") from error
            finally:
                # Uploads can be root-owned in sticky /tmp, even for non-root tasks.
                try:
                    await (root or self.exec_as_agent)(environment, command=cleanup)
                except Exception:
                    pass
            return
        if (self._offline or getattr(environment, "_network_disabled", False)
                or getattr(environment, "network_disabled", False)):
            raise RuntimeError("offline pi installation needs preinstalled node and pi or HARBOR_PI_TARBALL")
        await self.exec_as_root(environment, command="apt-get update && apt-get install -y curl",
                                env={"DEBIAN_FRONTEND": "noninteractive"})
        await self.exec_as_agent(environment, command=(
            f"set -euo pipefail; {nvm_node_install_snippet()} && "
            f"npm install -g {PI_PACKAGE}@{self._version or PI_VERSION} && pi --version"))

    def config_command(self) -> str:
        if not self.model_name or "/" not in self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")
        return setup_command(self.model_name.split("/", 1)[1], self._max_tokens,
                             context_window=self._context_window, reasoning=self._reasoning,
                             http_idle_timeout_s=self._http_idle_timeout_s, max_retries=self._max_retries)

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        await self.exec_as_agent(environment, command=self.config_command())
        await super().run(instruction, environment, context)
