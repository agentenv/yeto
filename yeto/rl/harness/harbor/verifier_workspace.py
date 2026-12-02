"""Create the task workdir on a separate verifier before its exec.

The verifier image often has a different ``WORKDIR`` from ``task.toml``. Harbor
then runs the verifier with ``docker exec -w <workdir>``. If that directory
was never created, the exec fails before the test script runs.

``ensure_dirs`` is the wrong call: it uses ``exec()`` without ``cwd``, and
Docker adds ``-w <workdir>`` when the task workdir is set, so the mkdir never
runs. This hook execs ``mkdir`` with ``cwd="/"`` and ``user="root"``.

It does not copy the agent's files. Those stay on the task's artifact list.
The directory is created before artifact upload: Harbor copies declared
files back onto their original paths, and ``ensure_dirs`` cannot create the
workdir while ``docker exec -w`` still points at it.
"""

from __future__ import annotations

import contextvars
import shlex
from typing import Any

# True only while ``Trial._run_separate_verifier`` is on the stack.
_SEPARATE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "yeto_harbor_separate_verifier", default=False,
)


def in_separate_verifier() -> bool:
    """True while Harbor runs a separate verifier (inside ``Trial._run_separate_verifier``,
    the hook below): its environment never calls the policy model."""
    return _SEPARATE.get()


def task_workdir(verifier_env: Any) -> str | None:
    """Absolute-or-relative workdir from the verifier's task env, or ``None``."""
    config = getattr(verifier_env, "task_env_config", None)
    workdir = getattr(config, "workdir", None)
    if not isinstance(workdir, str):
        return None
    workdir = workdir.strip()
    if not workdir or workdir == "/":
        return None
    return workdir


def mkdir_workdir_command(workdir: str) -> str:
    """``mkdir -p`` and open the directory, quoted, run from ``/``."""
    quoted = shlex.quote(workdir)
    return f"mkdir -p {quoted} && chmod 777 {quoted}"


async def mkdir_task_workdir(verifier_env: Any) -> None:
    """Create the task workdir. Does not call ``ensure_dirs``."""
    workdir = task_workdir(verifier_env)
    if workdir is None:
        return
    await verifier_env.exec(mkdir_workdir_command(workdir), cwd="/", user="root")


async def upload_with_workdir(original: Any, handler: Any, target_env: Any, *args: Any,
                              **kwargs: Any) -> Any:
    """``ArtifactHandler.upload_artifacts`` wrapper: mkdir before the copy."""
    if _SEPARATE.get():
        await mkdir_task_workdir(target_env)
    return await original(handler, target_env, *args, **kwargs)


async def verify_with_workdir(original: Any, verifier: Any, *args: Any, **kwargs: Any) -> Any:
    """``Verifier.verify`` wrapper: mkdir only on the separate verifier."""
    if _SEPARATE.get():
        verifier_env = getattr(verifier, "environment", None)
        if verifier_env is not None:
            await mkdir_task_workdir(verifier_env)
    return await original(verifier, *args, **kwargs)


def install_verifier_workspace_hook() -> None:
    """Patch Harbor's separate-verifier path. Idempotent."""
    from harbor.trial.trial import Trial
    from harbor.verifier.verifier import Verifier

    if not getattr(Trial._run_separate_verifier, "_yeto_workdir", False):
        original_run = Trial._run_separate_verifier

        async def _run_separate_verifier(self: Any, *args: Any, **kwargs: Any) -> Any:
            token = _SEPARATE.set(True)
            try:
                return await original_run(self, *args, **kwargs)
            finally:
                _SEPARATE.reset(token)

        _run_separate_verifier._yeto_workdir = True  # type: ignore[attr-defined]
        Trial._run_separate_verifier = _run_separate_verifier  # type: ignore[method-assign]

    from harbor.trial.artifact_handler import ArtifactHandler

    if not getattr(ArtifactHandler.upload_artifacts, "_yeto_workdir", False):
        original_upload = ArtifactHandler.upload_artifacts

        async def upload_artifacts(self: Any, target_env: Any, *args: Any, **kwargs: Any) -> Any:
            return await upload_with_workdir(original_upload, self, target_env, *args, **kwargs)

        upload_artifacts._yeto_workdir = True  # type: ignore[attr-defined]
        ArtifactHandler.upload_artifacts = upload_artifacts  # type: ignore[method-assign]

    if getattr(Verifier.verify, "_yeto_workdir", False):
        return
    original_verify = Verifier.verify

    async def verify(self: Any, *args: Any, **kwargs: Any) -> Any:
        return await verify_with_workdir(original_verify, self, *args, **kwargs)

    verify._yeto_workdir = True  # type: ignore[attr-defined]
    Verifier.verify = verify  # type: ignore[method-assign]
