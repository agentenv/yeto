"""Separate verifier: mkdir the task workdir from /, as root. No file copy."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from yeto.rl.harness.harbor.verifier_workspace import (
    _SEPARATE,
    mkdir_task_workdir,
    upload_with_workdir,
    verify_with_workdir,
)


class _Env:
    def __init__(self, workdir: str | None) -> None:
        self.task_env_config = SimpleNamespace(workdir=workdir)
        self.calls: list[tuple] = []

    async def exec(self, command: str, cwd: str | None = None, env=None, timeout_sec=None,
                   user: str | None = None):
        self.calls.append(("exec", command, cwd, user))

    async def ensure_dirs(self, dirs, **kwargs):
        self.calls.append(("ensure_dirs", tuple(dirs), kwargs))

    async def download_dir(self, *args, **kwargs):
        self.calls.append(("download_dir", args))

    async def upload_dir(self, *args, **kwargs):
        self.calls.append(("upload_dir", args))


def test_mkdir_uses_the_task_workdir_not_ensure_dirs():
    env = _Env("/var/task")
    asyncio.run(mkdir_task_workdir(env))
    assert env.calls == [("exec", "mkdir -p /var/task && chmod 777 /var/task", "/", "root")]


def test_mkdir_quotes_a_workdir_and_skips_root_or_missing():
    spaced = _Env("/var/my task")
    asyncio.run(mkdir_task_workdir(spaced))
    assert spaced.calls[0][1] == "mkdir -p '/var/my task' && chmod 777 '/var/my task'"
    for workdir in (None, "", "  ", "/"):
        env = _Env(workdir)
        asyncio.run(mkdir_task_workdir(env))
        assert env.calls == []


def test_verify_mkdirs_only_for_the_separate_verifier():
    env = _Env("/opt/app")
    verifier = SimpleNamespace(environment=env)
    order: list[str] = []
    exec_impl = env.exec

    async def recording_exec(*args, **kwargs):
        order.append("mkdir")
        return await exec_impl(*args, **kwargs)

    env.exec = recording_exec

    async def original(verifier_self):
        order.append("verify")
        return "graded"

    async def run(separate: bool):
        token = _SEPARATE.set(separate)
        try:
            return await verify_with_workdir(original, verifier)
        finally:
            _SEPARATE.reset(token)

    assert asyncio.run(run(True)) == "graded"
    assert order == ["mkdir", "verify"]
    assert env.calls == [("exec", "mkdir -p /opt/app && chmod 777 /opt/app", "/", "root")]
    assert all(name == "exec" for name, *_ in env.calls)
    env.calls.clear()
    order.clear()
    assert asyncio.run(run(False)) == "graded"
    assert env.calls == [] and order == ["verify"]


def test_upload_mkdirs_before_copying_artifacts():
    env = _Env("/workspace")
    order: list[str] = []

    async def original(handler, target_env):
        order.append("upload")
        assert target_env is env
        return "copied"

    async def run(separate: bool):
        token = _SEPARATE.set(separate)
        try:
            return await upload_with_workdir(original, object(), env)
        finally:
            _SEPARATE.reset(token)

    assert asyncio.run(run(True)) == "copied"
    assert order == ["upload"]
    assert env.calls[0] == ("exec", "mkdir -p /workspace && chmod 777 /workspace", "/", "root")
    env.calls.clear()
    assert asyncio.run(run(False)) == "copied"
    assert env.calls == []


def test_hook_installs_once():
    pytest.importorskip("harbor.trial.trial")
    from harbor.trial.trial import Trial
    from harbor.verifier.verifier import Verifier

    from yeto.rl.harness.harbor.verifier_workspace import install_verifier_workspace_hook

    install_verifier_workspace_hook()
    install_verifier_workspace_hook()
    assert Trial._run_separate_verifier._yeto_workdir is True
    assert Verifier.verify._yeto_workdir is True
