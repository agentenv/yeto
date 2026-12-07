"""A single-image AgentENV microVM starts its image's ENTRYPOINT as Docker does (harbor)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from tests.test_harbor_agentenv import FakeAgentenv
from yeto.rl.harness.harbor.agentenv_client import AgentenvQuota

pytest.importorskip("harbor")

ENTRY = ["/bin/sh", "/tests/entry.sh"]
TESTS_IMAGE = "aenv/919-tests-main:2"
AGENT_IMAGE = "aenv/919-main:1"


class RecordingFake(FakeAgentenv):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.cwds: list[str | None] = []

    def start_command(self, sandbox_id, command, *, cwd, env, user, shell=None):
        self.cwds.append(cwd)
        return super().start_command(sandbox_id, command, cwd=cwd, env=env, user=user, shell=shell)


def _task(tmp_path: Path, configs: dict | None) -> Path:
    """A staged task: environment/, tests/ and prepare's marker at its root."""
    task = tmp_path / "919"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    marker = {"task_id": "919", "host": "agentenv:gw", "digest": "d", "commit": "c"}
    if configs is not None:
        marker["image_configs"] = configs
    (task / ".yeto-warmup.json").write_text(json.dumps(marker))
    return task


def _env(environment_dir: Path, image: str, fake: FakeAgentenv, **kw):
    from harbor.models.task.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    from yeto.rl.harness.harbor.agentenv_env import AgentenvEnvironment

    return AgentenvEnvironment(
        environment_dir=environment_dir, environment_name="919", session_id="919__x__env",
        trial_paths=TrialPaths(trial_dir=environment_dir.parent / "trial"),
        task_env_config=EnvironmentConfig(docker_image=image, memory_mb=2048, cpus=1),
        client=fake, quota=AgentenvQuota(4, 60), **kw)


def _run(env) -> None:
    async def go():
        await env.start(force_build=False)
        result = await env.exec("true", timeout_sec=10)
        assert result.return_code == 0
        await env.stop(delete=True)

    asyncio.run(go())


def _entry_commands(fake: FakeAgentenv) -> list[int]:
    return [i for i, c in enumerate(fake.commands) if "image ENTRYPOINT" in c]


@pytest.fixture(autouse=True)
def _no_probe(monkeypatch):
    monkeypatch.delenv("YETO_RECORDS_PROXY_PUBLIC_BASE", raising=False)
    monkeypatch.delenv("TASK_SERVER_URL", raising=False)
    monkeypatch.delenv("YETO_AGENTENV_IMAGE_ENTRYPOINT", raising=False)


def test_the_separate_verifier_starts_its_entrypoint_with_the_keepalive_cmd(tmp_path):
    """Task 919's verifier image (``tests/``): ENTRYPOINT + ``sh -c 'sleep infinity'``,
    detached, as root (the image sets no USER) in its WORKDIR, before the trial runs."""
    task = _task(tmp_path, {TESTS_IMAGE: {"entrypoint": ENTRY, "user": "", "workdir": "/srv"}})
    fake = RecordingFake()
    env = _env(task / "tests", TESTS_IMAGE, fake)
    _run(env)
    [i] = _entry_commands(fake)
    command = fake.commands[i]
    assert "/bin/sh /tests/entry.sh sh -c 'sleep infinity'" in command and "setsid" in command
    assert fake.command_user[i] == "root" and fake.cwds[i] == "/srv"
    assert fake.commands[i + 1:] == ["bash -c true"]  # started in start(), before the trial's exec


def test_an_image_without_entrypoint_or_without_a_record_runs_as_before(tmp_path):
    task = _task(tmp_path, {TESTS_IMAGE: {"entrypoint": ENTRY}, AGENT_IMAGE: {"entrypoint": None, "user": ""}})
    for environment_dir, image in ((task / "environment", AGENT_IMAGE),  # recorded: none
                                   (task / "environment", "aenv/other:1")):  # not recorded
        fake = RecordingFake()
        _run(_env(environment_dir, image, fake))
        assert _entry_commands(fake) == []
        assert fake.commands == _baseline_commands(tmp_path)
    fake = RecordingFake()  # no marker at all (a task not staged by prepare)
    bare = tmp_path / "bare" / "environment"
    bare.mkdir(parents=True)
    _run(_env(bare, TESTS_IMAGE, fake))
    assert _entry_commands(fake) == []


def _baseline_commands(tmp_path: Path) -> list[str]:
    """The guest commands of a start + exec + stop with the feature off."""
    task = tmp_path / "baseline"
    (task / "environment").mkdir(parents=True, exist_ok=True)
    fake = RecordingFake()
    _run(_env(task / "environment", AGENT_IMAGE, fake, image_entrypoint=False))
    return fake.commands


def test_the_switch_turns_it_off(tmp_path, monkeypatch):
    task = _task(tmp_path, {TESTS_IMAGE: {"entrypoint": ENTRY}})
    fake = RecordingFake()
    _run(_env(task / "tests", TESTS_IMAGE, fake, image_entrypoint=False))
    assert _entry_commands(fake) == []
    monkeypatch.setenv("YETO_AGENTENV_IMAGE_ENTRYPOINT", "0")
    fake = RecordingFake()
    _run(_env(task / "tests", TESTS_IMAGE, fake))
    assert _entry_commands(fake) == []
    fake = RecordingFake()
    _run(_env(task / "tests", TESTS_IMAGE, fake, image_entrypoint=True))  # the kwarg wins
    assert len(_entry_commands(fake)) == 1


def test_a_named_user_is_left_to_envd_and_an_unknown_one_too(tmp_path):
    task = _task(tmp_path, {TESTS_IMAGE: {"entrypoint": ENTRY, "user": "app"},
                            AGENT_IMAGE: {"entrypoint": ["/start"]}})
    for image, directory in ((TESTS_IMAGE, task / "tests"), (AGENT_IMAGE, task / "environment")):
        fake = RecordingFake()
        _run(_env(directory, image, fake))
        [i] = _entry_commands(fake)
        assert fake.command_user[i] is None and fake.cwds[i] is None


def test_a_failing_start_is_logged_and_the_trial_goes_on(tmp_path, caplog):
    task = _task(tmp_path, {TESTS_IMAGE: {"entrypoint": ENTRY, "user": ""}})
    fake = RecordingFake(fail_on="image ENTRYPOINT")
    with caplog.at_level(logging.WARNING, logger="yeto.rl.harness.harbor.agentenv_env"):
        _run(_env(task / "tests", TESTS_IMAGE, fake))
    assert "image ENTRYPOINT" in caplog.text and "not started" in caplog.text
    assert fake.deleted == ["sb_1"]


def test_a_microvm_with_an_entrypoint_is_not_pooled(tmp_path):
    from yeto.rl.harness.harbor.agentenv_pool import AgentenvSandboxPool

    task = _task(tmp_path, {TESTS_IMAGE: {"entrypoint": ENTRY}})
    pool = object.__new__(AgentenvSandboxPool)  # never used: the environment must drop it
    env = _env(task / "tests", TESTS_IMAGE, RecordingFake(), pool=pool)
    assert env._pool is None
    assert _env(task / "environment", AGENT_IMAGE, RecordingFake(), pool=pool)._pool is pool


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")
def test_the_guest_command_detaches_and_logs(tmp_path):
    """The command really returns at once, leaving ENTRYPOINT + keep-alive running."""
    from yeto.rl.harness.harbor.agentenv_env import entrypoint_command

    script = tmp_path / "entry.sh"
    script.write_text('echo "entry argv: $*"; : > "$READY"; exec "$@"\n')
    log = tmp_path / "entrypoint.log"
    # ``sleep infinity`` is GNU / BusyBox (the guests); BSD sleep (macOS) wants a number.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sleep").write_text("#!/bin/sh\nexec /bin/sleep 600\n")
    (bin_dir / "sleep").chmod(0o755)
    started = time.monotonic()
    out = subprocess.run(["bash", "-c", entrypoint_command(["/bin/sh", str(script)], log=str(log))],
                         capture_output=True, text=True, timeout=20, check=False,
                         env={**os.environ, "READY": str(tmp_path / ".target-ready"),
                              "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"})
    assert out.returncode == 0 and time.monotonic() - started < 10
    pid = int(out.stdout.strip())
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / ".target-ready").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (tmp_path / ".target-ready").exists()
        text = log.read_text()
        assert "image ENTRYPOINT + CMD" in text and "entry argv: sh -c sleep infinity" in text
        os.kill(pid, 0)  # the keep-alive is still running
    finally:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass
