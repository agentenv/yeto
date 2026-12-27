"""CPU tests of the AgentENV sandbox provider with a fake E2B-compatible client."""

from __future__ import annotations

import asyncio
import io
import re
import tarfile
import threading
from pathlib import Path

import httpx
import pytest

from tests.sleep_fakes import fake_module_sleep
from yeto.rl.harness.harbor import agentenv_client
from yeto.rl.harness.harbor.agentenv_client import (
    AgentenvError,
    AgentenvQuota,
    CommandStatus,
    SdkAgentenvClient,
    check_in_flight_cap,
)
from yeto.rl.harness.harbor.agentenv_sandbox import AgentenvSandbox, SandboxSpec, wrap_bash

# agentenv_env imports harbor at module load; reference its tuning knob by name so
# collection does not require harbor (the env tests pytest.importorskip it).
REACH_TRIES_ENV = "YETO_AGENTENV_REACH_TRIES"


def _tar_of(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class FakeAgentenv:
    """In-memory AgentENV account: microVMs, background commands, guest files."""

    def __init__(self, *, fail_on: str | None = None, hang_on: str | None = None,
                 create_raises: bool = False, curl_code: int | None = 200,
                 curl_exit: int = 0) -> None:
        self.fail_on = fail_on
        self.hang_on = hang_on
        self.create_raises = create_raises
        # The in-microVM reachability self-check probes each endpoint with curl;
        # emulate a reply (``curl_code``, exit 0) or a network failure (``curl_exit``).
        self.curl_code = curl_code
        self.curl_exit = curl_exit
        self.live: set[str] = set()
        self.deleted: list[str] = []
        self.ttls: list[tuple[str, int]] = []
        self.commands: list[str] = []
        self.command_user: list[str | int | None] = []
        self.stopped: list[int] = []
        self.files: dict[str, bytes] = {}
        self.templates: list[str] = []
        self.forks: list[str] = []
        self.created = 0
        self.networks: list[dict] = []

    def create(self, *, template: str, ttl_seconds: int, metadata, env, idempotency_key: str, prebaked=None) -> str:
        if self.create_raises:
            raise AgentenvError("agentenv create failed: SandboxException")
        self.created += 1
        sandbox_id = f"sb_{self.created}"
        self.live.add(sandbox_id)
        self.templates.append(template)
        return sandbox_id

    def fork(self, sandbox_id: str, count: int, *, ttl_seconds: int) -> list[str]:
        assert sandbox_id in self.live  # the seed stays live and unchanged
        self.forks.append(sandbox_id)
        ids = []
        for _ in range(count):
            self.created += 1
            fid = f"fk_{self.created}"
            self.live.add(fid)
            ids.append(fid)
        return ids

    def start_command(self, sandbox_id: str, command: str, *, cwd, env, user, shell=None) -> int:
        assert sandbox_id in self.live
        self.commands.append(command)
        self.command_user.append(user)
        if (m := re.search(r"tar -czf (\S+\.tar\.gz)", command)):
            self.files[m.group(1)] = _tar_of({"./reward.txt": b"1\n"})
        return len(self.commands)

    def command_status(self, sandbox_id: str, process_id: int) -> CommandStatus:
        command = self.commands[process_id - 1]
        if self.hang_on and self.hang_on in command:
            return CommandStatus(running=True, exit_code=None, stdout="", stderr="")
        if self.fail_on and self.fail_on in command:
            return CommandStatus(running=False, exit_code=125, stdout="", stderr="boom")
        if "curl" in command:  # reachability self-check probe
            if self.curl_exit != 0:
                return CommandStatus(running=False, exit_code=self.curl_exit, stdout="",
                                     stderr=f"curl: ({self.curl_exit}) could not connect")
            return CommandStatus(running=False, exit_code=0,
                                 stdout=f"{self.curl_code} 0.012", stderr="")
        if "echo w=" in command:
            return CommandStatus(running=False, exit_code=0, stdout="w=0 s=0\n", stderr="")
        return CommandStatus(running=False, exit_code=0, stdout="ok\n", stderr="")

    def stop_command(self, sandbox_id: str, process_id: int) -> None:
        self.stopped.append(process_id)

    def put_file(self, sandbox_id: str, path: str, data: bytes, *, user) -> None:
        assert sandbox_id in self.live
        self.files[path] = data

    def get_file(self, sandbox_id: str, path: str, *, user) -> bytes:
        return self.files[path]

    def usage_seconds(self, sandbox_id: str) -> float | None:
        return None

    def set_network(self, sandbox_id, *, allow_internet_access, allow_out=(), deny_out=()):
        self.networks.append({"id": sandbox_id, "allow": allow_internet_access,
                              "allow_out": list(allow_out), "deny_out": list(deny_out)})

    def set_ttl(self, sandbox_id: str, ttl_seconds: int) -> None:
        assert sandbox_id in self.live
        self.ttls.append((sandbox_id, ttl_seconds))

    def delete(self, sandbox_id: str) -> None:
        self.live.discard(sandbox_id)
        self.deleted.append(sandbox_id)


async def _no_sleep(_: float) -> None:
    await asyncio.sleep(0)


def _sandbox(fake: FakeAgentenv, quota: AgentenvQuota | None = None, **kwargs) -> AgentenvSandbox:
    return AgentenvSandbox(fake, quota or AgentenvQuota(2, 30), name="task__abc__env", sleep=_no_sleep,
                          poll_interval_s=0.0, **kwargs)


SPEC = SandboxSpec(template="ubuntu:22.04", workdir="/app", cpus=1, memory_mb=2048)


def test_lifecycle_runs_directly_in_the_microvm_and_deletes_it():
    fake = FakeAgentenv()
    sandbox = _sandbox(fake)

    async def go():
        await sandbox.start(SPEC)
        out = await sandbox.exec("echo hi", cwd="/app", env={"A": "x y"}, user="root", timeout_s=30)
        await sandbox.close()
        await sandbox.close()  # idempotent
        return out

    out = asyncio.run(go())
    assert out.return_code == 0 and out.stdout == "ok\n"
    assert fake.templates == ["ubuntu:22.04"]  # microVM boots from the template, no docker run
    assert not any("docker" in c for c in fake.commands)  # no docker layer
    assert fake.commands[0].startswith("mkdir -p /app")  # workdir prepared directly in the guest
    assert fake.commands[-1] == wrap_bash("echo hi") and fake.command_user[-1] == "root"
    assert fake.deleted == ["sb_1"] and not fake.live and sandbox.sandbox_id is None


def test_create_failure_deletes_nothing_and_frees_the_slot():
    fake = FakeAgentenv(create_raises=True)
    quota = AgentenvQuota(1, 30)
    with pytest.raises(AgentenvError, match="create failed"):
        asyncio.run(_sandbox(fake, quota).start(SPEC))
    assert fake.created == 0 and not fake.live
    # The single slot is free again: a second start does not wait.
    asyncio.run(asyncio.wait_for(_sandbox(FakeAgentenv(), quota).start(SPEC), timeout=5))


def test_failed_workdir_prepare_deletes_the_microvm():
    fake = FakeAgentenv(fail_on="mkdir -p /app")
    with pytest.raises(AgentenvError, match="prepare workdir"):
        asyncio.run(_sandbox(fake).start(SPEC))
    assert fake.deleted == ["sb_1"]


def _sleep_pid(fake: FakeAgentenv) -> int:
    return next(i for i, command in enumerate(fake.commands, 1) if "sleep 999" in command)


def test_exec_timeout_stops_the_command():
    fake = FakeAgentenv(hang_on="sleep 999")
    sandbox = _sandbox(fake)

    async def go():
        await sandbox.start(SPEC)
        try:
            with pytest.raises(RuntimeError, match="timed out"):
                await sandbox.exec("sleep 999", timeout_s=0)
            # stopped before the timed-out exec raised (timeout_s 0: usually before its start
            # returned), not by a callback that may run after the close below
            assert fake.stopped == [_sleep_pid(fake)]
        finally:
            await sandbox.close()

    asyncio.run(go())
    assert fake.stopped == [_sleep_pid(fake)] and fake.deleted == ["sb_1"]


def test_exec_timeout_while_the_command_starts_still_stops_it():
    """The start call still runs when the exec times out (a slow gateway, a loaded host: the
    race the test above used to lose): the exec waits for the start and stops its command
    before it raises. The start is held at an event until the exec's 0 s timeout fired."""
    fake = FakeAgentenv(hang_on="sleep 999")
    sandbox = _sandbox(fake)
    started, release = threading.Event(), threading.Event()
    real_start = fake.start_command

    def slow_start(sandbox_id, command, *, cwd, env, user, shell=None):
        if "sleep 999" in command:
            started.set()
            release.wait(5)
        return real_start(sandbox_id, command, cwd=cwd, env=env, user=user, shell=shell)

    fake.start_command = slow_start

    async def go():
        await sandbox.start(SPEC)
        task = asyncio.create_task(sandbox.exec("sleep 999", timeout_s=0))
        await asyncio.to_thread(started.wait, 5)
        for _ in range(20):  # loop turns, not time: a 0 s timeout fires within a few of them
            await asyncio.sleep(0)
        release.set()  # the start returns only now, after the exec's timeout
        with pytest.raises(RuntimeError, match="timed out"):
            await task
        assert fake.stopped == [_sleep_pid(fake)]  # before the exec raised, so before the close
        await sandbox.close()

    asyncio.run(go())
    assert fake.stopped == [_sleep_pid(fake)] and fake.deleted == ["sb_1"]


def test_cancelled_exec_stops_the_command_and_close_still_deletes():
    fake = FakeAgentenv(hang_on="agent-run")
    sandbox = _sandbox(fake)

    async def go():
        await sandbox.start(SPEC)
        task = asyncio.create_task(sandbox.exec("agent-run"))
        while not any("agent-run" in command for command in fake.commands):
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await sandbox.close()

    asyncio.run(go())
    assert fake.stopped and fake.deleted == ["sb_1"]


def test_cancel_while_the_command_starts_still_stops_it():
    fake = FakeAgentenv(hang_on="agent-run")
    sandbox = _sandbox(fake)
    started, release = threading.Event(), threading.Event()
    real_start = fake.start_command

    def slow_start(sandbox_id, command, *, cwd, env, user, shell=None):
        if "agent-run" in command:
            started.set()
            release.wait(5)
        return real_start(sandbox_id, command, cwd=cwd, env=env, user=user, shell=shell)

    fake.start_command = slow_start

    async def go():
        await sandbox.start(SPEC)
        task = asyncio.create_task(sandbox.exec("agent-run"))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        # stopped before the cancelled exec returned: not by a callback that may run after
        # the close below, or never once the loop ends (the race this test used to lose)
        agent_pid = next(i for i, command in enumerate(fake.commands, 1) if "agent-run" in command)
        assert fake.stopped == [agent_pid]
        await sandbox.close()

    asyncio.run(go())
    agent_pid = next(i for i, command in enumerate(fake.commands, 1) if "agent-run" in command)
    assert fake.stopped == [agent_pid] and fake.deleted == ["sb_1"]


def test_cancel_during_create_still_deletes_the_microvm():
    gate = threading.Event()

    class SlowCreate(FakeAgentenv):
        def create(self, **kwargs) -> str:
            gate.wait(5)
            return super().create(**kwargs)

    fake = SlowCreate()
    sandbox = _sandbox(fake)

    async def go():
        task = asyncio.create_task(sandbox.start(SPEC))
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0.05)
        gate.set()  # the create returns after the cancel
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert fake.created == 1 and fake.deleted == ["sb_1"] and not fake.live


def test_file_transfer_is_direct_with_dirs_as_one_tar(tmp_path: Path):
    fake = FakeAgentenv()
    sandbox = _sandbox(fake)
    src = tmp_path / "tests"
    src.mkdir()
    (src / "test.sh").write_text("#!/bin/bash\nexit 0\n")
    (src / "test.sh").chmod(0o755)

    async def go():
        await sandbox.start(SPEC)
        await sandbox.upload_bytes(b"payload", "/solution/solve.sh")
        await sandbox.upload_dir(src, "/tests")
        await sandbox.download_dir("/logs/verifier", tmp_path / "out")
        await sandbox.close()

    asyncio.run(go())
    assert fake.files["/solution/solve.sh"] == b"payload"  # written straight into the guest
    assert (tmp_path / "out" / "reward.txt").read_text() == "1\n"
    staged = [p for p in fake.files if p.endswith(".tar.gz") and "/tmp/yeto-xfer/" in p]
    assert staged, "directories travel as one tar archive under /tmp"
    uploaded = tarfile.open(fileobj=io.BytesIO(fake.files[staged[0]]))
    assert uploaded.getmember("./test.sh").mode & 0o111  # exec bit survives
    assert any("tar -xzf" in c and "/tests" in c for c in fake.commands)
    assert any("rm -f" in c for c in fake.commands)  # staging is cleaned up


def test_wrap_bash_quotes_the_command():
    assert wrap_bash("echo '$HOME'; rm -rf /") == "bash -c 'echo '\"'\"'$HOME'\"'\"'; rm -rf /'"


def test_quota_limits_starts_per_minute(monkeypatch):
    now = [0.0]
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    fake_module_sleep(monkeypatch, agentenv_client, fake_sleep, name="asyncio")
    quota = AgentenvQuota(10, 2, clock=lambda: now[0])

    async def go():
        for _ in range(3):
            await quota.acquire()

    asyncio.run(go())
    assert slept == [60.0]


def test_quota_active_cap_blocks_until_release():
    quota = AgentenvQuota(1, 30)

    async def go():
        await quota.acquire()
        waiter = asyncio.create_task(quota.acquire())
        await asyncio.sleep(0)
        assert not waiter.done()
        quota.release()
        await asyncio.wait_for(waiter, timeout=5)

    asyncio.run(go())
    with pytest.raises(ValueError):
        AgentenvQuota(0, 30)


def test_in_flight_cap_matches_the_cap(monkeypatch):
    cap = agentenv_client.MAX_ACTIVE_SANDBOXES
    assert check_in_flight_cap(cap) == cap
    with pytest.raises(ValueError, match=f"active-sandbox cap {cap}"):
        check_in_flight_cap(cap + 1)
    monkeypatch.setenv(agentenv_client.MAX_ACTIVE_ENV, "8")
    with pytest.raises(ValueError):
        check_in_flight_cap(9)


def test_token_comes_from_either_env_name(monkeypatch):
    monkeypatch.delenv(agentenv_client.API_KEY_ENV, raising=False)
    monkeypatch.delenv(agentenv_client.SDK_API_KEY_ENV, raising=False)
    with pytest.raises(AgentenvError) as err:
        agentenv_client.load_token()
    assert "secret" not in str(err.value).lower() and "e2b_" not in str(err.value)
    monkeypatch.setenv(agentenv_client.SDK_API_KEY_ENV, "e2b_fallback")
    assert agentenv_client.load_token() == "e2b_fallback"
    monkeypatch.setenv(agentenv_client.API_KEY_ENV, "agentenv_primary")
    assert agentenv_client.load_token() == "agentenv_primary"


# -- Harbor side (needs the pinned Harbor installed) --------------------------


def test_agentenv_task_maps_to_the_import_path(tmp_path: Path):
    pytest.importorskip("harbor")
    from yeto.rl.agentic import AgentTask
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config
    from yeto.rl.harness.harbor.agentenv_env import AGENTENV_IMPORT_PATH

    (tmp_path / "t1").mkdir()
    task = AgentTask.from_mapping({"task_id": "t1", "agent": "oracle", "provider": "agentenv",
                                   "model_name": "m", "wall_clock_s": 60.0})
    config = build_trial_config(task, "http://x", HarborSettings(tasks_dir=tmp_path))
    assert config.environment.import_path == AGENTENV_IMPORT_PATH and config.environment.type is None


def test_agentenv_environment_on_harbor_interface(tmp_path: Path):
    pytest.importorskip("harbor")
    from harbor.models.task.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    from yeto.rl.harness.harbor.agentenv_env import AgentenvEnvironment

    fake = FakeAgentenv()
    env = AgentenvEnvironment(
        environment_dir=tmp_path, environment_name="t1", session_id="t1__x__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="img:1", memory_mb=2048, cpus=1),
        client=fake, quota=AgentenvQuota(2, 30))
    assert env.type() == "agentenv" and not env.capabilities.mounted

    async def go():
        await env.start(force_build=False)
        result = await env.exec("true", timeout_sec=10)
        await env.stop(delete=True)
        return result

    result = asyncio.run(go())
    assert result.return_code == 0 and fake.templates == ["img:1"] and fake.deleted == ["sb_1"]
    with pytest.raises(ValueError, match="docker_image"):
        AgentenvEnvironment(environment_dir=tmp_path, environment_name="t1", session_id="s",
                            trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
                            task_env_config=EnvironmentConfig(), client=fake)


def _reach_env(tmp_path: Path, fake: FakeAgentenv, **reach_kwargs):
    from harbor.models.task.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    from yeto.rl.harness.harbor.agentenv_env import AgentenvEnvironment

    return AgentenvEnvironment(
        environment_dir=tmp_path, environment_name="t1", session_id="t1__x__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="img:1", memory_mb=2048, cpus=1),
        client=fake, quota=AgentenvQuota(2, 30), **reach_kwargs)


def test_agentenv_network_check_raises_when_judge_unreachable(tmp_path: Path, monkeypatch):
    """An unreachable required endpoint fails startup."""
    pytest.importorskip("harbor")
    from yeto.rl.harness.harbor.agentenv_network import NetworkError

    monkeypatch.setenv(REACH_TRIES_ENV, "1")  # no retry backoff in the test
    # curl inside the microVM cannot connect to the judge/records endpoint.
    fake = FakeAgentenv(curl_exit=7)
    env = _reach_env(tmp_path, fake,
                     reach_endpoints={"task-server": "http://judge.invalid:8000",
                                      "records-proxy": "http://records.invalid:9000"})

    with pytest.raises(NetworkError, match="required sidecar"):
        asyncio.run(env.start(force_build=False))
    assert fake.deleted == ["sb_1"]  # the microVM is torn down on a failed self-check


def test_agentenv_network_check_passes_when_reachable(tmp_path: Path, monkeypatch):
    """A reachable endpoint lets the start proceed (and the probe actually ran)."""
    pytest.importorskip("harbor")

    monkeypatch.setenv(REACH_TRIES_ENV, "1")
    fake = FakeAgentenv(curl_code=200)
    env = _reach_env(tmp_path, fake, reach_endpoints={"records-proxy": "http://records.ok:9000"})

    async def go():
        await env.start(force_build=False)
        await env.stop(delete=True)

    asyncio.run(go())
    assert any("curl" in c for c in fake.commands)  # the reachability probe ran


def test_agentenv_network_check_discovers_records_proxy_from_process_env(tmp_path: Path, monkeypatch):
    """YETO_RECORDS_PROXY_PUBLIC_BASE in the sampler process env is probed (and must be reachable)."""
    pytest.importorskip("harbor")
    from yeto.rl.harness.harbor.agentenv_network import NetworkError

    monkeypatch.setenv(REACH_TRIES_ENV, "1")
    monkeypatch.setenv("YETO_RECORDS_PROXY_PUBLIC_BASE", "http://records.invalid:9000")
    fake = FakeAgentenv(curl_exit=7)  # unreachable
    env = _reach_env(tmp_path, fake)  # no explicit override: discover from env

    with pytest.raises(NetworkError, match="records-proxy"):
        asyncio.run(env.start(force_build=False))


def test_a_separate_verifier_does_not_probe_the_records_proxy(tmp_path: Path, monkeypatch):
    """A separate verifier never calls the model; its microVM is often no-network
    (papers-eprint-2026-2156's ``[verifier.environment]``), so the records proxy is not a
    required sidecar there. Seen on Modal: every trial whose agent finished failed as
    NetworkError at the verifier's start. The judge (task-server) is still probed."""
    pytest.importorskip("harbor")
    from yeto.rl.harness.harbor import verifier_workspace
    from yeto.rl.harness.harbor.agentenv_network import NetworkError

    monkeypatch.setenv(REACH_TRIES_ENV, "1")
    monkeypatch.setenv("YETO_RECORDS_PROXY_PUBLIC_BASE", "http://records.invalid:9000")
    monkeypatch.delenv("TASK_SERVER_URL", raising=False)
    fake = FakeAgentenv(curl_exit=7)  # unreachable from the verifier microVM

    async def verifier_start():
        token = verifier_workspace._SEPARATE.set(True)
        try:
            env = _reach_env(tmp_path, fake)
            await env.start(force_build=False)
            await env.stop(delete=True)
        finally:
            verifier_workspace._SEPARATE.reset(token)

    asyncio.run(verifier_start())
    assert not any("curl" in c for c in fake.commands)
    monkeypatch.setenv("TASK_SERVER_URL", "http://judge.invalid:8000")

    async def judged():
        token = verifier_workspace._SEPARATE.set(True)
        try:
            await _reach_env(tmp_path, fake).start(force_build=False)
        finally:
            verifier_workspace._SEPARATE.reset(token)

    with pytest.raises(NetworkError, match="task-server"):
        asyncio.run(judged())


def test_agentenv_network_check_noop_without_endpoints(tmp_path: Path, monkeypatch):
    """A self-contained task (no judge/records endpoint set) skips the probe cleanly."""
    pytest.importorskip("harbor")

    monkeypatch.delenv("YETO_RECORDS_PROXY_PUBLIC_BASE", raising=False)
    monkeypatch.delenv("TASK_SERVER_URL", raising=False)
    fake = FakeAgentenv(curl_exit=7)  # would fail IF a probe ran
    env = _reach_env(tmp_path, fake)

    async def go():
        await env.start(force_build=False)
        await env.stop(delete=True)

    asyncio.run(go())
    assert not any("curl" in c for c in fake.commands)  # nothing to probe, no probe ran


# -- create body passthrough (compose: sizes + drives) and set_network ----------


class _BodyRecordingClient(SdkAgentenvClient):
    """A real client with only the POST/PUT swapped for a recorder, so the body
    building under test (not a reimplementation of it) is what gets asserted."""

    def __init__(self) -> None:
        super().__init__(api_key="k", api_url="http://gw.test", cold_start=True)
        self.posted: list[dict] = []
        self.puts: list[dict] = []
        self.fail_status: int | None = None

    def _rest_create(self, path, body, op, *, headers=None) -> str:
        self.posted.append({"path": path, "body": body})
        return "sb_body"

    def _put(self, url, *, json, headers, timeout, trust_env):
        self.puts.append({"url": url, "json": json, "headers": headers})
        if self.fail_status is not None:
            return httpx.Response(self.fail_status, json={"message": "nope"},
                                  request=httpx.Request("PUT", url))
        return httpx.Response(200, json={}, request=httpx.Request("PUT", url))


@pytest.fixture
def record_client(monkeypatch):
    import sys
    import types

    # The constructor imports e2b's Sandbox; the data plane is never touched here.
    module = types.ModuleType("e2b")
    module.Sandbox = object
    monkeypatch.setitem(sys.modules, "e2b", module)
    monkeypatch.delenv(agentenv_client.INSECURE_ENV, raising=False)
    return _BodyRecordingClient()


DRIVE = {"driveID": "compose_0", "readOnly": False, "mountPath": "/mnt/compose_0",
         "source": {"image": "sha256:" + "a" * 64}}


def test_create_body_without_drives_keeps_the_old_shape(record_client, monkeypatch):
    """Golden: a plain create (no sizes, no drives) must send exactly the body it
    always did. The recorder sits at ``_rest_create``, so ``secure`` is not in the
    captured body; any other drift here changes every task's create."""
    monkeypatch.delenv("YETO_AGENTENV_CPU_COUNT", raising=False)
    monkeypatch.delenv("YETO_AGENTENV_MEMORY_MB", raising=False)
    monkeypatch.delenv(agentenv_client.DISK_SIZE_MB_ENV, raising=False)
    record_client.create(template="img:1", ttl_seconds=60, metadata=None, env=None, idempotency_key="i")
    (call,) = record_client.posted
    assert call["path"] == "/sandboxes-cold"
    assert call["body"] == {"image": "img:1", "timeout": 60, "cpuCount": 2,
                            "memoryMB": 4096, "diskSizeMB": agentenv_client.DEFAULT_DISK_SIZE_MB}
    assert "attachedDrives" not in call["body"]


@pytest.mark.parametrize("metadata", [None, {"agent_template": "saved-alias"}])
def test_drives_force_the_cold_route_when_cold_start_is_off(record_client, metadata):
    """A compose create carries drives. The template route drops them, so it must go cold."""
    warm = type(record_client)()
    warm._cold = False
    warm.create(template="aenv/aenv-compose:abc", ttl_seconds=60, metadata=metadata, env=None,
                idempotency_key="i", cpus=4, memory_mb=8192, drives=[DRIVE])
    (call,) = warm.posted
    assert call["path"] == "/sandboxes-cold"
    assert call["body"]["attachedDrives"] == [DRIVE]
    assert call["body"]["image"] == "aenv/aenv-compose:abc"
    assert call["body"]["cpuCount"] == 4 and call["body"]["memoryMB"] == 8192
    warm.posted.clear()
    warm.create(template="img-1", ttl_seconds=60, metadata=None, env=None, idempotency_key="i")
    (plain,) = warm.posted
    assert plain["path"] == "/sandboxes"
    assert "attachedDrives" not in plain["body"] and "cpuCount" not in plain["body"]


def test_create_body_with_drives_and_sizes(record_client):
    record_client.create(template="img:1", ttl_seconds=60, metadata=None, env=None, idempotency_key="i",
                         cpus=8, memory_mb=16384, disk_size_mb=32768, drives=[DRIVE])
    (call,) = record_client.posted
    body = call["body"]
    assert body["cpuCount"] == 8 and body["memoryMB"] == 16384 and body["diskSizeMB"] == 32768
    assert body["attachedDrives"] == [DRIVE]


def test_create_rejects_bad_sizes_and_too_many_drives(record_client):
    for kwargs in ({"cpus": 0}, {"memory_mb": 0}, {"cpus": -1}):
        with pytest.raises(AgentenvError, match="> 0"):
            record_client.create(template="img:1", ttl_seconds=60, metadata=None, env=None,
                                idempotency_key="i", **kwargs)
    too_many = [DRIVE] * (agentenv_client.MAX_EXTRA_DRIVES + 1)
    with pytest.raises(AgentenvError, match="at most 24 drives"):
        record_client.create(template="img:1", ttl_seconds=60, metadata=None, env=None,
                             idempotency_key="i", drives=too_many)
    assert record_client.posted == []


def test_set_network_body_matches_the_upstream_update_schema(record_client, monkeypatch):
    """AgentENV ``SandboxNetworkUpdateConfig``: ``allowOut`` / ``denyOut`` camelCase,
    ``allow_internet_access`` snake_case (openapi.yml, models.rs serde rename). The PUT
    replaces the whole policy, so every body states all three fields."""
    monkeypatch.setattr(httpx, "put", record_client._put)
    record_client.set_network("sb_1", allow_internet_access=False)
    (call,) = record_client.puts
    assert call["url"] == "http://gw.test/sandboxes/sb_1/network"
    assert call["json"] == {"allow_internet_access": False, "allowOut": [], "denyOut": []}
    assert "allowInternetAccess" not in call["json"]  # unknown to the gateway: no-network would open up
    assert call["headers"]["X-API-Key"] == "k"

    record_client.set_network("sb_1", allow_internet_access=True,
                              allow_out=["api.example", "10.0.0.5/32"], deny_out=["0.0.0.0/0"])
    assert record_client.puts[1]["json"] == {"allow_internet_access": True,
                                             "allowOut": ["api.example", "10.0.0.5/32"],
                                             "denyOut": ["0.0.0.0/0"]}
    assert all(set(put["json"]) == {"allowOut", "denyOut", "allow_internet_access"}
               for put in record_client.puts)


def test_set_network_back_to_public_clears_the_allowlist(record_client, monkeypatch):
    """Agent phase on an allowlist, then public again: the second body carries empty
    lists and the toggle on, so the deny-all and the allowOut of the first are gone."""
    monkeypatch.setattr(httpx, "put", record_client._put)
    record_client.set_network("sb_1", allow_internet_access=True,
                              allow_out=["10.0.0.5/32"], deny_out=["0.0.0.0/0"])
    record_client.set_network("sb_1", allow_internet_access=True, allow_out=[], deny_out=[])
    record_client.set_network("sb_1", allow_internet_access=True)  # the defaults say the same
    first, public, default = (put["json"] for put in record_client.puts)
    assert first["denyOut"] == ["0.0.0.0/0"] and first["allowOut"] == ["10.0.0.5/32"]
    assert public == default == {"allow_internet_access": True, "allowOut": [], "denyOut": []}


@pytest.mark.parametrize("status", [401, 403, 500])
def test_set_network_errors_are_agentenv_errors(record_client, monkeypatch, status):
    monkeypatch.setattr(httpx, "put", record_client._put)
    record_client.fail_status = status
    with pytest.raises(AgentenvError, match=f"HTTP {status}: nope") as err:
        record_client.set_network("sb_1", allow_internet_access=True)
    assert err.value.status == status


def test_cold_start_hint_names_a_missing_boot_image():
    image = "aenv/aenv-compose:145c3cdcf7574251"
    # The gateway names the tag without ``aenv/`` (agentenv src/image/resolver.rs).
    for text in ("image tag 'aenv-compose:145c3cdcf7574251' was not found", f"image {image} was not found"):
        hint = agentenv_client.cold_start_hint(400, text, {"image": image, "diskSizeMB": 65536})
        assert image in hint and "was not found" in hint and "aenv build --image" in hint


def test_cold_start_hint_names_a_missing_drive_image():
    image = "aenv/target:20261201"
    body = {"diskSizeMB": 65536,
            "attachedDrives": [{"driveID": "compose_1", "source": {"image": image}}]}
    hint = agentenv_client.cold_start_hint(400, "image tag 'target:20261201' was not found", body)
    assert "aenv build --image" in hint and image in hint
    # A different mirror image name does not steal the generic disk hint.
    other = agentenv_client.cold_start_hint(400, "the node is out of space", body)
    assert "diskSizeMB" in other


FP = "aenv-compose:145c3cdcf7574251"


@pytest.mark.parametrize("text,image,expected", [
    (f"image tag '{FP}' was not found", f"aenv/{FP}", True),       # upstream wording, ref with prefix
    (f"image tag '{FP}' was not found", FP, True),                 # bare tag on both sides
    (f"image aenv/{FP} was not found.", FP, True),                 # prefixed text, bare query
    (f"HTTP 400: Image Tag '{FP}' Was Not Found", f"aenv/{FP}", True),
    ("image tag 'aenv-compose:0000000000000000' was not found", f"aenv/{FP}", False),  # another fingerprint
    (f"image tag '{FP}0' was not found", FP, False),               # a longer tag is not this one
    (f"image tag 'x{FP}' was not found", FP, False),
    (f"HTTP 500: {FP}", FP, False),                                # named but not missing
    ("image tag 'target:1' was not found", FP, False),
])
def test_is_missing_image_matches_the_tag_with_or_without_the_prefix(text, image, expected):
    assert agentenv_client.text_names_missing_image(text, image) is expected
    error = AgentenvError("agentenv cold start failed: HTTP 400", status=400, gateway_text=text)
    assert error.missing_image(image) is expected
    assert agentenv_client.is_missing_image(error, image) is expected
    assert agentenv_client.is_missing_image(RuntimeError(text), image) is expected


class _RefusingClient(SdkAgentenvClient):
    """A real client whose control-plane POST answers ``status`` with ``text``."""

    def __init__(self, status: int, text: str) -> None:
        super().__init__(api_key="secret-key-1", api_url="http://gw.test", cold_start=True)
        self.status, self.text = status, text

    def post(self, url, *, json, headers, timeout, trust_env):
        return httpx.Response(self.status, text=self.text, request=httpx.Request("POST", url))


def test_refused_create_carries_the_gateway_text(record_client, monkeypatch):
    """The error says what the gateway said (redacted, cut) and keeps the raw text for
    :func:`is_missing_image`; request env values and the key never appear in it."""
    text = ('{"code":400,"message":"image tag \'aenv-compose:145c3cdcf7574251\' was not found '
            'for env FLAG=flag{s3cr3t-value} key secret-key-1"}')
    client = _RefusingClient(400, text)
    monkeypatch.setattr(httpx, "post", client.post)
    # one worker node: the refusal reads as an image never published (AgentenvImageNotOnNode otherwise)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(200, json=[{"id": "n1"}],
                                                                        request=httpx.Request("GET", url)))
    with pytest.raises(AgentenvError) as err:
        client.create(template="aenv/aenv-compose:145c3cdcf7574251", ttl_seconds=60, metadata=None,
                      env={"FLAG": "flag{s3cr3t-value}"}, idempotency_key="i", drives=[DRIVE])
    message = str(err.value)
    assert message.startswith("agentenv cold start failed: HTTP 400: image tag 'aenv-compose:")
    assert "was not found" in message and "aenv build --image" in message
    assert "s3cr3t" not in message and "secret-key-1" not in message
    assert type(err.value) is AgentenvError
    assert err.value.status == 400 and err.value.missing_image("aenv/aenv-compose:145c3cdcf7574251")
    assert not err.value.missing_image("aenv/aenv-compose:0000000000000000")


def test_refused_create_text_is_cut(record_client, monkeypatch):
    client = _RefusingClient(500, "x" * 5000)
    monkeypatch.setattr(httpx, "post", client.post)
    with pytest.raises(AgentenvError) as err:
        client.create(template="img:1", ttl_seconds=60, metadata=None, env=None, idempotency_key="i")
    said = str(err.value).split("HTTP 500: ", 1)[1].split(" (", 1)[0]
    assert len(said) <= agentenv_client.GATEWAY_TEXT_MAX and said.endswith("...")


def test_quota_refusal_keeps_its_class(record_client, monkeypatch):
    client = _RefusingClient(429, '{"message":"rate limited"}')
    monkeypatch.setattr(httpx, "post", client.post)
    with pytest.raises(agentenv_client.AgentenvQuotaError, match="HTTP 429: rate limited"):
        client.create(template="img:1", ttl_seconds=60, metadata=None, env=None, idempotency_key="i")


class _RunRecorder:
    """Stands in for ``e2b.Sandbox``: records the kwargs of ``commands.run``."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.commands = self

    def run(self, command, **kwargs):
        self.calls.append({"command": command, **kwargs})
        return type("Handle", (), {"pid": len(self.calls)})()


def test_start_command_passes_shell_only_when_given(record_client):
    box = _RunRecorder()
    record_client._boxes["sb_1"] = box
    record_client.start_command("sb_1", "echo hi", cwd=None, env=None, user=None)
    record_client.start_command("sb_1", "docker info", cwd=None, env=None, user=None,
                                shell=("/bin/sh", "-c"))
    plain, compose = box.calls
    # Single-image exec: ``run`` gets exactly the arguments it always did.
    assert plain == {"command": "echo hi", "background": True, "cwd": None, "envs": None,
                     "user": None, "timeout": 0}
    assert compose["shell"] == ["/bin/sh", "-c"]


def test_single_image_exec_sends_no_shell_and_create_no_extras():
    """Golden: a single-image sandbox calls ``create`` and ``start_command`` with the
    pre-compose arguments only (the strict fake signature refuses anything else)."""

    class Strict(FakeAgentenv):
        def start_command(self, sandbox_id, command, *, cwd, env, user):
            return super().start_command(sandbox_id, command, cwd=cwd, env=env, user=user)

    fake = Strict()
    sandbox = _sandbox(fake)

    async def go():
        await sandbox.start(SPEC)
        await sandbox.exec("true", timeout_s=10)
        await sandbox.close()

    asyncio.run(go())
    assert fake.templates == ["ubuntu:22.04"] and fake.deleted == ["sb_1"]


def test_plain_start_refuses_a_spec_with_drives():
    fake = FakeAgentenv()
    spec = SandboxSpec(template="aenv/aenv-compose:145c3cdcf7574251", drives=(DRIVE,))
    quota = AgentenvQuota(1, 30)
    with pytest.raises(AgentenvError, match="start_compose"):
        asyncio.run(_sandbox(fake, quota).start(spec))
    assert fake.created == 0 and quota._active._value == 1


def test_an_image_reference_goes_cold_even_with_cold_start_off(record_client):
    """``/sandboxes`` takes only a template alias; an aenv/ or sha256: image is a cold start."""
    warm = type(record_client)()
    warm._cold = False
    for image in ("aenv/arvo-1:vul", "sha256:" + "a" * 64):
        warm.create(template=image, ttl_seconds=60, metadata=None, env=None, idempotency_key="i")
    assert [(c["path"], c["body"]["image"]) for c in warm.posted] == [
        ("/sandboxes-cold", "aenv/arvo-1:vul"), ("/sandboxes-cold", "sha256:" + "a" * 64)]
