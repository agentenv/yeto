"""CPU tests of the agentenv compose sandbox (drives, preflight, up, teardown).

``FakeAgentenv`` comes from :mod:`tests.test_harbor_agentenv`; its ``drives``
support and the compose command branches live in the local subclass below so the
shared fake stays the single source of truth for the account behavior.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_harbor_agentenv import FakeAgentenv, _no_sleep

pytest.importorskip("harbor")
from harbor.models.task.config import EnvironmentConfig  # noqa: E402
from harbor.models.trial.paths import TrialPaths  # noqa: E402

from yeto.rl.harness.harbor import agentenv_compose  # noqa: E402
from yeto.rl.harness.harbor.agentenv_client import (  # noqa: E402
    AgentenvError,
    AgentenvQuota,
    CommandStatus,
)
from yeto.rl.harness.harbor.agentenv_env import AgentenvEnvironment  # noqa: E402
from yeto.rl.harness.harbor.agentenv_guest import ComposeGuest  # noqa: E402
from yeto.rl.harness.harbor.agentenv_sandbox import AgentenvSandbox, SandboxSpec  # noqa: E402


class FakeKernel:
    """What the guest node reports for the kernel probes.

    ``after_docker``: the bridge and the legacy iptables tables show up only once
    dockerd has initialized (it creates docker0 and its chains), as on a real guest.
    """

    def __init__(self, *, bridge: bool = True, netfilter: bool = True, after_docker: bool = True) -> None:
        self.bridge, self.netfilter, self.after_docker = bridge, netfilter, after_docker


class ComposeFakeAgentenv(FakeAgentenv):
    """FakeAgentenv plus drive capture and the compose command branches."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.drives: list[list[dict]] = []
        self.created_ids: list[str] = []
        self.kernel = FakeKernel()
        # Every command the sandbox ran, in order, with its sandbox id and shell.
        self.trace: list[tuple[str, str]] = []
        self.shells: list[list[str] | None] = []
        self.unhealthy: tuple[str, ...] = ()
        self.docker_ready = True
        self.docker_ready_after = 0  # failed ``docker info`` polls before it answers
        self.docker_polls = 0
        self.docker_up = False  # dockerd has initialized (docker0, iptables chains)
        self.driver = "plain"
        self.image_configs: dict[str, dict] = {}
        self.up_raises_envd = False
        self.up_stderr: str | None = None  # a failed ``up`` with this stderr
        self.up_gateway_error: str | None = None  # the gateway fails the ``up`` status poll
        self.ps_output = "NAME STATE\ntarget-1 running\n"
        self.mmds_ok = True
        self.register_fails = False
        self.down_fails = False
        self.ups: list[str] = []
        self.deleted_after: list[int] = []

    def create(self, *, drives=None, cpus=None, memory_mb=None, disk_size_mb=None, **kwargs) -> str:
        sandbox_id = super().create(**kwargs)
        self.drives.append(list(drives or []))
        self.created_ids.append(sandbox_id)
        return sandbox_id

    def delete(self, sandbox_id: str) -> None:
        super().delete(sandbox_id)
        self.deleted_after.append(len(self.commands))

    def start_command(self, sandbox_id: str, command: str, *, cwd, env, user, shell=None) -> int:
        pid = super().start_command(sandbox_id, command, cwd=cwd, env=env, user=user)
        self.trace.append((sandbox_id, command))
        self.shells.append(shell)
        if " compose " in command and " up " in command:
            self.ups.append(command)
        return pid

    def _present(self, feature: bool) -> bool:
        return feature and (self.docker_up or not self.kernel.after_docker)

    def command_status(self, sandbox_id: str, process_id: int) -> CommandStatus:
        command = self.commands[process_id - 1]
        if self.hang_on and self.hang_on in command:
            return CommandStatus(running=True, exit_code=None, stdout="", stderr="")
        if "/sys/module/bridge" in command:
            ok = self._present(self.kernel.bridge)
            return CommandStatus(running=False, exit_code=0 if ok else 1, stdout="", stderr="")
        if "/proc/net/ip_tables_names" in command:
            ok = self._present(self.kernel.netfilter)
            return CommandStatus(running=False, exit_code=0 if ok else 1, stdout="", stderr="")
        if "docker info" in command:
            self.docker_polls += 1
            if not self.docker_ready or self.docker_polls <= self.docker_ready_after:
                return CommandStatus(running=False, exit_code=1, stdout="", stderr="daemon down")
            self.docker_up = True
            return CommandStatus(running=False, exit_code=0, stdout=self.driver + "\n", stderr="")
        if "imageConfigs" in command:
            if not self.mmds_ok:
                return CommandStatus(running=False, exit_code=1, stdout="", stderr="mmds 500")
            body = json.dumps([{"driveId": k, "config": v} for k, v in self.image_configs.items()])
            return CommandStatus(running=False, exit_code=0, stdout=body, stderr="")
        if "plain-snapshotter" in command:
            if self.register_fails:
                return CommandStatus(running=False, exit_code=1, stdout="", stderr="mapping busy")
            return CommandStatus(running=False, exit_code=0, stdout="registered", stderr="")
        if " up " in command:
            if self.up_gateway_error is not None:
                raise AgentenvError(self.up_gateway_error, status=502)
            if self.up_stderr is not None:
                return CommandStatus(running=False, exit_code=1, stdout="", stderr=self.up_stderr)
            if self.up_raises_envd:
                return CommandStatus(running=False, exit_code=1, stdout="",
                                     stderr="dependency failed to start")
            return CommandStatus(running=False, exit_code=0, stdout="", stderr="")
        if "ps -a" in command:
            return CommandStatus(running=False, exit_code=0, stdout=self.ps_output, stderr="")
        if "logs" in command:
            return CommandStatus(running=False, exit_code=0, stdout="target | ready\n", stderr="")
        if " down " in command:
            return CommandStatus(running=False, exit_code=1 if self.down_fails else 0,
                                 stdout="", stderr="down boom" if self.down_fails else "")
        return CommandStatus(running=False, exit_code=0, stdout="ok\n", stderr="")


@pytest.fixture(autouse=True)
def _fresh_tracker(monkeypatch):
    from yeto.rl.harness.harbor import agentenv_sandbox

    monkeypatch.setattr(agentenv_sandbox, "_TRACKER", agentenv_sandbox._Tracker())
    monkeypatch.setenv(agentenv_sandbox.SWEEP_INTERVAL_ENV, "0")  # no background thread in tests


def _plan(services: tuple[str, ...] = ("main", "target")) -> SimpleNamespace:
    entries = tuple(
        SimpleNamespace(name=name, image=f"sha256:{index:064x}", drive_id=f"compose_{index}",
                        mount_path=f"/mnt/compose_{index}",
                        local_image=f"aenv-compose/service-{index}:local")
        for index, name in enumerate(services))
    compose = {"services": {s.name: {"image": s.local_image} for s in entries}}
    return SimpleNamespace(project_name="yeto-t-abc12345", compose=compose, services=entries,
                           published_ports=(), warnings=())


GUEST = "aenv/aenv-compose:0123456789abcdef"
SPEC = SandboxSpec(template=GUEST, workdir="/app", cpus=8, memory_mb=16384, disk_size_mb=32768)


def _sandbox(fake: ComposeFakeAgentenv, **kwargs) -> AgentenvSandbox:
    return AgentenvSandbox(fake, kwargs.pop("quota", None) or AgentenvQuota(2, 30),
                           name="task__abc__env", sleep=_no_sleep, poll_interval_s=0.0, **kwargs)


def _seed_configs(fake: ComposeFakeAgentenv, plan) -> None:
    fake.image_configs = {s.drive_id: {"Env": ["A=1"], "Cmd": ["/bin/sh"]} for s in plan.services}


def _commands(fake: ComposeFakeAgentenv) -> list[str]:
    return [command for _, command in fake.trace]


def _start(fake: ComposeFakeAgentenv, plan, sandbox=None):
    sandbox = sandbox or _sandbox(fake)

    async def go():
        await sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=60)

    asyncio.run(go())
    return sandbox


def _commands_after(fake: ComposeFakeAgentenv, mark: int) -> list[str]:
    return fake.commands[mark:]


# -- drives and file staging ------------------------------------------------


def test_each_service_gets_its_own_drive_in_planner_order():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target", "third"))
    _seed_configs(fake, plan)
    _start(fake, plan)
    # One create (no probe VM): the task's VM gets one drive per service.
    assert fake.drives == [[{"driveID": s.drive_id, "readOnly": False,
                             "mountPath": s.mount_path,
                             "source": {"image": s.image}} for s in plan.services]]
    assert [d["driveID"] for d in fake.drives[0]] == ["compose_0", "compose_1", "compose_2"]


def test_compose_file_is_created_before_it_is_written():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    commands = _commands(fake)
    # The explicit project-dir mkdir is the first of the pair; upload_bytes then
    # mkdirs the parent again before writing, so the second one marks the write.
    mkdirs = [i for i, c in enumerate(commands)
              if f"mkdir -p {agentenv_compose.GUEST_PROJECT_DIR}" in c]
    assert len(mkdirs) >= 2 and mkdirs[0] + 1 == mkdirs[1]
    assert json.loads(fake.files[agentenv_compose.GUEST_COMPOSE_PATH]) == plan.compose
    assert agentenv_compose.GUEST_COMPOSE_PATH.startswith("/tmp/yeto-compose")
    assert sandbox.sandbox_id


def test_register_reads_the_drive_config_from_a_staged_file():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    _start(fake, plan)
    registers = [c for c in fake.commands if "plain-snapshotter register" in c]
    assert len(registers) == 2
    assert plan.services[1].local_image in registers[1]
    path = f"{agentenv_compose.GUEST_PROJECT_DIR}/config-compose_1.json"
    assert json.loads(fake.files[path]) == fake.image_configs["compose_1"]


# -- up / failure paths -----------------------------------------------------


def test_up_uses_wait_no_build_no_pull_and_the_remaining_budget():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    _start(fake, plan)
    assert len(fake.ups) == 1
    up = fake.ups[0]
    for flag in ("up", "--detach", "--no-build", "--pull never", "--wait", "--wait-timeout"):
        assert flag in up
    seconds = int(up.split("--wait-timeout")[1].split()[0])
    assert 1 <= seconds <= 60


def test_unhealthy_service_deletes_the_sandbox_and_never_runs_the_agent():
    fake = ComposeFakeAgentenv()
    fake.up_raises_envd = True
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _sandbox(fake)

    async def go():
        with pytest.raises(agentenv_compose.ComposeInfraError, match="compose up failed"):
            await sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=60)

    asyncio.run(go())
    assert sandbox.sandbox_id is None
    assert len(fake.created_ids) == 1 and fake.deleted == fake.created_ids and not fake.live
    assert not [c for c in fake.commands if "exec -T" in c]  # the agent never ran
    # ``up`` was tried, so the project goes down before the delete.
    downs = [i for i, c in enumerate(fake.commands) if " compose " in c and " down " in c]
    assert len(downs) == 1 and fake.deleted_after == [len(fake.commands)]


def _up_error(fake: ComposeFakeAgentenv) -> BaseException:
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _sandbox(fake)

    async def go():
        with pytest.raises((agentenv_compose.ComposeDefinitionError, agentenv_compose.ComposeInfraError)) as err:
            await sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=60)
        return err.value

    error = asyncio.run(go())
    assert sandbox.sandbox_id is None and not fake.live  # every failure deletes the microVM
    return error


def _counted_as_infra(error: BaseException) -> bool:
    """What the trial does with this failure: retried before the agent ran, and counted
    against the task's infra attempts (both read Harbor's recorded class name)."""
    from yeto.rl.engine.agentic_round import infra_failure
    from yeto.rl.harness.harbor.trial import retryable_setup_failure

    name = type(error).__name__
    result = SimpleNamespace(exception_info=SimpleNamespace(exception_type=name, exception_message=str(error)),
                             agent_execution=None, verifier_result=None)
    from yeto.rl.agentic import Outcome

    finished = SimpleNamespace(turns=(), trajectory=SimpleNamespace(
        outcome=Outcome.ABORTED, reason=f"{name}: {error}", verdict=SimpleNamespace(exception_type=name)))
    retried, infra = retryable_setup_failure(result) is not None, infra_failure(finished) is not None
    assert retried == infra
    return infra


@pytest.mark.parametrize("stderr", [
    "dependency failed to start: container yeto-t-abc12345-target-1 is unhealthy",
    "container yeto-t-abc12345-target-1 exited (1)",
    "service \"seed\" didn't complete successfully: exit 2",
])
def test_unhealthy_or_exited_service_is_a_definition_error(stderr):
    """The task's own project broke: not retried and not an infra attempt."""
    fake = ComposeFakeAgentenv()
    fake.up_stderr = stderr
    error = _up_error(fake)
    assert isinstance(error, agentenv_compose.ComposeDefinitionError)
    assert stderr in str(error) and "docker compose ps -a" in str(error)
    assert not _counted_as_infra(error)


def test_wait_timeout_with_a_service_still_unhealthy_is_a_definition_error():
    fake = ComposeFakeAgentenv()
    fake.up_stderr = "application not healthy after 1m0s"
    fake.ps_output = "NAME STATE\ntarget-1 Up 61 seconds (unhealthy)\n"
    error = _up_error(fake)
    assert isinstance(error, agentenv_compose.ComposeDefinitionError) and not _counted_as_infra(error)


def test_wait_timeout_with_every_service_running_stays_infra():
    fake = ComposeFakeAgentenv()
    fake.up_stderr = "application not healthy after 1m0s"
    error = _up_error(fake)
    assert isinstance(error, agentenv_compose.ComposeInfraError) and _counted_as_infra(error)


def test_gateway_5xx_during_up_is_an_infra_error():
    fake = ComposeFakeAgentenv()
    fake.up_gateway_error = "agentenv command_status failed: HTTP 502: upstream unavailable"
    error = _up_error(fake)
    assert isinstance(error, agentenv_compose.ComposeInfraError) and "HTTP 502" in str(error)
    assert _counted_as_infra(error)


def test_failed_up_collects_ps_and_logs_in_its_error():
    fake = ComposeFakeAgentenv()
    fake.up_raises_envd = True
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)

    async def go():
        with pytest.raises(agentenv_compose.ComposeInfraError) as err:
            await _sandbox(fake).start_compose(plan, SPEC, GUEST, startup_timeout_s=60)
        return err

    message = str(asyncio.run(go()).value)
    assert "docker compose ps -a" in message and "docker compose logs" in message


def test_non_plain_driver_is_refused():
    fake = ComposeFakeAgentenv()
    fake.driver = "overlay2"
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    with pytest.raises(agentenv_compose.ComposeInfraError, match="plain snapshotter"):
        asyncio.run(_sandbox(fake).start_compose(plan, SPEC, GUEST, startup_timeout_s=60))


def test_mmds_read_failure_is_infra_error():
    fake = ComposeFakeAgentenv()
    fake.mmds_ok = False
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    with pytest.raises(agentenv_compose.ComposeInfraError, match="instance metadata"):
        asyncio.run(_sandbox(fake).start_compose(plan, SPEC, GUEST, startup_timeout_s=60))


def test_docker_never_ready_is_infra_error():
    fake = ComposeFakeAgentenv()
    fake.docker_ready = False
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    with pytest.raises(agentenv_compose.ComposeInfraError, match="did not become ready"):
        asyncio.run(_sandbox(fake).start_compose(plan, SPEC, GUEST, startup_timeout_s=0))


def test_missing_image_config_names_the_service():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    fake.image_configs = {plan.services[0].drive_id: {"Cmd": ["/bin/sh"]}}
    with pytest.raises(agentenv_compose.ComposeInfraError, match="service target image config"):
        asyncio.run(_sandbox(fake).start_compose(plan, SPEC, GUEST, startup_timeout_s=60))


def test_env_override_rides_on_the_create():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    envs = []
    real_create = fake.create

    def capture(**kwargs):
        envs.append(kwargs.get("env"))
        return real_create(**kwargs)

    fake.create = capture
    sandbox = _sandbox(fake)

    async def go():
        await sandbox.start_compose(plan, SPEC, GUEST, env={"FLAG": "F-1"},
                                    startup_timeout_s=60)

    asyncio.run(go())
    assert envs == [{"FLAG": "F-1"}]


def test_spec_sizes_and_drives_go_to_the_one_create():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    seen = []
    real_create = fake.create

    def capture(**kwargs):
        seen.append({k: kwargs.get(k) for k in ("drives", "cpus", "memory_mb", "disk_size_mb", "cold")})
        return real_create(**kwargs)

    fake.create = capture
    sandbox = _sandbox(fake)
    _start(fake, plan, sandbox)
    (only,) = seen
    assert (only["cpus"], only["memory_mb"], only["disk_size_mb"]) == (8, 16384, 32768)
    assert [d["driveID"] for d in only["drives"]] == ["compose_0", "compose_1"] and only["cold"] is None
    assert sandbox._holds_slot and sandbox._quota._active._value == 1


# -- preflight ---------------------------------------------------------------


@pytest.mark.parametrize("flag,needle", [("bridge", "bridge"), ("netfilter", "netfilter")])
def test_preflight_missing_feature_deletes_the_vm_before_any_register(flag, needle):
    fake = ComposeFakeAgentenv()
    setattr(fake.kernel, flag, False)
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _sandbox(fake)

    async def go():
        with pytest.raises(agentenv_compose.ComposeInfraError, match=needle):
            await sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=60)

    asyncio.run(go())
    # The task's own VM is the only one built, and it is gone again.
    assert len(fake.created_ids) == 1 and fake.deleted == fake.created_ids and not fake.live
    assert not fake.ups and not [c for c in fake.commands if "plain-snapshotter" in c]
    assert sandbox.sandbox_id is None and sandbox._quota._active._value == 2


def test_preflight_reports_every_missing_item_at_once():
    fake = ComposeFakeAgentenv()
    fake.kernel = FakeKernel(bridge=False, netfilter=False)
    with pytest.raises(agentenv_compose.ComposeInfraError) as err:
        asyncio.run(_start_probe(fake))
    for needle in ("bridge", "netfilter"):
        assert needle in str(err.value)


async def _start_probe(fake):
    sandbox = _sandbox(fake)
    await sandbox.start_compose(_plan(), SPEC, GUEST, startup_timeout_s=60)
    return sandbox


def test_preflight_waits_for_docker_so_a_late_bridge_is_not_a_failure():
    """dockerd creates docker0 and its iptables chains during its init: checked as soon
    as envd answers they are absent. The kernel probes run only after Docker answers."""
    fake = ComposeFakeAgentenv()
    fake.docker_ready_after = 3  # dockerd still initializing for three polls
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    _start(fake, plan)
    commands = _commands(fake)
    ready = max(i for i, c in enumerate(commands) if "docker info" in c)
    probes = [i for i, c in enumerate(commands) if "/sys/module/bridge" in c or "ip_tables_names" in c]
    assert fake.docker_polls == 4 and probes and min(probes) > ready
    assert len(fake.ups) == 1


def test_docker_never_ready_names_a_missing_kernel_feature_too():
    fake = ComposeFakeAgentenv()
    fake.docker_ready = False
    fake.kernel = FakeKernel(bridge=False, after_docker=False)
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    with pytest.raises(agentenv_compose.ComposeInfraError, match="did not become ready") as err:
        asyncio.run(_sandbox(fake).start_compose(plan, SPEC, GUEST, startup_timeout_s=0))
    assert "bridge" in str(err.value) and "netfilter" not in str(err.value)
    assert fake.deleted == fake.created_ids and not fake.live


@pytest.mark.parametrize("count", [0, 25])
def test_drive_slots_are_checked_before_any_vm(count):
    fake = ComposeFakeAgentenv()
    plan = _plan(tuple(f"s{i}" for i in range(count)))
    quota = AgentenvQuota(1, 30)
    sandbox = _sandbox(fake, quota=quota)
    with pytest.raises(agentenv_compose.ComposeDefinitionError, match="drive"):
        asyncio.run(sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=60))
    assert fake.created == 0 and not sandbox._holds_slot and quota._active._value == 1


def test_twenty_four_services_fit():
    fake = ComposeFakeAgentenv()
    plan = _plan(tuple(f"s{i}" for i in range(24)))
    _seed_configs(fake, plan)
    _start(fake, plan)
    assert len(fake.drives[0]) == 24


# -- registration --------------------------------------------------------------


def test_mmds_read_sends_accept_json_with_a_v2_token():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    _start(fake, plan)
    (read,) = [c for c in fake.commands if "imageConfigs" in c]
    assert "Accept: application/json" in read
    assert "X-metadata-token-ttl-seconds" in read and "X-metadata-token: $token" in read


def test_register_failure_is_compose_infra_error():
    fake = ComposeFakeAgentenv()
    fake.register_fails = True
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _sandbox(fake)
    with pytest.raises(agentenv_compose.ComposeInfraError, match="register service main image failed"):
        asyncio.run(sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=60))
    assert fake.deleted == fake.created_ids and not fake.live and not fake.ups


def test_register_is_bounded_by_the_startup_budget():
    fake = ComposeFakeAgentenv(hang_on="plain-snapshotter register")
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _sandbox(fake)

    async def go():
        with pytest.raises(agentenv_compose.ComposeInfraError, match="startup budget"):
            await asyncio.wait_for(sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=0.2),
                                   timeout=10)

    asyncio.run(go())
    assert fake.stopped and fake.deleted == fake.created_ids and not fake.ups


def test_every_guest_command_runs_under_bin_sh():
    """The compose guest has no bash: every command (start, up, down) asks for /bin/sh."""
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    asyncio.run(sandbox.stop_compose(plan))
    assert fake.shells and all(shell == ["/bin/sh", "-c"] for shell in fake.shells)


# -- teardown ----------------------------------------------------------------


def test_stop_compose_downs_before_delete():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    real = sandbox.sandbox_id
    mark = len(fake.commands)
    asyncio.run(sandbox.stop_compose(plan))
    (down,) = [c for c in _commands_after(fake, mark) if " compose " in c]
    assert " down " in down and "--remove-orphans" in down and "-t 10" in down
    # Order: the stop's down is the command right after the mark, then the delete.
    assert fake.deleted_after[-1] == mark + 1
    assert sandbox.sandbox_id is None and fake.deleted[-1] == real and not fake.live


def test_stop_compose_deletes_even_when_down_fails():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    fake.down_fails = True
    real = sandbox.sandbox_id
    asyncio.run(sandbox.stop_compose(plan))
    assert fake.deleted == [real] and sandbox.sandbox_id is None and not fake.live


# -- per-service operations --------------------------------------------------


def _env_with_guest(tmp_path: Path, fake: ComposeFakeAgentenv, sandbox: AgentenvSandbox,
                    plan) -> AgentenvEnvironment:
    env = AgentenvEnvironment(
        environment_dir=tmp_path, environment_name="t1", session_id="task__abc__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image=GUEST, workdir="/app",
                                          memory_mb=16384, cpus=8),
        client=fake, quota=AgentenvQuota(2, 30))
    env._sandbox = sandbox
    return env


def test_sidecar_exec_touches_only_that_service(tmp_path: Path):
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    env = _env_with_guest(tmp_path, fake, sandbox, plan)
    guest = ComposeGuest(env, sandbox, project_name=plan.project_name)
    before = len(fake.commands)
    asyncio.run(guest.service_exec("id", service="target"))
    added = fake.commands[before:]
    assert len(added) == 1 and "exec -T" in added[0] and " target " in added[0]
    assert added[0].rstrip().endswith("sh -c id")
    assert " main " not in added[0]


def test_main_exec_adds_umask_workdir_and_user(tmp_path: Path):
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    env = _env_with_guest(tmp_path, fake, sandbox, plan)
    guest = ComposeGuest(env, sandbox, project_name=plan.project_name)
    asyncio.run(guest.service_exec("id"))
    command = fake.commands[-1]
    assert "umask 022; id" in command and " main " in command and "-w /app" in command


def test_stop_service_leaves_the_rest_running():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target", "third"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    guest = ComposeGuest(SimpleNamespace(), sandbox, project_name=plan.project_name)
    asyncio.run(guest.stop_service("target"))
    stops = [c for c in fake.commands if " compose " in c and " stop " in c]
    assert len(stops) == 1 and stops[0].rstrip().endswith("target")
    assert " down " not in " ".join(fake.commands)


def test_download_dir_from_a_sidecar_goes_through_compose_cp(tmp_path: Path):
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    guest = ComposeGuest(SimpleNamespace(), sandbox, project_name=plan.project_name)
    before = len(fake.commands)
    asyncio.run(guest.service_download_dir("/logs/artifacts", tmp_path / "out",
                                           service="target"))
    added = fake.commands[before:]
    assert any("cp" in c and "target:/logs/artifacts/." in c for c in added)
    assert (tmp_path / "out").is_dir()


def test_cancelled_start_still_deletes_the_vm_without_a_down():
    fake = ComposeFakeAgentenv(hang_on=" up ")
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _sandbox(fake)

    async def go():
        task = asyncio.create_task(sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=60))
        while not fake.ups:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert fake.deleted == fake.created_ids and not fake.live
    assert not [c for c in fake.commands if " down " in c]  # a cancel deletes at once
    assert sandbox._quota._active._value == 2


def test_cancelled_stop_compose_still_deletes_the_vm():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    real = sandbox.sandbox_id
    fake.hang_on = " down "

    async def go():
        task = asyncio.create_task(sandbox.stop_compose(plan))
        while not [c for c in fake.commands if " down " in c]:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert fake.deleted == [real] and not fake.live and sandbox.sandbox_id is None
    assert fake.stopped  # the hung down was stopped in the guest
    assert sandbox._quota._active._value == 2


def test_close_after_a_good_start_downs_before_the_delete():
    """The environment's re-up after the proxy rewrite may fail after ``start_compose``
    returned; its cleanup is ``close()``, which must still bring the project down."""
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    mark = len(fake.commands)
    asyncio.run(sandbox.close())
    (down,) = fake.commands[mark:]
    assert " down " in down and plan.project_name in down
    assert fake.deleted_after[-1] == mark + 1 and not fake.live
    asyncio.run(sandbox.close())  # idempotent: no second down
    assert len(fake.commands) == mark + 1


def test_real_compose_plan_dataclasses_drive_the_start():
    services = tuple(agentenv_compose.ComposeService(
        name, f"sha256:{i:064x}", f"compose_{i}", f"/mnt/compose_{i}",
        f"aenv-compose/service-{i}:local") for i, name in enumerate(("main", "target")))
    plan = agentenv_compose.ComposePlan("yeto-t-real0001",
                                        {"services": {s.name: {"image": s.local_image}
                                                      for s in services}},
                                        services, (), ())
    fake = ComposeFakeAgentenv()
    _seed_configs(fake, plan)
    _start(fake, plan)
    assert [d["driveID"] for d in fake.drives[-1]] == ["compose_0", "compose_1"]
    assert any("aenv-compose/service-1:local /mnt/compose_1" in c for c in fake.commands)


def test_preflight_failure_is_infra_error_not_definition_error():
    assert issubclass(agentenv_compose.ComposeInfraError, RuntimeError)
    assert not issubclass(agentenv_compose.ComposeInfraError, ValueError)
    assert issubclass(agentenv_compose.ComposeDefinitionError, ValueError)
    assert not issubclass(agentenv_compose.ComposeDefinitionError, AgentenvError)


class _FlakyDelete(ComposeFakeAgentenv):
    """Deletes fail ``failures`` times (a gateway blip), then succeed."""

    def __init__(self, failures: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.failures, self.delete_calls = failures, 0

    def delete(self, sandbox_id: str) -> None:
        self.delete_calls += 1
        if self.delete_calls <= self.failures:
            raise AgentenvError("agentenv delete failed: ConnectError")
        super().delete(sandbox_id)


@pytest.mark.parametrize("failures, deleted", [(2, True), (99, False)])
def test_close_retries_a_failed_delete(failures, deleted):
    """A blip during teardown must not leave the microVM billing until its TTL."""
    from yeto.rl.harness.harbor import agentenv_sandbox

    client = _FlakyDelete(failures)
    box = AgentenvSandbox(client, AgentenvQuota(2, 30), name="t", template="img:1",
                          sleep=_no_sleep, poll_interval_s=0.0)

    async def go():
        await box.start(SandboxSpec(template="img:1"))
        sandbox_id = box.sandbox_id
        await box.close()
        return sandbox_id

    sandbox_id = asyncio.run(go())
    assert client.delete_calls == (failures + 1 if deleted else agentenv_sandbox.DELETE_ATTEMPTS)
    assert (sandbox_id not in client.live) is deleted
    assert agentenv_sandbox.undeleted_ids() == ([] if deleted else [sandbox_id])


def test_compose_delete_failure_is_recorded_and_flushed_later():
    """A compose guest whose ``down`` worked but whose VM delete kept failing goes into
    the failed-delete record; the pool-close flush deletes it once the gateway is back."""
    from yeto.rl.harness.harbor import agentenv_sandbox

    fake = _FlakyDelete(agentenv_sandbox.DELETE_ATTEMPTS)
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _start(fake, plan)
    real = sandbox.sandbox_id
    mark = len(fake.commands)
    asyncio.run(sandbox.close())
    (down,) = fake.commands[mark:]
    assert " down " in down and plan.project_name in down
    assert fake.delete_calls == agentenv_sandbox.DELETE_ATTEMPTS and real in fake.live
    assert agentenv_sandbox.undeleted_ids() == [real] and sandbox.sandbox_id is None
    assert agentenv_sandbox.flush_undeleted() == []  # the gateway answers again
    assert real not in fake.live and agentenv_sandbox.undeleted_ids() == []
