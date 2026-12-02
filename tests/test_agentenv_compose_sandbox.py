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

try:  # teammate B owns this module; stub it until it lands so C can run alone
    from yeto.rl.harness.harbor import agentenv_compose  # noqa: F401
except ImportError:
    import sys
    import types

    agentenv_compose = types.ModuleType("yeto.rl.harness.harbor.agentenv_compose")
    agentenv_compose.GUEST_COMPOSE_PATH = "/tmp/yeto-compose/compose.json"
    agentenv_compose.GUEST_PROJECT_DIR = "/tmp/yeto-compose"
    agentenv_compose.ComposeDefinitionError = type("ComposeDefinitionError", (ValueError,), {})
    agentenv_compose.ComposeInfraError = type("ComposeInfraError", (RuntimeError,), {})
    sys.modules[agentenv_compose.__name__] = agentenv_compose
    import yeto.rl.harness.harbor as _harbor_pkg
    from yeto.rl.harness.harbor import __dict__ as _harbor_ns  # noqa: F401
    setattr(_harbor_pkg, "agentenv_compose", agentenv_compose)
from yeto.rl.harness.harbor.agentenv_client import (
    AgentenvError,
    AgentenvQuota,
    CommandStatus,
)
from yeto.rl.harness.harbor.agentenv_env import AgentenvEnvironment
from yeto.rl.harness.harbor.agentenv_guest import ComposeGuest
from yeto.rl.harness.harbor.agentenv_sandbox import AgentenvSandbox, SandboxSpec

pytest.importorskip("harbor")
from harbor.models.task.config import EnvironmentConfig  # noqa: E402
from harbor.models.trial.paths import TrialPaths  # noqa: E402


class FakeKernel:
    """What the guest node reports for the preflight probes."""

    def __init__(self, *, bridge: bool = True, netfilter: bool = True, free_mb: int = 8192) -> None:
        self.bridge, self.netfilter, self.free_mb = bridge, netfilter, free_mb


class ComposeFakeAgentenv(FakeAgentenv):
    """FakeAgentenv plus drive capture and the compose command branches."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.drives: list[list[dict]] = []
        self.created_ids: list[str] = []
        self.kernel = FakeKernel()
        # Every command the sandbox ran, in order, with its sandbox id.
        self.trace: list[tuple[str, str]] = []
        self.unhealthy: tuple[str, ...] = ()
        self.docker_ready = True
        self.driver = "plain"
        self.image_configs: dict[str, dict] = {}
        self.up_raises_envd = False
        self.mmds_ok = True
        self.down_fails = False
        self.ups: list[str] = []
        self.deleted_after: list[int] = []

    def create(self, *, drives=None, cpus=None, memory_mb=None, disk_size_mb=None, cold=None, **kwargs) -> str:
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
        if " compose " in command and " up " in command:
            self.ups.append(command)
        return pid

    def command_status(self, sandbox_id: str, process_id: int) -> CommandStatus:
        command = self.commands[process_id - 1]
        sandbox = self.created_ids.index(sandbox_id) if sandbox_id in self.created_ids else -1
        # The DinD preflight only matters when the *probe* is the current VM.
        is_probe = sandbox_id in self.created_ids[:-1] or len(self.created_ids) == 1
        if "bridge" in command or command.startswith("test -d /sys/class/net"):
            ok = is_probe and self.kernel.bridge
            return CommandStatus(running=False, exit_code=0 if ok else 1, stdout="", stderr="")
        if "/proc/net/ip_tables_names" in command:
            ok = is_probe and self.kernel.netfilter
            return CommandStatus(running=False, exit_code=0 if ok else 1, stdout="", stderr="")
        if "df -Pk /mnt" in command:
            ok = is_probe and self.kernel.free_mb >= 1024
            return CommandStatus(running=False, exit_code=0 if ok else 1, stdout="", stderr="")
        if "docker info" in command:
            if not self.docker_ready:
                return CommandStatus(running=False, exit_code=1, stdout="", stderr="daemon down")
            return CommandStatus(running=False, exit_code=0, stdout=self.driver + "\n", stderr="")
        if "imageConfigs" in command:
            if not self.mmds_ok:
                return CommandStatus(running=False, exit_code=1, stdout="", stderr="mmds 500")
            body = json.dumps([{"driveId": k, "config": v} for k, v in self.image_configs.items()])
            return CommandStatus(running=False, exit_code=0, stdout=body, stderr="")
        if "plain-snapshotter" in command:
            return CommandStatus(running=False, exit_code=0, stdout="registered", stderr="")
        if " up " in command:
            if self.up_raises_envd:
                return CommandStatus(running=False, exit_code=1, stdout="",
                                     stderr="dependency failed to start")
            return CommandStatus(running=False, exit_code=0, stdout="", stderr="")
        if "ps -a" in command:
            return CommandStatus(running=False, exit_code=0,
                                 stdout="NAME STATE\ntarget-1 running\n", stderr="")
        if "logs" in command:
            return CommandStatus(running=False, exit_code=0, stdout="target | ready\n", stderr="")
        if " down " in command:
            return CommandStatus(running=False, exit_code=1 if self.down_fails else 0,
                                 stdout="", stderr="down boom" if self.down_fails else "")
        return CommandStatus(running=False, exit_code=0, stdout="ok\n", stderr="")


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
    # Two creates: the probe VM gets none, the real VM gets one drive per service.
    assert fake.drives == [[], [{"driveID": s.drive_id, "readOnly": False,
                                 "mountPath": s.mount_path,
                                 "source": {"image": s.image}} for s in plan.services]]
    assert [d["driveID"] for d in fake.drives[1]] == ["compose_0", "compose_1", "compose_2"]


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
    assert fake.deleted == fake.created_ids and not fake.live  # probe VM + real VM
    assert not [c for c in fake.commands if "exec -T" in c]  # the agent never ran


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


def test_env_override_rides_on_both_creates():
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
    assert envs == [{"FLAG": "F-1"}, {"FLAG": "F-1"}]


def test_spec_sizes_go_to_the_real_create_only():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    seen = []
    real_create = fake.create

    def capture(**kwargs):
        seen.append({k: kwargs.get(k) for k in ("drives", "cpus", "memory_mb", "disk_size_mb")})
        return real_create(**kwargs)

    fake.create = capture
    sandbox = _sandbox(fake)
    _start(fake, plan, sandbox)
    assert seen[0]["drives"] is None and seen[0]["cpus"] is None
    assert (seen[1]["cpus"], seen[1]["memory_mb"], seen[1]["disk_size_mb"]) == (8, 16384, 32768)
    # The probe is gone, but its quota slot stayed with the real VM.
    assert sandbox._holds_slot and sandbox._quota._active._value == 1
    assert sandbox.usage_seconds is None


# -- preflight ---------------------------------------------------------------


@pytest.mark.parametrize("flag,needle", [("bridge", "bridge"), ("netfilter", "netfilter"),
                                         ("free_mb", "free under /mnt")])
def test_preflight_missing_feature_creates_no_real_sandbox(flag, needle):
    fake = ComposeFakeAgentenv()
    setattr(fake.kernel, flag, False if flag != "free_mb" else 512)
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _sandbox(fake)

    async def go():
        with pytest.raises(agentenv_compose.ComposeInfraError, match=needle):
            await sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=60)

    asyncio.run(go())
    # Only the probe VM was built and it is gone again.
    assert len(fake.created_ids) == 1 and fake.deleted == fake.created_ids and not fake.live
    assert not fake.ups


def test_preflight_reports_every_missing_item_at_once():
    fake = ComposeFakeAgentenv()
    fake.kernel = FakeKernel(bridge=False, netfilter=False, free_mb=10)
    with pytest.raises(agentenv_compose.ComposeInfraError) as err:
        asyncio.run(_start_probe(fake))
    for needle in ("bridge", "netfilter", "free under /mnt"):
        assert needle in str(err.value)


async def _start_probe(fake):
    sandbox = _sandbox(fake)
    await sandbox.start_compose(_plan(), SPEC, GUEST, startup_timeout_s=60)
    return sandbox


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
    assert fake.deleted == [fake.created_ids[0], real] and sandbox.sandbox_id is None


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


def test_cancelled_start_still_deletes_the_probe_vm():
    fake = ComposeFakeAgentenv()
    plan = _plan(("main", "target"))
    _seed_configs(fake, plan)
    sandbox = _sandbox(fake)

    async def go():
        task = asyncio.create_task(sandbox.start_compose(plan, SPEC, GUEST, startup_timeout_s=60))
        while not fake.created_ids:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert fake.deleted == fake.created_ids and not fake.live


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
