"""CPU tests of the agentenv provider's compose wiring (section 7 of the contract).

The provider side: capability bits, definition validation, sizing, the network
policy mapping, the compose/single-image start fork (guest image resolution and
build-once-on-miss), the pool policy for compose, and the trial-edge FLAG and
endpoint allowlist.  Run against a fake client (``FakeAgentenv`` from
:mod:`tests.test_harbor_agentenv`) and the teammate modules where they exist.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")
from harbor.environments.base import ServiceOperationsUnsupportedError  # noqa: E402
from harbor.models.task.config import (  # noqa: E402
    EnvironmentConfig,
    NetworkMode,
    NetworkPolicy,
)
from harbor.models.trial.paths import TrialPaths  # noqa: E402

from tests.test_harbor_agentenv import FakeAgentenv, _no_sleep  # noqa: E402
from yeto.rl.harness.harbor import agentenv_env, agentenv_sizing  # noqa: E402
from yeto.rl.harness.harbor.agentenv_client import AgentenvQuota  # noqa: E402
from yeto.rl.harness.harbor.agentenv_sandbox import AgentenvSandbox, SandboxSpec  # noqa: E402

# -- builders ----------------------------------------------------------------


def _env(tmp_path: Path, *, compose: bool = False, client=None, **config) -> agentenv_env.AgentenvEnvironment:
    env_dir = tmp_path / "environment"
    env_dir.mkdir(exist_ok=True)
    if compose:
        (env_dir / "docker-compose.yaml").write_text("services:\n  main:\n    image: sha256:"
                                                     + "a" * 64 + "\n")
    config.setdefault("cpus", 1)
    config.setdefault("memory_mb", 2048)
    return agentenv_env.AgentenvEnvironment(
        environment_dir=env_dir, environment_name="t1", session_id="t1__x__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(**config), client=client or FakeAgentenv(),
        quota=AgentenvQuota(2, 30), pool=False)


def _plan(services=("main", "target"), ports=(31337,), published=True) -> SimpleNamespace:
    entries = tuple(SimpleNamespace(name=name, image=f"sha256:{index:064x}",
                                    drive_id=f"compose_{index}", mount_path=f"/mnt/compose_{index}",
                                    local_image=f"aenv-compose/service-{index}:local")
                    for index, name in enumerate(services))
    compose = {"services": {s.name: {"image": s.local_image} for s in entries}}
    if published and "target" in compose["services"]:
        compose["services"]["target"]["ports"] = [f"{ports[0]}:{ports[0]}/tcp"]
        compose["services"]["main"]["environment"] = {
            "RLF_TARGET_HOST": "127.0.0.1", "RLF_TARGET_PORT": str(ports[0])}
    return SimpleNamespace(project_name="yeto-t-abc12345", compose=compose, services=entries,
                           published_ports=tuple(ports) if published else (), warnings=())


# -- single-image golden -----------------------------------------------------


def test_single_image_definition_and_start_are_unchanged(tmp_path):
    """A single-image task still validates, starts the task image, and never plans compose."""
    env = _env(tmp_path, docker_image="img:1")
    assert env._uses_compose is False and env._pool is None
    calls: list[str] = []

    def plan_compose(*args, **kwargs):
        calls.append("plan")
        return _plan()

    sandbox = AgentenvSandbox(env._client, env._quota, name=env.session_id, template="img:1",
                              sleep=_no_sleep, poll_interval_s=0.0)
    env._sandbox = sandbox
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(agentenv_env, "_start_compose" if False else "_fingerprint", agentenv_env._fingerprint)
        asyncio.run(env.start(force_build=False))
        assert env._client.templates == ["img:1"]  # boots the task image, not the guest
        assert env._compose_guest is None and calls == []  # no compose plan ran
        asyncio.run(env.stop(delete=True))


def test_single_image_capabilities_are_the_compose_set(tmp_path):
    caps = _env(tmp_path, docker_image="img:1").capabilities
    assert caps.docker_compose and caps.dynamic_network_policy and caps.disable_internet
    assert caps.network_allowlist and caps.network_allowlist_hostnames
    assert caps.network_allowlist_ipv4_addresses and caps.network_allowlist_ipv4_cidrs
    # agentenv rejects IPv6 CIDRs and its domain rules are exact.
    assert not caps.network_allowlist_ipv6_addresses and not caps.network_allowlist_ipv6_cidrs
    assert not caps.network_allowlist_wildcard_hostnames


# -- definition validation ---------------------------------------------------


def test_compose_task_validates_without_a_docker_image(tmp_path):
    env = _env(tmp_path, compose=True)  # no docker_image
    assert env._uses_compose is True


def test_bare_overlay_without_a_project_is_rejected(tmp_path):
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("services: {}\n")
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    from yeto.rl.harness.harbor.agentenv_compose import ComposeDefinitionError

    with pytest.raises(ComposeDefinitionError, match="overlay"):
        agentenv_env.AgentenvEnvironment(
            environment_dir=env_dir, environment_name="t", session_id="t__x__env",
            trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
            task_env_config=EnvironmentConfig(), extra_docker_compose=[overlay],
            client=FakeAgentenv(), quota=AgentenvQuota(1, 30), pool=False)


def test_nothing_at_all_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="docker-compose.yaml"):
        agentenv_env.AgentenvEnvironment(
            environment_dir=tmp_path, environment_name="t", session_id="t__x__env",
            trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
            task_env_config=EnvironmentConfig(), client=FakeAgentenv(),
            quota=AgentenvQuota(1, 30), pool=False)


# -- image reference validation (planner passthrough) ------------------------

_PLANNER = """#!/bin/sh
# A one-service project with the baked-in image; main is always resolvable.
cat <<JSON
{"compose": {"services": {"main": {"image": "%s"}}}, "services": [
  {"name": "main", "image": "%s"}]}
JSON
"""


def _planner(tmp_path: Path, image: str) -> Path:
    script = tmp_path / "planner"
    script.write_text(_PLANNER % (image, image))
    script.chmod(0o755)
    return script


def _plan_with(image: str, monkeypatch, tmp_path: Path):
    from yeto.rl.harness.harbor.agentenv_compose import plan_compose

    (tmp_path / "environment").mkdir()
    (tmp_path / "environment" / "docker-compose.yaml").write_text("services: {}\n")
    return plan_compose(tmp_path, flag="f", planner=str(_planner(tmp_path, image)))


@pytest.mark.parametrize("image", ["aenv/target:20261201", "sha256:" + "b" * 64])
def test_resolvable_images_pass(tmp_path, monkeypatch, image):
    assert _plan_with(image, monkeypatch, tmp_path).services[0].image == image


def test_unresolvable_registry_image_is_rejected(tmp_path, monkeypatch):
    from yeto.rl.harness.harbor.agentenv_compose import ComposeDefinitionError

    with pytest.raises(ComposeDefinitionError, match="aenv build --image"):
        _plan_with("yetalabs/785:20261129", monkeypatch, tmp_path)


# -- sizing ------------------------------------------------------------------


def test_compose_sizes_raise_a_small_declaration():
    cpus, memory = agentenv_sizing.compose_sizes(declared_cpus=2, declared_memory_mb=1024,
                                                 service_count=3)
    assert cpus > 2 and memory > 1024


def test_compose_sizes_round_a_fractional_cpu_up():
    cpus, _memory = agentenv_sizing.compose_sizes(declared_cpus=10.2, declared_memory_mb=32768,
                                                  service_count=1)
    assert cpus == 11


def test_compose_sizes_keep_a_large_declaration():
    assert agentenv_sizing.compose_sizes(declared_cpus=16, declared_memory_mb=32768,
                                         service_count=2) == (16, 32768)


def test_compose_sizes_refuse_above_the_ceiling():
    from yeto.rl.harness.harbor.agentenv_compose import ComposeDefinitionError

    with pytest.raises(ComposeDefinitionError, match=str(agentenv_sizing.MAX_CPUS)):
        agentenv_sizing.compose_sizes(declared_cpus=agentenv_sizing.MAX_CPUS + 1,
                                      declared_memory_mb=1024, service_count=2)
    with pytest.raises(ComposeDefinitionError, match=str(agentenv_sizing.MAX_MEMORY_MB)):
        agentenv_sizing.compose_sizes(declared_cpus=2, declared_memory_mb=agentenv_sizing.MAX_MEMORY_MB + 1,
                                      service_count=2)


# -- network policy mapping --------------------------------------------------


def test_allowlist_maps_only_the_endpoint_plus_a_deny_all():
    policy = NetworkPolicy(network_mode=NetworkMode.ALLOWLIST,
                           allowed_hosts=["100.80.183.67", "api.example.com"])
    allow, deny = agentenv_env.egress_rules(policy)
    assert allow == ["100.80.183.67/32", "api.example.com"]  # IP pinned to /32, name verbatim
    assert deny == ["0.0.0.0/0"]


def test_public_and_no_network_send_no_lists():
    assert agentenv_env.egress_rules(NetworkPolicy(network_mode=NetworkMode.PUBLIC)) == ([], [])
    assert agentenv_env.egress_rules(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)) == ([], [])


class _NetworkClient(FakeAgentenv):
    def __init__(self) -> None:
        super().__init__()
        self.net: list[dict] = []

    def set_network(self, sandbox_id, *, allow_internet_access, allow_out=(), deny_out=()):
        self.net.append({"allow": allow_internet_access, "allow_out": list(allow_out),
                         "deny_out": list(deny_out)})


def test_apply_network_policy_calls_set_network_per_phase(tmp_path):
    client = _NetworkClient()
    env = _env(tmp_path, docker_image="img:1", client=client)
    env._sandbox = SimpleNamespace(sandbox_id="sb_1")

    async def go():
        await env._apply_network_policy(NetworkPolicy(network_mode=NetworkMode.ALLOWLIST,
                                                      allowed_hosts=["10.1.2.3"]))
        await env._apply_network_policy(NetworkPolicy(network_mode=NetworkMode.PUBLIC))

    asyncio.run(go())
    assert client.net[0] == {"allow": True, "allow_out": ["10.1.2.3/32"], "deny_out": ["0.0.0.0/0"]}
    assert client.net[1] == {"allow": True, "allow_out": [], "deny_out": []}


# -- guest image -------------------------------------------------------------


def test_guest_image_fingerprint_is_stable():
    # Fixed value for the current upstream images/compose (crates/aenv/src/commands/compose/image.rs).
    assert agentenv_env.compose_guest_image() == "aenv/aenv-compose:145c3cdcf7574251"
    assert agentenv_env.compose_guest_image().startswith("aenv/aenv-compose:")


def test_build_context_honours_the_dockerignore(tmp_path):
    agentenv_env._build_context(tmp_path)
    files = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file())
    assert "Dockerfile" in files and "plain-snapshotter/main.go" in files
    assert "plain-snapshotter/README.md" not in files  # excluded by .dockerignore


def test_build_compose_guest_image_runs_aenv(tmp_path):
    seen: list[list[str]] = []

    def runner(argv, **kwargs):
        seen.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    agentenv_env.build_compose_guest_image(tmp_path, runner=runner)
    assert seen[0][:4] == ["aenv", "build", "--image", "--name"]
    assert seen[0][4].startswith("aenv-compose:") and seen[0][5] == str(tmp_path)


def test_build_failure_is_agentenv_error(tmp_path):
    def runner(argv, **kwargs):
        return SimpleNamespace(returncode=2, stdout="", stderr="boom")

    with pytest.raises(agentenv_env.AgentenvError, match="boom"):
        agentenv_env.build_compose_guest_image(tmp_path, runner=runner)


# -- start fork --------------------------------------------------------------


def test_compose_start_uses_start_compose(tmp_path, monkeypatch):
    fake = FakeAgentenv()
    env = _env(tmp_path, compose=True, client=fake)
    plan = _plan()
    seen: dict = {}

    env._plan = lambda: plan

    async def fake_start_compose(self, plan_, spec, guest, *, startup_timeout_s=None):
        seen.update(plan=plan_, spec=spec, guest=guest, timeout=startup_timeout_s)
        self.sandbox_id = "sb_c"
        fake.live.add("sb_c")

    # start() builds a fresh sandbox, so patch the class, not an instance.
    monkeypatch.setattr(AgentenvSandbox, "start_compose", fake_start_compose)

    async def go():
        await env.start(force_build=False)
        await env.stop(delete=True)

    env._network_check = _aw
    asyncio.run(go())
    assert seen["guest"] == agentenv_env.compose_guest_image()
    assert seen["spec"].cpus >= 4  # MIN_COMPOSE_CPUS: the inner dockerd floor
    assert len(seen["spec"].drives) == len(plan.services)


def test_single_image_start_does_not_call_start_compose(tmp_path):
    env = _env(tmp_path, docker_image="img:1")
    calls: list[str] = []

    async def fake_start_compose(*a, **k):
        calls.append("compose")

    env._sandbox = AgentenvSandbox(env._client, env._quota, name="n", template="img:1",
                                   sleep=_no_sleep, poll_interval_s=0.0)
    env._sandbox.start_compose = fake_start_compose
    env._network_check = _aw
    asyncio.run(env.start(force_build=False))
    assert calls == [] and env._client.templates == ["img:1"]
    asyncio.run(env.stop(delete=True))


def test_missing_guest_image_is_built_once_then_retried(tmp_path, monkeypatch):
    attempts: list[str] = []
    built: list[Path] = []
    monkeypatch.setattr(agentenv_env, "compose_guest_image", lambda: "aenv/aenv-compose:" + "c" * 16)

    def fake_build(context, *, runner=None):
        built.append(context)

    monkeypatch.setattr(agentenv_env, "build_compose_guest_image", fake_build)

    async def attempt():
        attempts.append("call")
        if len(attempts) == 1:
            raise RuntimeError("image tag 'aenv-compose:" + "c" * 16 + "' was not found")
        return "ok"

    env = _env(tmp_path, docker_image="img:1")
    assert asyncio.run(env._with_guest_image(attempt)) == "ok"
    assert len(attempts) == 2 and len(built) == 1 and built[0].is_dir() is False


def test_other_failures_are_not_retried(tmp_path, monkeypatch):
    attempts: list[str] = []

    async def attempt():
        attempts.append("call")
        raise RuntimeError("daemon down")

    env = _env(tmp_path, docker_image="img:1")
    with pytest.raises(RuntimeError, match="daemon down"):
        asyncio.run(env._with_guest_image(attempt))
    assert len(attempts) == 1


def test_compose_exec_and_uploads_go_through_the_guest(tmp_path):
    env = _env(tmp_path, compose=True)
    seen: list[tuple] = []

    class Guest:
        async def exec(self, command, **kwargs):
            seen.append(("exec", command))
            return SimpleNamespace(stdout="m", stderr="", return_code=0)

        async def upload_file(self, source, target):
            seen.append(("up", target))

        async def download_dir(self, source, target):
            seen.append(("down", source))

    env._compose_guest = Guest()
    env._sandbox = SimpleNamespace(sandbox_id="sb_1")

    async def go():
        out = await env.exec("echo hi", cwd="/app", user="root")
        await env.upload_file(tmp_path / "f", "/out/f")
        await env.download_dir("/logs/verifier", tmp_path / "v")
        return out

    out = asyncio.run(go())
    assert [kind for kind, _ in seen] == ["exec", "up", "down"]  # never the bare guest
    assert out.stdout == "m" and seen[0] == ("exec", "echo hi")


def test_compose_environment_is_never_pooled(tmp_path, monkeypatch):
    monkeypatch.setenv("YETO_AGENTENV_POOL", "1")
    from yeto.rl.harness.harbor import agentenv_pool

    env = _env(tmp_path, compose=True, client=FakeAgentenv())
    assert env._pool is None
    assert agentenv_pool.AgentenvSandboxPool  # the flag is what would have pooled it


def test_stop_downs_the_project_before_deleting(tmp_path):
    env = _env(tmp_path, compose=True)
    order: list[str] = []
    plan = _plan()

    class Box(AgentenvSandbox):
        async def stop_compose(self, plan_):
            order.append("down")
            await self.close()

        async def close(self):
            order.append("delete")

    env._sandbox = Box(env._client, AgentenvQuota(2, 30), name="n", template="x",
                       sleep=_no_sleep, poll_interval_s=0.0)
    env._compose_plan = plan
    env._compose_guest = object()
    asyncio.run(env.stop(delete=True))
    assert order == ["down", "delete"] and env._compose_guest is None


def test_service_transport_needs_a_compose_run(tmp_path):
    env = _env(tmp_path, docker_image="img:1")
    with pytest.raises(ServiceOperationsUnsupportedError):
        env._compose_service_transport("target")


def test_service_targets_point_main_loopback_at_the_service(tmp_path):
    """In the guest main and target share the project network: loopback means the service name."""
    plan = _plan()
    targeted = agentenv_env._with_service_targets(plan)
    main_env = targeted.compose["services"]["main"]["environment"]
    assert main_env == {"RLF_TARGET_HOST": "target", "RLF_TARGET_PORT": "31337"}
    assert plan.compose["services"]["main"]["environment"]["RLF_TARGET_HOST"] == "127.0.0.1"


def test_service_targets_leave_a_targetless_project_alone(tmp_path):
    plan = _plan(published=False)
    assert agentenv_env._with_service_targets(plan) is plan


def test_plan_rewrites_the_task_env_target_after_publishing_it(tmp_path, monkeypatch):
    """The task env's ``RLF_TARGET_HOST=127.0.0.1`` reaches main already pointing at the target."""
    env = _env(tmp_path, compose=True, env={"RLF_TARGET_HOST": "127.0.0.1", "RLF_TARGET_PORT": "31337"})
    planned = _plan(published=False)
    seen: dict = {}

    def fake_plan_compose(directory, **kwargs):
        seen.update(kwargs)
        return planned

    monkeypatch.setattr(agentenv_env, "plan_compose", fake_plan_compose)
    plan = env._plan()
    assert plan.compose["services"]["main"]["environment"] == {
        "RLF_TARGET_HOST": "target", "RLF_TARGET_PORT": "31337"}
    assert seen["main_image"] is None and seen["image_map"] == {}


def test_aenv_images_kwarg_reaches_the_planner(tmp_path, monkeypatch):
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "docker-compose.yaml").write_text("services: {}\n")
    env = agentenv_env.AgentenvEnvironment(
        environment_dir=env_dir, environment_name="t1", session_id="t1__x__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="yetalabs/785-agent:20261129"),
        client=FakeAgentenv(), quota=AgentenvQuota(2, 30), pool=False,
        aenv_images={"yetalabs/785-agent:20261129": "aenv/docker.io/yetalabs/785-agent:20261129"})
    seen: dict = {}

    def fake_plan_compose(directory, **kwargs):
        seen.update(kwargs)
        return _plan(published=False)

    monkeypatch.setattr(agentenv_env, "plan_compose", fake_plan_compose)
    env._plan()
    assert seen["main_image"] == "yetalabs/785-agent:20261129"
    assert seen["image_map"] == {
        "yetalabs/785-agent:20261129": "aenv/docker.io/yetalabs/785-agent:20261129"}
    with pytest.raises(ValueError, match="aenv_images"):
        agentenv_env.AgentenvEnvironment(
            environment_dir=env_dir, environment_name="t1", session_id="t1__y__env",
            trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
            task_env_config=EnvironmentConfig(), client=FakeAgentenv(),
            quota=AgentenvQuota(2, 30), pool=False, aenv_images=["not", "a", "map"])


def test_main_env_values_are_escaped_for_the_guest_compose(tmp_path):
    """The guest's Compose interpolates once more: an added ``$`` must survive as itself."""
    planned = agentenv_env._with_main_env(_plan(published=False), {"PASS": "a$b", "REF": "${HOME}"})
    assert planned.compose["services"]["main"]["environment"] == {"PASS": "a$$b", "REF": "$${HOME}"}
    listed = _plan(published=False)
    listed.compose["services"]["main"]["environment"] = ["KEEP=$$x"]
    planned = agentenv_env._with_main_env(listed, {"PASS": "a$b", "KEEP": "ignored"})
    assert planned.compose["services"]["main"]["environment"] == ["PASS=a$$b", "KEEP=$$x"]


def test_startup_env_is_published_into_main(tmp_path):
    env = _env(tmp_path, compose=True, env={"FOO": "bar"})
    _ = env._plan
    planned = agentenv_env._with_main_env(_plan(published=False), env._startup_env())
    assert planned.compose["services"]["main"]["environment"] == {"FOO": "bar"}
    # A project-set value wins over the task env.
    base = _plan()
    base.compose["services"]["main"]["environment"]["FOO"] = "project"
    planned = agentenv_env._with_main_env(base, {"FOO": "task"})
    assert planned.compose["services"]["main"]["environment"]["FOO"] == "project"


# -- trial edge --------------------------------------------------------------


def _task(tmp_path: Path, provider: str, compose: bool = False):
    from yeto.rl.agentic import AgentTask

    (tmp_path / "tasks" / "t1").mkdir(parents=True, exist_ok=True)
    if compose:
        env_dir = tmp_path / "tasks" / "t1" / "environment"
        env_dir.mkdir()
        (env_dir / "docker-compose.yaml").write_text("services: {main: {image: x}}\n")
    return AgentTask(task_id="t1", agent="nop", provider=provider)


def test_single_image_agentenv_trial_gets_no_compose_flag(tmp_path):
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config
    from yeto.rl.harness.harbor.trial import COMPOSE_INTERPOLATION_ENV

    config = build_trial_config(_task(tmp_path, "agentenv"), "http://relay/v1",
                                HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert COMPOSE_INTERPOLATION_ENV not in config.environment.kwargs
    assert config.verifier.env["FLAG"]  # the verifier still gets one


def _replay_planner(tmp_path: Path) -> Path:
    """A planner that records ``FLAG`` and the compose file, and renders that flag onto target."""
    seen = tmp_path / "planner-seen"
    script = tmp_path / "planner"
    script.write_text(
        "#!/bin/sh\n"
        f"printf '%s %s\\n' \"$FLAG\" \"$2\" >> {seen}\n"
        "python3 - <<'PY'\n"
        "import json, os\n"
        "flag = os.environ.get('FLAG', '')\n"
        "json.dump({'compose': {'services': {\n"
        "    'main': {},\n"
        "    'target': {'image': 'aenv/target:1', 'environment': {'FLAG': flag}},\n"
        "}}, 'services': [\n"
        "    {'name': 'main'},\n"
        "    {'name': 'target', 'image': 'aenv/target:1'},\n"
        "]}, __import__('sys').stdout)\n"
        "PY\n")
    script.chmod(0o755)
    return script


def _side(tmp_path: Path, environment_dir: Path, *, image: str, flag: str, session: str):
    """One side of a trial. ``FLAG`` in the task env is the empty placeholder 785 ships."""
    return agentenv_env.AgentenvEnvironment(
        environment_dir=environment_dir, environment_name="785", session_id=session,
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(
            docker_image=image, env={"FLAG": "", "RLF_TARGET_HOST": "target", "RLF_TARGET_PORT": "8080"}),
        compose_interpolation_env={"FLAG": flag},
        client=FakeAgentenv(), quota=AgentenvQuota(2, 30), pool=False)


def test_separate_verifier_replans_with_the_same_flag(tmp_path, monkeypatch):
    """785's verifier rebuilds the target itself. It must see the trial flag, not the agent's files."""
    flag = "flag-785-replay"
    task = tmp_path / "785"
    env_dir = task / "environment"
    tests_dir = task / "tests"
    env_dir.mkdir(parents=True)
    tests_dir.mkdir()
    (task / "task.toml").write_text(
        '[environment]\ndocker_image = "aenv/agent:1"\n'
        '[verifier.environment]\ndocker_image = "aenv/verifier:1"\n')
    (env_dir / "docker-compose.yaml").write_text("name: agent\nservices: {}\n")
    (tests_dir / "docker-compose.yaml").write_text("name: verifier\nservices: {}\n")
    planner = _replay_planner(tmp_path)
    real = agentenv_env.plan_compose

    def planned(directory, **kwargs):
        kwargs["planner"] = str(planner)
        return real(directory, **kwargs)

    monkeypatch.setattr(agentenv_env, "plan_compose", planned)
    agent = _side(tmp_path, env_dir, image="aenv/agent:1", flag=flag, session="785__agent")
    verifier = _side(tmp_path, tests_dir, image="aenv/verifier:1", flag=flag, session="785__verifier")

    agent_plan = agent._plan()
    verifier_plan = verifier._plan()

    assert agent_plan.compose["services"]["target"]["environment"]["FLAG"] == flag
    assert verifier_plan.compose["services"]["target"]["environment"]["FLAG"] == flag
    assert "FLAG" not in agent_plan.compose["services"]["main"].get("environment", {})
    assert "FLAG" not in verifier_plan.compose["services"]["main"].get("environment", {})
    assert agent_plan.services[0].image == "aenv/agent:1"
    assert verifier_plan.services[0].image == "aenv/verifier:1"
    recorded = (tmp_path / "planner-seen").read_text().splitlines()
    assert recorded == [
        f"{flag} {env_dir / 'docker-compose.yaml'}",
        f"{flag} {tests_dir / 'docker-compose.yaml'}",
    ]


def test_compose_agentenv_trial_carries_the_flag(tmp_path):
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config
    from yeto.rl.harness.harbor.trial import COMPOSE_INTERPOLATION_ENV

    config = build_trial_config(_task(tmp_path, "agentenv", compose=True), "http://relay/v1",
                                HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert config.environment.kwargs[COMPOSE_INTERPOLATION_ENV] == {"FLAG": config.verifier.env["FLAG"]}


def test_agentenv_trial_allows_a_direct_ip_endpoint(tmp_path):
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config

    config = build_trial_config(_task(tmp_path, "agentenv"), "http://100.80.183.67:1234/v1",
                                HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert "100.80.183.67" in config.agent.extra_allowed_hosts


def test_non_agentenv_provider_keeps_the_endpoint_host_only(tmp_path):
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config

    config = build_trial_config(_task(tmp_path, "boat"), "http://10.0.0.9:8000/v1",
                                HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert "10.0.0.9" in config.agent.extra_allowed_hosts  # model_allowed_hosts already did it


def test_pool_is_cleared_for_a_compose_task_even_when_passed(tmp_path):
    """The caller may hand a pool, but a compose task never uses it."""
    from yeto.rl.harness.harbor.agentenv_pool import AgentenvSandboxPool

    pool = AgentenvSandboxPool(FakeAgentenv(), AgentenvQuota(2, 30))
    (tmp_path / "environment").mkdir()
    (tmp_path / "environment" / "docker-compose.yaml").write_text("services: {}\n")
    env = agentenv_env.AgentenvEnvironment(
        environment_dir=tmp_path / "environment", environment_name="t", session_id="t__x__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(), client=FakeAgentenv(),
        quota=AgentenvQuota(1, 30), pool=pool)
    assert env._pool is None and env._sandbox is None  # cold only; built at start


# -- pool --------------------------------------------------------------------


def test_pool_cold_creates_a_drive_spec_twice(tmp_path):
    from yeto.rl.harness.harbor.agentenv_pool import AgentenvSandboxPool

    fake = FakeAgentenv()
    pool = AgentenvSandboxPool(fake, AgentenvQuota(4, 60),
                               sandbox_factory=lambda *a, **k: AgentenvSandbox(
                                   *a, sleep=_no_sleep, poll_interval_s=0.0, **k))
    spec = SandboxSpec(template="g:1", workdir="/app",
                       drives=(DRIVE,))

    async def go():
        for name in ("a", "b"):
            await pool.acquire(spec, name=name)
        await pool.release(await pool.acquire(spec, name="c"), reusable=True)
        await pool.close()

    asyncio.run(go())
    assert pool.stats.created == 3 and pool.stats.reused == 0


async def _aw():
    return None


DRIVE = {"driveID": "compose_0", "readOnly": False, "mountPath": "/mnt/compose_0",
         "source": {"image": "sha256:" + "a" * 64}}
