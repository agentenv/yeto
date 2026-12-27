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

from tests.test_harbor_agentenv import FakeAgentenv, _BodyRecordingClient, _no_sleep  # noqa: E402
from yeto.rl.harness.harbor import agentenv_env, agentenv_sizing  # noqa: E402
from yeto.rl.harness.harbor.agentenv_client import AgentenvQuota, is_missing_image  # noqa: E402
from yeto.rl.harness.harbor.agentenv_sandbox import AgentenvSandbox, SandboxSpec  # noqa: E402

# -- builders ----------------------------------------------------------------


def _env(tmp_path: Path, *, compose: bool = False, client=None, pool=False, network_policy=None,
         phase_network_policies=None, agent_template=None, **config) -> agentenv_env.AgentenvEnvironment:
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
        quota=AgentenvQuota(2, 30), pool=pool, network_policy=network_policy,
        phase_network_policies=phase_network_policies, agent_template=agent_template)


def _fast_box(env) -> None:
    """Give a non-pooled env a sandbox that does not sleep between polls."""
    env._sandbox = AgentenvSandbox(env._client, env._quota, name=env.session_id,
                                   template=env._template(), sleep=_no_sleep, poll_interval_s=0.0)



@pytest.mark.parametrize("dockerfile", [False, True])
def test_start_uploads_a_prebuilt_task_dir_like_harbor_providers(tmp_path, dockerfile):
    """Harbor's separate verifier skips the tests upload: its env dir is ``tests/``
    and start() must copy it into the workdir when the image is prebuilt and the
    dir has no build spec (``should_upload_environment_dir``)."""
    env = _env(tmp_path, docker_image="img:1", workdir="/tests")
    (env.environment_dir / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    if dockerfile:
        (env.environment_dir / "Dockerfile").write_text("FROM img:1\n")
    _fast_box(env)
    uploads = []

    async def upload_dir(source, target):
        uploads.append((Path(source), target))

    env.upload_dir = upload_dir

    async def go():
        await env.start(force_build=False)
        await env.stop(delete=True)

    asyncio.run(go())
    assert uploads == ([] if dockerfile else [(env.environment_dir, "/tests")])

PUBLIC = NetworkPolicy(network_mode=NetworkMode.PUBLIC)
NO_NETWORK = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)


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


class _GoldenClient(FakeAgentenv):
    """Records every create's keyword arguments and every ``/network`` call."""

    def __init__(self) -> None:
        super().__init__()
        self.create_kwargs: list[dict] = []

    def create(self, **kwargs) -> str:
        self.create_kwargs.append(kwargs)
        return super().create(**kwargs)  # the pre-compose signature: extra kwargs fail here


@pytest.fixture
def record_client(monkeypatch):
    """A real client with only the POST swapped for a recorder (e2b stubbed)."""
    import sys
    import types

    from yeto.rl.harness.harbor import agentenv_client

    module = types.ModuleType("e2b")
    module.Sandbox = object
    monkeypatch.setitem(sys.modules, "e2b", module)
    monkeypatch.delenv(agentenv_client.INSECURE_ENV, raising=False)
    return _BodyRecordingClient()


@pytest.fixture
def no_size_env(monkeypatch):
    from yeto.rl.harness.harbor import agentenv_client

    for name in ("YETO_AGENTENV_CPU_COUNT", "YETO_AGENTENV_MEMORY_MB", agentenv_client.DISK_SIZE_MB_ENV,
                 "TASK_SERVER_URL", "YETO_RECORDS_PROXY_PUBLIC_BASE"):
        monkeypatch.delenv(name, raising=False)


def test_single_image_public_golden(tmp_path, monkeypatch, record_client, no_size_env):
    """An explicit image always goes to the cold endpoint with single-image sizing."""
    def no_plan(*args, **kwargs):
        raise AssertionError("a single-image task must not plan compose")

    monkeypatch.setattr(agentenv_env, "plan_compose", no_plan)
    client = _GoldenClient()
    # What Harbor hands a public task: the run's endpoint allowlist is ignored on public.
    env = _env(tmp_path, docker_image="img-1", client=client, network_policy=PUBLIC,
               phase_network_policies=[PUBLIC, PUBLIC], env={"FOO": "bar"})
    assert env._uses_compose is False and env._pool is None
    _fast_box(env)

    async def go():
        await env.start(force_build=False)
        await env.stop(delete=True)

    asyncio.run(go())
    assert client.networks == []  # public: no PUT /network
    assert env._compose_guest is None
    (kwargs,) = client.create_kwargs
    assert set(kwargs) == {"template", "ttl_seconds", "metadata", "env", "idempotency_key", "prebaked"}
    assert kwargs["prebaked"] is False
    assert kwargs["template"] == "img-1" and kwargs["env"] == {"FOO": "bar"}

    # The explicit image takes precedence over the client's default route.
    record_client.create(**kwargs)
    warm = _BodyRecordingClient()
    warm._cold = False
    warm.create(**kwargs)
    ttl, metadata = kwargs["ttl_seconds"], kwargs["metadata"]
    assert record_client.posted == [{"path": "/sandboxes-cold", "body": {
        "image": "img-1", "timeout": ttl, "cpuCount": 2, "memoryMB": 4096, "diskSizeMB": 65536,
        "metadata": metadata, "envVars": {"FOO": "bar"}}}]
    assert warm.posted == record_client.posted


@pytest.mark.parametrize("image", [None, "registry.example/task:latest"])
def test_prebaked_template_overrides_image_and_cold_default(tmp_path, image, record_client):
    (tmp_path / "task.toml").write_text('[metadata]\nagent_template = "  warm-alias  "\n')
    client = _GoldenClient()
    env = _env(tmp_path, docker_image=image, client=client, network_policy=PUBLIC)
    _fast_box(env)

    async def go():
        await env.start(force_build=False)
        await env.stop(delete=True)

    asyncio.run(go())
    (kwargs,) = client.create_kwargs
    assert kwargs["prebaked"] is True
    record_client._cold = True
    record_client.create(**kwargs)
    (request,) = record_client.posted
    assert request["path"] == "/sandboxes"
    assert request["body"]["templateID"] == "warm-alias"
    assert "image" not in request["body"]


def test_single_image_trial_config_golden(tmp_path):
    """The trial config of a single-image agentenv task is the pre-compose one."""
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config
    from yeto.rl.harness.harbor.trial import agentenv_ttl_s

    task = _task(tmp_path, "agentenv")
    config = build_trial_config(task, "http://100.80.183.67:1234/v1",
                                HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert config.environment.import_path == agentenv_env.AGENTENV_IMPORT_PATH
    assert config.environment.kwargs == {"ttl_s": agentenv_ttl_s(task.budget.wall_clock_s)}
    assert config.agent.extra_allowed_hosts == ["100.80.183.67"]  # the endpoint host, nothing added
    assert set(config.verifier.env) == {"FLAG"}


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


def test_compose_disk_follows_the_storage_declaration(monkeypatch):
    from yeto.rl.harness.harbor import agentenv_client

    monkeypatch.delenv(agentenv_client.DISK_SIZE_MB_ENV, raising=False)
    assert agentenv_sizing.compose_disk_size_mb(declared_storage_mb=None) is None  # client default stays
    assert agentenv_sizing.compose_disk_size_mb(declared_storage_mb=100_000) == 100_000
    # Never below the default: that is the smallest size the images boot with.
    assert agentenv_sizing.compose_disk_size_mb(declared_storage_mb=10_240) == agentenv_client.DEFAULT_DISK_SIZE_MB
    monkeypatch.setenv(agentenv_client.DISK_SIZE_MB_ENV, "80000")
    assert agentenv_sizing.compose_disk_size_mb(declared_storage_mb=10_240) == 80000


def test_compose_disk_refuses_above_the_ceiling():
    from yeto.rl.harness.harbor.agentenv_compose import ComposeDefinitionError

    with pytest.raises(ComposeDefinitionError, match=str(agentenv_sizing.MAX_DISK_SIZE_MB)):
        agentenv_sizing.compose_disk_size_mb(declared_storage_mb=agentenv_sizing.MAX_DISK_SIZE_MB + 1)


def test_compose_start_sends_the_declared_storage(tmp_path, monkeypatch):
    """``storage = "100G"`` (Harbor parses it to storage_mb) reaches the compose create."""
    seen: dict = {}
    env = _env(tmp_path, compose=True, storage="100G")
    env._plan = lambda: _plan()

    async def fake_start_compose(self, plan_, spec, guest, *, startup_timeout_s=None):
        seen["spec"] = spec
        raise RuntimeError("stop here")

    monkeypatch.setattr(AgentenvSandbox, "start_compose", fake_start_compose)
    with pytest.raises(RuntimeError, match="stop here"):
        asyncio.run(env.start(force_build=False))
    assert seen["spec"].disk_size_mb == env._effective_storage_mb == 102400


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


def _pool():
    from yeto.rl.harness.harbor.agentenv_pool import AgentenvSandboxPool

    return AgentenvSandboxPool(FakeAgentenv(), AgentenvQuota(2, 30))


def test_public_task_keeps_the_pool(tmp_path):
    pool = _pool()
    env = _env(tmp_path, docker_image="img:1", pool=pool, network_policy=PUBLIC,
               phase_network_policies=[PUBLIC, PUBLIC])
    assert env._pool is pool and env._sandbox is None


@pytest.mark.parametrize("policies", [
    (NO_NETWORK, [NO_NETWORK]),
    (PUBLIC, [NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["10.1.2.3"])]),
    (PUBLIC, [PUBLIC, NO_NETWORK]),  # only the verifier phase is restricted
])
def test_restricted_task_is_not_pooled(tmp_path, policies):
    """A pooled microVM has no client to set egress and would carry it to the next task."""
    baseline, phases = policies
    client = _NetworkClient()
    env = _env(tmp_path, docker_image="img:1", client=client, pool=_pool(),
               network_policy=baseline, phase_network_policies=phases)
    assert env._pool is None and env._client is client and env._sandbox is not None


def test_no_network_baseline_is_installed_on_start(tmp_path, monkeypatch, no_size_env):
    client = _NetworkClient()
    env = _env(tmp_path, docker_image="img:1", client=client, pool=_pool(),
               network_policy=NO_NETWORK, phase_network_policies=[NO_NETWORK])
    _fast_box(env)

    async def go():
        await env.start(force_build=False)
        sandbox_id = env.sandbox_id
        await env.stop(delete=True)
        return sandbox_id

    sandbox_id = asyncio.run(go())
    assert client.net == [{"allow": False, "allow_out": [], "deny_out": []}]
    assert sandbox_id is not None


def test_pooled_environment_refuses_a_restricted_policy(tmp_path):
    """Never silently open: a pooled env asked to restrict egress raises."""
    env = _env(tmp_path, docker_image="img:1", pool=_pool(), network_policy=PUBLIC,
               phase_network_policies=[PUBLIC])
    env._sandbox = SimpleNamespace(sandbox_id="sb_pooled")
    with pytest.raises(RuntimeError, match="pooled"):
        asyncio.run(env._apply_network_policy(NO_NETWORK))


def test_harbor_phase_switch_applies_each_phase(tmp_path, monkeypatch, no_size_env):
    """Through Harbor's own two-phase entry (``Trial._phase_network_policy`` ->
    ``set_network_policy``): the agent phase carries only the model endpoint and
    the deny-all, the verifier phase turns internet access off, and each phase is
    restored to the public baseline afterwards."""
    from harbor.trial.trial import Trial

    endpoint_only = NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["10.1.2.3"])
    client = _NetworkClient()
    env = _env(tmp_path, docker_image="img:1", client=client, network_policy=PUBLIC,
               phase_network_policies=[endpoint_only, NO_NETWORK])
    _fast_box(env)

    async def go():
        await env.start(force_build=False)
        assert client.net == []  # public baseline: nothing at start
        async with Trial._phase_network_policy(None, env, baseline_policy=PUBLIC,
                                               phase_policy=endpoint_only):
            agent = list(client.net)
        async with Trial._phase_network_policy(None, env, baseline_policy=PUBLIC,
                                               phase_policy=NO_NETWORK):
            verifier = list(client.net)
        await env.stop(delete=True)
        return agent, verifier

    agent, verifier = asyncio.run(go())
    assert agent == [{"allow": True, "allow_out": ["10.1.2.3/32"], "deny_out": ["0.0.0.0/0"]}]
    assert verifier[-1] == {"allow": False, "allow_out": [], "deny_out": []}
    assert client.net == [agent[0], {"allow": True, "allow_out": [], "deny_out": []},
                          verifier[-1], {"allow": True, "allow_out": [], "deny_out": []}]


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


FP_IMAGE = "aenv/aenv-compose:" + "c" * 16


@pytest.fixture
def fresh_builds(monkeypatch):
    """An empty process build cache and a counting build in place of ``aenv build``."""
    built: list[str] = []
    monkeypatch.setattr(agentenv_env, "_GUEST_BUILDS", {})
    monkeypatch.setattr(agentenv_env, "compose_guest_image", lambda: FP_IMAGE)
    monkeypatch.setattr(agentenv_env, "_build_guest_image_now", lambda: built.append("build"))
    return built


def _gateway(monkeypatch, missing_text: str):
    """httpx.post: first a 400 with the gateway's own text, then a created sandbox."""
    import httpx

    calls: list[dict] = []

    def post(url, *, json, headers, timeout, trust_env):
        calls.append(json)
        request = httpx.Request("POST", url)
        if len(calls) == 1:
            return httpx.Response(400, text=missing_text, request=request)
        return httpx.Response(201, json={"sandboxID": "sb_new", "envdAccessToken": "t"}, request=request)

    monkeypatch.setattr(httpx, "post", post)
    return calls


@pytest.mark.parametrize("missing_text", [
    f"image {FP_IMAGE} was not found",
    "image tag '" + FP_IMAGE.removeprefix("aenv/") + "' was not found",
])
def test_missing_guest_image_from_the_real_client_is_built_then_retried(
        tmp_path, monkeypatch, record_client, fresh_builds, missing_text):
    """The error is the real client's for a gateway 400, not a hand-written string."""
    from yeto.rl.harness.harbor.agentenv_client import SdkAgentenvClient

    calls = _gateway(monkeypatch, missing_text)
    client = SdkAgentenvClient(api_key="k", api_url="http://gw.test", cold_start=True)

    async def attempt():
        return await asyncio.to_thread(client.create, template=FP_IMAGE, ttl_seconds=60, metadata=None,
                                       env=None, idempotency_key="i")

    env = _env(tmp_path, docker_image="img:1")
    assert asyncio.run(env._with_guest_image(attempt)) == "sb_new"
    assert fresh_builds == ["build"] and len(calls) == 2


def test_missing_image_matches_both_reference_forms():
    tag = FP_IMAGE.removeprefix("aenv/")
    assert is_missing_image(RuntimeError(f"image tag '{tag}' was not found"), FP_IMAGE)
    assert is_missing_image(RuntimeError(f"image {FP_IMAGE} Was Not Found"), FP_IMAGE)
    assert not is_missing_image(RuntimeError(f"image {FP_IMAGE} is broken"), FP_IMAGE)
    other = "aenv/aenv-compose:" + "d" * 16
    assert not is_missing_image(RuntimeError(f"image {other} was not found"), FP_IMAGE)


def test_concurrent_misses_build_once_across_loops(tmp_path, monkeypatch, fresh_builds):
    """Trials on two event loops (two worker threads), four each, all miss the
    image: one build, every trial retries after it, and a later miss reuses it."""
    import threading

    release = threading.Event()
    builds: list[str] = []

    def slow_build():
        builds.append("build")
        release.wait(5)

    monkeypatch.setattr(agentenv_env, "_build_guest_image_now", slow_build)
    env = _env(tmp_path, docker_image="img:1")
    missing = RuntimeError(f"image {FP_IMAGE} was not found")

    def trials(results: list) -> None:
        async def one():
            tries = []

            async def attempt():
                tries.append(1)
                if len(tries) == 1:
                    raise missing
                return "ok"

            return await env._with_guest_image(attempt)

        async def many():
            return await asyncio.gather(*(one() for _ in range(4)))

        results.extend(asyncio.run(many()))

    out_a: list = []
    out_b: list = []
    workers = [threading.Thread(target=trials, args=(out,)) for out in (out_a, out_b)]
    for worker in workers:
        worker.start()
    while not builds:
        threading.Event().wait(0.01)
    threading.Event().wait(0.05)  # let every trial reach the wait
    release.set()
    for worker in workers:
        worker.join(5)
    assert out_a == ["ok"] * 4 and out_b == ["ok"] * 4
    assert builds == ["build"]

    async def later():
        raise missing

    with pytest.raises(RuntimeError, match="was not found"):  # cached: no second build
        asyncio.run(env._with_guest_image(later))
    assert builds == ["build"]


def test_failed_build_is_retried_by_the_next_miss(tmp_path, monkeypatch, fresh_builds):
    outcomes = iter([agentenv_env.AgentenvError("builder down"), None])
    builds: list[str] = []

    def build():
        builds.append("build")
        if (exc := next(outcomes)) is not None:
            raise exc

    monkeypatch.setattr(agentenv_env, "_build_guest_image_now", build)
    env = _env(tmp_path, docker_image="img:1")

    def attempt_factory():
        tries = []

        async def attempt():
            tries.append(1)
            if len(tries) == 1:
                raise RuntimeError(f"image {FP_IMAGE} was not found")
            return "ok"

        return attempt

    with pytest.raises(agentenv_env.AgentenvError, match="builder down"):
        asyncio.run(env._with_guest_image(attempt_factory()))
    assert asyncio.run(env._with_guest_image(attempt_factory())) == "ok"
    assert builds == ["build", "build"]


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


def _start_check(tmp_path: Path, which=lambda name: None):
    import json

    from yeto.rl.engine.engine_sampler_entry import TaskDirCheck

    row = {"metadata": {"instance_id": "t1", "provider": "agentenv"}}
    return TaskDirCheck(tmp_path / "tasks").compose_without_planner([(0, json.loads(json.dumps(row)))],
                                                                    "metadata", which=which,
                                                                    version=lambda planner: None)


def test_start_check_and_trial_agree_on_what_a_compose_task_is(tmp_path):
    """One test (``environment/`` only) for the start check and the trial: a compose
    task needs the planner at the start and gets the compose FLAG in its trial; a
    single-image task needs neither."""
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config
    from yeto.rl.harness.harbor.trial import COMPOSE_INTERPOLATION_ENV, task_has_compose

    settings = HarborSettings(tasks_dir=tmp_path / "tasks")
    task = _task(tmp_path, "agentenv")
    assert not task_has_compose(settings.tasks_dir, task) and _start_check(tmp_path) is None
    assert COMPOSE_INTERPOLATION_ENV not in build_trial_config(task, "http://relay/v1", settings).environment.kwargs
    env_dir = tmp_path / "tasks" / "t1" / "environment"
    env_dir.mkdir()
    (env_dir / "docker-compose.yaml").write_text("services: {main: {image: x}}\n")
    assert task_has_compose(settings.tasks_dir, task)
    assert "aenv-compose-plan" in _start_check(tmp_path)
    assert _start_check(tmp_path, which=lambda name: f"/usr/bin/{name}") is None
    assert COMPOSE_INTERPOLATION_ENV in build_trial_config(task, "http://relay/v1", settings).environment.kwargs


def test_compose_only_under_tests_is_a_definition_error_at_the_start_and_in_the_trial(tmp_path):
    """``tests/docker-compose.yaml`` without ``environment/docker-compose.yaml``: the
    start check refuses it as a task definition error (with or without the planner),
    and a trial built anyway refuses it with the same reason."""
    from yeto.rl.agentic import HarnessConfigError
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config
    from yeto.rl.harness.harbor.trial import compose_shape_error, task_has_compose

    settings = HarborSettings(tasks_dir=tmp_path / "tasks")
    task = _task(tmp_path, "agentenv")
    tests_dir = tmp_path / "tasks" / "t1" / "tests"
    tests_dir.mkdir()
    (tests_dir / "docker-compose.yaml").write_text("services: {main: {image: x}}\n")
    assert not task_has_compose(settings.tasks_dir, task)
    reason = compose_shape_error(settings.tasks_dir, task)
    assert reason and "tests/docker-compose.yaml" in reason and "no environment/docker-compose.yaml" in reason
    for which in (lambda name: None, lambda name: f"/usr/bin/{name}"):
        problem = _start_check(tmp_path, which=which)
        assert problem == f"1 AgentENV task definition error(s): {reason}"
    with pytest.raises(HarnessConfigError) as error:
        build_trial_config(task, "http://relay/v1", settings)
    assert str(error.value) == reason
    # beside an environment/ project the tests/ one is a separate verifier's: allowed
    env_dir = tmp_path / "tasks" / "t1" / "environment"
    env_dir.mkdir()
    (env_dir / "docker-compose.yaml").write_text("services: {main: {image: x}}\n")
    assert compose_shape_error(settings.tasks_dir, task) is None
    assert _start_check(tmp_path, which=lambda name: f"/usr/bin/{name}") is None
    build_trial_config(task, "http://relay/v1", settings)
    # another provider is not the agentenv compose path: no refusal
    build_trial_config(_task(tmp_path, "docker"), "http://relay/v1", settings)


def test_a_compose_definition_error_is_not_retried():
    """Harbor records the class name; a bad project must not burn setup retries."""
    from yeto.rl.harness.harbor.trial import retryable_setup_failure

    result = SimpleNamespace(
        exception_info=SimpleNamespace(exception_type="ComposeDefinitionError", exception_message="bad"),
        agent_execution=None, verifier_result=None)
    assert retryable_setup_failure(result) is None
    infra = SimpleNamespace(
        exception_info=SimpleNamespace(exception_type="ComposeInfraError", exception_message="node"),
        agent_execution=None, verifier_result=None)
    assert retryable_setup_failure(infra) == "ComposeInfraError"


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


async def _aw():
    return None


DRIVE = {"driveID": "compose_0", "readOnly": False, "mountPath": "/mnt/compose_0",
         "source": {"image": "sha256:" + "a" * 64}}


# -- model host allowlist by provider capability and task baseline ----------------------


def _policy_task(tmp_path: Path, provider: str, network_mode: str):
    task = _task(tmp_path, provider)
    (tmp_path / "tasks" / "t1" / "task.toml").write_text(
        f'[environment]\ndocker_image = "aenv/t:1"\nnetwork_mode = "{network_mode}"\n')
    return task


@pytest.fixture
def fresh_policy_warnings(monkeypatch):
    from yeto.rl.harness.harbor import trial

    monkeypatch.setattr(trial, "_POLICY_WARNED", set())
    return trial


def _policy_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "cannot change network policy" in r.getMessage()]


def test_no_network_task_on_docker_without_egress_control_gets_no_host_and_one_warning(
        tmp_path, monkeypatch, caplog, fresh_policy_warnings):
    """Docker cannot switch policy here (no Linux host, no nftables kernel): adding the
    model host would make Harbor refuse every trial, so it is left out, warned once."""
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config
    from yeto.rl.harness.harbor.trial import bind_trial_runtime

    trial = fresh_policy_warnings
    monkeypatch.setattr(trial.sys, "platform", "darwin")
    monkeypatch.setattr(trial, "_docker_egress_kernel_support", lambda: False)
    settings = HarborSettings(tasks_dir=tmp_path / "tasks")
    task = _policy_task(tmp_path, "docker", "no-network")
    with caplog.at_level("WARNING", logger=trial.logger.name):
        for _ in range(3):
            config = build_trial_config(task, "http://relay.example:8080/v1", settings)
            bind_trial_runtime(config, "http://relay.example:8080/v1")
            assert config.agent.extra_allowed_hosts == []
    [warning] = _policy_warnings(caplog)
    assert "DockerEnvironment" in warning and "no-network" in warning
    # Harbor builds the trial's network plan without a phase switch: nothing to refuse
    from harbor.models.task.config import TaskConfig
    from harbor.trial.network_policy import resolve_agent_env_baseline, resolve_agent_phase_policy

    task_config = TaskConfig.model_validate_toml((tmp_path / "tasks" / "t1" / "task.toml").read_text())
    baseline = resolve_agent_env_baseline(task_config, config.environment)
    assert resolve_agent_phase_policy(task_config, config.agent, baseline) == baseline


def test_no_network_task_on_docker_with_egress_control_keeps_the_host(tmp_path, monkeypatch, caplog,
                                                                      fresh_policy_warnings):
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config

    trial = fresh_policy_warnings
    monkeypatch.setattr(trial.sys, "platform", "linux")
    with caplog.at_level("WARNING", logger=trial.logger.name):
        config = build_trial_config(_policy_task(tmp_path, "docker", "no-network"), "http://relay/v1",
                                    HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert config.agent.extra_allowed_hosts == ["relay"] and not _policy_warnings(caplog)


def test_no_network_task_on_agentenv_allows_the_model_host(tmp_path, caplog, fresh_policy_warnings):
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config
    from yeto.rl.harness.harbor.trial import bind_trial_runtime

    trial = fresh_policy_warnings
    with caplog.at_level("WARNING", logger=trial.logger.name):
        config = build_trial_config(_policy_task(tmp_path, "agentenv", "no-network"), "http://relay.example/v1",
                                    HarborSettings(tasks_dir=tmp_path / "tasks"))
        bind_trial_runtime(config, "http://relay.example/v1")
    assert config.agent.extra_allowed_hosts == ["relay.example"] and not _policy_warnings(caplog)
    from harbor.models.task.config import NetworkMode, TaskConfig
    from harbor.trial.network_policy import resolve_agent_env_baseline, resolve_agent_phase_policy

    task_config = TaskConfig.model_validate_toml((tmp_path / "tasks" / "t1" / "task.toml").read_text())
    phase = resolve_agent_phase_policy(task_config, config.agent,
                                       resolve_agent_env_baseline(task_config, config.environment))
    assert phase.network_mode == NetworkMode.ALLOWLIST and phase.allowed_hosts == ["relay.example"]


@pytest.mark.parametrize("provider", ["docker", "agentenv", "boat"])
def test_public_task_keeps_the_host_with_no_policy_warning(tmp_path, monkeypatch, caplog, provider,
                                                           fresh_policy_warnings):
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config
    from yeto.rl.harness.harbor.trial import bind_trial_runtime

    trial = fresh_policy_warnings
    monkeypatch.setattr(trial.sys, "platform", "darwin")
    monkeypatch.setattr(trial, "_docker_egress_kernel_support", lambda: False)
    with caplog.at_level("WARNING", logger=trial.logger.name):
        config = build_trial_config(_policy_task(tmp_path, provider, "public"), "http://relay/v1",
                                    HarborSettings(tasks_dir=tmp_path / "tasks"))
        bind_trial_runtime(config, "http://relay/v1")
    assert config.agent.extra_allowed_hosts == ["relay"] and not _policy_warnings(caplog)


def test_a_config_without_a_task_toml_keeps_the_host(tmp_path, fresh_policy_warnings):
    """CPU fakes and tasks Harbor cannot read keep today's behaviour: Harbor decides."""
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config

    config = build_trial_config(_task(tmp_path, "docker"), "http://relay/v1",
                                HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert config.agent.extra_allowed_hosts == ["relay"]


def test_the_compose_budget_counts_from_start_and_ends_before_harbors_bound():
    """Harbor bounds start() by build_timeout_sec and calls a timeout there infrastructure:
    the compose budget counts from start() (planning included) and ends a margin before
    it, so a service stuck in health: starting is reported as the task's definition error."""
    import time
    from types import SimpleNamespace

    from yeto.rl.harness.harbor import agentenv_env as ae

    env = SimpleNamespace(task_env_config=SimpleNamespace(build_timeout_sec=600))
    budget = ae.AgentenvEnvironment._startup_timeout_s
    assert budget(env) == 600 - ae.COMPOSE_START_MARGIN_S
    assert budget(env, time.monotonic() - 100) == pytest.approx(600 - 100 - ae.COMPOSE_START_MARGIN_S, abs=1)
    assert budget(env, time.monotonic() - 10_000) == ae.COMPOSE_MIN_STARTUP_S
    short = SimpleNamespace(task_env_config=SimpleNamespace(build_timeout_sec=100))
    assert budget(short) == 100 - 0.4 * 100


@pytest.mark.parametrize("value", ["", "  ", 0, False])
def test_invalid_agent_template_cannot_fall_back_to_image_or_task(tmp_path, value):
    (tmp_path / "task.toml").write_text('[metadata]\nagent_template = "fallback"\n')
    with pytest.raises(ValueError, match="agent_template must be a non-empty string"):
        _env(tmp_path, docker_image="img:1", agent_template=value)
