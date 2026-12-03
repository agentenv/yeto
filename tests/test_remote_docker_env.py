"""remote-docker: Harbor's docker environment on another host's daemon, without host bind mounts."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from yeto.rl.agentic import AgentTask, HarnessConfigError

pytest.importorskip("harbor.environments.docker.docker")

from harbor.environments.docker.docker import DockerEnvironment  # noqa: E402
from harbor.models.task.config import EnvironmentConfig  # noqa: E402
from harbor.models.trial.config import ServiceVolumeConfig  # noqa: E402
from harbor.models.trial.paths import TrialPaths  # noqa: E402

from yeto.rl.harness.harbor.remote_docker_env import RemoteDockerEnvironment  # noqa: E402


def _env(tmp_path: Path, cls: type = RemoteDockerEnvironment, **kwargs: object) -> DockerEnvironment:
    env_dir = tmp_path / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    paths = TrialPaths(trial_dir=tmp_path / "trial")
    paths.mkdir()
    mounts = [ServiceVolumeConfig(type="bind", source=str(paths.agent_dir), target="/logs/agent")]
    with patch.object(DockerEnvironment, "_detect_windows_containers", return_value=False):
        return cls(environment_dir=env_dir, environment_name="t", session_id="t__1", trial_paths=paths,
                   task_env_config=EnvironmentConfig(docker_image="ubuntu:24.04"), mounts=mounts, **kwargs)


def test_not_mounted_and_no_bind_volume(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "ssh://root@sandbox")
    env = _env(tmp_path)
    assert env.capabilities.mounted is False
    assert env.capabilities.docker_compose is True  # everything else is Harbor's docker environment
    compose = json.loads(env._write_mounts_compose_file().read_text())
    assert compose == {"services": {"main": {"volumes": []}}}
    assert env._mount_targets(writable_only=True) == ["/logs/agent"], "start() still creates the target"


def test_local_docker_keeps_its_bind_mounts(tmp_path):
    env = _env(tmp_path, DockerEnvironment)
    assert env.capabilities.mounted is True
    assert json.loads(env._write_mounts_compose_file().read_text())["services"]["main"]["volumes"]


def test_needs_a_docker_host(tmp_path, monkeypatch):
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    with pytest.raises(HarnessConfigError, match="DOCKER_HOST"):
        _env(tmp_path)


def test_trial_config_loads_it_by_import_path(tmp_path):
    from yeto.rl.harness.harbor.trial import HarborSettings, build_trial_config

    (tmp_path / "tasks" / "hello").mkdir(parents=True)
    task = AgentTask(task_id="hello", agent="nop", provider="remote-docker")
    config = build_trial_config(task, "http://relay/v1", HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert config.environment.import_path == "yeto.rl.harness.harbor.remote_docker_env:RemoteDockerEnvironment"


def _task(tmp_path: Path, provider: str) -> AgentTask:
    (tmp_path / "tasks" / "hello").mkdir(parents=True, exist_ok=True)
    return AgentTask(task_id="hello", agent="nop", provider=provider)


def test_each_trial_has_its_own_flag_outside_the_agent_env(tmp_path, monkeypatch):
    """FLAG is verifier-only and compose-only; two trials do not share it."""
    from yeto.rl.harness.harbor.trial import COMPOSE_INTERPOLATION_ENV, HarborSettings, build_trial_config

    monkeypatch.delenv("FLAG", raising=False)
    settings = HarborSettings(
        tasks_dir=tmp_path / "tasks",
        provider_kwargs={"docker_host": "ssh://sbxdock@sandbox", COMPOSE_INTERPOLATION_ENV: {"OTHER": "kept"}},
    )
    task = _task(tmp_path, "remote-docker")
    first = build_trial_config(task, "http://relay.example:8080/v1", settings)
    second = build_trial_config(task, "http://10.1.2.3:8000/v1", settings)
    flags = []
    for config in (first, second):
        flag = config.verifier.env["FLAG"]
        flags.append(flag)
        assert len(flag) == 32 and flag == flag.lower()
        assert "FLAG" not in config.agent.env
        assert "FLAG" not in config.environment.env
        slot = config.environment.kwargs[COMPOSE_INTERPOLATION_ENV]
        assert slot["FLAG"] == flag and slot["OTHER"] == "kept"
        assert config.environment.kwargs["docker_host"] == "ssh://sbxdock@sandbox"
    assert flags[0] != flags[1]
    # the shared settings mapping is not mutated with a trial flag
    assert "FLAG" not in settings.provider_kwargs[COMPOSE_INTERPOLATION_ENV]
    assert "FLAG" not in os.environ
    docker = build_trial_config(_task(tmp_path, "docker"), "http://relay/v1",
                                HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert docker.verifier.env["FLAG"] == docker.environment.kwargs[COMPOSE_INTERPOLATION_ENV]["FLAG"]
    assert "FLAG" not in docker.agent.env and "FLAG" not in docker.environment.env
    boat = build_trial_config(_task(tmp_path, "boat"), "http://relay/v1",
                              HarborSettings(tasks_dir=tmp_path / "tasks"))
    assert "FLAG" not in boat.agent.env and COMPOSE_INTERPOLATION_ENV not in boat.environment.kwargs
    assert boat.verifier.env["FLAG"]


def test_extra_allowed_hosts_is_the_endpoint_host(tmp_path):
    """Harbor rejects host:port, so the allowlist is the URL host and nothing else."""
    from harbor.models.task.config import normalize_allowed_hosts

    from yeto.rl.harness.harbor.trial import HarborSettings, build_trial_config

    task = _task(tmp_path, "docker")
    settings = HarborSettings(tasks_dir=tmp_path / "tasks")
    with_port = build_trial_config(task, "http://relay.example:8080/v1", settings)
    assert with_port.agent.extra_allowed_hosts == ["relay.example"]
    ip = build_trial_config(task, "http://10.1.2.3:8000/v1", settings)
    assert ip.agent.extra_allowed_hosts == ["10.1.2.3"]
    bare = build_trial_config(task, "http://relay/v1", settings)
    assert bare.agent.extra_allowed_hosts == ["relay"]
    with pytest.raises(ValueError, match="not URLs, ports"):
        normalize_allowed_hosts(["relay.example:8080"])
    with pytest.raises(HarnessConfigError, match="no host"):
        build_trial_config(task, "http:///v1", settings)


def test_remote_docker_injects_flag_into_compose_env_only(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "ssh://root@sandbox")
    monkeypatch.delenv("FLAG", raising=False)
    first = _env(tmp_path / "a", compose_interpolation_env={"FLAG": "a" * 32, "OTHER": "1"})
    second = _env(tmp_path / "b", compose_interpolation_env={"FLAG": "b" * 32})
    assert first._compose_env_vars()["FLAG"] == "a" * 32
    assert second._compose_env_vars()["FLAG"] == "b" * 32
    assert first._compose_env_vars()["OTHER"] == "1"
    assert "FLAG" not in first._startup_env() and "FLAG" not in first._persistent_env
    assert "FLAG" not in first._write_env_compose_file().read_text()
    assert "FLAG" not in os.environ

    plain = _env(tmp_path / "c", DockerEnvironment, compose_interpolation_env={"FLAG": "c" * 32})
    # Harbor drops the kwarg. Without the per-trial context, compose does not see FLAG.
    assert plain._compose_env_vars().get("FLAG") is None
    assert "FLAG" not in plain._startup_env()


def test_plain_docker_compose_env_reads_the_trial_context(tmp_path, monkeypatch):
    """docker and remote-docker both interpolate FLAG, and concurrent trials do not share it."""
    from yeto.rl.harness.harbor.compose_flag import compose_flag

    monkeypatch.setenv("DOCKER_HOST", "ssh://root@sandbox")
    monkeypatch.delenv("FLAG", raising=False)
    plain = _env(tmp_path / "docker", DockerEnvironment, compose_interpolation_env={"FLAG": "dropped"})
    remote = _env(tmp_path / "remote", compose_interpolation_env={"FLAG": "remote-flag", "OTHER": "1"})

    async def read_plain(flag: str) -> str:
        with compose_flag(flag):
            env = plain._compose_env_vars()
            assert env["FLAG"] == flag
            assert "FLAG" not in plain._startup_env() and "FLAG" not in plain._persistent_env
            assert os.environ.get("FLAG") is None
            return env["FLAG"]

    async def read_remote() -> str:
        # The kwarg wins over a different task's context: remote-docker keeps its own literal.
        with compose_flag("context-flag"):
            env = remote._compose_env_vars()
            assert env["OTHER"] == "1"
            return env["FLAG"]

    async def both() -> tuple[set[str], str]:
        flags = await asyncio.gather(read_plain("a" * 32), read_plain("b" * 32))
        return set(flags), await read_remote()

    flags, remote_flag = asyncio.run(both())
    assert flags == {"a" * 32, "b" * 32}
    assert remote_flag == "remote-flag"
    assert os.environ.get("FLAG") is None


def _empty_result() -> SimpleNamespace:
    return SimpleNamespace(
        exception_info=None, verifier_result=None, agent_result=None,
        environment_setup=None, agent_setup=None, agent_execution=None, verifier=None,
    )


def test_harness_sets_host_and_flag_for_a_builder_that_does_not(monkeypatch):
    """Miles' docker builder is not build_trial_config; HarborHarness.run still fills both."""
    from yeto.rl.harness.harbor.compose_flag import current_compose_flag
    from yeto.rl.harness.harbor.trial import HarborHarness

    monkeypatch.delenv("FLAG", raising=False)

    class Cfg:
        def __init__(self) -> None:
            self.agent = SimpleNamespace(extra_allowed_hosts=[])
            self.verifier = SimpleNamespace(env={})
            self.environment = SimpleNamespace(env={})

    seen: dict[str, object] = {}

    class Trial:
        paths = SimpleNamespace(trial_dir="/tmp/t")

        @classmethod
        async def create(cls, config: Cfg) -> Trial:
            seen["hosts"] = list(config.agent.extra_allowed_hosts)
            seen["flag"] = config.verifier.env["FLAG"]
            seen["compose"] = dict(current_compose_flag() or {})
            seen["env"] = dict(config.environment.env)
            return cls()

        async def run(self) -> SimpleNamespace:
            return _empty_result()

    class Limits:
        def slots(self, provider: str) -> None:
            return None

    harness = HarborHarness(lambda task, url: Cfg(), trial_cls=Trial, limits=Limits())
    asyncio.run(harness.run(AgentTask(task_id="hello", agent="nop", provider="docker"),
                            "http://relay.example:8080/v1"))
    assert seen["hosts"] == ["relay.example"]
    assert ":" not in seen["hosts"][0]
    assert seen["flag"] == seen["compose"]["FLAG"]
    assert len(seen["flag"]) == 32
    assert seen["env"] == {}
    assert "FLAG" not in os.environ


def test_harness_keeps_a_builder_flag_and_replaces_the_allowlist(monkeypatch):
    from yeto.rl.harness.harbor.compose_flag import current_compose_flag
    from yeto.rl.harness.harbor.trial import HarborHarness

    monkeypatch.delenv("FLAG", raising=False)
    flag = "ab" * 16

    class Cfg:
        def __init__(self) -> None:
            self.agent = SimpleNamespace(extra_allowed_hosts=["other.example"])
            self.verifier = SimpleNamespace(env={"FLAG": flag, "OTHER": "1"})
            self.environment = SimpleNamespace(env={"KEEP": "1"})

    seen: dict[str, object] = {}

    class Trial:
        paths = SimpleNamespace(trial_dir="/tmp/t")

        @classmethod
        async def create(cls, config: Cfg) -> Trial:
            seen["hosts"] = list(config.agent.extra_allowed_hosts)
            seen["verifier"] = dict(config.verifier.env)
            seen["compose"] = dict(current_compose_flag() or {})
            seen["env"] = dict(config.environment.env)
            return cls()

        async def run(self) -> SimpleNamespace:
            return _empty_result()

    class Limits:
        def slots(self, provider: str) -> None:
            return None

    harness = HarborHarness(lambda task, url: Cfg(), trial_cls=Trial, limits=Limits())
    asyncio.run(harness.run(AgentTask(task_id="hello", agent="nop", provider="docker"),
                            "http://10.1.2.3:8000/v1"))
    assert seen["hosts"] == ["10.1.2.3"]
    assert seen["verifier"] == {"FLAG": flag, "OTHER": "1"}
    assert seen["compose"] == {"FLAG": flag}
    assert seen["env"] == {"KEEP": "1"}
    assert "FLAG" not in os.environ
