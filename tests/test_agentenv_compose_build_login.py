"""A trial's ``aenv compose build`` uses the trial's gateway and key (12.3).

``yeto sandbox prepare`` hands ``aenv build`` the gateway key through a private
``XDG_CONFIG_HOME``; the trial path (``yeto sandbox validate``, a sampler) built
compose services with whatever ``aenv auth`` had stored, so a fresh control machine
failed every build with "not authenticated -- run aenv auth first". Now the trial's
build gets the same private credentials from the client's environment.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_agentenv_compose import _build_task, _FakeBuild
from yeto.rl.harness.harbor import agentenv_compose as ac
from yeto.sandbox.agentenv_ops import gateway_environ

GATEWAY_URL = "http://gw.test:8080"


class _Stop(Exception):
    """Raised by the fake planner after the build: the rest of planning is not under test."""


class _LoginRecordingBuild(_FakeBuild):
    """``aenv compose build`` that records the credentials file it would read."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[dict] = []

    def __call__(self, argv, **kwargs):
        env = kwargs["env"]
        home = env.get("XDG_CONFIG_HOME")
        credentials = Path(home) / "aenv" / "credentials" if home else None
        self.seen.append({
            "xdg": home,
            "text": credentials.read_text() if credentials and credentials.is_file() else None,
            "mode": (credentials.stat().st_mode & 0o777) if credentials and credentials.is_file() else None})
        return super().__call__(argv, **kwargs)


@pytest.fixture
def planned(monkeypatch, tmp_path):
    """Plan a task with one ``build:`` service; returns the build's recorded logins."""
    monkeypatch.setattr(ac, "_BUILT", {})
    monkeypatch.setattr(ac, "_BUILD_LOCKS", {})
    monkeypatch.delenv(ac.IMAGE_MAP_ENV, raising=False)
    for name in ("AGENTENV_API_URL", "E2B_API_URL", "AGENTENV_API_KEY", "E2B_API_KEY",
                 "AGENTENV_API_KEY_FILE", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"  # a fresh control machine: aenv auth never ran
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    def planner(_planner, _file, _compose, _project, _env, *, build=False):
        if build:
            return {"services": [{"name": "main"}, {"name": "target", "build": {"context": "./relay"}}]}, ""
        raise _Stop

    monkeypatch.setattr(ac, "_run_planner", planner)
    monkeypatch.setattr(ac, "_locate_planner", lambda planner: "/fake/aenv-compose-plan")

    def plan(env=None):
        build = _LoginRecordingBuild()
        task = _build_task(tmp_path / f"t{len(list(tmp_path.iterdir()))}")
        with pytest.raises(_Stop):
            ac.plan_compose(task, flag="f", env=env, build_runner=build)
        (seen,) = build.seen
        return seen

    return plan


def test_validate_build_on_a_machine_without_aenv_login_gets_the_gateway_key(planned, monkeypatch):
    """``agentenv_trial`` puts ``gateway_environ`` into the process environment; the
    compose build then reads a private credentials file with that gateway and key."""
    gateway = SimpleNamespace(api_url=GATEWAY_URL, api_key_env="GW1_KEY", sandbox_url=None)
    env = gateway_environ(gateway, {"GW1_KEY": "sekrit-1"})
    for name, value in env.items():  # as agentenv_trial does (os.environ.update)
        monkeypatch.setenv(name, value)
    seen = planned()
    assert seen["xdg"] and not seen["xdg"].startswith(os.environ["HOME"])
    assert seen["text"] == f'url = "{GATEWAY_URL}"\napi_key = "sekrit-1"\n'
    assert seen["mode"] == 0o600
    assert not Path(seen["xdg"]).exists()  # removed after the build


def test_a_sampler_with_a_key_file_and_the_sdk_url_gets_it_too(planned, monkeypatch, tmp_path):
    key_file = tmp_path / "agentenv.env"
    key_file.write_text("AGENTENV_API_KEY=sekrit-2\n")
    monkeypatch.setenv("AGENTENV_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("E2B_API_URL", GATEWAY_URL)
    assert planned()["text"] == f'url = "{GATEWAY_URL}"\napi_key = "sekrit-2"\n'


@pytest.mark.parametrize("env", [{}, {"AGENTENV_API_KEY": "k"}, {"AGENTENV_API_URL": GATEWAY_URL}])
def test_without_both_url_and_key_the_stored_login_is_used(planned, monkeypatch, env):
    monkeypatch.setenv("XDG_CONFIG_HOME", "/operator/config")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert planned()["xdg"] == "/operator/config"


def test_prepare_and_trial_write_the_same_credentials_file(tmp_path):
    """One writer for both paths (``AgentenvPublisher.aenv_env`` uses it)."""
    path = ac.write_aenv_credentials(tmp_path, GATEWAY_URL, "k")
    assert path == tmp_path / "aenv" / "credentials"
    assert path.read_text() == f'url = "{GATEWAY_URL}"\napi_key = "k"\n'
    assert tomllib.loads(path.read_text()) == {"url": GATEWAY_URL, "api_key": "k"}  # aenv reads TOML
