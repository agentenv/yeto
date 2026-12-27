"""Regression tests for long-horizon agent tasks and offline execution."""

import asyncio
import shutil
import subprocess
import tarfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.agentic.admission import AdmissionGate
from yeto.rl.agentic.runner import run_agent_task
from yeto.rl.agentic.types import AgentTask, Outcome, TrialVerdict
from yeto.rl.compaction import CompactionConfig
from yeto.rl.harness.gateway.records import KIND_SUMMARY, RecordingBackend, RecordsMismatch
from yeto.rl.harness.gateway.translate import chat_to_messages
from yeto.rl.harness.harbor.agentenv_client import AgentenvQuota, check_in_flight_cap
from yeto.rl.harness.harbor.pi_config import models_json


def test_reasoning_alias_and_pi_setting():
    assistant = {"role": "assistant", "reasoning": "scratch", "content": "call"}
    messages = chat_to_messages({"messages": [assistant, dict(assistant, reasoning_content="original")]})
    assert [m["reasoning_content"] for m in messages] == ["scratch", "original"]
    assert all("reasoning" not in m for m in messages)
    assert models_json("ds41", 512)["providers"]["yeto"]["models"][0]["reasoning"] is True
    assert models_json("plain", 512, reasoning=False)["providers"]["yeto"]["models"][0]["reasoning"] is False


class _Template:
    spec = SimpleNamespace(stop_tokens=("!",))
    stop_token_ids = (ord("!"),)

    @staticmethod
    def stop_text(token):
        return "!" if token == ord("!") else None

    @staticmethod
    def render(messages, *, tools, add_generation_prompt):
        text = "".join("A" + m["content"] + "!" if m["role"] == "assistant" else "U" + m["content"]
                       for m in messages)
        return text + ("A" if add_generation_prompt else "")

    @staticmethod
    def parse(text):
        return {"role": "assistant", "content": text}

    @staticmethod
    def encode(text):
        return list(map(ord, text))

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))


@pytest.mark.parametrize("budget", [None, 4096, 560])
def test_length_turn_can_only_continue_through_compaction(budget):
    replies = iter(["x" * 64, "<summary>ok</summary>!", "done!"])
    engine = FakeEngine(token_reply=lambda prompt, index: _Template.encode(next(replies)), max_model_len=4096)
    engine.start(None, 0)
    config = None if budget is None else CompactionConfig(
        context_budget=budget, t_comp=512, keep_recent_steps=0, summary_prompt="summary",
        resume_template="{summary}")
    backend = RecordingBackend(engine, _Template(), compaction=config)

    async def run():
        key = await backend.create_session("trial")
        messages = [{"role": "user", "content": "task"}]
        params = {"max_tokens": 64}
        result = (await backend.chat(key, messages, params))["choices"][0]
        assert result["finish_reason"] == "length"
        messages.extend([result["message"], {"role": "user", "content": "next"}])
        if budget != 560:
            with pytest.raises(RecordsMismatch, match="length-truncated"):
                await backend.chat(key, messages, params)
            assert len(engine.token_requests) == 1
            return
        result = (await backend.chat(key, messages, params))["choices"][0]
        assert result["message"]["content"] == "done"
        first, second = backend.sessions[key].segments
        assert first.turns[0].stop_added == (ord("!"),)
        assert first.turns[1].kind == KIND_SUMMARY
        assert "ok" in _Template.decode(second.token_ids)

    asyncio.run(run())


def test_agentenv_override(monkeypatch):
    monkeypatch.setenv("AGENTENV_MAX_ACTIVE_SANDBOXES", "1024")
    assert AgentenvQuota.from_env().max_active == check_in_flight_cap(1024) == 1024
    with pytest.raises(ValueError, match="1024"):
        check_in_flight_cap(1025)
    monkeypatch.setenv("AGENTENV_MAX_ACTIVE_SANDBOXES", "0")
    with pytest.raises(ValueError, match="positive"):
        AgentenvQuota.from_env()


def test_task_timeouts_and_template(tmp_path):
    defaults = {"provider": "docker", "agent_timeout_s": 100, "verifier_timeout_s": 120}
    row = {"task_id": "long", "agent": "pi", "backend": "agentenv", "agent_timeout_sec": 7200,
           "verifier_timeout_sec": 1800, "metadata": {"agent_template": "saved"}}
    task = AgentTask.from_mapping(row, defaults=defaults)
    assert task.provider == "agentenv" and task.budget.agent_timeout_s == 7200
    assert task.budget.verifier_timeout_s == 1800 and task.budget.wall_clock_s == 9600
    explicit = AgentTask.from_mapping(dict(row, provider="docker", wall_clock_s=12000, agent_timeout_s=123))
    assert explicit.provider == "docker" and explicit.budget.wall_clock_s == 12000
    assert explicit.budget.agent_timeout_s == 123
    with pytest.raises(ValueError, match="verifier_timeout_s"):
        AgentTask.from_mapping(dict(row, verifier_timeout_sec=-1))
    pytest.importorskip("harbor")
    from yeto.rl.harness.harbor import HarborSettings, build_trial_config

    (tmp_path / "long").mkdir()
    cfg = build_trial_config(task, "http://relay/v1", HarborSettings(tasks_dir=tmp_path, turn_max_tokens=512))
    assert cfg.agent.override_timeout_sec == 7200 and cfg.verifier.override_timeout_sec == 1800
    assert cfg.environment.kwargs["agent_template"] == "saved"


@pytest.mark.parametrize(("strict", "rewards", "outcome"), [
    (False, None, Outcome.POLICY_LIMIT), (True, None, Outcome.ABORTED),
    (True, {"reward": 1.0}, Outcome.POLICY_LIMIT)])
def test_timeout_quarantine(strict, rewards, outcome):
    task = AgentTask.from_mapping({"task_id": "long", "agent": "pi", "provider": "agentenv",
                                   "abort_timeout_without_verifier": strict})
    harness = SimpleNamespace(run=AsyncMock(return_value=TrialVerdict(rewards, "AgentTimeoutError")))
    trajectory = asyncio.run(run_agent_task(task, harness, "http://relay/v1", AdmissionGate(1)))
    assert trajectory.outcome == outcome
    assert trajectory.reward == (1 if rewards else 0)
    if strict and not rewards:
        assert trajectory.reason == "agent_timeout_without_verifier"


class _OfflineSandbox:
    def __init__(self, home, *, root_upload=True):
        self.home = home
        self.root_upload = root_upload
        self.commands = []
        self.uploads = []

    async def exec(self, command, **kwargs):
        self.commands.append(command)
        if kwargs.get("user") == "root":
            assert "chmod 0644" in command or "rm -f" in command
        elif "tar -xf" in command and self.root_upload:
            # Simulate the sticky bit denying removal of the root-owned upload.
            assert "trap " in command
            assert next(self.home.glob("yeto-pi-*.tar")).stat().st_mode & 0o004
            command = "rm() { return 1; }; " + command
        assert not any(word in command for word in ("apt-get", "curl", "npm install", "nvm install"))
        result = subprocess.run(["bash", "-c", command.replace("/tmp/yeto-pi-", f"{self.home}/yeto-pi-")],
                                env={"HOME": str(self.home), "PATH": f"{self.home}/bin:/usr/bin:/bin"},
                                capture_output=True, text=True)
        return SimpleNamespace(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

    async def upload_file(self, source, target):
        self.uploads.append(source)
        uploaded = self.home / target.split("/")[-1]
        shutil.copyfile(source, uploaded)
        uploaded.chmod(0o600)


def _tools(path):
    path.mkdir(parents=True)
    for name, version in (("node", "v22"), ("pi", "1.5.1")):
        tool = path / name
        tool.write_text(f"#!/bin/sh\necho {version}\n")
        tool.chmod(0o755)


@pytest.mark.parametrize("location", ["bin", ".nvm/versions/node/v22/bin", "bundle", "user_bundle"])
def test_pi_offline_install_and_run(monkeypatch, tmp_path, location):
    pytest.importorskip("harbor.agents.installed.pi")
    from yeto.rl.harness.harbor.pi_agent import YetoPi

    sandbox = _OfflineSandbox(tmp_path, root_upload=location != "user_bundle")
    if location.endswith("bundle"):
        _tools(tmp_path / "source")
        archive = tmp_path / "tools.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(tmp_path / "source", arcname="bin")
        monkeypatch.setenv("HARBOR_PI_TARBALL", str(archive))
    else:
        _tools(tmp_path / location)
    agent = YetoPi(logs_dir=tmp_path, model_name="yeto/m", max_tokens=16, version="1.5.1", offline=True)
    if not sandbox.root_upload:
        monkeypatch.setattr(agent, "exec_as_root", None)
    asyncio.run(agent.install(sandbox))
    assert len(sandbox.uploads) == int(location.endswith("bundle"))
    assert not list(tmp_path.glob("yeto-pi-*.tar"))
    result = asyncio.run(agent.exec_as_agent(sandbox, ". ~/.nvm/nvm.sh; pi --version"))
    assert result.stdout.strip() == "1.5.1"


@pytest.mark.parametrize("mode", [
    "offline", "no_network", "PI_OFFLINE", "HARBOR_PI_OFFLINE", "network_disabled", "_network_disabled", "tarball"])
def test_pi_offline_failure_never_installs_online(monkeypatch, tmp_path, mode):
    pytest.importorskip("harbor.agents.installed.pi")
    from yeto.rl.harness.harbor.pi_agent import YetoPi

    kwargs = {}
    sandbox = _OfflineSandbox(tmp_path)
    if mode.endswith("PI_OFFLINE"):
        monkeypatch.setenv(mode, "1")
    elif mode.endswith("network_disabled"):
        setattr(sandbox, mode, True)
    elif mode == "tarball":
        archive = tmp_path / "invalid.tar"
        archive.write_text("invalid")
        kwargs[mode] = str(archive)
    else:
        kwargs[mode] = True
    agent = YetoPi(logs_dir=tmp_path, model_name="yeto/m", max_tokens=16, **kwargs)
    with pytest.raises(RuntimeError, match="offline pi"):
        asyncio.run(agent.install(sandbox))
    assert len(sandbox.commands) == (4 if mode == "tarball" else 1)
    if mode == "tarball":
        assert "tar -xf" in sandbox.commands[-2] and "rm -f" in sandbox.commands[-1]
    assert not list(tmp_path.glob("yeto-pi-*.tar"))


def test_detached_pi_also_selects_the_offline_binary(tmp_path, monkeypatch):
    pytest.importorskip("harbor.agents.installed.pi")
    from yeto.rl.harness.harbor import pi_agent

    _tools(tmp_path / "bin")
    sandbox = _OfflineSandbox(tmp_path)
    wrapped = []

    def wrap(command):
        wrapped.append(command)
        return command

    monkeypatch.setattr(pi_agent, "DetachedAgentSentinel", lambda: SimpleNamespace(wrap_command=wrap))
    poll = AsyncMock(return_value=SimpleNamespace(state="exited", exit_code=0))
    monkeypatch.setattr(pi_agent, "poll_detached_agent", poll)
    agent = pi_agent.YetoPi(logs_dir=tmp_path, model_name="yeto/m", max_tokens=16, version="1.5.1",
                            offline=True, durable=True)
    result = asyncio.run(agent.exec_as_agent(sandbox, ". ~/.nvm/nvm.sh; pi --version"))
    assert result.stdout.strip() == "1.5.1" and result.return_code == 0
    assert len(wrapped) == 1 and "nvm.sh" not in wrapped[0]
    poll.assert_awaited_once()


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_active_limit_uses_default(monkeypatch, value):
    monkeypatch.delenv("AGENTENV_MAX_ACTIVE_SANDBOXES", raising=False)
    default = AgentenvQuota.from_env().max_active
    monkeypatch.setenv("AGENTENV_MAX_ACTIVE_SANDBOXES", value)
    assert AgentenvQuota.from_env().max_active == default


@pytest.mark.parametrize(("overrides", "expected"), [
    ({}, 500), ({"agent_timeout_s": 100}, 500), ({"verifier_timeout_sec": 50}, 500),
    ({"agent_timeout_sec": 200}, 920), ({"verifier_timeout_s": 130}, 830),
    ({"agent_timeout_s": 200, "wall_clock_s": 400}, 400),
])
def test_task_respects_default_wall_unless_timeout_increases(overrides, expected):
    defaults = dict(agent="pi", provider="docker", wall_clock_s=500, agent_timeout_s=100, verifier_timeout_sec=120)
    task = AgentTask.from_mapping({"task_id": "test", **overrides}, defaults=defaults)
    assert task.budget.wall_clock_s == expected


@pytest.mark.parametrize("strict", [False, True])
def test_reattach_uses_task_timeout_policy(monkeypatch, strict):
    from yeto.rl.agentic import finish
    from yeto.rl.engine.agentic_round import AgenticRound

    task = AgentTask("test", "pi", "docker", abort_timeout_without_verifier=strict)
    harness = SimpleNamespace(reattach=AsyncMock(return_value=TrialVerdict(None, "AgentTimeoutError")))
    runtime = SimpleNamespace(_task=lambda *_: task, harness=harness, wal=None, recorder=None,
                              max_response_len=32, max_prompt_len=64)
    recovered = SimpleNamespace(handle=None, trial=SimpleNamespace(agent_sentinel_path=None))
    sample = AsyncMock()
    monkeypatch.setattr(finish, "finish_sample", sample)
    asyncio.run(AgenticRound._reattach_trial(runtime, None, "trial", AdmissionGate(1), recovered, "http://relay"))
    trajectory = sample.await_args.args[0]
    assert trajectory.outcome == (Outcome.ABORTED if strict else Outcome.POLICY_LIMIT)
    if strict:
        assert trajectory.reason == "agent_timeout_without_verifier"
