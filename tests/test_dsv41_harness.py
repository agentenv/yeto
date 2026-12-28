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


HARNESS_MIX = ["pi", "claude-code", "codex", "opencode", "terminus-2"]


@pytest.mark.parametrize(("task_id", "seed", "extra"), [
    ("alpine", 14, {"is_alpine": True}),
    ("tt_go__example", 42, {}),
    ("lcb__cve-2025-32440", 42, {}),
])
def test_musl_pi_remap_is_deterministic_and_respects_pins(task_id, seed, extra):
    import hashlib

    index = int(hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest(), 16)
    assert HARNESS_MIX[index % len(HARNESS_MIX)] == "pi"
    row = {"instance_id": task_id, "provider": "docker", **extra}
    expected = HARNESS_MIX[1:][index % (len(HARNESS_MIX) - 1)]
    for trial in range(8):
        task = AgentTask.from_mapping(dict(row, trajectory_id=str(trial)), harness_mix=HARNESS_MIX,
                                      harness_mix_seed=seed)
        assert task.agent == expected
    assert AgentTask.from_mapping(row, harness_mix=["pi"]).agent == "pi"
    assert AgentTask.from_mapping(dict(row, agent="pi"), harness_mix=HARNESS_MIX, harness_mix_seed=seed).agent == "pi"


def test_task_extra_metadata_is_json_safe_and_preserves_hashability():
    row = {"task_id": "task", "agent": "codex", "provider": "boat", "cpus": 4, "network_mode": "private",
           "verifier_template": {"args": ["run"]}, "non_json": object(), "non_finite": float("nan")}
    task = AgentTask.from_mapping(row)
    assert task.extra_metadata == {"cpus": 4, "network_mode": "private", "verifier_template": {"args": ["run"]}}
    assert {task: "ok"}[AgentTask("task", "codex", "boat")] == "ok"


@pytest.mark.parametrize(("key", "bad"), [
    ("harness_mix", []), ("harness_mix", "pi"), ("harness_mix", ["pi", "../bad"]), ("harness_mix", [1]),
    ("harness_mix_seed", True), ("harness_mix_seed", "42"), ("agent_server_url", "ftp://invalid"),
    ("agent_server_url", "http://"), ("agent_server_url", "http://host:99999"), ("agent_server_url", 123),
])
def test_agentic_harness_spec_validation(key, bad):
    from yeto.rl.engine import engine_sampler_entry as entry

    with pytest.raises(entry.SamplerSpecError, match=key):
        entry.check_prompts_static({"prompts": {"format": "agentic"}, "agentic": {key: bad}})


def test_remote_harness_static_checks_and_env_resolution():
    from yeto.launch.agentic_rows import pool_provider
    from yeto.rl.agentic import HarnessConfigError
    from yeto.rl.engine import engine_sampler_entry as entry
    from yeto.rl.engine.agentic_round import harness_settings

    section = {"agent_server_url": "from_env", "harness_mix": HARNESS_MIX}
    spec = {"prompts": {"format": "agentic"}, "agentic": section}
    entry.check_prompts_static(spec)
    assert entry.check_task_dirs(spec, {"HARBOR_TASKS_DIR": "missing"}) is None
    assert pool_provider(spec) is None
    with pytest.raises(HarnessConfigError, match="HARBOR_AGENT_SERVER_URL"):
        harness_settings(section, {})
    with pytest.raises(HarnessConfigError, match="HTTP"):
        harness_settings(section, {"HARBOR_AGENT_SERVER_URL": "file:///invalid"})
    assert harness_settings(dict(section, agent_server_url="https://server.example/run-root/")) == (
        "https://server.example/run-root", tuple(HARNESS_MIX), 42)


@pytest.mark.parametrize(("response", "outcome", "reward"), [
    ({"eval_report": {"reward": 0.25}, "reward": 1, "reward_valid": True}, Outcome.OK, 0.25),
    ({"eval_report": {"score": 1}, "exit_status": "AgentTimeLimitExceeded"}, Outcome.OK, 1.0),
    ({"eval_report": {"a": 1.0, "b": 0.0}, "reward": 0.0, "reward_valid": True}, Outcome.OK, 0.0),
    ({"eval_report": {"a": 1.0, "b": 2.0}, "reward": 1.0, "reward_valid": True}, Outcome.OK, 1.0),
    ({"eval_report": {"reward": -1.0}, "reward": -1.0, "reward_valid": True}, Outcome.OK, 0.0),
    ({"eval_report": {"reward": -2.0}, "reward": -2.0, "reward_valid": True}, Outcome.ABORTED, 0.0),
    ({"eval_report": {"reward": 1.0}, "reward": 1.0, "reward_valid": False, "exit_status": "AgentError"},
     Outcome.ABORTED, 0.0),
    ({"exit_status": "AgentTimeLimitExceeded", "eval_report": {}, "reward_valid": False, "reward": 0.0},
     Outcome.ABORTED, 0.0),
    ({"reward_valid": True, "reward": 0.75}, Outcome.OK, 0.75),
    ({"exit_status": "AgentTimeLimitExceeded", "eval_report": {}}, Outcome.POLICY_LIMIT, 0.0),
    ({"exit_status": "SequenceLengthLimitExceeded", "reward": 1.0}, Outcome.POLICY_LIMIT, 0.0),
    ({"exit_status": "SequenceLengthLimitExceeded", "eval_report": {}, "reward_valid": True, "reward": 0.0},
     Outcome.POLICY_LIMIT, 0.0),
    ({"exit_status": "RpcError", "reward": 0.0}, Outcome.ABORTED, 0.0),
    ({"exit_status": "TaskNotFound", "eval_report": {}}, Outcome.ABORTED, 0.0),
    ({"exit_status": "SandboxBootFailure", "reward_valid": False, "reward": 0}, Outcome.ABORTED, 0.0),
    ({"exit_status": "AgentTimeoutError"}, Outcome.ABORTED, 0.0),
    ({"reward_valid": True, "reward": float("nan")}, Outcome.ABORTED, 0.0),
    ({"reward_valid": True, "reward": True}, Outcome.ABORTED, 0.0),
    ({"exit_status": "AgentTimeLimitExceeded", "eval_report": {"_invalid_reward_reason": "verifier crashed"},
      "reward_valid": True, "reward": 0.0}, Outcome.ABORTED, 0.0),
    ({"eval_report": {}, "reward": 0}, Outcome.ABORTED, 0.0),
])
def test_agent_server_verdict_classification(response, outcome, reward):
    from yeto.rl.agentic import classify
    from yeto.rl.harness.harbor.agent_server import verdict_from_response

    verdict = verdict_from_response(dict(response, agent_metrics={"steps": 2}))
    assert verdict.agent_metrics == {"steps": 2}
    assert classify(verdict)[:2] == (outcome, reward)
    if outcome is not Outcome.OK:
        assert verdict.rewards is None
    if outcome is Outcome.POLICY_LIMIT:
        assert response["exit_status"] in verdict.exception_message


def test_agent_server_preserves_verifier_trust_checks():
    from yeto.rl.agentic import TrustViolation, classify
    from yeto.rl.harness.harbor.agent_server import verdict_from_response

    with pytest.raises(TrustViolation):
        classify(verdict_from_response({"eval_report": {"reward": 2}, "reward_valid": True, "reward": 1}))


@pytest.mark.asyncio
async def test_remote_trials_call_distinct_proxy_sessions_with_one_group_agent(monkeypatch):
    import socket
    import sys

    import httpx
    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer

    from yeto.rl.agentic import classify
    from yeto.rl.engine.agentic_round import round_factory
    from yeto.rl.engine.engine_sampler import PromptItem
    from yeto.rl.engine.sampler_engine import Provenance, SamplingParams
    from yeto.rl.harness.chat_templates import ChatTemplate
    from yeto.rl.harness.harbor import HarborAgentServerHarness, HarborSettings

    monkeypatch.setitem(sys.modules, "harbor", None)
    monkeypatch.setattr(HarborSettings, "from_env", lambda: pytest.fail("local Harbor setup"))
    monkeypatch.setattr(_Template, "spec", SimpleNamespace(name="test", verified=True, stop_tokens=("!",),
                                                          keeps_history_reasoning=True))
    monkeypatch.setattr(ChatTemplate, "load", lambda *args, **kwargs: _Template())
    transport = httpx.AsyncHTTPTransport

    def keepalive_transport(**kwargs):
        assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in kwargs["socket_options"]
        return transport(**kwargs)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", keepalive_transport)
    payloads = []

    async def run(request):
        payload = await request.json()
        if payload["task_id"] == "failed":
            return web.json_response({"eval_report": {"reward": 0.0}}, status=503)
        payloads.append(payload)
        body = {"model": "ds41", "max_tokens": 16, "messages": [{"role": "user", "content": "task"}]}
        async with ClientSession() as client:
            async with client.post(payload["base_url"] + "/chat/completions", json=body) as answer:
                assert answer.status == 200, await answer.text()
        return web.json_response({"eval_report": {"reward": 1.0}, "agent_metrics": {"turns": 1}})

    app = web.Application()
    app.router.add_post("/api/run", run)
    async with TestServer(app) as server:
        url = str(server.make_url("/api/"))
        engine = FakeEngine(token_reply=lambda prompt, index: _Template.encode("ok!"))
        engine.start(None, 0)
        spec = {"sampling": {}, "agentic": {"agent_server_url": "from_env", "harness_mix": HARNESS_MIX,
                                            "turn_max_tokens": 32, "template": "test", "model": "ds41",
                                            "max_in_flight": 4, "max_response_len": 64}}
        make = round_factory(spec, engine, {"HARBOR_AGENT_SERVER_URL": url})
        sampling = SamplingParams(max_tokens=32, n=4)
        rnd = make(engine, None, prompts=lambda _: [], sampling=sampling, emit=lambda *a, **kw: None,
                   provenance=Provenance.of(engine.identity, sampler_id="s", sampling=sampling))
        try:
            assert isinstance(rnd.harness, HarborAgentServerHarness)
            extra = {"domain": "shell", "is_alpine": False, "cpus": 2, "memory_mb": 1024,
                     "container_mode": "docker", "docker_image": "example", "verifier_mode": "separate",
                     "dataset_name": "test", "orig_task_uid": "xyz", "task_name": "task"}
            row = dict(extra, instance_id="task-123", agent_timeout_sec=3600, verifier_timeout_sec=300,
                       agent_template="custom", max_seq_len=262144, base_url="ignored", model="ignored")
            item = PromptItem("p", "prompt", metadata={"agent_task": row})
            gate = AdmissionGate(4)
            trials = [asyncio.run_coroutine_threadsafe(rnd._trial(item, f"session-{i}", gate), rnd.loop.loop)
                      for i in range(sampling.n)]
            results = await asyncio.wait_for(asyncio.gather(*(asyncio.wrap_future(t) for t in trials)), 15)
            assert all(r.trajectory.outcome == Outcome.OK and r.segments.response_ids for r in results)
            assert len({p["base_url"] for p in payloads}) == sampling.n
            for payload in payloads:
                assert payload == {**extra, "instance_id": "task-123", "task_id": "task-123",
                                   "agent_name": "claude-code", "model": "openai/ds41", "base_url": payload["base_url"],
                                   "sampling_params": {"max_tokens": 32, "temperature": 1.0, "top_p": 1.0},
                                   "agent_timeout_sec": 3600, "verifier_timeout_sec": 300,
                                   "agent_template": "custom", "max_seq_len": 262144}
            failed = await rnd.harness.run(AgentTask("failed", "pi", "docker"), "http://proxy/v1")
            assert failed.rewards is None and classify(failed)[0] is Outcome.ABORTED
        finally:
            rnd.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("wall", "timeout"), [(100, 600), (7200, 7320)])
async def test_agent_server_timeout_is_infrastructure(monkeypatch, wall, timeout):
    import httpx

    from yeto.rl.agentic import AgentBudget, classify
    from yeto.rl.harness.harbor import HarborAgentServerHarness

    async def timed_out(request):
        assert request.extensions["timeout"]["read"] == timeout
        raise httpx.ReadTimeout("idle connection")

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **kwargs: httpx.MockTransport(timed_out))
    task = AgentTask("slow", "codex", "docker", budget=AgentBudget(wall_clock_s=wall))
    verdict = await HarborAgentServerHarness("http://server").run(task, "http://proxy/v1")
    assert verdict.rewards is None and classify(verdict)[0] is Outcome.ABORTED
    assert "ReadTimeout" in verdict.exception_message
