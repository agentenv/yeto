"""Agentic rounds of the engine sampler island (CPU).

Real pieces: ``build_engine_sampler`` with ``AgenticRound``, the outer layer
(``run_agent_task``, ``finish_sample``), ``ProxyTokenRecorder`` serving a
``RecordsProxy`` over HTTP on 127.0.0.1, ``FileSampleBuffer`` and the verl
buffer trainer's ``group_rows``.  Fakes: the engine (scripted ``FakeEngine``)
and the agent (a Codex-like harness calling the recorder URL over Responses).
Tokenizer: Qwen3-0.6B from the local HF cache (skip if absent); the nemotron3
template tests use the Nemotron-3.5-Super-VL-120B tokenizer files. Repos are
declared in tests/hf_assets.py.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from hf_assets import require_hf_repo
from test_records_proxy import SCRIPT, ScriptedModel, _template, echo, responses_body, tool_output, user_item

from yeto.rl.agentic import TrialVerdict
from yeto.rl.engine.agentic_round import LOST_VERSION, AgenticRound
from yeto.rl.engine.buffer_payload import decode_group
from yeto.rl.engine.engine_sampler import EngineSamplerConfig, PromptItem, build_engine_sampler
from yeto.rl.engine.policy_release import PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.sampler_engine import SamplingParams
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder

pytest.importorskip("aiohttp")

SIGNED = {"max_tokens": 256, "temperature": 1.0, "top_p": 1.0}
TASK = {"instance_id": "fix-git", "agent_name": "codex", "trajectory_id": "row-traj"}


@pytest.fixture(scope="module")
def qwen():
    return _template("qwen3")


class Agent:
    """Codex-like harness: three Responses turns against the recorder URL; the
    verdict reward comes from ``rewards`` (one per trial, in call order)."""

    def __init__(self, rewards: list[float], *, fail: set[int] = frozenset(), turns: int = 3) -> None:
        self.rewards = list(rewards)
        self.fail = set(fail)
        self.turns = turns
        self.calls = 0
        self.endpoints: list[str] = []

    async def run(self, task: Any, endpoint: str) -> TrialVerdict:
        import aiohttp

        index = self.calls
        self.calls += 1
        self.endpoints.append(endpoint)
        if index in self.fail:
            raise RuntimeError("sandbox lost")  # infrastructure: ABORTED
        items = [user_item("read a.txt")]
        async with aiohttp.ClientSession() as http:
            for turn in range(self.turns):
                async with http.post(f"{endpoint}/responses", json=responses_body(copy.deepcopy(items))) as reply:
                    assert reply.status == 200, await reply.text()
                    response = await reply.json()
                items += echo(response["output"])
                items += [tool_output(o["call_id"], f"result {turn}")
                          for o in response["output"] if o["type"] == "function_call"]
        return TrialVerdict(rewards={"reward": self.rewards[index]})


def _island(tmp_path: Path, template, agent: Agent, *, n: int = 2, groups: int = 2, rounds: int = 1,
            min_samples: int = 2, script_turns: int = 3, infra_retries: int = 0):
    from test_records_proxy import engine_for

    store = CheckpointStore(tmp_path)
    releases = PolicyReleaseStore(store)
    buffer = FileSampleBuffer(store, batch_size=1)
    engine = engine_for(ScriptedModel(template, copy.deepcopy(SCRIPT) * (n * groups * rounds)),
                        max_model_len=8192)
    proxy = RecordsProxy(engine, template, model="policy", signed_sampling=SIGNED, sampler_id="modal-0")
    recorder = ProxyTokenRecorder(proxy)
    events: list[tuple[str, dict]] = []
    config = EngineSamplerConfig(sampler_id="modal-0", num_rollouts=rounds, max_backlog_groups=100,
                                 sampling=SamplingParams(max_tokens=256, n=n), max_prompt_tokens=1024)

    def prompts(rollout_id: int) -> list[PromptItem]:
        return [PromptItem(f"row{rollout_id * groups + g}", f"TB2.1 task t{g}",
                           metadata={"row": g, "agent_task": dict(TASK)}) for g in range(groups)]

    def make(engine_, writer, **kw):
        return AgenticRound(engine_, writer, recorder=recorder, harness=agent, max_in_flight=1,
                            max_response_len=4096, max_prompt_len=4096, min_samples=min_samples,
                            task_defaults={"provider": "boat", "model_name": "policy"},
                            infra_retries=infra_retries, **kw)

    island = build_engine_sampler(config, engine=engine, releases=releases, buffer=buffer,
                                  emit=lambda name, **f: events.append((name, f)), prompts=prompts,
                                  reward=lambda item, c: 0.0, checks=PostLoadChecks(expected_expert_matrices=None,
                                                                                    require_fixed_answers=False),
                                  sleep=lambda s: None, make_round=make)
    return island, store, events, recorder, engine


def _entries(store):
    reader = FileSampleBuffer(store, batch_size=1)
    reader.refresh()
    return reader, [s.entry for s in reader.select("t", 100)]


def test_agentic_round_writes_groups_the_trainer_rows_read_with_the_tool_mask(tmp_path, qwen):
    from yeto.rl.adapters.verl import buffer_feed as bf

    agent = Agent([1.0, 0.0, 1.0, 1.0])
    island, store, events, recorder, engine = _island(tmp_path, qwen, agent)
    try:
        assert island.run() == 1
    finally:
        island.round.close()
    reader, entries = _entries(store)
    assert len(entries) == 2 and {e.behavior_version for e in entries} == {engine.served_version()}
    samples = decode_group(reader.read_payload(entries[0].payload_ref))
    assert [s["reward"] for s in samples] == [1.0, 0.0]
    for s in samples:
        length = s["response_length"]
        assert len(s["rollout_log_probs"]) == len(s["loss_mask"]) == length and len(s["tokens"]) > length
        assert 0 < sum(s["loss_mask"]) < length  # tool output inside the response is masked
        assert all(lp == 0.0 for lp, m in zip(s["rollout_log_probs"], s["loss_mask"]) if m == 0)
        assert s["metadata"]["agent"]["yeto_agent_outcome"] == "ok" and s["metadata"]["agent_turns"] == 3
        assert s["metadata"]["task_id"] == "fix-git" and "agent_task" not in s["metadata"]
    # trained == sampled: the last engine prompt is a prefix of prompt + response
    last_prompt = list(engine.token_requests[-1][0][0])
    every = [x for e in entries for x in decode_group(reader.read_payload(e.payload_ref))]
    assert any(x["tokens"][:len(last_prompt)] == last_prompt for x in every)
    # the verl buffer trainer's rows carry the sample's mask, not all ones
    shape = bf.RowShape(prompt_length=4096, response_length=4096, pad_token_id=0)
    rows = bf.group_rows(samples, uid="u", param_versions=[0, 0], shape=shape)
    for s, mask in zip(samples, rows["tensors"]["response_mask"]):
        assert mask[:s["response_length"]] == s["loss_mask"] and sum(mask) == sum(s["loss_mask"])
    (round_event,) = [f for n, f in events if n == "rl_sampler_engine_round"]
    agentic = round_event["agentic"]
    assert agentic["trials"] == 4 and agentic["kept"] == 4 and agentic["lost_rate"] == 0.0
    assert agentic["reward_mean"] == 0.75 and round_event["groups"] == 2
    assert len(agent.endpoints) == 4 and all("/t/" in e for e in agent.endpoints)
    assert [n for n, _ in events][-1] == "rl_agentic_close"


def test_aborted_trials_are_left_out_counted_and_small_groups_dropped(tmp_path, qwen):
    agent = Agent([1.0] * 4, fail={0})  # trial 0 (group 0) loses its sandbox
    island, store, events, recorder, engine = _island(tmp_path, qwen, agent, min_samples=2)
    try:
        assert island.run() == 1
    finally:
        island.round.close()
    _, entries = _entries(store)
    assert len(entries) == 1  # group 0 kept 1 < 2 trials: not written
    (round_event,) = [f for n, f in events if n == "rl_sampler_engine_round"]
    agentic = round_event["agentic"]
    assert agentic["trials"] == 4 and agentic["kept"] == 3 and agentic["lost"] == {"RuntimeError": 1}
    assert agentic["lost_rate"] == 0.25 and agentic["groups_below_min"] == 1
    assert agentic["outcomes"]["harness_outcome_aborted_total"] == 1


def test_infra_failed_trial_is_run_again_and_its_group_written_whole(tmp_path, qwen):
    """A trial that lost its sandbox before calling the model runs again."""
    agent = Agent([1.0] * 5, fail={0})  # the first attempt of group 0's slot 0 fails
    island, store, events, recorder, engine = _island(tmp_path, qwen, agent, min_samples=2, infra_retries=2)
    try:
        assert island.run() == 1
    finally:
        island.round.close()
    _, entries = _entries(store)
    assert len(entries) == 2  # both groups whole
    (retry,) = [f for n, f in events if n == "rl_agentic_trial_retry"]
    assert retry["reason"] == "RuntimeError" and retry["attempt"] == 1 and retry["slot"] == 0
    assert (retry["error_type"], retry["detail"]) == ("RuntimeError", "sandbox lost")  # why, for the next look
    (round_event,) = [f for n, f in events if n == "rl_sampler_engine_round"]
    agentic = round_event["agentic"]
    assert agentic["lost"] == {} and agentic["groups_below_min"] == 0
    assert agentic["infra_retries"] == {"RuntimeError": 1} and agentic["groups_refilled"] == 1
    assert (agentic["retried_trials"], agentic["lost_trials"]) == (1, 0)
    groups = [f for n, f in events if n == "rl_agentic_group"]
    assert sorted(g["infra_retries"] for g in groups) == [[0, 0], [1, 0]]
    assert sorted(g["retried_trials"] for g in groups) == [0, 1] and all(g["lost_trials"] == 0 for g in groups)


def test_infra_retries_stop_at_the_limit(tmp_path, qwen):
    agent = Agent([1.0] * 6, fail={0, 1, 2})  # slot 0 of group 0 fails 3 times; limit 2
    island, store, events, recorder, engine = _island(tmp_path, qwen, agent, min_samples=2, infra_retries=2)
    try:
        assert island.run() == 1
    finally:
        island.round.close()
    _, entries = _entries(store)
    assert len(entries) == 1
    (round_event,) = [f for n, f in events if n == "rl_sampler_engine_round"]
    agentic = round_event["agentic"]
    assert agentic["infra_retries"] == {"RuntimeError": 2} and agentic["lost"] == {"RuntimeError": 1}
    assert agentic["infra_retries_exhausted_total"] == 1


def test_trial_served_by_another_version_is_lost(tmp_path, qwen):
    from yeto.rl.agentic import TokenTurn

    class Recorder:
        def __init__(self) -> None:
            self.open_ids: list[str] = []

        async def open(self, trajectory_id, sampling_params):
            self.open_ids.append(trajectory_id)
            return "http://unused"

        async def close(self, trajectory_id):
            version = 7 if trajectory_id.endswith("-1") else None
            return [TokenTurn(prompt_ids=(1, 2), completion_ids=(3, 4), completion_logprobs=(-0.1, -0.2),
                              policy_version=version)]

    class Harness:
        async def run(self, task, endpoint):
            return TrialVerdict(rewards={"reward": 1.0})

    from yeto.rl.adapters.sampler_engines.fake import FakeEngine
    from yeto.rl.engine.buffer_payload import GroupWriter

    store = CheckpointStore(tmp_path)
    engine = FakeEngine()
    engine.start(None, 0)
    events = []
    rnd = AgenticRound(engine, GroupWriter(FileSampleBuffer(store, batch_size=1), "s"), recorder=Recorder(),
                       harness=Harness(), max_in_flight=4, max_response_len=64, min_samples=1,
                       task_defaults={"provider": "docker"}, weight_switch="drain",  # the drain-mode rule
                       prompts=lambda r: [PromptItem("p", "t", metadata={"agent_task": dict(TASK)})],
                       sampling=SamplingParams(max_tokens=8, n=2), provenance=_provenance(engine),
                       emit=lambda n, **f: events.append((n, f)))
    try:
        rnd(0)
        rnd.flush()  # streaming: the call returns once the stream wants more tasks; flush settles the group
    finally:
        rnd.close()
    agentic = [f for n, f in events if n == "rl_sampler_engine_round"][-1]["agentic"]
    assert agentic["lost"] == {LOST_VERSION: 1} and agentic["kept"] == 1


def _provenance(engine):
    from yeto.rl.engine.sampler_engine import Provenance

    return Provenance.of(engine.identity, sampler_id="s", sampling=SamplingParams(max_tokens=8, n=2))


def test_a_row_without_an_agent_task_fails_the_round_loudly(tmp_path):
    from yeto.rl.adapters.sampler_engines.fake import FakeEngine
    from yeto.rl.agentic import HarnessConfigError
    from yeto.rl.engine.buffer_payload import GroupWriter

    engine = FakeEngine()
    engine.start(None, 0)
    rnd = AgenticRound(engine, GroupWriter(FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1), "s"),
                       recorder=None, harness=None, max_in_flight=1, max_response_len=8,
                       prompts=lambda r: [PromptItem("p", "t")], sampling=SamplingParams(max_tokens=8, n=2),
                       provenance=_provenance(engine), emit=lambda n, **f: None, min_samples=1)
    try:
        with pytest.raises(HarnessConfigError, match="agent_task"):
            rnd(0)
    finally:
        rnd.loop.close()


def test_jsonl_prompts_carry_the_agent_task_and_the_spec_pairs_format_and_section(tmp_path):
    from yeto.rl.engine.engine_sampler_entry import SamplerSpecError, build_prompts, build_reward

    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"prompt": "TB2.1 task fix-git", "metadata": TASK}) + "\n")
    spec = {"prompts": {"path": str(path), "input_key": "prompt", "groups_per_round": 1, "format": "agentic"},
            "agentic": {"template": "nemotron3"}}
    (item,) = build_prompts(spec, {})(0)
    assert item.metadata["agent_task"] == TASK
    assert build_reward(spec)(item, None) == 0.0
    with pytest.raises(SamplerSpecError, match="go together"):
        build_prompts({**spec, "agentic": None}, {})


def _agentic_spec(tmp_path, ids, **prompts):
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps({"prompt": f"task {i}", "metadata": {"instance_id": i}}) + "\n"
                            for i in ids))
    return {"prompts": {"path": str(path), "input_key": "prompt", "groups_per_round": 1, "format": "agentic",
                        **prompts},
            "agentic": {"template": "nemotron3", "task_defaults": {"agent": "codex", "provider": "remote-docker"}}}


def _staged(tmp_path, ids):
    root = tmp_path / "tasks"
    for i in ids:
        (root / i).mkdir(parents=True)
        (root / i / "task.toml").write_text("")
    return {"HARBOR_TASKS_DIR": str(root)}


def test_a_prompt_whose_task_was_never_staged_refuses_the_sampler_start(tmp_path):
    """71 prompts but 40 staged task directories: the start names the missing ids
    and their count instead of every such trial failing as INFRA_FAILED later."""
    from yeto.rl.engine.engine_sampler_entry import SamplerSpecError, build_prompts

    ids = [f"t{i:02d}" for i in range(71)]
    env = _staged(tmp_path, ids[:40])
    with pytest.raises(SamplerSpecError) as error:
        build_prompts(_agentic_spec(tmp_path, ids), env)
    text = str(error.value)
    assert "31 of 71 prompt row(s)" in text and "31 task(s) with no task directory" in text
    assert "t40, t41" in text and "t49 ..." in text and "t50" not in text  # the first 10 ids
    assert 'prompts.missing_tasks "skip"' in text
    # every task staged, or no local task root: the sampler starts as before
    assert len(build_prompts(_agentic_spec(tmp_path, ids[:40]), env).rows) == 40
    assert len(build_prompts(_agentic_spec(tmp_path, ids), {}).rows) == 71


def test_missing_tasks_skip_draws_only_the_staged_tasks(tmp_path, capsys):
    from yeto.rl.engine.engine_sampler_entry import SamplerSpecError, build_prompts

    ids = ["a", "b", "c", "d"]
    env = _staged(tmp_path, ["a", "c"])
    prompts = build_prompts(_agentic_spec(tmp_path, ids, missing_tasks="skip"), env)
    assert [item.metadata["agent_task"]["instance_id"] for r in range(4) for item in prompts(r)] == ["a", "c"] * 2
    assert [item.prompt_id for item in prompts(0) + prompts(1)] == ["row0", "row2"]  # file row numbers kept
    assert "prompts.missing_tasks skip: 2 of 4 prompt row(s)" in capsys.readouterr().err
    # a slot checks only its own rows
    assert len(build_prompts(_agentic_spec(tmp_path, ids, data_slot="0/2"), env).rows) == 2
    with pytest.raises(SamplerSpecError, match="leaves no row"):
        build_prompts(_agentic_spec(tmp_path, ["b", "d"], missing_tasks="skip"), env)
    with pytest.raises(SamplerSpecError, match="not one of"):
        build_prompts(_agentic_spec(tmp_path, ids, missing_tasks="ignore"), env)


def test_the_task_check_applies_to_dispensed_prompts_and_refuses_skip_there(tmp_path):
    from yeto.rl.engine.engine_sampler_entry import SamplerSpecError, build_prompts

    env = _staged(tmp_path, ["a"])
    spec = _agentic_spec(tmp_path, ["a", "b"], dispense={"address": "127.0.0.1:1", "learner_id": 0})
    with pytest.raises(SamplerSpecError, match="1 of 2 prompt row.*: b"):
        build_prompts(spec, env)
    spec["prompts"]["missing_tasks"] = "skip"
    with pytest.raises(SamplerSpecError, match="does not apply with prompts.dispense"):
        build_prompts(spec, env)


def test_agentenv_compose_tasks_without_the_planner_refuse_the_sampler_start(tmp_path, monkeypatch):
    """A compose task on AgentENV is planned on the sampler's host (aenv-compose-plan);
    without the planner every trial fails as infrastructure in seconds and the dispenser
    settles the task exhausted for every sampler, so the start is refused instead."""
    import shutil

    from yeto.rl.engine.engine_sampler_entry import SamplerSpecError, build_prompts

    env = _staged(tmp_path, ["plain", "web"])
    (tmp_path / "tasks" / "web" / "environment").mkdir()
    (tmp_path / "tasks" / "web" / "environment" / "docker-compose.yaml").write_text("services: {}\n")
    spec = _agentic_spec(tmp_path, ["plain", "web"])
    spec["agentic"]["task_defaults"]["provider"] = "agentenv"
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None)
    with pytest.raises(SamplerSpecError, match=r"1 AgentENV compose task\(s\) \(web\).*aenv-compose-plan"):
        build_prompts(spec, env)
    with pytest.raises(SamplerSpecError, match="aenv-compose-plan"):  # the dispenser path checks too
        build_prompts({**spec, "prompts": {**spec["prompts"], "dispense": {"address": "127.0.0.1:1",
                                                                          "learner_id": 0}}}, env)
    # another provider, or only single-image tasks: nothing is refused
    other = tmp_path / "other"
    other.mkdir()
    assert len(build_prompts(_agentic_spec(other, ["plain", "web"]), env).rows) == 2
    single = tmp_path / "single"
    single.mkdir()
    spec_plain = _agentic_spec(single, ["plain"])
    spec_plain["agentic"]["task_defaults"]["provider"] = "agentenv"
    assert len(build_prompts(spec_plain, env).rows) == 1
    from yeto.rl.harness.harbor import agentenv_compose

    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: f"/usr/local/bin/{name}")
    monkeypatch.setattr(agentenv_compose, "planner_version_problem", lambda planner: None)
    assert len(build_prompts(spec, env).rows) == 2


def _fake_planner(directory, help_text: str, *, aenv: str | None = None) -> str:
    """An ``aenv-compose-plan`` that prints ``help_text`` for ``-h`` (and an ``aenv`` beside it)."""
    import os

    directory.mkdir(parents=True, exist_ok=True)
    planner = directory / "aenv-compose-plan"
    planner.write_text(f"#!/bin/sh\ncat >&2 <<'EOT'\n{help_text}\nEOT\nexit 2\n")
    os.chmod(planner, 0o755)
    if aenv is not None:
        cli = directory / "aenv"
        cli.write_text(f"#!/bin/sh\necho '{aenv}'\n")
        os.chmod(cli, 0o755)
    return str(planner)


def test_a_compose_planner_older_than_0_2_6_refuses_the_sampler_start(tmp_path, monkeypatch):
    """0.2.5's planner reads a JSON request on stdin, so every compose trial fails as
    infrastructure: the start is refused, as for a missing planner. The planner has no
    --version; its -h (the 0.2.6 flags) or the aenv CLI beside it decides."""
    import shutil

    from yeto.rl.engine.engine_sampler_entry import SamplerSpecError, build_prompts
    from yeto.rl.harness.harbor.agentenv_compose import planner_version_problem

    env = _staged(tmp_path, ["web"])
    (tmp_path / "tasks" / "web" / "environment").mkdir()
    (tmp_path / "tasks" / "web" / "environment" / "docker-compose.yaml").write_text("services: {}\n")
    spec = _agentic_spec(tmp_path, ["web"])
    spec["agentic"]["task_defaults"]["provider"] = "agentenv"
    new = _fake_planner(tmp_path / "new", "Usage of aenv-compose-plan:\n  -f value\n  -p string\n"
                                          "  -project-directory string")
    old = _fake_planner(tmp_path / "old", "decode planner request: EOF")
    vague = _fake_planner(tmp_path / "vague", "usage: ?")
    vague_new = _fake_planner(tmp_path / "vague-new", "usage: ?", aenv="aenv 0.2.7")
    vague_old = _fake_planner(tmp_path / "vague-old", "usage: ?", aenv="aenv 0.2.5")
    assert planner_version_problem(new) is None and planner_version_problem(vague_new) is None
    assert ">= 0.2.6" in planner_version_problem(old) and "0.2.5 or older" in planner_version_problem(old)
    assert "cannot confirm" in planner_version_problem(vague)
    assert "says 0.2.5" in planner_version_problem(vague_old)
    assert "did not run" in planner_version_problem(str(tmp_path / "missing" / "aenv-compose-plan"))
    for planner, refused in ((new, False), (old, True), (vague, True), (vague_new, False)):
        monkeypatch.setattr(shutil, "which", lambda name, *a, _p=planner, **k: _p)
        if refused:
            with pytest.raises(SamplerSpecError, match=r"1 AgentENV compose task\(s\) \(web\).*>= 0.2.6"):
                build_prompts(spec, env)
        else:
            assert len(build_prompts(spec, env).rows) == 1


def test_a_task_id_that_names_a_path_still_stops_the_start(tmp_path):
    """The check reads task ids as AgentTask does: an id naming a path outside the
    task root is refused, never counted as a missing (skippable) task."""
    from yeto.rl.engine.engine_sampler_entry import build_prompts

    env = _staged(tmp_path, ["a"])
    (tmp_path / "outside").mkdir()
    for mode in ("error", "skip"):
        with pytest.raises(ValueError, match="safe identifier"):
            build_prompts(_agentic_spec(tmp_path, ["a", "../outside"], missing_tasks=mode), env)


# ---------------------------------------------------------------------- nemotron3 template
NEMOTRON3_REPO = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"


@pytest.fixture(scope="module")
def nemotron3():
    from yeto.rl.harness.chat_templates import ChatTemplate

    return ChatTemplate.load("nemotron3", tokenizer_path=require_hf_repo(NEMOTRON3_REPO))


def test_nemotron3_template_aligns_merges_codex_system_messages_and_keeps_history_reasoning(nemotron3):
    from yeto.rl.harness.chat_templates import check_alignment
    from yeto.rl.harness.gateway.proxy import chat_tools
    from test_records_proxy import TOOLS, assistant, call

    tools = chat_tools("responses", {"tools": TOOLS})
    messages = [{"role": "system", "content": "a"}, {"role": "system", "content": "b"},
                {"role": "user", "content": "u"}]
    text = nemotron3.render(messages, tools=tools, add_generation_prompt=True)
    assert text.count("<|im_start|>system") == 1 and text.endswith("<think>\n")
    assert check_alignment(nemotron3, messages, tools=tools).aligned
    history = [*messages, assistant("first thought", calls=[call("c1", "ls")]),
               {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
               {"role": "user", "content": "again"}]
    rendered = nemotron3.render(history, tools=tools, add_generation_prompt=True)
    assert "first thought" in rendered  # truncate_history_thinking=False: the stream stays append-only
    assert check_alignment(nemotron3, history, tools=tools).aligned


def test_nemotron3_codex_loop_records_one_aligned_stream(nemotron3):
    from test_records_proxy import engine_for, run_codex

    engine = engine_for(ScriptedModel(nemotron3, copy.deepcopy(SCRIPT)))
    proxy = RecordsProxy(engine, nemotron3, model="policy", signed_sampling=SIGNED, max_chains=1)
    outputs = run_codex(proxy, "t1")
    assert outputs[-1]["output"][-1]["content"][0]["text"] == "The file says hello."
    records = proxy.records("t1")
    assert records["gateway"]["invalidated"] is None
    assert records["counters"].get("render_drift_turns", 0) == 0
    (sample,) = records["sessions"][0]["samples"]
    assert [t["kind"] for t in sample["turns"]] == ["action"] * 3


def test_chat_renderer_passes_the_template_kwargs():
    from yeto.rl.engine.engine_sampler_entry import chat_renderer

    seen = {}

    class Tok:
        def apply_chat_template(self, messages, **kw):
            seen.update(kw)
            return messages[0]["content"]

    render = chat_renderer("unused", template_kwargs={"thinking_effort": "low"}, tokenizer=Tok())
    assert render("q") == "q"
    assert seen["thinking_effort"] == "low" and seen["add_generation_prompt"] is True
