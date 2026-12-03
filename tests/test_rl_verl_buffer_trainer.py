"""Verl trainer island over the sample buffer (CPU, no verl/Ray).

The trainer actor is a fake reached through the island's ``call``; the buffer,
the release store, the yeto driver, the fully_async rollout port (version map,
policy-age judgement), the feed, the publisher and the merged checkpoint are
the real ones. The end-to-end test runs the real engine sampler island (fake
engine) in a thread against the same store.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from types import SimpleNamespace
import torch
from safetensors.torch import load_file, save_file

from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.adapters.verl import buffer_feed as bf
from yeto.rl.adapters.verl import fully_async_round as far
from yeto.rl.adapters.verl.buffer_ports import (CONSUMED_LOG, RELEASE_LOG, BufferReleasePublisher,
                                                install_buffer_ports, is_base_adapter)
from yeto.rl.adapters.verl.fully_async_translate import VersionMap
from yeto.rl.adapters.verl.merged_release import MergeError, lora_pairs, write_merged_checkpoint
from yeto.rl.engine.algorithm import AlgorithmSpec, CorrectionSpec, ExecutionSpec
from yeto.rl.engine.buffer_payload import GroupWriter
from yeto.rl.engine.engine_sampler import EngineSamplerConfig, PromptItem, build_engine_sampler
from yeto.rl.engine.policy_release import PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_checks import PostLoadChecks
from yeto.rl.engine.sampler_engine import SamplingParams

TOLERANT = AlgorithmSpec(execution=ExecutionSpec(max_policy_staleness=1),
                         correction=CorrectionSpec(method="tis", tis_clip=2.0, tis_clip_low=0.0))
MODULE = "model.layers.0.q_proj"
NAMES = (f"base_model.model.{MODULE}.lora_A.weight", f"base_model.model.{MODULE}.lora_B.weight")
SHAPE = bf.RowShape(prompt_length=6, response_length=8, pad_token_id=0)


def _sample(version, *, prompt=(11, 12), response=(21, 22, 23), reward=1.0, known=True, index=0,
            provenance=None):
    tokens = (list(prompt) if known else []) + list(response)
    return {"index": index, "prompt": "p", "tokens": tokens, "response_length": len(response),
            "rollout_log_probs": [-0.5] * len(response), "reward": reward,
            "metadata": {"weight_version": str(version), "prompt_tokens_known": known,
                         "finish_reason": "stop", "provenance": provenance or {"engine": "fake"}}}


# ---------------------------------------------------------------------- rows
def test_group_rows_pad_like_the_agent_loop():
    rows = bf.group_rows([_sample(3, index=0), _sample(3, response=(31,), reward=0.0, index=1)],
                         uid="buf7", param_versions=[2, 2], shape=SHAPE)
    t, nt = rows["tensors"], rows["non_tensor"]
    assert t["prompts"][0] == [0, 0, 0, 0, 11, 12]
    assert t["responses"][0] == [21, 22, 23, 0, 0, 0, 0, 0]
    assert t["response_mask"][1] == [1, 0, 0, 0, 0, 0, 0, 0]
    assert t["input_ids"][0] == [0, 0, 0, 0, 11, 12, 21, 22, 23, 0, 0, 0, 0, 0]
    assert t["attention_mask"][0] == [0] * 4 + [1] * 5 + [0] * 5
    assert t["position_ids"][0] == [0, 0, 0, 0, 0, 1, 2, 3, 4, 4, 4, 4, 4, 4]
    assert t["rm_scores"][0][:4] == [0.0, 0.0, 1.0, 0.0] and sum(t["rm_scores"][1]) == 0.0
    assert t["rollout_log_probs"][0][:4] == [-0.5, -0.5, -0.5, 0.0]
    assert nt["uid"] == ["buf7", "buf7"] and nt["min_global_steps"] == [2, 2] == nt["max_global_steps"]
    assert nt["provenance"][0] == {"engine": "fake"} and nt["finish_reason"] == ["stop", "stop"]
    assert len(rows["meta_info"]["metrics"]) == 2


def test_group_rows_rebuild_unknown_prompt_ids_with_the_trainer_tokenizer():
    rows = bf.group_rows([_sample(0, known=False)], uid="u", param_versions=[0], shape=SHAPE,
                         tokenize=lambda text: [5, 6, 7])
    assert rows["tensors"]["prompts"][0] == [0, 0, 0, 5, 6, 7]
    with pytest.raises(Exception, match="no tokenizer"):
        bf.group_rows([_sample(0, known=False)], uid="u", param_versions=[0], shape=SHAPE)


def test_group_rows_refuse_samples_wider_than_the_rows():
    with pytest.raises(bf.BufferFeedError, match="exceed"):
        bf.group_rows([_sample(0, prompt=tuple(range(1, 8)))], uid="u", param_versions=[0], shape=SHAPE)
    with pytest.raises(bf.BufferFeedError, match="param versions"):
        bf.group_rows([_sample(0)], uid="u", param_versions=[], shape=SHAPE)


# ---------------------------------------------------------------------- feed
def _buffer(tmp_path):
    return FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)


def test_feed_maps_versions_judges_and_records_each_position_once(tmp_path):
    writer = GroupWriter(_buffer(tmp_path), "s0")
    for key, version in (("a", 0), ("b", 1), ("c", 5)):
        writer.write([_sample(version, index=0), _sample(version, index=1)], group_key=key)
    reader, vmap, added, records = _buffer(tmp_path), VersionMap(), [], []
    vmap.record(0, 0)
    vmap.record(1, 1)
    feed = bf.BufferFeed(reader, vmap=lambda: vmap, shape=SHAPE, add_group=added.append,
                         record=records.append, sleep=lambda s: None)
    collector = far.RoundCollector(vmap, 1, 1, 3)
    for _ in range(3):
        meta = feed.pull()
        keep = collector.offer(far.SampleMeta(**meta))
        feed("yeto_keep_last" if keep else "yeto_drop_last")
    assert len(added) == 2  # kept groups reach the trainer actor at once (recorded at round close)
    feed.close_round(0)
    records.sort(key=lambda r: r["position"])
    assert [r["position"] for r in records] == [0, 1, 2] == feed.pulled_positions
    assert [r["kept"] for r in records] == [True, True, False]  # v5 was never published here
    assert records[2]["param_versions"] == [None, None]
    assert [rows["non_tensor"]["uid"][0] for rows in added] == ["buf0", "buf1"]
    assert collector.discarded[0].unknown
    assert feed.read_cursor() == 3


def test_feed_returns_none_at_the_data_end_and_times_out_without_data(tmp_path):
    buffer = _buffer(tmp_path)
    clock = iter(range(0, 100, 10))
    feed = bf.BufferFeed(buffer, vmap=VersionMap, shape=SHAPE, add_group=print, record=print,
                         wait_s=15, clock=lambda: next(clock), sleep=lambda s: None)
    with pytest.raises(bf.BufferFeedError, match="no buffer group within 15 s"):
        feed.pull()
    buffer.mark_data_end()
    assert bf.BufferFeed(_buffer(tmp_path), vmap=VersionMap, shape=SHAPE, add_group=print,
                         record=print).pull() is None
    with pytest.raises(bf.BufferFeedError, match="without a pulled group"):
        feed.keep()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, "1.0"])
def test_feed_drops_a_group_whose_reward_is_missing_or_not_finite(tmp_path, bad):
    # one NaN reward makes verl's GRPO advantages of the whole group NaN (a NaN loss);
    # a missing reward is a failed reward call, not a zero reward: the group is
    # consumed and recorded, never handed to the trainer actor (as the Miles reader does)
    writer = GroupWriter(_buffer(tmp_path), "s0")
    writer.write([_sample(0, index=0), _sample(0, index=1, reward=bad)], group_key="bad")
    writer.write([_sample(0, index=0), _sample(0, index=1, reward=0.0)], group_key="good")
    vmap, added, records, events = VersionMap(), [], [], []
    vmap.record(0, 0)
    feed = bf.BufferFeed(_buffer(tmp_path), vmap=lambda: vmap, shape=SHAPE, add_group=added.append,
                         record=records.append, sleep=lambda s: None,
                         emit=lambda event, **f: events.append((event, f)))
    meta = feed.pull()
    assert meta["uid"] == "buf1" and meta["rewards"] == (1.0, 0.0)
    feed.keep()
    assert [r["non_tensor"]["uid"][0] for r in added] == ["buf1"]
    assert records[0]["position"] == 0 and records[0]["kept"] is False
    assert records[0]["dropped"] == bf.NONFINITE_REWARD_REASON
    assert feed.dropped == {bf.NONFINITE_REWARD_REASON: 1}
    assert events[0][1]["reason"] == bf.NONFINITE_REWARD_REASON
    assert feed.pulled_positions == [0, 1]


def test_buffer_call_routes_queue_calls_to_the_feed():
    seen = []

    class _Feed:  # The call also commits the cursor record after a train call
        def __call__(self, name, *a):
            seen.append(("feed", name))

        def commit_round(self):
            seen.append(("feed", "commit_round"))

    call = bf.BufferCall(_Feed(), lambda name, *a, **k: seen.append(("actor", name)))
    call("yeto_pull_sample")
    call("yeto_train_step")
    assert seen == [("feed", "yeto_pull_sample"), ("actor", "yeto_train_step"),
                    ("feed", "commit_round")]


# ---------------------------------------------------------------------- merge
def _base(tmp_path, *, dtype=torch.bfloat16):
    base = tmp_path / "base"
    base.mkdir()
    weights = {f"{MODULE}.weight": torch.randn(4, 4).to(dtype), "lm_head.weight": torch.randn(3, 4).to(dtype)}
    save_file(weights, str(base / "model.safetensors"))
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (base / "tokenizer.json").write_text("{}")
    return base, weights


def test_merge_adds_b_times_a_and_keeps_the_layout(tmp_path):
    base, weights = _base(tmp_path, dtype=torch.float32)
    a, b = torch.randn(2, 4), torch.randn(4, 2)
    summary = write_merged_checkpoint(base, {NAMES[0]: a, NAMES[1]: b}, tmp_path / "out")
    out = load_file(str(tmp_path / "out" / "model.safetensors"))
    assert torch.allclose(out[f"{MODULE}.weight"], weights[f"{MODULE}.weight"] + b @ a, atol=1e-6)
    assert torch.equal(out["lm_head.weight"], weights["lm_head.weight"])
    assert summary["merged_modules"] == 1 and summary["max_relative_change"] > 0
    assert (tmp_path / "out" / "config.json").read_text() == (base / "config.json").read_text()
    assert (tmp_path / "out" / "tokenizer.json").is_file()


def test_merge_keeps_the_base_dtype_and_refuses_unknown_or_misshaped_modules(tmp_path):
    base, _ = _base(tmp_path)
    write_merged_checkpoint(base, {NAMES[0]: torch.ones(2, 4), NAMES[1]: torch.ones(4, 2)}, tmp_path / "o1")
    assert load_file(str(tmp_path / "o1" / "model.safetensors"))[f"{MODULE}.weight"].dtype == torch.bfloat16
    other = "base_model.model.model.layers.9.q_proj"
    with pytest.raises(MergeError, match="no weight for 1 LoRA modules"):
        write_merged_checkpoint(base, {f"{other}.lora_A.weight": torch.ones(2, 4),
                                       f"{other}.lora_B.weight": torch.ones(4, 2)}, tmp_path / "o2")
    with pytest.raises(MergeError, match="do not fit"):
        write_merged_checkpoint(base, {NAMES[0]: torch.ones(2, 3), NAMES[1]: torch.ones(4, 2)}, tmp_path / "o3")
    with pytest.raises(MergeError, match="only side"):
        lora_pairs({NAMES[0]: torch.ones(2, 4)})


def test_base_adapter_is_version_zero_with_zero_b():
    zero = {NAMES[0]: torch.ones(2, 4), NAMES[1]: torch.zeros(4, 2)}
    assert is_base_adapter(0, zero)
    assert not is_base_adapter(1, zero)
    assert not is_base_adapter(0, {**zero, NAMES[1]: torch.full((4, 2), 1e-3)})


# ---------------------------------------------------------------------- driver end to end
class FakeBufferActor:
    """Stands in for YetoBufferTrainer: kept rows, a LoRA pair, a param version."""

    def __init__(self):
        self.tensors = {NAMES[0]: torch.full((2, 4), 0.1), NAMES[1]: torch.zeros(4, 2)}
        self.param_version = 0
        self.kept, self.assembled = [], []

    def __call__(self, name, *args, timeout=None):
        return getattr(self, name)(*args)

    def yeto_configure(self, *_):
        return None

    def yeto_add_group(self, rows):
        self.kept.append(rows)
        return len(self.kept)

    def yeto_remove_group(self, uid):
        self.kept = [r for r in self.kept if r["non_tensor"]["uid"][0] != uid]
        return len(self.kept)

    def yeto_assemble(self):
        self.assembled.append([r["non_tensor"]["uid"][0] for r in self.kept])
        n, self.kept = len(self.kept), []
        return {"samples": n, "queue_size": None}

    def yeto_train_step(self):
        self.tensors[NAMES[1]] += 0.01
        self.param_version += 1
        return {"metrics": {"actor/grad_norm": 0.5, "actor/pg_loss": 0.1, "actor/lr": 1e-5},
                "criteria": {}, "param_version": self.param_version}

    def yeto_param_version(self):
        return self.param_version

    def yeto_export_lora(self):
        return {k: v.clone() for k, v in self.tensors.items()}, {"count": 2}

    def yeto_export_digest(self, kwargs):
        from yeto.rl.adapters.verl.ports_impl import digest_lora_tensors

        self.digest_exports = getattr(self, "digest_exports", 0) + 1
        return digest_lora_tensors(dict(self.tensors), **kwargs)

    def yeto_call_workers(self, fn, tensors, reset):
        for k in self.tensors:
            self.tensors[k] = tensors[k].clone().float()
        return [{"applied": len(tensors)}]


def _trainer(tmp_path, store_dir, actor, *, rounds, required, base, buffer=None, limit=1,
             releases=None, resume_versions=False, no_release=False, release_only=None, wait_s=30, **ports):
    from yeto.rl.adapters.verl.entry import verl_capabilities
    from yeto.rl.adapters.verl.fully_async_ports import FullyAsyncIsland, FullyAsyncTrainerGroup
    from yeto.rl.adapters.verl.ports_impl import VerlPolicyState
    from yeto.rl.core import CanonicalTensorSpec, canonical_layout_hash
    from yeto.rl.engine.bridges import LocalOnlySync
    from yeto.rl.engine.driver import EventTape, IslandDriver

    specs = (CanonicalTensorSpec(NAMES[0], (2, 4), "float32", 8), CanonicalTensorSpec(NAMES[1], (4, 2), "float32", 8))
    island = FullyAsyncIsland(actor, learner_id=0, limit=limit, required=required,
                              out_dir=str(tmp_path / "out"),
                              readback_dir=str(tmp_path / "rb"), base_model_revision="a" * 40,
                              lora_config_hash="b" * 64, layout_hash=canonical_layout_hash(specs),
                              expected_specs=specs)
    tape = EventTape(tmp_path / "tape.jsonl", 0)
    island.emit = lambda event, **f: tape.append({"event": event, **f})
    store = CheckpointStore(store_dir)
    if buffer is None:  # not ``or``: an empty FileSampleBuffer is falsy (len 0)
        buffer = FileSampleBuffer(store, batch_size=1, create_index=False)
    rollout, publisher, placement = install_buffer_ports(
        island, buffer=buffer,
        releases=releases or PolicyReleaseStore(store), shape=bf.RowShape(64, 16, 0), base_dir=base,
        tokenize=lambda text: [7, 8], poll_s=0.01, wait_s=wait_s, resume_versions=resume_versions,
        no_release=no_release, release_only=release_only, **ports)
    profile = far.execution_profile_for(TOLERANT, 1, groups_per_round=required, samples_per_group=2, sync="none")
    driver = IslandDriver(
        learner_id=0, rollout=rollout, trainer=FullyAsyncTrainerGroup(island), policy_state=VerlPolicyState(island),
        publisher=publisher, placement=placement,
        capabilities=verl_capabilities("sha256:" + "0" * 64, fully_async_limit=1),
        algorithm=TOLERANT, sync=LocalOnlySync(rounds), events=tape, profile=profile)
    publisher.bind(driver)  # as trainer.run_fully_async_island does for a buffer trainer
    # ``rounds``: the rounds this launch runs past the version account it continues
    # (--total-steps counts the run's rounds, LocalOnlySync._end)
    driver.sync.num_rollout += driver.sync.resumed_at
    driver.round_phases = True  # as trainer.run_fully_async_island does
    return driver, island, publisher


def _lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def test_sampler_island_and_verl_buffer_trainer_run_three_rounds(tmp_path):
    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    base, weights = _base(tmp_path, dtype=torch.float32)
    sampler_events, done = [], threading.Event()
    engine = FakeEngine(max_model_len=64)
    config = EngineSamplerConfig(sampler_id="island0", num_rollouts=40, max_backlog_groups=2,
                                 sampling=SamplingParams(max_tokens=6, n=2), max_prompt_tokens=32, poll_s=0.01)
    sampler = build_engine_sampler(
        config, engine=engine, releases=PolicyReleaseStore(store), buffer=FileSampleBuffer(store, batch_size=1),
        emit=lambda n, **f: sampler_events.append((n, f)),
        prompts=lambda r: [PromptItem(f"p{r}", f"prompt {r}", label="x")], reward=lambda item, c: float(len(c.token_ids) % 2),
        checks=PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(), probe_pairs=(("Q", " 7"),)),
        should_stop=done.is_set,
        sleep=lambda s: time.sleep(0.005))
    thread = threading.Thread(target=sampler.run, daemon=True)
    thread.start()
    actor = FakeBufferActor()
    driver, island, publisher = _trainer(tmp_path, store_dir, actor, rounds=3, required=2, base=base)
    try:
        state = driver.run()
    finally:
        done.set()
        thread.join(timeout=10)
    assert driver.rounds_completed == 3 and state.policy_version == 3
    assert island.vmap.to_dict() == {"0": 0, "1": 1, "2": 2, "3": 3}
    # no group consumed twice; trained groups are those handed to the actor
    consumed = _lines(tmp_path / "out" / CONSUMED_LOG.format(learner=0))
    positions = [r["position"] for r in consumed]
    assert positions == sorted(set(positions)) == list(range(len(positions)))
    kept = [r for r in consumed if r["kept"]]
    assert len(kept) == 6 and [len(a) for a in actor.assembled] == [2, 2, 2]
    assert sorted(u for a in actor.assembled for u in a) == sorted(f"buf{r['position']}" for r in kept)
    # versions: v0 (the base) is not released; v1..v3 are, in order
    releases = _lines(tmp_path / "out" / RELEASE_LOG.format(learner=0))
    assert [(r["policy_version"], r["released"]) for r in releases] == [(0, False), (1, True), (2, True), (3, True)]
    assert [r["seq"] for r in releases if r["released"]] == [1, 2, 3]
    latest = PolicyReleaseStore(store).latest()
    assert (latest.version, latest.weights, latest.buffer_selected) == (3, "full", releases[-1]["buffer_selected"])
    merged = load_file(str(store_dir / "policy-releases" / latest.path / "model.safetensors"))
    a, b = actor.tensors[NAMES[0]], actor.tensors[NAMES[1]]
    assert torch.allclose(merged[f"{MODULE}.weight"], weights[f"{MODULE}.weight"] + b @ a, atol=1e-6)
    # the sampler loaded the releases in order, and the trained groups respect the age limit
    loaded = [f["policy_version"] for n, f in sampler_events if n == "rl_sampler_policy_loaded"]
    assert loaded == sorted(set(loaded)) and set(loaded) <= {1, 2, 3}
    events = _lines(tmp_path / "tape.jsonl")
    carry = [e for e in events if e["event"] == "rl_rollout_carry_over"]
    assert [e["rollout_id"] for e in carry] == [0, 1, 2]
    rounds = [e for e in events if e["event"] == "rl_verl_fa_round"]
    assert sum(e["kept"] for e in rounds) == 6
    assert sum(e["pulled"] for e in rounds) == len(consumed)


def _released(releases, version):
    """One release of an earlier process of the island, with a hash-shaped policy hash."""
    releases.release(version, f"{version:064d}", lambda d: (d / "w.bin").write_text(str(version)))


def test_a_relaunched_buffer_trainer_trains_the_groups_of_the_releases_it_finds(tmp_path):
    """The version account continues above the store's releases.

    An earlier process released v1, v2 and v3; the samplers then wrote groups with
    v1, v2 and v3. This process must start at v3, train the groups inside the
    policy-age window (v3 and v2), discard v1 as over-age (not as unknown), and
    release v4 -- never v3 again."""
    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    releases = PolicyReleaseStore(store, keep=4)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    for version in (1, 2, 3):
        _released(releases, version)
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    for i, version in enumerate((1, 2, 3)):  # oldest first: all three are judged this round
        writer.write([_sample(version, index=0), _sample(version, index=1)], group_key=f"g{i}")
    actor = FakeBufferActor()
    driver, island, _publisher = _trainer(tmp_path, store_dir, actor, rounds=1, required=2, base=base,
                                          buffer=FileSampleBuffer(store, batch_size=1, create_index=False),
                                          releases=releases, resume_versions=True)
    state = driver.run()

    assert driver.rounds_completed == 1 and state.policy_version == 4  # one round from v3
    events = {e["event"]: e for e in _lines(tmp_path / "tape.jsonl")}
    assert {k: events["rl_buffer_resume_versions"][k] for k in
            ("base_version", "start_version", "known_versions", "restored_versions")} == {
        "base_version": 3, "start_version": 3, "known_versions": [1, 2, 3], "restored_versions": [2]}
    # the driver restored the publication of v2 (v3 is published again by this process)
    assert events["rl_published_policies_restored"]["versions"] == [2]
    # the first publication is v3, which the store already holds: nothing is released
    assert events["rl_policy_release_skipped"]["reason"] == "resumed_base_version"
    consumed = _lines(tmp_path / "out" / CONSUMED_LOG.format(learner=0))
    assert [(r["position"], r["behavior_versions"], r["param_versions"], r["kept"]) for r in consumed] == [
        (0, [1, 1], [1, 1], False),   # age 2 > max_policy_age 1
        (1, [2, 2], [2, 2], True),    # age 1
        (2, [3, 3], [3, 3], True)]    # age 0
    rounds = [e for e in _lines(tmp_path / "tape.jsonl") if e["event"] == "rl_verl_fa_round"]
    assert [(e["rollout_id"], e["kept"], e["discarded"]) for e in rounds] == [(3, 2, 1)]
    carry = [e for e in _lines(tmp_path / "tape.jsonl") if e["event"] == "rl_rollout_carry_over"]
    assert carry[0]["over_age_discarded_groups"] == 1 and carry[0]["unknown_version_discarded_groups"] == 0
    assert carry[0]["discard_reasons"] == ["policy age 2 exceeds max_policy_age=1"]
    # the group of v2 kept the label of the release that generated it, and the driver took it
    policies = [e for e in _lines(tmp_path / "tape.jsonl") if e["event"] == "rl_group_policies"][0]
    assert sorted(g[1] for g in policies["groups"]) == [f"yeto:2:{2:064d}",
                                                        f"yeto:3:{island.hashes[3]}"]
    # the round's release is v4: the version numbers of the store stay distinct
    release_log = _lines(tmp_path / "out" / RELEASE_LOG.format(learner=0))
    assert [(r["policy_version"], r["released"]) for r in release_log] == [(3, False), (4, True)]
    assert releases.latest().version == 4
    assert island.vmap.to_dict() == {"0": 3, "1": 4}  # verl's param versions still start at 0
    assert island.consume_map.to_dict() == {"1": 1, "2": 2, "3": 3, "4": 4}


def _stale_backlog(tmp_path, *, stale, fresh):
    """A relaunched buffer trainer (releases v1..v3 in the store) whose buffer holds
    ``stale`` groups of v1 (age 2 > max_policy_age 1) and then ``fresh`` groups of v3."""
    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    releases = PolicyReleaseStore(store, keep=4)
    for version in (1, 2, 3):
        _released(releases, version)
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    for i in range(stale + fresh):
        version = 1 if i < stale else 3
        writer.write([_sample(version, index=0), _sample(version, index=1)], group_key=f"g{i}")
    return store_dir, store, releases


def test_a_round_drops_every_over_age_group_and_waits_for_newer_ones(tmp_path):
    """More over-age groups than verl's old 8 x required pull cap (16 here): they are
    dropped and counted (the round's trainer.policy_age record, as on a Miles trainer)
    and the round fills from the newer groups behind them, instead of raising
    ("only 0/2 within the policy-age limit", exit 1, taken for an infrastructure fault)."""
    store_dir, store, releases = _stale_backlog(tmp_path, stale=40, fresh=2)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    driver, _island, _publisher = _trainer(tmp_path, store_dir, FakeBufferActor(), rounds=1, required=2,
                                           base=base, releases=releases, resume_versions=True,
                                           buffer=FileSampleBuffer(store, batch_size=1, create_index=False))
    driver.run()
    assert driver.rounds_completed == 1
    tape = _lines(tmp_path / "tape.jsonl")
    [round_event] = [e for e in tape if e["event"] == "rl_verl_fa_round"]
    assert (round_event["pulled"], round_event["kept"], round_event["discarded"]) == (42, 2, 40)
    [age] = [e for e in tape if e.get("breaker") == "trainer.policy_age" or e.get("name") == "trainer.policy_age"]
    assert age["count"] == 40


def test_only_a_wait_with_no_group_stops_the_island_as_trainer_sample_wait(tmp_path):
    """Over-age groups only, then nothing: the island stops by trainer.sample_wait (the
    deterministic stop, exit 11 in a fleet), not by a RuntimeError of the pull cap."""
    from yeto.launch.island_lifecycle import island_stop_line
    from yeto.rl.adapters.verl.buffer_feed import BufferFeedError

    store_dir, store, releases = _stale_backlog(tmp_path, stale=40, fresh=0)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    driver, _island, _publisher = _trainer(tmp_path, store_dir, FakeBufferActor(), rounds=1, required=2,
                                           base=base, releases=releases, resume_versions=True, wait_s=0.3,
                                           buffer=FileSampleBuffer(store, batch_size=1, create_index=False))
    with pytest.raises(BufferFeedError) as raised:
        driver.run()
    assert getattr(raised.value, "yeto_breaker", None) == "trainer.sample_wait"
    assert island_stop_line(raised.value) is not None  # the whitelist: a deterministic stop


class _Ticks:
    """A clock one second further at every read; a feed that never stops runs out of it."""

    def __init__(self, limit=20000):
        self.now, self.limit = 0.0, limit

    def __call__(self):
        self.now += 1.0
        assert self.now < self.limit, "the island never stopped"
        return self.now


@pytest.mark.parametrize("version", [1, 9], ids=["over_age", "never_published"])
def test_groups_that_keep_coming_and_are_never_trainable_stop_the_island_by_sample_wait(tmp_path, capsys,
                                                                                         version):
    """The samplers keep writing groups this trainer drops (over the policy-age limit, or of
    a version it never published: a migrated fleet trainer whose pools load a release above
    its account). Every pull used to start the wait again, so the island waited for good
    (rollout 0 for 24 min, no round, no stop). The wait for a trainable group now runs from
    the first pull of the round and the island stops by trainer.sample_wait within it
    (the deterministic stop, exit 11 in a fleet)."""
    from yeto.launch.island_lifecycle import island_stop_line
    from yeto.rl.adapters.verl.buffer_feed import BufferFeedError

    store_dir, store, releases = _stale_backlog(tmp_path, stale=3, fresh=0)
    pool = GroupWriter(FileSampleBuffer(store, batch_size=1), "pool")
    written = []

    def pool_writes_while_the_trainer_waits(_seconds):
        written.append(len(written))
        pool.write([_sample(version, index=0), _sample(version, index=1)], group_key=f"late{len(written)}")

    clock = _Ticks()
    base, _weights = _base(tmp_path, dtype=torch.float32)
    driver, _island, _publisher = _trainer(tmp_path, store_dir, FakeBufferActor(), rounds=1, required=2,
                                           base=base, releases=releases, resume_versions=True, wait_s=30,
                                           buffer=FileSampleBuffer(store, batch_size=1, create_index=False),
                                           clock=clock, sleep=pool_writes_while_the_trainer_waits)
    with pytest.raises(BufferFeedError, match="no trainable buffer group within 30 s") as raised:
        driver.run()
    assert getattr(raised.value, "yeto_breaker", None) == "trainer.sample_wait"
    assert island_stop_line(raised.value) is not None  # the whitelist: a deterministic stop
    assert len(written) > 3  # groups kept coming while the round waited
    events = [json.loads(line.split(" ", 1)[1]) for line in capsys.readouterr().out.splitlines()
              if line.startswith("YETO_RL_EVENT ")]
    [trip] = [e for e in events if e.get("event") == "rl_breaker" and e.get("name") == "trainer.sample_wait"
              and e.get("state") == "trip"]
    assert (trip["action"], trip["limit"]) == ("stop", 30.0)
    assert 30 < trip["value"] <= 40  # within the wait (and a few clock reads)


def test_the_wait_for_a_trainable_group_starts_at_the_first_pull_after_a_kept_one(tmp_path):
    """The time a round trains is not counted, a kept group starts the wait again, and a
    dropped one does not."""
    writer = GroupWriter(_buffer(tmp_path), "s0")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="kept")
    now = [0.0]
    vmap = VersionMap()
    vmap.record(0, 0)
    feed = bf.BufferFeed(_buffer(tmp_path), vmap=lambda: vmap, shape=SHAPE, add_group=print, record=print,
                         wait_s=100, clock=lambda: now[0], sleep=lambda s: None, emit=lambda *a, **f: None)
    feed.pull()
    feed.keep()
    now[0] += 10_000  # the round trains
    for i in range(3):
        writer.write([_sample(7, index=0), _sample(7, index=1)], group_key=f"unknown{i}")
    feed.pull()  # the wait starts here
    now[0] += 60
    feed.drop()
    feed.pull()
    now[0] += 60  # 120 s since the first pull after the kept group, with groups all along
    with pytest.raises(bf.BufferFeedError, match="the 2 groups pulled since were all dropped") as raised:
        feed.drop()
    assert raised.value.yeto_breaker == "trainer.sample_wait"


def test_groups_the_feed_itself_drops_stop_the_island_by_sample_wait_while_more_wait(tmp_path):
    """A run of groups the feed drops before any round judges them (here: wider than the
    rows) trips trainer.sample_wait at the drop that passes ``wait_s``, with groups still
    in the buffer -- not only once the buffer runs dry."""
    writer = GroupWriter(_buffer(tmp_path), "s0")
    wide = tuple(range(1, SHAPE.prompt_length + 2))
    for i in range(20):
        writer.write([_sample(0, prompt=wide, index=0), _sample(0, prompt=wide, index=1)], group_key=f"w{i}")
    now, events = [0.0], []

    def clock():
        now[0] += 10.0
        return now[0]

    vmap = VersionMap()
    vmap.record(0, 0)
    reader = _buffer(tmp_path)
    feed = bf.BufferFeed(reader, vmap=lambda: vmap, shape=SHAPE, add_group=print, record=print, wait_s=50,
                         clock=clock, sleep=lambda s: None, emit=lambda event, **f: events.append((event, f)))
    with pytest.raises(bf.BufferFeedError, match="were all dropped") as raised:
        feed.pull()
    assert raised.value.yeto_breaker == "trainer.sample_wait"
    assert feed.dropped[bf.OVER_LENGTH_REASON] < 20 and reader.read_cursor < 20  # groups were left
    [trip] = [f for event, f in events if event == "rl_breaker" and f.get("state") == "trip"]
    assert trip["name"] == "trainer.sample_wait" and 50 < trip["value"] <= 70


def test_after_dropped_groups_an_empty_buffer_waits_from_the_first_pull_not_kept(tmp_path):
    """Groups dropped, then nothing: the wait runs from the first pull after the last kept
    group (t=0), not from the pull that found the buffer empty (t=50)."""
    writer = GroupWriter(_buffer(tmp_path), "s0")
    writer.write([_sample(7, index=0), _sample(7, index=1)], group_key="never-published")
    now, events = [0.0], []

    def sleep(seconds):
        now[0] += 10.0

    vmap = VersionMap()
    vmap.record(0, 0)
    feed = bf.BufferFeed(_buffer(tmp_path), vmap=lambda: vmap, shape=SHAPE, add_group=print, record=print,
                         wait_s=100, clock=lambda: now[0], sleep=sleep,
                         emit=lambda event, **f: events.append((event, f)))
    assert feed.pull()["min_steps"] == (None, None)
    feed.drop()  # the round's collector: a version this trainer never published
    now[0] = 50.0
    with pytest.raises(bf.BufferFeedError, match="the 1 groups pulled since were all dropped"):
        feed.pull()
    [trip] = [f for event, f in events if event == "rl_breaker" and f.get("state") == "trip"]
    # stopped at t=110 (100 s after the first pull not kept), after 110 s without a trainable group
    assert now[0] == 110.0 and trip["name"] == "trainer.sample_wait" and trip["value"] == 110.0


def test_a_pause_for_an_unreadable_lease_is_not_a_wait_for_groups(tmp_path):
    """As on the core reader: while the incarnation gate cannot read a lease the group is
    neither trained nor dropped, and that pause does not count toward trainer.sample_wait."""
    from yeto.rl.engine.incarnation_lease import LeaseUnknown

    writer = GroupWriter(_buffer(tmp_path), "s0")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="fenced")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="trainable")
    now, unread = [0.0], [3]

    class Gate:
        def verdict(self, entry, position):
            if unread[0]:
                unread[0] -= 1
                raise LeaseUnknown("lease unreadable")
            return "superseded incarnation" if position == 0 else None

    def sleep(seconds):
        now[0] += 100  # 300 s of lease outage, past wait_s

    vmap = VersionMap()
    vmap.record(0, 0)
    feed = bf.BufferFeed(_buffer(tmp_path), vmap=lambda: vmap, shape=SHAPE, add_group=print, record=print,
                         wait_s=60, clock=lambda: now[0], sleep=sleep, emit=lambda *a, **f: None,
                         incarnation_gate=Gate())
    assert feed.pull()["uid"] == "buf1" and feed.lease_waits == 3
    assert feed.dropped == {bf.STALE_REASON: 1}


def test_a_buffer_trainer_whose_store_holds_no_release_counts_from_zero(tmp_path):
    """A run that starts here is unchanged (the account begins at v0)."""
    from yeto.rl.engine.merged_release import resumed_releases

    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    releases = PolicyReleaseStore(store)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    assert resumed_releases(releases, 1) is None
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="g0")
    actor = FakeBufferActor()
    driver, island, _publisher = _trainer(tmp_path, store_dir, actor, rounds=1, required=1, base=base,
                                          buffer=FileSampleBuffer(store, batch_size=1, create_index=False),
                                          releases=releases, resume_versions=True)
    state = driver.run()
    assert state.policy_version == 1 and driver.rounds_completed == 1
    events = [e["event"] for e in _lines(tmp_path / "tape.jsonl")]
    assert "rl_buffer_resume_versions" not in events and "rl_published_policies_restored" not in events
    # v0 is the base (nothing released), v1 is released, as without a store history
    assert [(r["policy_version"], r["released"]) for r in
            _lines(tmp_path / "out" / RELEASE_LOG.format(learner=0))] == [(0, False), (1, True)]
    assert island.consume_map.to_dict() == {"0": 0, "1": 1}


def test_a_synced_buffer_trainer_refuses_a_resumed_version_account(tmp_path):
    from yeto.rl.adapters.verl.fully_async_ports import FullyAsyncIsland
    from yeto.rl.engine.merged_release import BufferLane, lane_cursor_log

    store = CheckpointStore(tmp_path / "store")
    island = FullyAsyncIsland(FakeBufferActor(), learner_id=0, limit=1, required=1,
                              out_dir=str(tmp_path / "out"), readback_dir=str(tmp_path / "rb"))
    buffer = FileSampleBuffer(store, batch_size=1, lane=BufferLane(0, 2))
    with pytest.raises(ValueError, match="come from the syncer"):
        install_buffer_ports(island, buffer=buffer, releases=PolicyReleaseStore(store), shape=SHAPE,
                             base_dir=tmp_path, cursor_log=lane_cursor_log(buffer), resume_versions=True)


def test_publisher_releases_the_base_when_its_adapter_is_not_zero(tmp_path):
    from yeto.rl.adapters.verl.fully_async_ports import FullyAsyncIsland

    actor = FakeBufferActor()
    actor.tensors[NAMES[1]] += 1.0
    island = FullyAsyncIsland(actor, learner_id=0, limit=1, required=1, out_dir=str(tmp_path / "out"),
                              readback_dir=str(tmp_path / "rb"))
    store = CheckpointStore(tmp_path / "store")
    feed = bf.BufferFeed(FileSampleBuffer(store, batch_size=1), vmap=lambda: island.vmap, shape=SHAPE,
                         add_group=print, record=print)

    class State:
        policy_version = 0

        @staticmethod
        def policy_tensor_hash():
            return "0" * 64

        @staticmethod
        def to_lora():
            return type("L", (), {"tensors": actor.tensors})

    calls = []
    publisher = BufferReleasePublisher(island, PolicyReleaseStore(store), feed, base_dir=tmp_path,
                                       merge=lambda base, tensors, d: calls.append(d) or {"merged_modules": 1})
    result = publisher.publish(State())
    assert len(calls) == 1 and island.published == (0, "0" * 64)
    assert result.manifest.target_policy_version == 0 and island.vmap.to_dict() == {"0": 0}


# ---------------------------------------------------------------------- island entry
def _entry_args(*extra):
    from yeto.rl.adapters.verl.island_entry import parse_args

    return parse_args(["--model", "m", "--model-revision", "r", "--data", "d", "--learner-id", "0",
                       "--reward-function", "gsm8k_reward:score", "--global-rounds", "3",
                       "--groups-per-round", "2", "--samples-per-group", "2",
                       "--rollout-max-response-len", "64", "--event-tape", "t", "--inner-lr", "1e-5",
                       "--seq-len", "512", "--seed", "1", *extra])[0]


def test_island_entry_plans_a_buffer_trainer_and_refuses_other_roles():
    from yeto.rl.adapters.verl.island_entry import sample_buffer_section

    assert sample_buffer_section(_entry_args()) is None
    section = sample_buffer_section(_entry_args("--rl-sample-role", "trainer", "--rl-resume-store", "/s",
                                                "--rl-single-island-no-sync",
                                                "--rl-max-policy-age", "1", "--rl-sample-wait-s", "60"))
    assert section == {"store": "/s", "wait_s": 60.0, "lane": None,
                       "release_delta_full_every": 0}  # Staged bf16 deltas, off here
    # A sampler island runs the engine sampler (no buffer section); other roles stop
    assert sample_buffer_section(_entry_args("--rl-sample-role", "sampler", "--rl-resume-store", "/s")) is None
    with pytest.raises(SystemExit, match="engine sampler"):
        sample_buffer_section(_entry_args("--rl-sample-role", "convertible", "--rl-resume-store", "/s"))
    with pytest.raises(SystemExit, match="max-policy-age"):
        sample_buffer_section(_entry_args("--rl-sample-role", "trainer", "--rl-resume-store", "/s"))


def test_island_entry_plans_a_synced_trainer_lane_and_refuses_partial_flags():
    from yeto.rl.adapters.verl.island_entry import sample_buffer_section

    synced = ("--rl-sample-role", "trainer", "--syncer", "h:1", "--rl-max-policy-age", "2")
    section = sample_buffer_section(_entry_args(*synced, "--rl-sample-store", "/s", "--rl-sample-lanes", "2"))
    assert section == {"store": "/s", "wait_s": None, "lane": "0/2",
                       "release_delta_full_every": 0}
    for extra, message in ((("--rl-sample-store", "/s"), "needs --rl-sample-store and --rl-sample-lanes"),
                           (("--rl-sample-store", "/s", "--rl-sample-lanes", "2", "--rl-resume-store", "/s"),
                            "not --rl-resume-store")):
        with pytest.raises(SystemExit, match=message):
            sample_buffer_section(_entry_args(*synced, *extra))
    with pytest.raises(SystemExit, match="need --rl-sample-role trainer with a syncer"):
        sample_buffer_section(_entry_args("--rl-sample-role", "trainer", "--rl-single-island-no-sync",
                                          "--rl-max-policy-age", "1", "--rl-resume-store", "/s",
                                          "--rl-sample-lanes", "2"))


# ---------------------------------------------------------------------- synced trainers
class _State:
    """A published policy state: local version, hash, the LoRA tensors."""

    def __init__(self, version, tensors, label):
        import hashlib

        self.policy_version, self._tensors = version, tensors
        self.label, self._digest = label, hashlib.sha256(label.encode()).hexdigest()

    def policy_tensor_hash(self):
        return self._digest

    def to_lora(self):
        return type("L", (), {"tensors": self._tensors})


def _synced_publisher(tmp_path, store, lane, events):
    from yeto.rl.adapters.verl.fully_async_ports import FullyAsyncIsland
    from yeto.rl.engine.merged_release import BufferLane, lane_cursor_log

    actor = FakeBufferActor()
    island = FullyAsyncIsland(actor, learner_id=lane, limit=2, required=1,
                              out_dir=str(tmp_path / f"out{lane}"), readback_dir=str(tmp_path / "rb"))
    (tmp_path / f"out{lane}").mkdir(exist_ok=True)
    island.emit = lambda event, **f: events.append((event, f))
    buffer = FileSampleBuffer(store, batch_size=1, lane=BufferLane(lane, 2))
    _, publisher, _ = install_buffer_ports(
        island, buffer=buffer, releases=PolicyReleaseStore(store), shape=SHAPE, base_dir=tmp_path,
        cursor_log=lane_cursor_log(buffer))
    def merge(base, tensors, directory):
        (directory / "model.safetensors").write_bytes(b"w")
        return {}

    publisher.merge = merge
    driver = type("D", (), {"outer_version": None})()
    publisher.bind(driver)
    return actor, island, publisher, driver


def test_only_the_publisher_releases_each_new_merged_version_once(tmp_path):
    store = CheckpointStore(tmp_path / "store")
    nonzero = {NAMES[0]: torch.ones(2, 4), NAMES[1]: torch.ones(4, 2)}
    zero = {NAMES[0]: torch.ones(2, 4), NAMES[1]: torch.zeros(4, 2)}
    events = {0: [], 1: []}
    islands = {m: _synced_publisher(tmp_path, store, m, events[m]) for m in (0, 1)}
    # (local version, outer version of the applied base): base, a local round without a
    # merge, merges 1 and 2, then merge 4 (merge 3 missed: a gap)
    steps = [(0, 0, zero), (1, 0, nonzero), (2, 1, nonzero), (3, 2, nonzero), (4, 4, nonzero)]
    for local, outer, tensors in steps:
        for m, (actor, island, publisher, driver) in islands.items():
            actor.param_version = local
            driver.outer_version = outer
            publisher.publish(_State(local, tensors, f"h{outer}-{local}"))
    released = [f for e, f in events[0] if e == "rl_policy_released"]
    assert [(f["policy_version"], f["local_version"]) for f in released] == [(1, 2), (2, 3), (4, 4)]
    assert all(f["origin"] == {"kind": "merged", "learner_id": 0, "num_learners": 2,
                               "local_version": f["local_version"]} for f in released)
    assert [f for e, f in events[0] if e == "rl_policy_release_gap"] == [{"previous_version": 2, "policy_version": 4}]
    assert not [e for e, _ in events[1] if e == "rl_policy_released"]
    assert ("rl_policy_release_role", {"learner_id": 1, "num_learners": 2, "publisher": False}) in events[1]
    latest = PolicyReleaseStore(store).latest()
    assert (latest.seq, latest.version, latest.policy_hash) == (3, 4, _State(4, {}, "h4-4").policy_tensor_hash())
    # both islands pair each merged version with the first local version that applied it
    for _, island, publisher, _ in islands.values():
        assert publisher.feed.merged.to_dict() == {"0": 0, "1": 2, "2": 3, "4": 4}


def test_a_synced_feed_reads_its_lane_translates_merged_versions_and_logs_each_round(tmp_path):
    store = CheckpointStore(tmp_path / "store")
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    for i, version in enumerate((0, 0, 1, 1, 3, 3)):  # merged behavior versions
        writer.write([_sample(version, index=0)], group_key=f"g{i}")
    events = []
    actor, island, publisher, driver = _synced_publisher(tmp_path, store, 1, events)
    for local, outer in ((0, 0), (1, 1), (2, 1)):  # merge 1 applied at local 1; local 2 trains on
        actor.param_version = local
        driver.outer_version = outer
        publisher.publish(_State(local, {NAMES[1]: torch.zeros(4, 2)}, f"h{local}"))
    feed = publisher.feed
    pulled = []
    for _ in range(3):
        meta = feed.pull()
        pulled.append((meta["uid"], meta["min_steps"]))
        feed.keep() if None not in meta["min_steps"] else feed.drop()
    # lane 1 of 2: positions 1, 3, 5; merged v0 -> local 0, v1 -> local 1, v3 never applied here
    assert pulled == [("buf1", (0,)), ("buf3", (1,)), ("buf5", (None,))]
    island.call("yeto_assemble")  # collection ended: the cursor record is only pending
    lane_file = tmp_path / "store" / "sample-buffer" / "lanes" / "1-of-2.jsonl"
    assert not lane_file.exists()  # nothing recorded yet: the round has not trained
    # The record is written once the round has trained, so an island that
    # stopped between the two reads these groups again (tests/test_rl_buffer_feed_cursor.py
    # covers that, and BufferCall commits after the train call returns)
    feed.commit_round()
    assert _lines(lane_file) == [{"rollout_id": 2, "positions": [1, 3], "cursor": 6}]
    # a restarted island continues after the recorded cursor
    again = _synced_publisher(tmp_path, store, 1, [])[2].feed
    assert again.buffer.read_cursor == 6


def test_two_shard_samplers_drain_their_backlog_through_the_verl_release(tmp_path):
    """Root cause of a stuck shard backlog: the verl trainer released without the per-shard
    read positions, so a shard sampler never saw its backlog drain (stuck at the cap).
    Two shard samplers with a 2-group cap now feed three rounds of 2 groups."""
    from yeto.rl.engine.engine_sampler_entry import build_stores
    from yeto.rl.engine.sample_buffer import open_trainer_buffer

    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    done, threads, events = threading.Event(), [], []
    for sid in ("island0", "island1"):
        releases, buffer = build_stores({"store": str(store_dir), "sampler_id": sid,
                                         "buffer_shards": ["island0", "island1"]})
        config = EngineSamplerConfig(sampler_id=sid, num_rollouts=40, max_backlog_groups=2,
                                     sampling=SamplingParams(max_tokens=6, n=2), max_prompt_tokens=32, poll_s=0.01)
        sampler = build_engine_sampler(
            config, engine=FakeEngine(max_model_len=64), releases=releases, buffer=buffer,
            emit=lambda n, _sid=sid, **f: events.append((_sid, n, f)),
            prompts=lambda r, _sid=sid: [PromptItem(f"{_sid}-p{r}", f"prompt {r}", label="x")],
            reward=lambda item, c: float(len(c.token_ids) % 2),
            checks=PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(), probe_pairs=(("Q", " 7"),)),
            should_stop=done.is_set, sleep=lambda s: time.sleep(0.005))
        def run(_sampler=sampler, _sid=sid):
            try:
                _sampler.run()
            except BaseException as error:  # noqa: BLE001 - surfaced by the assert below
                events.append((_sid, "crashed", {"error": repr(error)}))
                raise

        threads.append(threading.Thread(target=run, daemon=True))
        threads[-1].start()
    trainer_buffer = open_trainer_buffer(store, batch_size=1, create_index=False, shards=["island0", "island1"])
    driver, _island, _publisher = _trainer(tmp_path, store_dir, FakeBufferActor(), rounds=3, required=2,
                                           base=base, buffer=trainer_buffer)
    try:
        driver.run()
    except Exception:
        listing = sorted(str(p.relative_to(store_dir)) for p in (store_dir / "sample-buffer").rglob("*.jsonl"))
        raise AssertionError(f"buffer {len(trainer_buffer)} shards {trainer_buffer.index.shard_names()} "
                             f"files {listing}; "
                             f"sampler events: {[(sid, n) for sid, n, _f in events][-20:]}; "
                             f"crashes: {[f for _sid, n, f in events if n == 'crashed']}")
    finally:
        done.set()
        for t in threads:
            t.join(timeout=10)
    assert driver.rounds_completed == 3
    releases = _lines(tmp_path / "out" / RELEASE_LOG.format(learner=0))
    shards = [r["buffer_shards"] for r in releases if r["released"]]
    assert all(set(s) <= {"island0", "island1"} and sum(s.values()) == r["buffer_selected"]
               for s, r in zip(shards, [r for r in releases if r["released"]]))
    assert PolicyReleaseStore(store).latest().buffer_shards == shards[-1]


def test_verl_buffer_trainer_ends_finished_when_the_samplers_end_early(tmp_path):
    """The buffer ended with groups passed over as too old, so
    the trainer could not fill its last round. On verl that was "rollouter ended
    the queue" (INFRA_FAILED); it is the buffer's end: the run ends FINISHED."""
    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    engine = FakeEngine(max_model_len=64)
    config = EngineSamplerConfig(sampler_id="island0", num_rollouts=4, max_backlog_groups=8,
                                 sampling=SamplingParams(max_tokens=6, n=2), max_prompt_tokens=32, poll_s=0.01)
    sampler = build_engine_sampler(
        config, engine=engine, releases=PolicyReleaseStore(store), buffer=FileSampleBuffer(store, batch_size=1),
        emit=lambda n, **f: None,
        prompts=lambda r: [PromptItem(f"p{r}", f"prompt {r}", label="x")], reward=lambda item, c: float(len(c.token_ids) % 2),
        checks=PostLoadChecks(expected_expert_matrices=None, fixed_prompts=(), probe_pairs=(("Q", " 7"),)),
        should_stop=lambda: False, sleep=lambda s: time.sleep(0.005))
    sampler.run()  # 4 groups, then the data end
    driver, _island, _publisher = _trainer(tmp_path, store_dir, FakeBufferActor(), rounds=3, required=2, base=base)
    driver.run()
    assert driver.rounds_completed == 2
    events = _lines(tmp_path / "tape.jsonl")
    exhausted = [e for e in events if e["event"] == "rl_buffer_exhausted"]
    assert [e["rollout_id"] for e in exhausted] == [2] and "SampleBufferExhausted" in exhausted[0]["error"]


def test_a_single_buffer_trainer_continues_after_the_groups_it_trained(tmp_path):
    """A restarted trainer without a lane used to read the
    buffer from the first group again. The cursor log the synced trainers already
    have now serves it too, so it continues where it stopped."""
    from yeto.rl.engine.merged_release import lane_cursor_log
    from yeto.rl.engine.resume import CheckpointStore
    from yeto.rl.engine.sample_buffer import open_trainer_buffer

    store = CheckpointStore(tmp_path)
    buffer = open_trainer_buffer(store, batch_size=1, create_index=True, shards=["modal-0"])
    assert lane_cursor_log(buffer) is None  # no lane, no learner id: as before
    log = lane_cursor_log(buffer, 0)
    assert log is not None and log.last_cursor() == 0
    log.append(0, [0, 1, 2, 3], 4)
    log.append(1, [4, 5, 6, 7], 8)
    assert lane_cursor_log(buffer, 0).last_cursor() == 8  # a new process reads the same log
    assert lane_cursor_log(buffer, 1).last_cursor() == 0  # another learner has its own
    assert log.path.name == "solo0.jsonl"


def test_a_measurement_run_trains_every_round_and_writes_no_release(tmp_path):
    """A memory / MFU run trains as usual but
    writes no policy release, and says so for every round it skips."""
    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    releases = PolicyReleaseStore(store)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    for i in range(4):
        writer.write([_sample(0, index=0), _sample(0, index=1)], group_key=f"g{i}")
    actor = FakeBufferActor()
    driver, island, _publisher = _trainer(tmp_path, store_dir, actor, rounds=2, required=2, base=base,
                                          buffer=FileSampleBuffer(store, batch_size=1, create_index=False),
                                          releases=releases, no_release=True)
    state = driver.run()

    assert driver.rounds_completed == 2 and state.policy_version == 2
    assert releases.latest() is None  # nothing written to the store
    events = _lines(tmp_path / "tape.jsonl")
    assert not [e for e in events if e["event"] == "rl_policy_released"]
    skipped = [e for e in events if e["event"] == "rl_policy_release_skipped"]
    assert skipped and all(e["reason"] == "measurement_no_release" for e in skipped)
    assert sorted(e["policy_version"] for e in skipped) == sorted({e["policy_version"] for e in skipped})


def test_measurement_no_release_is_planned_from_the_flag_and_refused_on_a_synced_trainer(tmp_path):
    from yeto.rl.adapters.verl.island_entry import sample_buffer_section

    common = ("--rl-sample-role", "trainer", "--rl-resume-store", "/s", "--rl-single-island-no-sync",
              "--rl-max-policy-age", "1", "--rl-sample-wait-s", "60")
    assert "no_release" not in sample_buffer_section(_entry_args(*common))
    assert sample_buffer_section(_entry_args(*common, "--rl-measure-no-release"))["no_release"] is True

    from yeto.rl.engine.sample_buffer import BufferLane

    island = SimpleNamespace(emit=lambda *a, **k: None)
    with pytest.raises(ValueError, match="single trainer"):
        BufferReleasePublisher(island, PolicyReleaseStore(CheckpointStore(tmp_path / "s")), feed=None,
                               base_dir=tmp_path, lane=BufferLane.parse("0/2"), no_release=True)


def test_a_run_releases_only_the_listed_versions(tmp_path):
    """Two trained rounds publish v1 and v2;
    only v2 is released."""
    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    releases = PolicyReleaseStore(store)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    for i in range(4):
        writer.write([_sample(0, index=0), _sample(0, index=1)], group_key=f"g{i}")
    actor = FakeBufferActor()
    driver, island, _publisher = _trainer(tmp_path, store_dir, actor, rounds=2, required=2, base=base,
                                          buffer=FileSampleBuffer(store, batch_size=1, create_index=False),
                                          releases=releases, release_only=[2])
    state = driver.run()

    assert driver.rounds_completed == 2 and state.policy_version == 2
    assert releases.latest() is not None and releases.latest().version == 2
    events = _lines(tmp_path / "tape.jsonl")
    assert [e["policy_version"] for e in events if e["event"] == "rl_policy_released"] == [2]
    skipped = [e for e in events if e["event"] == "rl_policy_release_skipped"]
    assert {e["policy_version"] for e in skipped} == {1}
    assert all(e["reason"] == "not_a_release_version" for e in skipped)
    # the read heartbeat follows every consumed group, released or not
    from yeto.rl.engine.sample_buffer import read_read_position
    beat = read_read_position(store_dir / "sample-buffer")
    assert beat is not None and beat["buffer_selected"] == 4 and beat["train_step"] == 1  # read during step 2
    assert beat["release"] is None  # no release existed when it last read


def _staged_run(tmp_path, *, background, close=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    releases = PolicyReleaseStore(store)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    for i in range(4):
        writer.write([_sample(0, index=0), _sample(0, index=1)], group_key=f"g{i}")
    driver, island, publisher = _trainer(
        tmp_path, store_dir, FakeBufferActor(), rounds=2, required=2, base=base,
        buffer=FileSampleBuffer(store, batch_size=1, create_index=False), releases=releases,
        staging=tmp_path / "staging", delta_full_every=4, release_background=background)
    state = driver.run()
    if close:
        publisher.close()  # as trainer.run_fully_async_island does after the driver returns
    return driver, state, releases, _lines(tmp_path / "tape.jsonl"), _lines(island.out / RELEASE_LOG.format(learner=0))


def test_background_releases_match_the_inline_ones(tmp_path):
    """--rl-release-background: the training thread writes each staged release and
    returns; the upload runs on a worker and its record lands at the next release
    (or close). Same releases, same order, same log lines as the inline path."""
    inline = _staged_run(tmp_path / "inline", background=False)
    background = _staged_run(tmp_path / "background", background=True)
    for driver, state, releases, events, log in (inline, background):
        assert driver.rounds_completed == 2 and state.policy_version == 2
        assert [r.version for r in releases.records()] == [1, 2]
        assert [e["policy_version"] for e in events if e["event"] == "rl_policy_released"] == [1, 2]
        assert [e["policy_version"] for e in events if e["event"] == "rl_policy_release_delta"] == [1, 2]
        assert [r["released"] for r in log if r["policy_version"] > 0] == [True, True]
    keys = ("policy_version", "policy_hash", "released", "seq", "path", "payload_bytes")
    assert ([{k: r.get(k) for k in keys} for r in inline[4]]
            == [{k: r.get(k) for k in keys} for r in background[4]])
    bg_events = background[3]
    assert [e["policy_version"] for e in bg_events if e["event"] == "rl_policy_release_background"] == [1, 2]
    assert not [e for e in inline[3] if e["event"] == "rl_policy_release_background"]
    # v1's record is put when v2's publication waits for it, before v2 starts its upload
    order = [(e["event"], e["policy_version"]) for e in bg_events
             if e["event"] in ("rl_policy_released", "rl_policy_release_background")]
    assert order == [("rl_policy_release_background", 1), ("rl_policy_released", 1),
                     ("rl_policy_release_background", 2), ("rl_policy_released", 2)]
    assert all("wait_seconds" in r and "write_seconds" in r for r in background[4] if r["policy_version"] > 0)


def test_the_driver_drains_the_last_background_release_before_it_finishes(tmp_path):
    """The driver's end-of-run drain (and a commanded island's, before its STOPPED
    event: the head then releases the island) reaches the verl publisher: the last
    background upload is in the store and on the tape without ``close``."""
    driver, state, releases, events, log = _staged_run(tmp_path, background=True, close=False)
    assert state.policy_version == 2
    assert releases.latest() is not None and releases.latest().version == 2
    assert [e["policy_version"] for e in events if e["event"] == "rl_policy_released"] == [1, 2]
    assert [r["released"] for r in log if r["policy_version"] > 0] == [True, True]


def test_a_failed_background_release_raises_at_the_next_one(tmp_path):
    from yeto.rl.engine.policy_release import PolicyReleaseError

    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    releases = PolicyReleaseStore(store)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    for i in range(4):
        writer.write([_sample(0, index=0), _sample(0, index=1)], group_key=f"g{i}")
    calls = []
    original = releases.release_staged

    def flaky(*args, **kwargs):
        calls.append(args[0])
        if len(calls) == 1:
            raise OSError("store unreachable")
        return original(*args, **kwargs)

    releases.release_staged = flaky
    driver, _island, _publisher = _trainer(
        tmp_path, store_dir, FakeBufferActor(), rounds=2, required=2, base=base,
        buffer=FileSampleBuffer(store, batch_size=1, create_index=False), releases=releases,
        staging=tmp_path / "staging", delta_full_every=4, release_background=True)
    with pytest.raises(PolicyReleaseError, match="store unreachable"):
        driver.run()
    assert calls == [1]  # v2 was never uploaded over a failed v1
    assert releases.latest() is None


def test_background_releases_need_staging_on_a_single_trainer(tmp_path):
    with pytest.raises(ValueError, match="--rl-release-background"):
        BufferReleasePublisher(SimpleNamespace(), None, None, base_dir=tmp_path, background=True)


def test_release_background_is_planned_from_the_flag():
    from yeto.rl.adapters.verl.island_entry import sample_buffer_section

    common = ("--rl-sample-role", "trainer", "--rl-resume-store", "/s", "--rl-single-island-no-sync",
              "--rl-max-policy-age", "1", "--rl-sample-wait-s", "60")
    assert "release_background" not in sample_buffer_section(_entry_args(*common))
    assert sample_buffer_section(_entry_args(*common, "--rl-release-background"))["release_background"] is True


def test_every_round_puts_its_time_breakdown_on_the_tape(tmp_path):
    """rl_round_phases: the wall seconds of each driver phase per round (the wait for
    samples, train, sync, publish), and the trained tokens, for MFU per round."""
    _driver, _state, _releases, events, _log = _staged_run(tmp_path, background=False)
    rounds = [e for e in events if e["event"] == "rl_round_phases"]
    trained = {e["rollout_id"]: e for e in events if e["event"] == "rl_round_trained"}
    assert [e["rollout_id"] for e in rounds] == sorted(trained) == [0, 1]
    for row in rounds:
        phases = row["phase_seconds"]
        assert {"train", "publish"} <= set(phases)
        assert row["wall_seconds"] == pytest.approx(sum(phases.values()), abs=0.01)
        assert phases["train"] >= row["train_seconds"] - 0.01
        assert row["trained_tokens"] > 0 and 0 < row["train_fraction"] <= 1.0


def test_release_only_versions_is_planned_from_the_flag():
    from yeto.rl.adapters.verl.island_entry import sample_buffer_section

    common = ("--rl-sample-role", "trainer", "--rl-resume-store", "/s", "--rl-single-island-no-sync",
              "--rl-max-policy-age", "1", "--rl-sample-wait-s", "60")
    assert "release_only" not in sample_buffer_section(_entry_args(*common))
    assert sample_buffer_section(_entry_args(*common, "--rl-release-only-versions", "2,4"))["release_only"] == [2, 4]


def test_d21_a_group_wider_than_the_rows_is_dropped_not_fatal(tmp_path):
    """A sample past the row widths used to raise in keep()
    and end the island INFRA_FAILED; the feed now records the group dropped
    (over_length) and goes on to the next one."""
    writer = GroupWriter(_buffer(tmp_path), "s0")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="ok1")
    writer.write([_sample(0, index=0), _sample(0, index=1, prompt=tuple(range(1, 8)))], group_key="wide")
    writer.write([_sample(0, index=0, response=tuple(range(1, 10)))], group_key="long")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="ok2")
    reader, vmap, added, records = _buffer(tmp_path), VersionMap(), [], []
    vmap.record(0, 0)
    feed = bf.BufferFeed(reader, vmap=lambda: vmap, shape=SHAPE, add_group=added.append,
                         record=records.append, sleep=lambda s: None)
    for _ in range(2):
        assert feed.pull() is not None
        feed("yeto_keep_last")
    feed.close_round(0)
    records.sort(key=lambda r: r["position"])
    assert [(r["position"], r["kept"], r.get("dropped")) for r in records] == [
        (0, True, None), (1, False, "over_length"), (2, False, "over_length"), (3, True, None)]
    assert "prompt 7" in records[1]["detail"] and "response 9" in records[2]["detail"]
    assert [rows["non_tensor"]["uid"][0] for rows in added] == ["buf0", "buf3"]
    assert feed.pulled_positions == [0, 1, 2, 3] and feed.read_cursor() == 4


def test_d22_a_group_short_of_samples_per_group_is_dropped(tmp_path):
    """An agentic group with 3 of 4 trials made a 15-sample
    round and verl's mini-batch split asserted (15 % 16); with group_size the feed
    drops the short group."""
    writer = GroupWriter(_buffer(tmp_path), "s0")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="ok1")
    writer.write([_sample(0, index=0)], group_key="short")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="ok2")
    reader, vmap, added, records = _buffer(tmp_path), VersionMap(), [], []
    vmap.record(0, 0)
    feed = bf.BufferFeed(reader, vmap=lambda: vmap, shape=SHAPE, add_group=added.append,
                         record=records.append, sleep=lambda s: None, group_size=2)
    for _ in range(2):
        assert feed.pull() is not None
        feed("yeto_keep_last")
    feed.close_round(0)
    records.sort(key=lambda r: r["position"])
    assert [(r["position"], r["kept"], r.get("dropped")) for r in records] == [
        (0, True, None), (1, False, "short_group"), (2, True, None)]
    assert [rows["non_tensor"]["uid"][0] for rows in added] == ["buf0", "buf2"]


def test_d3_relay_ports_forward_group_size():
    import inspect

    from yeto.rl.adapters.verl.relay_trainer import install_relay_ports

    assert "group_size" in inspect.signature(install_relay_ports).parameters
@pytest.mark.parametrize("relay", [False, True])
def test_both_buffer_trainer_paths_pass_group_size_to_the_feed(monkeypatch, tmp_path, relay):
    """Only the relay path forwarded group_size, so a 120B store trainer
    (install_buffer_ports) trained a 3-sample group and verl asserted 15 % 16."""
    import sys
    import types

    from verl_island_fakes import stub_verl_and_ray

    with stub_verl_and_ray():
        omegaconf = types.ModuleType("omegaconf")
        omegaconf.OmegaConf = types.SimpleNamespace(to_container=lambda config, resolve: {})
        sys.modules["omegaconf"] = omegaconf  # the image's; the stub restores sys.modules
        from verl_island_fakes import modules

        (island_credential_guard, buffer_ports, runner, relay_trainer, trainer, merged_release, policy_release,
         release_delta, resume, sample_buffer) = modules(
            "yeto.island_credential_guard", "yeto.rl.adapters.verl.buffer_ports",
            "yeto.rl.adapters.verl.buffer_trainer_runner", "yeto.rl.adapters.verl.relay_trainer",
            "yeto.rl.adapters.verl.trainer", "yeto.rl.engine.merged_release", "yeto.rl.engine.policy_release",
            "yeto.rl.engine.release_delta", "yeto.rl.engine.resume", "yeto.rl.engine.sample_buffer")

        seen = {}

        def capture(name, result):
            def fake(island, **kwargs):
                seen[name] = kwargs
                return result
            return fake

        monkeypatch.setattr(island_credential_guard, "check_island_credentials", lambda: None)
        monkeypatch.setattr(buffer_ports, "install_buffer_ports", capture("install_buffer_ports", (1, 2, 3)))
        monkeypatch.setattr(buffer_ports, "release_weights_for", lambda island, plan: None)
        monkeypatch.setattr(relay_trainer, "install_relay_ports", capture("install_relay_ports", (1, 2, 3)))
        monkeypatch.setattr(relay_trainer, "relay_buffer", lambda *a, **k: ("buffer", None))
        monkeypatch.setattr(resume, "store_for", lambda *a, **k: "store")
        monkeypatch.setattr(sample_buffer, "open_trainer_buffer", lambda *a, **k: "buffer")
        monkeypatch.setattr(policy_release, "PolicyReleaseStore", lambda *a, **k: "releases")
        monkeypatch.setattr(release_delta, "default_mirror", lambda *a, **k: None)
        monkeypatch.setattr(merged_release, "lane_cursor_log", lambda *a: None)
        monkeypatch.setattr(runner, "release_staging_dir", lambda plan, environ: tmp_path)
        monkeypatch.setattr(trainer, "run_fully_async_island",
                            lambda call, start, plan, cfg, *, buffer_ports: buffer_ports("island"))
        section = {"store": str(tmp_path), **({relay_trainer.RELAY_SECTION_KEY: {"channel": 0}} if relay else {})}
        task = runner.YetoBufferTaskRunner.__new__(runner.YetoBufferTaskRunner)
        task.components = {"trainer": None, "tokenizer": types.SimpleNamespace(encode=None, pad_token_id=0)}
        task._initialize_trainer = lambda config, steps: None
        config = types.SimpleNamespace(data=types.SimpleNamespace(max_prompt_length=8, max_response_length=8))
        plan = {runner.SAMPLE_BUFFER_PLAN_KEY: section, "global_rounds": 1, "learner_id": 0,
                "samples_per_group": 16, "model_path": str(tmp_path), "sync": "none"}
        task.run(config, plan)
    (name,) = seen
    assert name == ("install_relay_ports" if relay else "install_buffer_ports")
    assert seen[name]["group_size"] == 16


def test_dropped_groups_are_counted_and_a_high_drop_rate_warns(tmp_path, capsys):
    """Dropped groups emit rl_buffer_group_dropped with running counts; a drop rate
    above the threshold over a window warns once per window."""
    writer = GroupWriter(_buffer(tmp_path), "s0")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="ok1")
    for key in ("s1", "s2", "s3"):
        writer.write([_sample(0, index=0)], group_key=key)
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="ok2")
    reader, vmap, added, records, events = _buffer(tmp_path), VersionMap(), [], [], []
    vmap.record(0, 0)
    feed = bf.BufferFeed(reader, vmap=lambda: vmap, shape=SHAPE, add_group=added.append,
                         record=records.append, sleep=lambda s: None, group_size=2,
                         emit=lambda event, **fields: events.append((event, fields)),
                         drop_window=4, drop_warn_ratio=0.5, drop_stall_warn_s=1e9)
    for _ in range(2):
        assert feed.pull() is not None
        feed("yeto_keep_last")
    dropped = [f for e, f in events if e == "rl_buffer_group_dropped"]
    assert [(f["reason"], f["count"], f["position"]) for f in dropped] == [
        ("short_group", 1, 1), ("short_group", 2, 2), ("short_group", 3, 3)]
    high = [f for e, f in events if e == "rl_buffer_drop_rate_high"]
    assert len(high) == 1 and high[0]["rate"] == 0.75 and high[0]["window"] == 4
    assert "3 of the last 4 buffer groups were dropped" in capsys.readouterr().out
    assert feed.dropped == {"short_group": 3} and feed.accepted == 2


def test_a_long_run_of_drops_reports_a_starved_feed(tmp_path, capsys):
    writer = GroupWriter(_buffer(tmp_path), "s0")
    for key in ("s1", "s2", "s3"):
        writer.write([_sample(0, index=0)], group_key=key)
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="ok")
    reader, vmap, events = _buffer(tmp_path), VersionMap(), []
    vmap.record(0, 0)
    now = [0.0]

    def clock():
        now[0] += 400.0
        return now[0]

    feed = bf.BufferFeed(reader, vmap=lambda: vmap, shape=SHAPE, add_group=lambda rows: None,
                         record=lambda fields: None, sleep=lambda s: None, group_size=2, clock=clock,
                         emit=lambda event, **fields: events.append((event, fields)),
                         drop_window=100, drop_stall_warn_s=600.0)
    assert feed.pull() is not None
    starved = [f for e, f in events if e == "rl_buffer_feed_starved"]
    assert starved and starved[0]["streak"] >= 1 and starved[0]["reason"] == "short_group"
    out = capsys.readouterr().out
    assert "no trainable group for" in out and "a trainable group again after 3 dropped groups" in out


def test_the_default_feed_emitter_prints_a_yeto_rl_event(capsys):
    from yeto.rl.event_echo import PREFIX

    bf.print_feed_event("rl_buffer_group_dropped", island_id=1, reason="short_group", count=1)
    line = capsys.readouterr().out.strip()
    assert line.startswith(PREFIX) and '"event":"rl_buffer_group_dropped"' in line


def test_background_release_log_stays_in_version_order_and_the_worker_never_reads_state(tmp_path, monkeypatch):
    """A publication that releases nothing while a background release is in flight
    puts its log line after that release's (flush); the release origin is computed
    on the training thread."""
    import threading

    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    releases = PolicyReleaseStore(store)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    for i in range(6):  # the last round's groups come from v1 (policy-age window 1)
        writer.write([_sample(i // 4, index=0), _sample(i // 4, index=1)], group_key=f"g{i}")
    driver, island, publisher = _trainer(
        tmp_path, store_dir, FakeBufferActor(), rounds=3, required=2, base=base,
        buffer=FileSampleBuffer(store, batch_size=1, create_index=False), releases=releases,
        release_only=[1, 3], staging=tmp_path / "staging", delta_full_every=4, release_background=True)
    origin_threads = []
    original = publisher._origin

    def origin(state):
        origin_threads.append(threading.current_thread() is threading.main_thread())
        return original(state)

    monkeypatch.setattr(publisher, "_origin", origin)
    driver.run()
    publisher.close()
    log = _lines(island.out / RELEASE_LOG.format(learner=0))
    assert [r["policy_version"] for r in log] == sorted(r["policy_version"] for r in log)
    assert [r["policy_version"] for r in log if r["released"] is True] == [1, 3]
    assert origin_threads and all(origin_threads)


def test_a_round_cut_behind_the_store_continues_above_its_releases(tmp_path):
    """The store holds v1..v3 (released after the last round cut, at v1). Retraining
    from the cut and calling its rounds v2, v3 would give those numbers other
    weights than the store's; the account continues at v3 as a relaunch does, and
    the first trained round releases v4: every version names one set of weights."""
    store_dir = tmp_path / "store"
    store = CheckpointStore(store_dir)
    releases = PolicyReleaseStore(store, keep=4)
    base, _weights = _base(tmp_path, dtype=torch.float32)
    for version in (1, 2, 3):
        _released(releases, version)
    hashes = {r.version: r.policy_hash for r in releases.records()}
    writer = GroupWriter(FileSampleBuffer(store, batch_size=1), "s0")
    for i, version in enumerate((2, 3)):
        writer.write([_sample(version, index=0), _sample(version, index=1)], group_key=f"g{i}")
    driver, island, _publisher = _trainer(tmp_path, store_dir, FakeBufferActor(), rounds=1, required=2,
                                          base=base, releases=releases, resume_versions=True,
                                          buffer=FileSampleBuffer(store, batch_size=1, create_index=False))
    driver.sync.round_cuts = SimpleNamespace(  # the cut the run resumes from: v1
        resume=lambda d: {"next_rollout_id": 1}, due=lambda *a, **k: False,
        save=lambda *a, **k: None, prepare=lambda *a, **k: None)
    state = driver.run()

    assert driver.rounds_completed == 1 and state.policy_version == 4
    events = _lines(tmp_path / "tape.jsonl")
    behind = [e for e in events if e["event"] == "rl_round_cut_behind_releases"]
    assert [(e["cut_rollout_id"], e["latest_release_version"]) for e in behind] == [(1, 3)]
    release_log = _lines(tmp_path / "out" / RELEASE_LOG.format(learner=0))
    assert [(r["policy_version"], r["released"]) for r in release_log] == [(3, False), (4, True)]
    records = releases.records()
    assert [r.version for r in records] == [1, 2, 3, 4]  # no version released twice
    assert {r.version: r.policy_hash for r in records if r.version <= 3} == hashes


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_group_with_a_non_finite_log_prob_is_dropped(tmp_path, bad):
    """verl's off-policy correction (TIS / pi_prox) and old-log-prob reuse take
    exp(old - rollout_log_probs): one NaN/inf behavior log-prob makes the batch's
    loss NaN (masked positions too: NaN * 0 is NaN). The feed drops the group as
    nonfinite_logprob instead of handing it to the trainer."""
    writer = GroupWriter(_buffer(tmp_path), "s0")
    poisoned = _sample(0, index=1)
    poisoned["rollout_log_probs"] = list(poisoned["rollout_log_probs"])
    poisoned["rollout_log_probs"][-1] = bad
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="ok1")
    writer.write([_sample(0, index=0), poisoned], group_key="bad")
    writer.write([_sample(0, index=0), _sample(0, index=1)], group_key="ok2")
    reader, vmap, added, records, events = _buffer(tmp_path), VersionMap(), [], [], []
    vmap.record(0, 0)
    feed = bf.BufferFeed(reader, vmap=lambda: vmap, shape=SHAPE, add_group=added.append,
                         record=records.append, sleep=lambda s: None, group_size=2,
                         emit=lambda event, **fields: events.append((event, fields)))
    for _ in range(2):
        assert feed.pull() is not None
        feed("yeto_keep_last")
    feed.close_round(0)
    records.sort(key=lambda r: r["position"])
    assert [(r["position"], r["kept"], r.get("dropped")) for r in records] == [
        (0, True, None), (1, False, "nonfinite_logprob"), (2, True, None)]
    assert [rows["non_tensor"]["uid"][0] for rows in added] == ["buf0", "buf2"]
    dropped = [f for e, f in events if e == "rl_buffer_group_dropped"]
    assert [(f["reason"], f["position"]) for f in dropped] == [("nonfinite_logprob", 1)]
    assert feed.dropped == {"nonfinite_logprob": 1}
