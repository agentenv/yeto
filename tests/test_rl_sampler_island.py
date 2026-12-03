"""CPU, no Ray, no Miles: sampler / trainer islands over
the durable sample buffer -- sample roles and launch flags, policy releases through
the store, the sampler loop (release loading, backlog cap, trainer stopped), the
engine weight load order, the releasing publisher and the group renumbering."""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.buffer_rollout_procs import sample
from yeto.rl.adapters.miles import buffer_rollout as br
from yeto.rl.adapters.miles import sampler_island as si
from yeto.rl.adapters.miles.release_plugin import WRITE_FULL_CHECKPOINT
from yeto.rl.engine import sample_roles
from yeto.rl.engine.policy_release import (
    LATEST,
    LORA,
    RELEASE_DIR,
    PolicyFollower,
    PolicyReleaseError,
    PolicyReleaseStore,
    directory_digest,
)
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_loop import SamplerLoop


def _group(g, version):
    return [sample(2 * g, g, version), sample(2 * g + 1, g, version)]


def _write_weights(directory: Path) -> None:
    (directory / "model.safetensors").write_text("w")


def _write_adapter(directory: Path, value: str = "a") -> None:
    (directory / "adapter_config.json").write_text('{"r": 8}')
    (directory / "adapter_model.safetensors").write_text(value)


# ---------------------------------------------------------------- roles and launch
def _launch_args(**kw):
    base = dict(rl_sample_role="sampler", rl_single_island_no_sync=True,
                rl_checkpoint_store="s3://b/run", rl_elastic=False, rl_max_policy_age=0)
    return SimpleNamespace(**{**base, **kw})


def test_role_both_is_the_default_and_adds_nothing():
    args = SimpleNamespace()
    assert sample_roles.sample_role(args) == "both"
    sample_roles.check_launch(args)
    assert sample_roles.island_flags(args) == ""
    assert sample_roles.resolve(args, groups_per_round=4) is None
    with pytest.raises(ValueError, match="needs --rl-sample-role sampler or trainer"):
        sample_roles.check_launch(SimpleNamespace(rl_sample_wait_s=5.0))


@pytest.mark.parametrize("kw, message", [
    ({"rl_single_island_no_sync": False}, "--rl-single-island-no-sync"),
    ({"rl_checkpoint_store": None}, "--rl-checkpoint-store"),
    ({"rl_elastic": True}, "--rl-elastic"),
    ({"rl_sample_role": "trainer"}, "--rl-max-policy-age >= 1"),
    ({"rl_sampler_max_backlog_rounds": 0}, "a value >= 1"),
    ({"rl_sample_wait_s": 3.0}, "--rl-sample-role trainer"),
    ({"rl_sampler_min_round_seconds": 0.0}, "a value > 0"),
    ({"rl_sample_role": "trainer", "rl_max_policy_age": 1, "rl_sampler_min_round_seconds": 5.0},
     "--rl-sampler-min-round-seconds needs --rl-sample-role sampler"),
    ({"rl_sample_role": "x"}, "expected one of"),
])
def test_launch_refuses_unsupported_role_combinations(kw, message):
    with pytest.raises(ValueError, match=message):
        sample_roles.check_launch(_launch_args(**kw))


def test_launch_forwards_the_role_flags_and_the_island_resolves_them():
    from yeto import launcher

    args = _launch_args(rl_sampler_max_backlog_rounds=2)
    sample_roles.check_launch(args)
    _, flags = launcher._ports_infra_flags(args)
    assert " --rl-sample-role sampler --rl-sampler-max-backlog-rounds 2" in flags
    _, default = launcher._ports_infra_flags(SimpleNamespace())
    assert "--rl-sample-role" not in default
    island = SimpleNamespace(rl_sample_role="sampler", rl_resume_store="/mnt/store",
                             rl_sampler_max_backlog_rounds=2)
    assert sample_roles.resolve(island, groups_per_round=8) == sample_roles.SampleBufferConfig(
        role="sampler", store="/mnt/store", max_backlog_groups=16)
    trainer = SimpleNamespace(rl_sample_role="trainer", rl_resume_store="/mnt/store",
                              rl_sample_wait_s=30.0)
    assert sample_roles.resolve(trainer, groups_per_round=8).wait_s == 30.0
    with pytest.raises(ValueError, match="--rl-resume-store"):
        sample_roles.resolve(SimpleNamespace(rl_sample_role="trainer"), groups_per_round=8)


def test_sampler_min_round_seconds_is_forwarded_and_resolved_for_the_sampler_only():
    args = _launch_args(rl_sampler_min_round_seconds=240.0)
    sample_roles.check_launch(args)
    assert " --rl-sampler-min-round-seconds 240.0" in sample_roles.island_flags(args)
    island = SimpleNamespace(rl_sample_role="sampler", rl_resume_store="/mnt/store",
                             rl_sampler_min_round_seconds=240.0)
    assert sample_roles.resolve(island, groups_per_round=8).min_round_s == 240.0
    pair = SimpleNamespace(rl_island_sample_role=["0:sampler", "1:trainer"],
                           rl_sampler_min_round_seconds=240.0, rl_sample_wait_s=9.0,
                           rl_sampler_max_backlog_rounds=None)
    assert sample_roles.island_args(pair, 1, 2).rl_sampler_min_round_seconds is None
    assert sample_roles.island_args(pair, 0, 2).rl_sampler_min_round_seconds == 240.0


def test_role_flags_exist_on_both_layers():
    import argparse

    from yeto.rl.engine.run_flags import CLI, ISLAND, flags_for

    for layer in (CLI, ISLAND):
        parser = argparse.ArgumentParser()
        for flag in flags_for(layer):
            if flag.options[0] in ("--rl-sample-role", "--rl-sample-wait-s",
                                   "--rl-sampler-max-backlog-rounds"):
                parser.add_argument(*flag.options, **dict(flag.kwargs))
        ns = parser.parse_args(["--rl-sample-role", "trainer", "--rl-sample-wait-s", "7.5"])
        assert (ns.rl_sample_role, ns.rl_sample_wait_s, ns.rl_sampler_max_backlog_rounds) == (
            "trainer", 7.5, None)
        assert parser.parse_args([]).rl_sample_role == "both"


def test_apply_sample_role_sets_the_buffer_config_and_the_island_environment():
    from yeto.rl.adapters.miles.island_entry import apply_sample_role

    miles_args, environ = SimpleNamespace(), {}
    apply_sample_role(SimpleNamespace(groups_per_round=4, learner_id=0), miles_args, environ)
    assert environ == {} and not hasattr(miles_args, "yeto_rl_sample_buffer")
    args = SimpleNamespace(groups_per_round=4, learner_id=3, rl_sample_role="sampler",
                           rl_resume_store="/mnt/store")
    apply_sample_role(args, miles_args, environ)
    assert miles_args.yeto_rl_sample_buffer.max_backlog_groups == 16
    assert environ == {br.BUFFER_ROOT_ENV: "/mnt/store", br.SAMPLER_ID_ENV: "island3"}


def test_ray_workers_get_the_buffer_environment():
    from yeto.rl.adapters.miles.entry import connect_island_ray

    seen = {}
    ray = SimpleNamespace(init=lambda **kw: seen.update(kw), is_initialized=lambda: False)
    env = {br.BUFFER_ROOT_ENV: "/mnt/store", br.MAX_POLICY_AGE_ENV: "2"}
    connect_island_ray(environ={"RAY_ADDRESS": "10.0.0.1:6379", **env}, ray_module=ray)
    workers = seen["runtime_env"]["env_vars"]
    assert {k: workers[k] for k in env} == env
    assert br.SAMPLER_ID_ENV not in workers


# ---------------------------------------------------------------- Miles argv
def _full_config(role, **kw):
    from tests.test_rl_miles_adapter_config import make_config, sub

    cfg = sub(make_config(), "trainable", parameter_mode="full", target_modules=())
    return dataclasses.replace(cfg, sample_buffer=sample_roles.SampleBufferConfig(
        role=role, store="/mnt/store", **kw))


def _tolerant():
    from yeto.rl.engine.algorithm import AlgorithmSpec, CorrectionSpec, ExecutionSpec

    return AlgorithmSpec(execution=ExecutionSpec(max_policy_staleness=1),
                         correction=CorrectionSpec(method="tis", tis_clip=2.0, tis_clip_low=0.0))


def test_miles_argv_of_the_sampler_and_the_trainer(monkeypatch):
    from tests.test_rl_miles_adapter_config import flag_value, make_config, sub
    from yeto.rl.adapters.miles import config as mc

    # A sampler island builds no trainer: no full-parameter DP check (make_config is DP=2).
    mc.translate_run_config(_full_config("sampler", max_backlog_groups=4), _tolerant())
    # The DP=2 trainers below describe a Miles pin with data-parallel replicas.
    monkeypatch.setattr(mc, "full_parameter_dp_replica_gap", lambda: None)
    base = mc.translate_run_config(sub(make_config(), "trainable", parameter_mode="full",
                                       target_modules=()), _tolerant())
    sampler = mc.translate_run_config(_full_config("sampler", max_backlog_groups=4), _tolerant())
    assert [a for a in sampler.argv if a not in base.argv] == [
        "--rollout-function-path", br.ROLLOUT_FUNCTION_PATHS["sampler"], "--debug-rollout-only"]
    trainer = mc.translate_run_config(_full_config("trainer"), _tolerant(), max_policy_age=1)
    assert flag_value(trainer.argv, "--rollout-function-path") == br.ROLLOUT_FUNCTION_PATHS["trainer"]
    assert flag_value(trainer.argv, "--save-hf") == mc.RELEASE_EXPORTER_SAVE_HF
    assert "--debug-rollout-only" not in trainer.argv and not trainer.rollout_overlap
    # partitioned + policy age: the buffer rollout replaces Miles' fully_async
    partitioned = sub(_full_config("trainer"), "serving", offload_train=False)
    partitioned = dataclasses.replace(partitioned, parallel=dataclasses.replace(
        make_config(colocated=False).parallel))
    assert "--fully-async" not in mc.translate_run_config(partitioned, _tolerant(), max_policy_age=1).argv


def test_miles_argv_of_a_lora_sampler_and_trainer():
    from tests.test_rl_miles_adapter_config import flag_value, make_config, sub
    from yeto.rl.adapters.miles import config as mc

    base = mc.translate_run_config(make_config(), _tolerant())
    assert flag_value(base.argv, "--lora-rank") is not None

    def buffer_config(role, **kw):
        return dataclasses.replace(make_config(), sample_buffer=sample_roles.SampleBufferConfig(
            role=role, store="/mnt/store", **kw))

    sampler = mc.translate_run_config(buffer_config("sampler", max_backlog_groups=4), _tolerant())
    assert [a for a in sampler.argv if a not in base.argv] == [
        "--rollout-function-path", br.ROLLOUT_FUNCTION_PATHS["sampler"], "--debug-rollout-only"]
    assert flag_value(sampler.argv, "--lora-rank") == flag_value(base.argv, "--lora-rank")
    two_gpus = buffer_config("trainer")
    assert two_gpus.parallel.colocated and mc.placement_request(two_gpus).trainer_gpus == 2
    one_gpu = sub(two_gpus, "parallel", actor_num_gpus_per_node=1)
    colocated = mc.translate_run_config(one_gpu, _tolerant(), max_policy_age=1)
    assert flag_value(colocated.argv, "--save-hf") == mc.RELEASE_EXPORTER_SAVE_HF
    with pytest.raises(mc.MilesConfigError, match="one trainer GPU only"):
        mc.translate_run_config(two_gpus, _tolerant(), max_policy_age=1)
    partitioned = dataclasses.replace(sub(buffer_config("trainer"), "serving", offload_train=False),
                                      parallel=make_config(colocated=False).parallel)
    trainer = mc.translate_run_config(partitioned, _tolerant(), max_policy_age=1)
    assert flag_value(trainer.argv, "--save-hf") == mc.RELEASE_EXPORTER_SAVE_HF


def test_miles_argv_of_a_convertible_node_is_lora_colocated_with_the_switchable_rollout():
    """A convertible node keeps the colocated LoRA argv (trainer and engines on
    the same GPUs); the rollout function changes, and the release exporter is on
    (the node releases what it trains for the other nodes)."""
    from tests.test_rl_miles_adapter_config import flag_value, make_config, sub
    from yeto.rl.adapters.miles import config as mc

    base = mc.translate_run_config(make_config(), _tolerant(), max_policy_age=1)
    cfg = dataclasses.replace(make_config(), sample_buffer=sample_roles.SampleBufferConfig(
        role="convertible", store="/mnt/store"))
    node = mc.translate_run_config(cfg, _tolerant(), max_policy_age=1)
    assert flag_value(node.argv, "--rollout-function-path") == br.ROLLOUT_FUNCTION_PATHS["convertible"]
    assert "--colocate" in node.argv and flag_value(node.argv, "--save-hf") == mc.RELEASE_EXPORTER_SAVE_HF
    assert "--debug-rollout-only" not in node.argv
    assert [a for a in node.argv if a not in base.argv] == [
        "--rollout-function-path", br.ROLLOUT_FUNCTION_PATHS["convertible"],
        "--save-hf", mc.RELEASE_EXPORTER_SAVE_HF,
        "--custom-rollout-log-function-path", br.ROLLOUT_LOG_FUNCTION]
    # full parameters on the colocated node (the K3.1 form: whole-checkpoint releases) are
    # accepted with the same switchable rollout; a node whose engines sit on other GPUs is not
    full = sub(cfg, "trainable", parameter_mode="full", target_modules=())
    full_node = mc.translate_run_config(full, _tolerant(), max_policy_age=1,
                                        full_parameter_sync=False)  # a pool has no syncer
    assert flag_value(full_node.argv, "--rollout-function-path") == br.ROLLOUT_FUNCTION_PATHS["convertible"]
    assert "--colocate" in full_node.argv and "--lora-rank" not in full_node.argv
    apart = dataclasses.replace(make_config(colocated=False), sample_buffer=sample_roles.SampleBufferConfig(
        role="convertible", store="/mnt/store"))
    with pytest.raises(mc.MilesConfigError, match="on a colocated island"):
        mc.translate_run_config(apart, _tolerant(), max_policy_age=1, full_parameter_sync=False)


# ---------------------------------------------------------------- releases
def test_release_is_committed_by_latest_and_republish_is_a_no_op(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path), keep=2, clock=lambda: 1.0)
    assert releases.latest() is None
    with pytest.raises(RuntimeError, match="export failed"):
        releases.release(1, "h1", lambda d: (_ for _ in ()).throw(RuntimeError("export failed")))
    assert releases.latest() is None  # a failed export never becomes LATEST
    first = releases.release(1, "h1", _write_weights, buffer_selected=4)
    assert (first.seq, first.path, first.buffer_selected) == (1, "r1-v1", 4)
    assert releases.resolve(first) == tmp_path / RELEASE_DIR / "r1-v1"
    assert releases.release(1, "h1", _write_weights) is None  # a restarted trainer republishes
    releases.release(2, "h2", _write_weights)
    assert releases.latest().version == 2
    # A trainer restored from an older cut used to release v1 again with other
    # weights here (LATEST went back to v1, and v1 named two sets of weights). The
    # trainer now continues above the store's releases and never releases a version
    # the store holds (test_a_single_trainer_restored_from_an_older_cut_...).
    assert sorted(p.name for p in (tmp_path / RELEASE_DIR).iterdir()) == [LATEST, "r1-v1", "r2-v2"]


def test_a_single_trainer_restored_from_an_older_cut_continues_above_the_store(tmp_path):
    """Intended change of semantics: the store holds v1..v3 (released after the last
    round cut, at v1). The relaunched single trainer continues its account at v3 (as
    the verl buffer trainer, rl_round_cut_behind_releases), releases nothing for v3,
    and its first trained round is v4: LATEST never goes back and every version
    names one set of weights."""
    from yeto.rl.engine.bridges import LocalOnlySync

    releases = PolicyReleaseStore(CheckpointStore(tmp_path), keep=4)
    for version in (1, 2, 3):
        releases.release(version, f"h{version}", _write_weights)
    hashes = {r.version: r.policy_hash for r in releases.records()}
    events = []
    sync = LocalOnlySync(2)
    sync.round_cuts = SimpleNamespace(resume=lambda d: {"next_rollout_id": 1})  # wired first
    driver = SimpleNamespace(
        publisher=SimpleNamespace(publish=lambda s: None), sync=sync, _max_policy_age=lambda: 2,
        emit=lambda event, **fields: events.append((event, fields)),
        export_local_resident=lambda *, policy_version: _State(policy_version, "cut"),
        rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
    args = SimpleNamespace(yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
        role="trainer", store=str(tmp_path), release_inline=True))
    exported = []
    actor = SimpleNamespace(export_hf=lambda rollout_id, path: exported.append(rollout_id)
                            or _write_weights(Path(path)))
    wired = si.wire_policy_releases(driver, miles_args=args, actor_model=actor,
                                    runner=SimpleNamespace(run=lambda value: value))
    br._ACTIVE.pop(br.TRAINER, None)
    assert driver.published_policy_history() == [(1, "h1"), (2, "h2"), (3, "h3")]
    # a buffer trainer draws no prompts: a relaunch above v0 needs no recorded data cursor
    assert driver.data_cursor_optional == "sample_buffer"

    start = sync.start(driver)
    assert (start.rollout_id, start.state.policy_version) == (3, 3)  # not the cut's 1
    assert sync.continues_releases_without_cut is False  # a cut was restored
    assert ("rl_round_cut_behind_releases",
            {"cut_rollout_id": 1, "latest_release_version": 3}) in events
    wired.publish(start.state)  # the cut's weights: v3 is the store's, not released again
    skipped = [f for e, f in events if e == "rl_policy_release_skipped"]
    assert [(f["policy_version"], f["reason"]) for f in skipped] == [(3, "resumed_base_version")]
    wired.publish(_State(4, "h4"))  # the first trained round
    assert exported == [4]
    assert [f["policy_version"] for e, f in events if e == "rl_policy_released"] == [4]
    records = releases.records()  # the trainer's store keeps the newest two
    assert [r.version for r in records] == [3, 4]  # no version released twice
    assert {r.version: r.policy_hash for r in records if r.version <= 3} == {3: hashes[3]}
    assert releases.latest().version == 4


def test_a_single_trainer_relaunched_without_a_cut_continues_above_the_store(tmp_path):
    """No round cut (a plain relaunch): the account starts at the store's vK, not at 0."""
    from yeto.rl.engine.bridges import LocalOnlySync

    releases = PolicyReleaseStore(CheckpointStore(tmp_path), keep=4)
    releases.release(1, "h1", _write_weights)
    releases.release(2, "h2", _write_weights)
    sync = LocalOnlySync(3)  # --total-steps 3: the round left after v2 is round 2
    driver = SimpleNamespace(
        publisher=SimpleNamespace(publish=lambda s: None), sync=sync, _max_policy_age=lambda: 1,
        emit=lambda event, **fields: None,
        export_local_resident=lambda *, policy_version: _State(policy_version, "base"),
        rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
    args = SimpleNamespace(yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
        role="trainer", store=str(tmp_path), release_inline=True))
    wired = si.wire_policy_releases(driver, miles_args=args, actor_model=SimpleNamespace(
        export_hf=lambda rollout_id, path: _write_weights(Path(path))),
        runner=SimpleNamespace(run=lambda value: value))
    br._ACTIVE.pop(br.TRAINER, None)
    start = sync.start(driver)
    assert start.rollout_id == 2 and sync._end() == 3 and not start.finished
    wired.publish(start.state)
    wired.publish(_State(3, "h3"))
    assert [(r.version, r.policy_hash) for r in releases.records()] == [(2, "h2"), (3, "h3")]


def test_lora_release_records_the_file_digest_and_the_follower_checks_it(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path))
    with pytest.raises(ValueError, match="weights must be one of"):
        releases.release(1, "h1", _write_adapter, weights="delta")
    full = releases.release(1, "h1", _write_weights)
    assert (full.weights, full.sha256, full.engine_checksum) == ("full", None, None)
    lora = releases.release(2, "h2", _write_adapter, weights=LORA, engine_checksum="c2")
    directory = releases.resolve(lora)
    assert (lora.weights, lora.engine_checksum) == (LORA, "c2")
    assert lora.sha256 == directory_digest(directory) and releases.latest() == lora
    other = tmp_path / "other"
    other.mkdir()
    _write_adapter(other, "b")
    assert directory_digest(other) != lora.sha256  # the bytes count, not only the names
    loaded = []
    follower = PolicyFollower(releases, lambda r, d: loaded.append(r.seq))
    weights = directory / "adapter_model.safetensors"
    original = weights.read_bytes()
    weights.write_bytes(b"x" * len(original))  # same size: only the digest tells
    with pytest.raises(PolicyReleaseError, match="weight files sha256"):
        follower.refresh()
    assert loaded == [] and follower.release is None
    weights.write_bytes(original + b"tail")  # another size: not complete, kept for a later refresh
    assert follower.refresh() is None and "1 of 2 files" in follower.incomplete
    _write_adapter(directory)
    assert follower.refresh().seq == 2 and loaded == [2]


def test_follower_loads_each_new_release_once_and_keeps_the_version_on_failure(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path))
    loaded, fail = [], [False]

    def load(release, directory):
        if fail[0]:
            raise RuntimeError("engine down")
        loaded.append((release.version, directory.name))

    follower = PolicyFollower(releases, load)
    assert follower.refresh() is None and follower.version == 0
    releases.release(1, "h1", _write_weights)
    assert follower.refresh().version == 1 and follower.refresh() is None
    releases.release(2, "h2", _write_weights)
    fail[0] = True
    with pytest.raises(RuntimeError, match="engine down"):
        follower.refresh()
    assert follower.version == 1  # still serving v1
    fail[0] = False
    follower.refresh()
    assert loaded == [(1, "r1-v1"), (2, "r2-v2")] and follower.version == 2


# ---------------------------------------------------------------- sampler loop
class _Sampler:
    """A fake sampler island: each round writes 2 groups at the served version."""

    def __init__(self, root, releases, max_backlog_groups=4, rounds=6):
        self.events = []
        self.served = []
        self.follower = PolicyFollower(releases, lambda r, d: self.served.append(r.version))
        writer_buffer = FileSampleBuffer(CheckpointStore(root), batch_size=2)
        self.writer = br.GroupWriter(writer_buffer, "island0-a")
        self.sleeps = 0
        self.on_sleep = lambda: None
        self.loop = SamplerLoop(
            follower=self.follower, buffer=FileSampleBuffer(CheckpointStore(root), batch_size=2),
            generate=self.generate, num_rollouts=rounds, max_backlog_groups=max_backlog_groups,
            emit=lambda event, **f: self.events.append((event, f)), poll_s=0.0,
            sleep=self.sleep, should_stop=lambda: self.sleeps > 20)

    def generate(self, rid):
        for g in range(2):  # Miles numbers groups from 0 in every round
            self.writer.write(_group(g, self.follower.version), group_key=f"r{rid}-g{g}")

    def sleep(self, _dt):
        self.sleeps += 1
        self.on_sleep()

    def names(self):
        return [e for e, _ in self.events]


def test_a_sampler_without_fixed_rounds_runs_until_its_trainer_ended(tmp_path):
    # A full-parameter synced group's sampler (num_rollouts None) covers
    # every round its trainer trains, then stops when the trainer's end record
    # appears; it marks no data end (the trainer ended on the syncer's final)
    from yeto.rl.engine.sampler_resume import stop_when_trainers_ended, write_trainer_end

    store = CheckpointStore(tmp_path)
    releases = PolicyReleaseStore(store)
    sampler = _Sampler(tmp_path, releases, max_backlog_groups=4, rounds=None)
    ended = stop_when_trainers_ended(store, 1)
    sampler.loop.should_stop = lambda: ended() or sampler.sleeps > 200
    trained = []  # rounds the trainer trained (2 groups each)

    def trainer_runs():  # at each backlog wait the trainer trains 2 rounds, 9 rounds in all
        if ended():
            return
        for _ in range(2):
            if len(trained) < 9:
                trained.append(len(trained))
        releases.release(len(trained), f"h{len(trained)}", _write_weights, buffer_selected=2 * len(trained))
        if len(trained) == 9:
            write_trainer_end(store, "0")

    sampler.on_sleep = trainer_runs
    rounds = sampler.loop.run()
    buffer = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=2)
    assert len(trained) == 9 and rounds >= 9 and len(buffer._entries) >= 2 * 9
    assert not buffer.data_ended and "rl_sampler_data_end" not in sampler.names()
    assert sampler.names()[-1] == "rl_sampler_stopped"


def test_sampler_loads_releases_and_waits_at_the_backlog_cap(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path))
    sampler = _Sampler(tmp_path, releases, max_backlog_groups=4, rounds=5)
    trainer_reads = iter([(1, 4), (2, 8)])  # (version, groups read) per release

    def trainer_runs():  # the trainer reads the backlog and releases a new version
        version, read = next(trainer_reads)
        releases.release(version, f"h{version}", _write_weights, buffer_selected=read)

    sampler.on_sleep = trainer_runs
    assert sampler.loop.run() == 5
    buffer = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=2)
    assert [e.behavior_version for e in buffer._entries] == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
    assert sampler.served == [1, 2]
    assert sampler.names().count("rl_sampler_backlog_full") == 2
    assert buffer.data_ended and sampler.names()[-1] == "rl_sampler_data_end"


def test_lora_sampler_waits_for_the_first_release(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path))
    sampler = _Sampler(tmp_path, releases, max_backlog_groups=100, rounds=2)
    sampler.loop.require_release = True
    sampler.loop.loaded_fields = lambda: {"served_checksum": "s"}
    sampler.on_sleep = lambda: releases.release(0, "h0", _write_adapter, weights=LORA)
    assert sampler.loop.run() == 2
    assert sampler.sleeps == 1 and sampler.served == [0]
    names = sampler.names()
    assert names[:3] == ["rl_sampler_waiting_policy", "rl_sampler_policy_loaded",
                         "rl_sampler_policy_ready"]
    loaded = dict(sampler.events)["rl_sampler_policy_loaded"]
    assert (loaded["weights"], loaded["served_checksum"], loaded["seq"]) == (LORA, "s", 1)
    assert loaded["sha256"] == releases.latest().sha256


def test_sampler_throttle_keeps_min_round_seconds_between_round_starts(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path))
    sampler = _Sampler(tmp_path, releases, max_backlog_groups=100, rounds=3)
    now = [0.0]
    slept = []
    sampler.loop.clock = lambda: now[0]
    sampler.loop.min_round_s = 10.0
    sampler.loop.sleep = slept.append

    def generate(rid, inner=sampler.generate):
        now[0] += 4.0  # a round takes 4 s
        inner(rid)

    sampler.loop.generate = generate
    assert sampler.loop.run() == 3
    assert slept == [6.0, 6.0]  # not after the last round
    assert sampler.names().count("rl_sampler_throttle") == 2


def test_sampler_keeps_the_last_version_while_the_trainer_is_stopped(tmp_path):
    releases = PolicyReleaseStore(CheckpointStore(tmp_path))
    releases.release(3, "h3", _write_weights, buffer_selected=0)
    sampler = _Sampler(tmp_path, releases, max_backlog_groups=4, rounds=5)
    assert sampler.loop.run() == 2  # the cap holds; stopped while waiting
    buffer = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=2)
    assert {e.behavior_version for e in buffer._entries} == {3} and len(buffer) == 4
    assert sampler.names()[-1] == "rl_sampler_stopped" and not buffer.data_ended


# ---------------------------------------------------------------- engine load
class _Engine:
    def __init__(self, log, name, version_after=None):
        self.log, self.server_url, self.version, self.version_after = log, name, None, version_after

    async def update_weights_from_disk(self, model_path, weight_version=None):
        self.log.append(("load", self.server_url, model_path, weight_version))

    async def update_weight_version(self, version):
        self.log.append(("stamp", self.server_url, version))
        self.version = self.version_after or version

    async def get_weight_version(self):
        return self.version


class _Controller:
    def __init__(self, log, engines):
        self.log, self.engines = log, engines

    async def start_update_weights(self):
        self.log.append(("lock",))
        return SimpleNamespace(rollout_engines=self.engines, snapshot_cell_id_to_hashes={"c0": "x"})

    async def end_update_weights(self, snapshot_cell_id_to_hashes, failed_cell_ids):
        self.log.append(("end", snapshot_cell_id_to_hashes))

    async def abort_update_weights(self):
        self.log.append(("abort",))


def _loader(log, engines):
    executor = SimpleNamespace(set_weight_version=lambda v: log.append(("executor", v)))
    return si.EngineReleaseLoader(_Controller(log, engines), executor, asyncio.run)


def test_engine_load_runs_under_the_update_lock_in_publisher_order(tmp_path):
    log = []
    loader = _loader(log, [_Engine(log, "e0"), _Engine(log, "e1")])
    releases = PolicyReleaseStore(CheckpointStore(tmp_path))
    release = releases.release(2, "h2", _write_weights)
    loader(release, releases.resolve(release))
    path = str(releases.resolve(release))
    assert log == [("lock",), ("load", "e0", path, "2"), ("load", "e1", path, "2"),
                   ("stamp", "e0", "2"), ("stamp", "e1", "2"), ("end", {"c0": "x"}),
                   ("executor", 2)]
    log.clear()
    loader.stamp(0)  # base weights: version only
    assert [step[0] for step in log] == ["lock", "stamp", "stamp", "end", "executor"]


def _lora_loader(log, engines, bodies, staging=None):
    async def post(engine, endpoint, payload):
        log.append((endpoint, engine.server_url, payload.get("lora_path")))
        return {"success": True}

    async def warmup(engine, adapter, timeout_s):
        log.append(("warmup", engine.server_url, adapter))

    controller = _Controller(log, engines)

    async def check_weights(action):
        log.append(("checksum",))
        return bodies

    controller.check_weights = check_weights
    executor = SimpleNamespace(set_weight_version=lambda v: log.append(("executor", v)))
    async def probe(engine, adapter):
        log.append(("probe", engine.server_url))
        return {"logprob_sum": -1.5}

    return si.EngineReleaseLoader(controller, executor, asyncio.run, lora=True, post=post,
                                  warmup=warmup, flatten=lambda raw: raw, probe=probe,
                                  staging_root=staging)


def test_lora_engine_load_hot_swaps_the_adapter_and_reads_it_back(tmp_path):
    from yeto.rl.adapters.miles.publish import weight_view_digest

    log = []
    body = {"model.w": "base", "lora:miles_lora:q_proj:0:A": "a1"}
    staging = tmp_path / "staging"
    staging.mkdir()
    loader = _lora_loader(log, [_Engine(log, "e0"), _Engine(log, "e1")], [body, dict(body)],
                          staging=str(staging))
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    expected = weight_view_digest([body], lora=True)
    assert expected == weight_view_digest([{"lora:miles_lora:q_proj:0:A": "a1"}], lora=False)
    first = releases.release(0, "h0", _write_adapter, weights=LORA, engine_checksum=expected)
    loader(first, releases.resolve(first))
    # the engines load a local copy: no file on the store stays open (Modal Volume reload)
    (path,) = [str(p) for p in staging.iterdir()]
    assert (Path(path) / "adapter_model.safetensors").read_text() == "a"
    assert log == [("lock",), ("load_lora_adapter", "e0", path), ("load_lora_adapter", "e1", path),
                   ("stamp", "e0", "0"), ("stamp", "e1", "0"), ("end", {"c0": "x"}),
                   ("executor", 0), ("warmup", "e0", "miles_lora"), ("warmup", "e1", "miles_lora"),
                   ("checksum",), ("probe", "e0")]
    assert loader.last_checksum == expected and loader.last_probe == {"logprob_sum": -1.5}
    log.clear()
    second = releases.release(1, "h1", _write_adapter, weights=LORA)  # no trainer checksum
    loader(second, releases.resolve(second))
    assert [step[0] for step in log[:5]] == ["lock", "unload_lora_adapter", "unload_lora_adapter",
                                            "load_lora_adapter", "load_lora_adapter"]
    (served,) = [str(p) for p in staging.iterdir()]  # the v0 copy was removed after the unload
    assert served != path and log[3][2] == served
    third = releases.release(2, "h2", _write_adapter, weights=LORA, engine_checksum="other")
    with pytest.raises(br.SampleBufferRolloutError, match="the trainer published other"):
        loader(third, releases.resolve(third))
    full = releases.release(3, "h3", _write_weights)
    with pytest.raises(br.SampleBufferRolloutError, match="holds full weights"):
        loader(full, releases.resolve(full))


def test_probe_generate_digests_the_greedy_answer(monkeypatch):
    sent = []

    async def post(engine, endpoint, payload, timeout_s):
        sent.append((endpoint, payload["lora_path"], payload["sampling_params"]["temperature"]))
        return {"text": " 72", "meta_info": {"output_token_logprobs": [[-0.5, 1, None],
                                                                       [-0.25, 2, None]]}}

    monkeypatch.setattr(si, "_post_engine", post)
    answer = asyncio.run(si.probe_generate(SimpleNamespace(server_url="e0"), "miles_lora"))
    assert sent == [("generate", "miles_lora", 0.0)]
    assert (answer["logprob_sum"], answer["tokens"], answer["text"]) == (-0.75, 2, " 72")


def test_engines_without_a_served_adapter_give_no_lora_checksum():
    from yeto.rl.adapters.miles.publish import weight_view_digest

    assert weight_view_digest([{"model.w": "base"}], lora=True) is None
    assert weight_view_digest([], lora=False) is None
    lora = {"lora:miles_lora:q_proj:0:A": "a1"}
    assert weight_view_digest([lora, {"lora:miles_lora:q_proj:0:A": "a2"}], lora=True) is None
    assert weight_view_digest([{"model.w": "x"}], lora=False) is not None


def test_engine_load_aborts_the_lock_when_an_engine_disagrees(tmp_path):
    log = []
    loader = _loader(log, [_Engine(log, "e0"), _Engine(log, "e1", version_after="9")])
    with pytest.raises(br.SampleBufferRolloutError, match="1/2 rollout engines"):
        loader.stamp(1)
    assert log[-1] == ("abort",) and ("executor", 1) not in log
    with pytest.raises(br.SampleBufferRolloutError, match="no rollout engines"):
        _loader([], []).stamp(1)


# ---------------------------------------------------------------- trainer releases
class _State:
    def __init__(self, version, digest):
        self.policy_version, self._digest = version, digest

    def policy_tensor_hash(self):
        return self._digest


def test_releasing_publisher_releases_every_publish(tmp_path):
    published, exported, events = [], [], []
    inner = SimpleNamespace(publish=lambda state: published.append(state.policy_version) or "result",
                            verify_serving_policy="inner-attr")
    positions = iter([None, 6, None])
    publisher = si.ReleasingPublisher(
        inner, PolicyReleaseStore(CheckpointStore(tmp_path)),
        export=lambda v, d: exported.append((v, d.name)) or _write_weights(d),
        read_position=lambda: next(positions), emit=lambda e, **f: events.append((e, f)))
    assert publisher.publish(_State(0, "h0")) == "result"
    publisher.publish(_State(1, "h1"))
    publisher.publish(_State(1, "h1"))  # republished after a restart: no new release
    latest = PolicyReleaseStore(CheckpointStore(tmp_path)).latest()
    assert published == [0, 1, 1] and exported == [(0, "r1-v0"), (1, "r2-v1")]
    assert (latest.version, latest.buffer_selected) == (1, 6)
    assert [f["seq"] for e, f in events if e == "rl_policy_released"] == [1, 2]
    assert publisher.verify_serving_policy == "inner-attr"


def test_releasing_publisher_records_the_lora_adapter_checksum(tmp_path):
    from yeto.rl.adapters.miles.publish import weight_view_digest

    body = {"model.w": "base", "lora:miles_lora:q_proj:0:A": "a1"}
    inner = SimpleNamespace(publish=lambda state: None,
                            last_engine_checksums={"e0": body, "e1": dict(body)})
    events = []
    publisher = si.ReleasingPublisher(
        inner, PolicyReleaseStore(CheckpointStore(tmp_path)),
        export=lambda v, d: _write_adapter(d), read_position=lambda: 0,
        emit=lambda e, **f: events.append((e, f)), weights=LORA)
    publisher.publish(_State(0, "h0"))
    latest = PolicyReleaseStore(CheckpointStore(tmp_path)).latest()
    assert latest.weights == LORA and latest.engine_checksum == weight_view_digest([body], lora=True)
    assert events[0][1]["sha256"] == latest.sha256
    inner.last_engine_checksums = {"e0": {"model.w": "base"}}  # adapter never served
    publisher.publish(_State(1, "h1"))
    assert PolicyReleaseStore(CheckpointStore(tmp_path)).latest().engine_checksum is None


def test_wire_policy_releases_exports_only_the_adapter_in_lora_mode(tmp_path):
    from yeto.rl.adapters.miles.release_plugin import WRITE_LORA_ADAPTER

    driver = SimpleNamespace(publisher=SimpleNamespace(publish=lambda s: None),
                             emit=lambda event, **fields: None,
                             rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
    args = SimpleNamespace(lora_rank=8, yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
        role="trainer", store=str(tmp_path)))
    calls = []

    def run_plugin(fn_path, kwargs):
        calls.append((fn_path, kwargs))
        _write_adapter(Path(kwargs["path"]))

    actor = SimpleNamespace(run_plugin=run_plugin)
    wired = si.wire_policy_releases(driver, miles_args=args, actor_model=actor,
                                    runner=SimpleNamespace(run=lambda value: value))
    br._ACTIVE.pop(br.TRAINER, None)
    wired.publish(_State(0, "h0"))
    assert calls == [(WRITE_LORA_ADAPTER, {"path": str(tmp_path / RELEASE_DIR / "r1-v0")})]
    assert PolicyReleaseStore(CheckpointStore(tmp_path)).latest().weights == LORA


def _fake_adapter_library(mp, calls, *, plain_peft=True):
    """Upstream adapter library (hf_export.save_hf_model's ``adapter/`` write):
    ``single_lora_parametrization`` + ``write_{peft,sampler}_export`` under
    ``write_checkpoint_dir``; ``SnapshotPublisher`` writes models only."""
    import sys
    import types

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        mp.setitem(sys.modules, name, mod)
        return mod

    for name in ("miles", "miles.backends", "miles.backends.megatron_utils", "miles.backends.megatron_utils.lora",
                 "miles.backends.training_utils", "miles.backends.training_utils.checkpoint",
                 "miles.backends.training_utils.checkpoint.adapter", "miles.utils", "miles.utils.hf_utils"):
        mp.setitem(sys.modules, name, types.ModuleType(name))
    module("miles.backends.megatron_utils.lora.checkpoint",
           single_lora_parametrization=lambda slots, args: ("param", args.lora_rank))
    module("miles.backends.training_utils.checkpoint.adapter.adapter_dir",
           write_peft_export=lambda d, slots, slot, param, targets, *, lora_dropout: calls.append(
               ("peft", d, slot, param, targets, lora_dropout)),
           write_sampler_export=lambda d, slots, slot, param, targets, *, lora_dropout: calls.append(
               ("sampler", d, slot, param, targets, lora_dropout)))
    module("miles.backends.training_utils.checkpoint.adapter.adapter_exports",
           has_plain_peft_form=lambda param, targets: plain_peft)

    def write_checkpoint_dir(path, write, *, completion_marker=None):
        calls.append(("dir", path, completion_marker))
        write(path)

    module("miles.backends.training_utils.checkpoint.io", write_checkpoint_dir=write_checkpoint_dir)
    module("miles.utils.hf_utils.config", HF_EXPORT_COMPLETE_MARKER=".complete")


def test_release_plugin_writes_the_adapter_through_the_adapter_library(tmp_path):
    from yeto.rl.adapters.miles import release_plugin

    calls = []
    args = SimpleNamespace(lora_rank=8, lora_dropout=0.0, offload_train=False)
    slots = SimpleNamespace(bf16_adapter_key_style="peft", targets="TARGETS")
    with pytest.MonkeyPatch.context() as mp:
        _fake_adapter_library(mp, calls)
        out = release_plugin.write_lora_adapter(SimpleNamespace(adapter_slots=slots, args=args), path=str(tmp_path))
    assert out == {"path": str(tmp_path), "layout": "peft"}
    assert calls == [("dir", tmp_path, ".complete"), ("peft", tmp_path, 0, ("param", 8), "TARGETS", 0.0)]
    # the sampler layout: asked for by the slots, or when there is no plain PEFT form
    for style, plain in (("sampler", True), ("peft", False)):
        calls.clear()
        with pytest.MonkeyPatch.context() as mp:
            _fake_adapter_library(mp, calls, plain_peft=plain)
            out = release_plugin.write_lora_adapter(
                SimpleNamespace(adapter_slots=SimpleNamespace(bf16_adapter_key_style=style, targets="T"), args=args),
                path=str(tmp_path))
        assert out["layout"] == "sampler" and calls[1][0] == "sampler"
    # an asleep colocated actor: groups reloaded, memory saver disabled, groups destroyed
    import sys
    calls = []

    class _Saver:
        def disable(self):
            import contextlib

            @contextlib.contextmanager
            def cm():
                calls.append("disable")
                yield
                calls.append("enable")
            return cm()

    fake_pg = SimpleNamespace(reload_process_groups=lambda: calls.append("reload"),
                              destroy_process_groups=lambda: calls.append("destroy"))
    with pytest.MonkeyPatch.context() as mp:
        _fake_adapter_library(mp, calls)
        mp.setitem(sys.modules, "miles.utils.reloadable_process_group", fake_pg)
        mp.setitem(sys.modules, "torch_memory_saver", SimpleNamespace(torch_memory_saver=_Saver()))
        asleep = SimpleNamespace(args=SimpleNamespace(offload_train=True, lora_rank=8, lora_dropout=0.0),
                                 _asleep=True, adapter_slots=slots)
        release_plugin.write_lora_adapter(asleep, path=str(tmp_path))
    assert [c if isinstance(c, str) else c[0] for c in calls] == ["reload", "disable", "dir", "peft", "enable", "destroy"]
    with pytest.raises(RuntimeError, match="adapter slots"):
        release_plugin.write_lora_adapter(SimpleNamespace(adapter_slots=None), path="x")


def test_wire_policy_releases_only_on_a_trainer_island(tmp_path):
    driver = SimpleNamespace(publisher=SimpleNamespace(publish=lambda s: None),
                             emit=lambda event, **fields: None,
                             rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
    assert si.wire_policy_releases(driver, miles_args=SimpleNamespace(), actor_model=None,
                                   runner=None) is None
    args = SimpleNamespace(yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
        role="trainer", store=str(tmp_path), release_inline=True))
    calls = []
    actor = SimpleNamespace(export_hf=lambda rollout_id, path: calls.append((rollout_id, path)))
    runner = SimpleNamespace(run=lambda value: value)
    wired = si.wire_policy_releases(driver, miles_args=args, actor_model=actor, runner=runner)
    assert driver.publisher is wired and wired.staging is None
    br._ACTIVE.pop(br.TRAINER, None)
    wired.publish(_State(0, "h0"))  # the base policy: the samplers' engines start with it
    assert calls == []
    wired.publish(_State(1, "h1"))
    assert calls == [(1, str(tmp_path / RELEASE_DIR / "r1-v1"))]


def test_a_trainer_island_stages_full_releases_and_uploads_them_in_the_background(tmp_path):
    """Default trainer island: every rank writes the export into a local staging
    directory (the release plugin); a background thread puts it into the store,
    then LATEST; the staging directory is removed; the driver drains the last one."""
    import threading

    events = []
    driver = SimpleNamespace(publisher=SimpleNamespace(publish=lambda s: None),
                             emit=lambda event, **fields: events.append((event, fields)),
                             rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
    store = tmp_path / "store"
    args = SimpleNamespace(yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
        role="trainer", store=str(store)))
    plugin_calls, gate = [], threading.Event()

    def run_plugin(fn_path, kwargs):
        plugin_calls.append((fn_path, kwargs["rollout_id"]))
        Path(kwargs["path"], "model.safetensors").write_bytes(b"w" * (kwargs["rollout_id"] + 1))
        return [{"writers": "all"}]

    actor = SimpleNamespace(run_plugin=run_plugin)
    runner = SimpleNamespace(run=lambda value: value)
    staging = tmp_path / "staging"
    wired = si.wire_policy_releases(driver, miles_args=args, actor_model=actor, runner=runner,
                                    environ={si.STAGING_ENV: str(staging)})
    br._ACTIVE.pop(br.TRAINER, None)
    original = wired.releases.release_staged

    def slow_release(*a, **k):
        assert gate.wait(10)  # the upload runs after publish returned
        return original(*a, **k)

    wired.releases.release_staged = slow_release
    wired.publish(_State(1, "h1"))
    assert plugin_calls == [(WRITE_FULL_CHECKPOINT, 1)]
    assert wired.releaser.busy and not (store / RELEASE_DIR / "LATEST.json").exists()
    read_from_thread = []
    wired.read_position_from_thread = lambda: read_from_thread.append(1) or 64
    gate.set()
    wired.publish(_State(2, "h2"))  # waits for v1's upload, then stages v2
    wired.drain_releases()
    latest = PolicyReleaseStore(CheckpointStore(store)).latest()
    assert (latest.seq, latest.version, latest.files) == (2, 2, {"model.safetensors": 3})
    assert latest.buffer_selected == 64 and read_from_thread == [1, 1]  # read on the upload thread
    assert sorted(p.name for p in (store / RELEASE_DIR).iterdir()) == ["LATEST.json", "r1-v1", "r2-v2"]
    assert list(staging.iterdir()) == []
    released = [f for e, f in events if e == "rl_policy_released"]
    assert [f["policy_version"] for f in released] == [1, 2] and all(f["staged"] for f in released)
    assert {"stage_export_s", "wait_previous_s", "upload_s", "latest_s"} <= set(released[1]["release_timings"])
    assert released[1]["visible_at"] >= released[1]["released_at"]
    exported = []
    driver.publisher = SimpleNamespace(publish=lambda s: None)
    fallback = si.wire_policy_releases(
        driver, miles_args=args, runner=runner,
        actor_model=SimpleNamespace(export_hf=lambda rollout_id, path: exported.append(rollout_id)),
        environ={si.STAGING_ENV: str(staging), si.STAGED_EXPORT_ENV: "miles"})
    br._ACTIVE.pop(br.TRAINER, None)
    fallback.export(3, staging)
    assert exported == [3] and fallback.staging == staging  # still staged, Miles writes


def test_a_failed_background_upload_fails_the_next_publish(tmp_path):
    from yeto.rl.engine.policy_release import BackgroundReleaser, PolicyReleaseError

    releaser = BackgroundReleaser()

    def fail():
        raise OSError("disk gone")

    releaser.submit(fail)
    with pytest.raises(PolicyReleaseError, match="disk gone"):
        releaser.submit(lambda: None)
    assert releaser.drain() >= 0.0  # the error is reported once


def test_a_failed_background_upload_is_logged_at_once_with_node_release_and_error(capsys):
    """The error waits for the next publish, which may never come (the trainer dies on a
    buffer read of the same network first): the upload thread prints it at once (11.17)."""
    import socket

    from yeto.rl.engine.object_store import ObjectStoreError
    from yeto.rl.engine.policy_release import BackgroundReleaser

    releaser = BackgroundReleaser()

    def fail():
        raise ObjectStoreError("1 of 9 files did not upload (first policy-releases/r9-v8/model-00003.safetensors: "
                               "EndpointConnectionError: Could not connect)")

    releaser.submit(fail, label="v8")
    releaser._thread.join()  # the upload ended; nobody called wait() yet
    err = capsys.readouterr().err
    assert (f"[yeto-release] background policy release upload of v8 failed on node {socket.gethostname()}: "
            "ObjectStoreError: 1 of 9 files did not upload (first policy-releases/r9-v8/model-00003.safetensors"
            ) in err
    assert "Traceback" in err


# ---------------------------------------------------------------- group identity
def test_groups_from_restarted_samplers_get_unique_buffer_identities(tmp_path):
    """Two sampler processes (a restart) both number their groups from 0; the
    trainer's batch has unique group and sample indexes, the same on a re-read."""
    for sampler_id in ("island0-a", "island0-b"):
        writer = br.GroupWriter(FileSampleBuffer(CheckpointStore(tmp_path), batch_size=2), sampler_id)
        for g in range(2):
            writer.write(_group(g, 1), group_key=f"r0-g{g}")
    reader = br.BatchReader(FileSampleBuffer(CheckpointStore(tmp_path), batch_size=4),
                            max_policy_age=1, wait_s=0.0, poll_s=0.0)
    taken, _ = reader.take(0, 4, current_version=1)
    groups = [br.renumber_group(g, position=pos, samples_per_group=2) for pos, g in taken]
    assert [s["group_index"] for g in groups for s in g] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert [s["index"] for g in groups for s in g] == list(range(8))
    assert groups[2][0]["metadata"]["yeto_sampler_identity"] == {"group_index": 0, "index": 0}
    reader.reset(0)
    again, _ = reader.take(1, 4, current_version=1)
    assert [pos for pos, _ in again] == [pos for pos, _ in taken]
    with pytest.raises(br.SampleBufferRolloutError, match="samples per group 1"):
        br.renumber_group(taken[0][1], position=0, samples_per_group=1)


def test_sampler_debug_rollout_only_is_not_a_placement_rewrite():
    """Seen on a GPU run: a fixed-partition sampler island asked
    for --debug-rollout-only and was refused as a rewritten placement."""
    import dataclasses

    from yeto.rl.adapters.miles import config as mc
    from yeto.rl.adapters.miles.placement import PlacementRewriteError

    launch = mc.translate_run_config(_make_miles_config(), _algorithm_spec())
    ns = SimpleNamespace(use_session_server=False, partial_rollout=False, indep_dp=False,
                         debug_rollout_only=True, colocate=launch.placement.kind == "colocated",
                         actor_num_nodes=1, actor_num_gpus_per_node=launch.placement.trainer_gpus,
                         rollout_num_gpus=launch.placement.rollout_gpus)
    with pytest.raises(PlacementRewriteError, match="debug_rollout_only=True"):
        mc.validate_parsed_args(ns, launch, num_cells=lambda _a: 1)
    sampler = dataclasses.replace(launch, argv=(*launch.argv, mc.SAMPLER_ONLY_FLAG))
    mc.validate_parsed_args(ns, sampler, num_cells=lambda _a: 1)


def _make_miles_config():
    from tests.test_rl_miles_adapter_config import make_config

    return make_config()


def _algorithm_spec():
    from yeto.rl.engine.algorithm import AlgorithmSpec

    return AlgorithmSpec()


def test_ray_metadata_sink_discard_drops_every_record():
    from yeto.rl.adapters.miles.rollout import RayMetadataSink

    class _Actor:
        class take_all:
            @staticmethod
            def remote():
                return ["a", "b"]

    sink = RayMetadataSink.__new__(RayMetadataSink)
    sink._ray = SimpleNamespace(get=lambda x: x)
    sink._actor = _Actor()
    assert sink.discard() == 2


def test_lora_loader_of_a_convertible_node_unloads_the_boot_adapter_first(tmp_path):
    log = []
    body = {"lora:miles_lora:q_proj:0:A": "a1"}
    staging = tmp_path / "staging"
    staging.mkdir()
    loader = _lora_loader(log, [_Engine(log, "e0")], [body], staging=str(staging))
    assert si.EngineReleaseLoader(None, None, None, lora=True, adapter_loaded=True)._adapter_loaded
    assert not si.EngineReleaseLoader(None, None, None, adapter_loaded=True)._adapter_loaded
    loader._adapter_loaded = True  # what adapter_loaded=True sets
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    first = releases.release(1, "h1", _write_adapter, weights=LORA)
    loader(first, releases.resolve(first))
    assert [step[0] for step in log[:3]] == ["lock", "unload_lora_adapter", "load_lora_adapter"]


def test_wire_policy_releases_on_a_convertible_node(tmp_path):
    driver = SimpleNamespace(publisher=SimpleNamespace(publish=lambda s: None),
                             emit=lambda event, **fields: None,
                             rollout=SimpleNamespace(_in_executor=lambda fn, *a: fn(None, *a)))
    args = SimpleNamespace(lora_rank=8, yeto_rl_sample_buffer=sample_roles.SampleBufferConfig(
        role="convertible", store=str(tmp_path)))
    actor = SimpleNamespace(run_plugin=lambda fn_path, kwargs: _write_adapter(Path(kwargs["path"])))
    wired = si.wire_policy_releases(driver, miles_args=args, actor_model=actor,
                                    runner=SimpleNamespace(run=lambda value: value))
    assert driver.publisher is wired
    br._ACTIVE.pop(br.TRAINER, None)
    wired.publish(_State(0, "h0"))
    assert PolicyReleaseStore(CheckpointStore(tmp_path)).latest().weights == LORA


def test_convertible_nodes_get_a_backlog_cap_at_least_one_start_wave():
    node = SimpleNamespace(rl_sample_role="convertible", rl_resume_store="/mnt/store",
                           rl_max_policy_age=3)
    # default: max(4, a_hard + 2) rounds; the start rule fires at up to a_hard + 1 rounds
    assert sample_roles.resolve(node, groups_per_round=4).max_backlog_groups == 20
    node.rl_max_policy_age = 1
    assert sample_roles.resolve(node, groups_per_round=4).max_backlog_groups == 16
    node.rl_sampler_max_backlog_rounds = 2
    assert sample_roles.resolve(node, groups_per_round=4).max_backlog_groups == 8
    launch = _launch_args(rl_sample_role="convertible", rl_convertible_node="island0",
                          rl_max_policy_age=2, rl_sampler_max_backlog_rounds=2)
    with pytest.raises(ValueError, match="at least 3"):
        sample_roles.check_launch(launch)
    launch.rl_sampler_max_backlog_rounds = 3
    sample_roles.check_launch(launch)


def test_the_rollout_executor_is_called_from_the_upload_thread_without_the_event_loop(monkeypatch):
    """The staged-release upload thread reads the trainer's buffer position through
    the Ray reference itself: the driver's event loop may be running meanwhile."""
    import sys
    import threading

    from yeto.rl.adapters.miles.rollout import MilesRolloutPool

    class ActorHandle:  # the Ray actor handle type name _executor_target looks for
        __ray_call__ = SimpleNamespace(remote=lambda fn, *a: ("ref", fn, a))

    got = []
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(
        get=lambda ref: got.append(threading.current_thread().name) or ref[1](None, *ref[2])))
    pool = MilesRolloutPool.__new__(MilesRolloutPool)
    pool._executor = ActorHandle()
    pool._run = lambda value: (_ for _ in ()).throw(AssertionError("the event loop was driven"))
    worker = threading.Thread(target=lambda: got.append(pool._in_executor_from_thread(
        lambda executor, x: x + 1, 41)), name="upload")
    worker.start()
    worker.join()
    assert got == ["upload", 42]
    local = MilesRolloutPool.__new__(MilesRolloutPool)
    local._executor = SimpleNamespace(data_source="source")
    assert local._in_executor_from_thread(lambda executor: executor.data_source) == "source"


# ---------------------------------------------------------------- upstream TrainParallelConfig
def test_sampler_train_parallel_config_names_every_upstream_field(monkeypatch):
    """Upstream ``RolloutExecutor.set_train_parallel_config`` takes a pydantic
    ``miles.utils.dp_schedule.TrainParallelConfig`` whose six fields are all required
    (``postprocess_rollout_data`` reads them as attributes); the sampler is DP=1."""
    import sys
    import types

    upstream_fields = ("dp_size", "cp_size", "vpp_size", "microbatch_group_size_per_vp_stage",
                       "independent_dp", "supports_precomputed_schedule")
    assert tuple(si.SAMPLER_TRAIN_PARALLEL_CONFIG) == upstream_fields
    assert si.SAMPLER_TRAIN_PARALLEL_CONFIG["dp_size"] == 1

    class TrainParallelConfig:  # strict: every field, no extras (FrozenStrictBaseModel)
        def __init__(self, **fields):
            assert set(fields) == set(upstream_fields), fields
            self.__dict__.update(fields)

    for name in ("miles", "miles.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = types.ModuleType("miles.utils.dp_schedule")
    module.TrainParallelConfig = TrainParallelConfig
    monkeypatch.setitem(sys.modules, "miles.utils.dp_schedule", module)
    config = si.sampler_train_parallel_config()
    assert (config.dp_size, config.cp_size, config.independent_dp) == (1, 1, False)
