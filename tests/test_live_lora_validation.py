"""Streaming groups may keep sampling during a live load, but commit only after validation."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_agentic_round_streaming import (
    AgenticRound, CheckpointStore, EngineSamplerConfig, FakeEngine, FileSampleBuffer, GROUP_EVENT,
    Harness, N, PolicyReleaseStore, Prompts, Recorder, SamplingParams, _entries, _wait, build_engine_sampler,
)
from yeto.rl.engine.engine_sampler_entry import SamplerSpecError, wait_for_lora_seed
from yeto.rl.engine.policy_release import FULL, LORA, PolicyRelease, ReleaseIncomplete, ReleaseNotLoaded
from yeto.rl.engine.sampler_checks import PostLoadChecks, SamplerLoadFatal


class DelayedProbe(PostLoadChecks):
    def __init__(self, verdict=True):
        super().__init__(fixed_prompts=[])
        self.verdict = verdict
        self.entered, self.finish = Event(), Event()

    def run(self, engine, *, expected_experts):
        if engine.served_version() != 1:
            return []
        self.entered.set()
        assert self.finish.wait(10)
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return [{"name": "probe", "passed": self.verdict}]


def config():
    return EngineSamplerConfig(sampler_id="s", num_rollouts=2, max_backlog_groups=100,
                               sampling=SamplingParams(max_tokens=8, n=N), max_prompt_tokens=1024,
                               live_poll_s=0.005, poll_s=0.01)


def island_at(tmp_path, harness, probes, stop=lambda: False):
    def make(engine, writer, **kw):
        return AgenticRound(engine, writer, recorder=Recorder(engine), harness=harness, max_in_flight=N * 3,
                            max_response_len=64, min_samples=1, task_defaults={"provider": "docker"},
                            weight_switch="live", wait_s=0.005, **kw)

    engine = FakeEngine()
    engine.updates_during_generation = True
    store = CheckpointStore(tmp_path)
    prompts = Prompts({0: ["before"], 1: ["during"], 2: ["after"]})
    events = []
    island = build_engine_sampler(config(), engine=engine, releases=PolicyReleaseStore(store),
                                  buffer=FileSampleBuffer(store, batch_size=1), prompts=prompts,
                                  emit=lambda name, **kw: events.append((name, kw)), reward=Mock(),
                                  checks=probes, make_round=make, should_stop=stop)
    return island, events


@pytest.mark.parametrize("verdict", [True, False, RuntimeError("probe died")])
def test_validate_before_commit_across_reload_and_recovery(tmp_path, verdict):
    probes = DelayedProbe(verdict)
    harness = Harness({"during": 0, "after": 0})
    harness.gates["before"] = Event()
    island, events = island_at(tmp_path, harness, probes)
    rnd, loader = island.round, island.loader
    try:
        rnd(0)
        _wait(lambda: len(harness.started) == N, timeout=3)
        with ThreadPoolExecutor(2) as workers:
            switch = workers.submit(loader._serve, None, None, 1, first=False)
            try:
                assert probes.entered.wait(2) and loader.validation_pending()
                # A second group can start and finish before the probe returns.
                rnd(1)
                harness.gates["before"].set()
                flushing = workers.submit(rnd.flush)
                _wait(lambda: len(rnd._finished) == 2, timeout=3)
                assert not flushing.done() and not _entries(tmp_path)[0]
            finally:
                probes.finish.set()
            if verdict is True:
                switch.result(3)
                assert loader.weights_state() == (True, 0)
            else:
                with pytest.raises(RuntimeError if isinstance(verdict, Exception) else ReleaseNotLoaded):
                    switch.result(3)
                assert loader.weights_state() == (False, 1)
                # Recovery must never erase the failed generation's mark.
                loader._serve(None, None, 2, first=False)
                assert loader.weights_state() == (True, 1)
            flushing.result(3)
        assert not loader.validation_pending()
        assert len(_entries(tmp_path)[0]) == (2 if verdict is True else 0)
        if verdict is not True:
            rejected = [v for k, v in events if k == GROUP_EVENT]
            assert len(rejected) == 2
            assert all(not v["written"] for v in rejected)
        island.loop.unchecked_in_flight = True  # a prior failure in this round
        rnd(2)
        rnd.flush()
        assert _entries(tmp_path)[0][-1].sample_id == "s-r2-after"
    finally:
        harness.gates["before"].set()
        probes.finish.set()
        rnd.close()


def test_stop_does_not_wait_for_probe_or_publish_unchecked(tmp_path):
    stop = Event()
    probes = DelayedProbe()
    island, _ = island_at(tmp_path, Harness({"before": 0}), probes, stop.is_set)
    try:
        with ThreadPoolExecutor(2) as workers:
            switch = workers.submit(island.loader._serve, None, None, 1, first=False)
            try:
                assert probes.entered.wait(2)
                island.round(0)
                flushing = workers.submit(island.round.flush)
                _wait(lambda: island.round._finished, timeout=2)
                stop.set()
                flushing.result(2)
                assert not _entries(tmp_path)[0] and island.loader.validation_pending()
            finally:
                probes.finish.set()
            switch.result(2)
    finally:
        island.round.close()


def test_fatal_refresh_exits_with_active_requests(tmp_path):
    harness = Harness()
    harness.gates["before"] = Event()
    island, _ = island_at(tmp_path, harness, DelayedProbe())
    try:
        island.round(0)
        _wait(lambda: len(harness.started) == N, timeout=2)
        island.loop._load_newest = Mock(side_effect=SamplerLoadFatal("fatal live switch"))
        with pytest.raises(SamplerLoadFatal, match="fatal live switch"):
            with island.loop._live_refresh():
                island.round.flush()
        assert not _entries(tmp_path)[0]
    finally:
        harness.gates["before"].set()
        island.round.close()


def test_shutdown_interrupts_live_probe_before_join(tmp_path):
    stop, interrupted = Event(), Event()
    probes = DelayedProbe()
    island, _ = island_at(tmp_path, Harness({"before": 0}), probes, stop.is_set)

    def interrupt_server():
        # Simulate a pending HTTP check that returns only on server shutdown.
        interrupted.set()
        probes.finish.set()

    def refresh(*, in_flight):
        assert in_flight
        island.loader._serve(None, None, 1, first=False)

    def run():
        with island.loop._live_refresh():
            assert probes.entered.wait(2)
            island.round(0)
            island.round.flush()

    island.loader.engine.stop = interrupt_server
    island.loop._load_newest = refresh
    try:
        with ThreadPoolExecutor(1) as workers:
            worker = workers.submit(run)
            try:
                _wait(lambda: island.round._finished, timeout=3)
                stop.set()
                worker.result(2)
                assert interrupted.is_set() and not island.loader.validation_pending()
                assert not _entries(tmp_path)[0]
            finally:
                probes.finish.set()
    finally:
        island.round.close()


def test_seed_wait_retries_empty_and_incomplete_publication(tmp_path):
    releases, events = Mock(), Mock()
    seed = PolicyRelease(1, 0, "seed", "seed", weights=LORA)
    releases.latest.side_effect = [None, seed, seed]
    releases.resolve.side_effect = [ReleaseIncomplete("publishing"), tmp_path]
    slept = []
    seeded = wait_for_lora_seed(config(), releases, events, lambda: False, sleep=slept.append)
    assert len(slept) == 2 and seeded.require_release
    assert seeded.initial_lora_release is seed and seeded.initial_lora_dir == tmp_path
    assert wait_for_lora_seed(seeded, releases, events, lambda: False) == seeded
    assert releases.latest.call_count == 3


def test_seed_wait_is_interruptible_and_refuses_full_release():
    releases, stop = Mock(), Event()
    releases.latest.return_value = None
    assert wait_for_lora_seed(config(), releases, Mock(), stop.is_set, sleep=lambda _: stop.set()) is None
    releases.latest.return_value = PolicyRelease(1, 0, "base", "base", weights=FULL)
    with pytest.raises(SamplerSpecError, match="LoRA seed"):
        wait_for_lora_seed(config(), releases, Mock(), lambda: False)
    releases.resolve.assert_not_called()


def _publish(releases, version):
    return releases.release(version, f"policy-{version}",
                            lambda d: (d / "adapter_model.safetensors").write_bytes(bytes([version])),
                            weights=LORA)


def _replacement(tmp_path, *, during_start=None):
    store = CheckpointStore(tmp_path)
    releases = PolicyReleaseStore(store, keep=1)
    _publish(releases, 17)
    bound = wait_for_lora_seed(config(), releases, Mock(), lambda: False)
    engine = FakeEngine()
    engine.supports_lora_hotload = engine.requires_lora_seed = engine.updates_during_generation = True
    start = engine.start

    def start_base(directory, version):
        if during_start:
            during_start(releases, bound)
        return start(directory, version)

    engine.start = Mock(side_effect=start_base)
    engine.load_lora_adapter = engine.load
    island = build_engine_sampler(bound, engine=engine, releases=releases,
                                  buffer=FileSampleBuffer(store, batch_size=1), prompts=Mock(),
                                  emit=Mock(), reward=Mock(), checks=PostLoadChecks(fixed_prompts=[]),
                                  sleep=lambda _: pytest.fail("unexpected admission wait"))
    return island, releases, engine


@pytest.mark.parametrize("new_version", [20, 11])
def test_replacement_loads_latest_seq_after_initial_directory_pruned(tmp_path, new_version):
    def publish(releases, bound):
        _publish(releases, new_version)
        assert not bound.initial_lora_dir.exists()

    island, releases, engine = _replacement(tmp_path, during_start=publish)
    assert [v for _, v in engine.loads] == [0, new_version]
    assert island.follower.release == releases.latest()
    assert island.follower.version == engine.served_version() == new_version
    assert island.loop._admit(0)
    assert engine.start.call_count == 1 and island.follower.counters.loaded == 0


def test_rollback_after_rejected_live_update_restarts_and_admits(tmp_path, monkeypatch):
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    island, releases, engine = _replacement(tmp_path)
    original = island.follower.release
    _publish(releases, 20)
    island.loader.checks.run = Mock(side_effect=[[{"name": "probe", "passed": False}], []])
    with pytest.raises(ReleaseNotLoaded):
        island.follower.refresh()
    assert island.follower.release == original and not island.loader.ready
    assert engine.served_version() == 20
    rollback = _publish(releases, 17)
    assert rollback.policy_hash == original.policy_hash and rollback.seq > original.seq
    assert island.follower.pending_seq() == rollback.seq
    assert island.loop._admit(1)
    assert engine.start.call_count == 2 and [v for _, v in engine.loads] == [0, 17, 20, 0, 17]
    assert island.loader.ready and island.follower.counters.adopted == 0
    assert island.follower.release == rollback and engine.served_version() == 17
    assert island.loader.can_adopt(17) and not island.loader.can_adopt(20)


def test_sglang_process_restarts_before_rollback_admission(tmp_path, monkeypatch):
    """Use the real adapter, mocking only process spawning and the server HTTP wire."""
    from yeto.rl.adapters.sampler_engines import from_spec

    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")
    section = from_spec.deepseek_v41_b200(tmp_path)
    section["options"].update(live_update=True, miles_live_lora=True)
    section["server"]["in_place_reload"] = True
    engine = from_spec.build(section)
    engine._metrics_probe = lambda args: False
    processes = [Mock(), Mock()]
    for process in processes:
        process.poll.return_value = None
        process.wait.return_value = 0
    engine._spawn = Mock(side_effect=processes)
    stamped = []

    def http(method, url, body, timeout):
        path = url.removeprefix(engine.config.url)
        if method == "GET":
            return 200, dict(tp_size=8, pp_size=1, dp_size=1, attn_dp_size=1, nnodes=1,
                             tokenizer_worker_num=1, enable_lora=True, disable_radix_cache=False,
                             enable_return_routed_experts=True)
        if path in ("/pause_generation", "/continue_generation"):
            return 200, {"status": "ok"}
        if path == "/load_lora_adapter":
            assert body["upsert"] is True
            return 200, {"success": True}
        assert path == "/update_weight_version"
        stamped.append(body["new_version"])
        return 200, {"success": True, "new_version": body["new_version"]}

    engine._http = http
    store = CheckpointStore(tmp_path)
    releases = PolicyReleaseStore(store, keep=1)
    _publish(releases, 17)
    seeded = wait_for_lora_seed(config(), releases, Mock(), lambda: False)
    island = build_engine_sampler(seeded, engine=engine, releases=releases,
                                  buffer=FileSampleBuffer(store, batch_size=1), prompts=Mock(),
                                  emit=Mock(), reward=Mock(), checks=PostLoadChecks(fixed_prompts=[]),
                                  sleep=lambda _: pytest.fail("rollback failed to restore sampler readiness"))
    try:
        _publish(releases, 20)
        island.loader.checks.run = Mock(side_effect=[[{"name": "probe", "passed": False}], []])
        with pytest.raises(ReleaseNotLoaded):
            island.follower.refresh()
        assert engine.served_version() == 20 and not island.loader.ready
        _publish(releases, 17)
        assert island.loop._admit(1)
        assert engine._spawn.call_count == 2 and engine._process is processes[1]
        processes[0].send_signal.assert_called_once()
        assert stamped == ["17", "20", "17"]
        assert island.loader.ready and engine.served_version() == island.follower.version == 17
    finally:
        engine.stop()


@pytest.mark.parametrize("retired,fenced,wait,elapsed", [
    (True, False, None, 0), (False, True, 60, 0), (False, False, 0, 0), (False, False, 10, 10),
])
def test_handoff_wait_respects_retirement_fence_and_zero(tmp_path, monkeypatch, retired, fenced, wait, elapsed):
    from yeto.rl.engine import engine_sampler_entry as entry, sampler_resume as resume

    data = SimpleNamespace(member_store=CheckpointStore(tmp_path), samples=None)
    spec = {"predecessor_retired": retired, "handoff_wait_s": wait}
    previous = SimpleNamespace(sampler_round={"sampler": "previous", "incarnation": "a",
                                               "rollout_id": 4, "last": True})
    original = resume.handoff_start
    clock = [0]

    def timed_handoff(*args, **kwargs):
        return original(*args, **kwargs, clock=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s))

    monkeypatch.setattr(resume, "handoff_start", timed_handoff)
    monkeypatch.setattr(entry, "predecessor_fenced", lambda *_: fenced)
    monkeypatch.setattr(entry, "predecessor_entries_of", lambda *_: [previous])
    assert entry.continue_predecessor(data, spec, object(), "previous", "new", Mock()) == 6
    assert clock[0] == elapsed and resume.handoff_requested(data.member_store, "previous")
