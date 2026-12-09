"""GroupProgressTable and group-blocking fast-lane scheduling (CPU).

Covers:
* Task 2.1: ``FastLaneConfig`` / ``parse_fast_lane_config`` validation,
  ``GroupProgressTable`` real-time progress tracking, remaining-trial /
  version-lag / age-s triggers, urgency ordering ``(-version_lag,
  remaining_trials, started_at)``, bounded concurrency share cap (``max_share``),
  per-group boost duration ceiling (``max_boost_s``) with permanent demotion and
  quota handoff, memory-bounded cleanup, ``call_hint``, and thread safety;
* Task 2.2: ``AgenticRound`` integration, ``agentic.fast_lane`` /
  ``session_host.engines.fast_lane`` static parsing and validation, L1 launch
  priority for retry tails and remaining slots, observability events
  (``rl_agentic_group`` / ``rl_sampler_engine_round``), and zero behavior delta
  when disabled;
* Task 2.3: ``RecordingBackend`` -> ``TurnSwitch`` -> ``EnginePool`` ->
  ``HostEngine`` -> ``VllmServerEngine`` fast-lane and ``priority`` propagation,
  priority wait-queue wakeup, ``reserve_slots`` routing with prefix-cache
  affinity preservation (``migrated=False`` / ``engine_migrations=0``),
  ``pass_vllm_priority`` byte-level body isolation, and orthogonality with
  prompt-group affinity and ``XhwGuard``.
"""

from __future__ import annotations

import asyncio
import copy
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from test_records_proxy import SIGNED, qwen, responses_body, user_item  # noqa: F401
from tests.test_session_host_spec import _section, _spec
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.adapters.sampler_engines.server import ServerConfig
from yeto.rl.adapters.sampler_engines.vllm_server import VllmOptions, VllmServerEngine
from yeto.rl.agentic import HarnessConfigError, TokenTurn, TrialVerdict
from yeto.rl.engine import agentic_round as ar
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine import session_host as sh
from yeto.rl.engine import xhw_guard as xg
from yeto.rl.engine.agentic_round import GROUP_EVENT, AgenticRound, group_provenance, sample_provenance
from yeto.rl.engine.buffer_payload import GroupWriter
from yeto.rl.engine.engine_pool import EnginePool, PoolStopped
from yeto.rl.engine.engine_sampler import ROUND_EVENT, PromptItem
from yeto.rl.engine.group_progress import (
    NORMAL_HINT,
    CallHint,
    FastLaneConfig,
    GroupProgressTable,
    parse_fast_lane_config,
)
from yeto.rl.engine.host_loader import HostEngine, ReleaseHold
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_engine import EngineUnavailable, Provenance, SamplingParams
from yeto.rl.engine.turn_switch import TurnSwitch
from yeto.rl.harness.gateway import records as records_mod
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder

SAMPLING = SamplingParams(max_tokens=4)
PROMPT = [[1, 2, 3]]
TASK = {"instance_id": "fix-git", "agent_name": "codex"}


class _Clock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


def _wait(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for condition"
        time.sleep(0.002)


class _PoolEngine(FakeEngine):
    """Fake pool member with controllable gate, entry order log, and priority capture."""

    pool_member = True
    reloads_in_place = True

    def __init__(self, name: str, *, reply_fn=None, accept_priority: bool = True,
                 order_log: list[tuple[str, int | None]] | None = None) -> None:
        super().__init__(token_reply=reply_fn or (lambda prompt, i: [int(prompt[0]), 9]), in_place=True)
        self.name = name
        self.up = True
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.entered_count = 0
        self.calls = 0
        self.priorities: list[int | None] = []
        self.order_log = order_log
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        if not accept_priority:
            self.generate_tokens = self._generate_no_priority  # type: ignore[method-assign]

    def _generate_no_priority(self, prompts, sampling, *, stop_token_ids=()):
        with self._cond:
            self.calls += 1
            self.entered_count += 1
            self.entered.set()
            self._cond.notify_all()
        if self.gate is not None:
            assert self.gate.wait(10)
        return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    def generate_tokens(self, prompts, sampling, *, stop_token_ids=(), priority: int | None = None):
        with self._cond:
            self.calls += 1
            self.entered_count += 1
            self.priorities.append(priority)
            if self.order_log is not None:
                self.order_log.append((f"{self.name}:{prompts[0][0]}", priority))
            self.entered.set()
            self._cond.notify_all()
        if self.gate is not None:
            assert self.gate.wait(10)
        return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    def wait_entered(self, count: int, timeout: float = 10.0) -> None:
        with self._cond:
            assert self._cond.wait_for(lambda: self.entered_count >= count, timeout=timeout)

    def healthy(self) -> bool:
        return self.up

    def check_health(self) -> None:
        if not self.up:
            raise EngineUnavailable(f"{self.name}: down")


# =============================================================================
# Task 2.1: GroupProgressTable, FastLaneConfig, starvation guards, thread safety
# =============================================================================

def test_fast_lane_config_defaults_and_validation():
    default = FastLaneConfig()
    assert default.enabled is False
    assert default.remaining_trials_threshold == 2
    assert default.version_lag_threshold is None
    assert default.age_s_threshold is None
    assert default.max_share == 0.25
    assert default.max_boost_s == 300.0
    assert default.priority_value == -1
    assert default.pass_vllm_priority is False
    assert default.reserve_slots == 0
    assert default.fast_lane_cap(16) == 4
    assert default.fast_lane_cap(2) == 1

    assert parse_fast_lane_config(None) == FastLaneConfig(enabled=False)
    assert parse_fast_lane_config(False) == FastLaneConfig(enabled=False)
    assert parse_fast_lane_config(True) == FastLaneConfig(enabled=True)
    assert parse_fast_lane_config({"enabled": False, "max_share": 0.5}).enabled is False
    assert parse_fast_lane_config({"remaining_trials_threshold": 1}).enabled is True

    for bad in [
        "yes",
        123,
        {"unknown_key": 1},
        {"enabled": "true"},
        {"remaining_trials_threshold": -1},
        {"remaining_trials_threshold": True},
        {"version_lag_threshold": 0},
        {"version_lag_threshold": False},
        {"age_s_threshold": 0},
        {"age_s_threshold": -5.0},
        {"age_s_threshold": float("inf")},
        {"max_share": 0.0},
        {"max_share": 1.5},
        {"max_share": True},
        {"max_boost_s": 0.0},
        {"max_boost_s": float("nan")},
        {"priority_value": True},
        {"priority_value": -1.5},
        {"pass_vllm_priority": 1},
        {"reserve_slots": -1},
        {"reserve_slots": True},
        # Even when disabled, invalid fields must be rejected statically.
        {"enabled": False, "max_share": 2.0},
    ]:
        with pytest.raises(ValueError):
            parse_fast_lane_config(bad)


def test_group_progress_remaining_trials_and_cleanup():
    clock = _Clock(10.0)
    table = GroupProgressTable(
        FastLaneConfig(enabled=True, remaining_trials_threshold=2, max_share=0.25),
        max_in_flight=16,
        clock=clock,
    )
    table.register_group("g0", rollout_id=0, total_trials=8)
    for _ in range(8):
        table.on_trial_start("g0", version=5, pool_version=5)
    prog = table.group("g0")
    assert prog is not None
    assert (prog.done_trials, prog.running_trials, prog.remaining_trials) == (0, 8, 8)
    assert not prog.fast_lane_active

    # 5 done, 3 remaining -> still above threshold 2.
    table.on_trial_done("g0", count=5, pool_version=5)
    assert not table.is_fast_lane("g0", pool_version=5)

    # 6 done, 2 running, 2 remaining -> enters candidate set and activates.
    table.on_trial_done("g0", count=1, pool_version=5)
    prog = table.group("g0")
    assert prog is not None
    assert (prog.done_trials, prog.running_trials, prog.remaining_trials) == (6, 2, 2)
    assert prog.fast_lane_active is True
    assert table.active_group_keys(pool_version=5) == ["g0"]

    # Remaining 2 trials finish -> immediately deactivates; remove_group cleans memory.
    table.on_trial_done("g0", count=2, pool_version=5)
    assert not table.is_fast_lane("g0", pool_version=5)
    popped = table.remove_group("g0", pool_version=5)
    assert popped is not None and popped.ever_promoted is True
    assert len(table) == 0
    assert table.group("g0") is None


def test_group_progress_version_lag_and_age_triggers_and_urgency_order():
    clock = _Clock(100.0)
    table = GroupProgressTable(
        FastLaneConfig(
            enabled=True,
            remaining_trials_threshold=2,
            version_lag_threshold=3,
            age_s_threshold=60.0,
            max_share=0.25,
        ),
        max_in_flight=16,  # cap = 4
        clock=clock,
    )
    # g_lag: 4 trials running, 0 done, started at v2; once pool_version=5, lag=3 triggers early rescue.
    table.register_group("g_lag", rollout_id=0, total_trials=4)
    for _ in range(4):
        table.on_trial_start("g_lag", version=2, pool_version=2)
    assert not table.is_fast_lane("g_lag", pool_version=4)  # lag 2 < 3
    assert table.is_fast_lane("g_lag", pool_version=5)  # lag 3 >= 3, cost 4 <= cap 4

    # Remove g_lag and test urgency ordering across 3 candidates competing for cap=2.
    table.remove_group("g_lag", pool_version=5)
    table.set_max_in_flight(8)  # cap = 2

    # g_age: started at t=100, lag=0, remaining=2 -> triggered by age at t=170
    table.register_group("g_age", rollout_id=1, total_trials=4)
    for _ in range(4):
        table.on_trial_start("g_age", version=5, pool_version=5)
    table.on_trial_done("g_age", count=2, pool_version=5)  # remaining=2

    clock.advance(10.0)
    # g_tail: started later at t=110, lag=0, remaining=1 -> fewer remaining beats g_age
    table.register_group("g_tail", rollout_id=2, total_trials=4)
    for _ in range(4):
        table.on_trial_start("g_tail", version=5, pool_version=5)
    table.on_trial_done("g_tail", count=3, pool_version=5)  # remaining=1

    clock.advance(10.0)
    # g_oldv: started at t=120, version=1 (lag=4 at pool_version=5), remaining=1 -> highest lag wins first!
    table.register_group("g_oldv", rollout_id=3, total_trials=4)
    for _ in range(4):
        table.on_trial_start("g_oldv", version=1, pool_version=5)
    table.on_trial_done("g_oldv", count=3, pool_version=5)  # remaining=1

    # Urgency order: g_oldv (lag=4, rem=1) -> g_tail (lag=0, rem=1) -> g_age (lag=0, rem=2).
    # With cap=2, g_oldv (1) + g_tail (1) = 2 fill the cap; g_age waits.
    assert table.active_group_keys(pool_version=5) == ["g_oldv", "g_tail"]
    assert not table.is_fast_lane("g_age", pool_version=5)

    # Pure age_s_threshold trigger with done_trials == 0:
    table.clear()
    table.set_max_in_flight(16)  # cap = 4
    table.register_group("g_slow", rollout_id=4, total_trials=3)
    for _ in range(3):
        table.on_trial_start("g_slow", version=5, pool_version=5)
    assert not table.is_fast_lane("g_slow", pool_version=5)
    clock.advance(60.0)
    assert table.is_fast_lane("g_slow", pool_version=5)


def test_group_progress_max_share_cap_and_max_boost_demotion():
    clock = _Clock(0.0)
    table = GroupProgressTable(
        FastLaneConfig(enabled=True, remaining_trials_threshold=2, max_share=0.25, max_boost_s=300.0),
        max_in_flight=16,  # cap = 4
        clock=clock,
    )
    # Create 5 blocked groups each with 7/8 done, 1 remaining.
    for idx in range(5):
        gkey = f"g{idx}"
        table.register_group(gkey, rollout_id=idx, total_trials=8)
        for _ in range(8):
            table.on_trial_start(gkey, version=1, pool_version=1)
        table.on_trial_done(gkey, count=7, pool_version=1)
        clock.advance(1.0)

    # First 4 groups fill cap=4; g4 must wait (INV-4).
    active = table.active_group_keys(pool_version=1)
    assert active == ["g0", "g1", "g2", "g3"]
    snap = table.snapshot(pool_version=1)
    assert snap["active_trials"] == 4 <= snap["cap"] == 4
    assert snap["candidate_groups"] == 5

    # Advance clock to t=300.0: g0 (promoted at t=0.0) hits max_boost_s=300.0 and is demoted,
    # immediately handing its quota to g4!
    clock.now = 300.0
    active_after = table.active_group_keys(pool_version=1)
    assert "g0" not in active_after
    assert active_after == ["g1", "g2", "g3", "g4"]
    g0 = table.group("g0")
    assert g0 is not None and g0.demoted is True and g0.fast_lane_active is False

    # Even when g1..g4 finish and quota is empty, demoted g0 stays demoted (no thrashing).
    for idx in range(1, 5):
        table.remove_group(f"g{idx}", pool_version=1)
    assert table.active_group_keys(pool_version=1) == []
    assert table.snapshot(pool_version=1)["demoted_groups_total"] == 1


def test_group_progress_call_hint_and_thread_safety():
    clock = _Clock(0.0)
    # pass_vllm_priority=False -> priority is always None.
    t_no_prio = GroupProgressTable(
        FastLaneConfig(enabled=True, remaining_trials_threshold=1, pass_vllm_priority=False),
        max_in_flight=8,
        clock=clock,
    )
    t_no_prio.register_group("g0", rollout_id=0, total_trials=2)
    t_no_prio.on_trial_start("g0", version=1)
    t_no_prio.on_trial_start("g0", version=1)
    assert t_no_prio.call_hint("g0", pool_version=1) == CallHint(fast_lane=False, priority=None)
    t_no_prio.on_trial_done("g0", count=1)
    assert t_no_prio.call_hint("g0", pool_version=1) == CallHint(fast_lane=True, priority=None)
    assert t_no_prio.call_hint(None, pool_version=1) == NORMAL_HINT

    # pass_vllm_priority=True -> fast lane gets priority_value (-2), normal gets 0, None gets None.
    t_prio = GroupProgressTable(
        FastLaneConfig(enabled=True, remaining_trials_threshold=1, priority_value=-2, pass_vllm_priority=True),
        max_in_flight=8,
        clock=clock,
    )
    t_prio.register_group("g0", rollout_id=0, total_trials=2)
    t_prio.on_trial_start("g0", version=1)
    t_prio.on_trial_start("g0", version=1)
    assert t_prio.call_hint("g0", pool_version=1) == CallHint(fast_lane=False, priority=0)
    t_prio.on_trial_done("g0", count=1)
    assert t_prio.call_hint("g0", pool_version=1) == CallHint(fast_lane=True, priority=-2)
    assert t_prio.call_hint(None, pool_version=1) == NORMAL_HINT

    # Concurrent readers/writers stress test (must not raise or exceed cap).
    table = GroupProgressTable(
        FastLaneConfig(enabled=True, remaining_trials_threshold=2, max_share=0.25, max_boost_s=10.0),
        max_in_flight=16,
    )
    errors: list[BaseException] = []

    def writer(tid: int) -> None:
        try:
            for i in range(40):
                gk = f"w{tid}:g{i}"
                table.register_group(gk, rollout_id=i, total_trials=4)
                for _ in range(4):
                    table.on_trial_start(gk, version=1, pool_version=2)
                table.on_trial_done(gk, count=3, pool_version=2)
                table.call_hint(gk, pool_version=2)
                table.on_trial_done(gk, count=1, pool_version=2)
                table.remove_group(gk, pool_version=2)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(150):
                snap = table.snapshot(pool_version=2)
                assert snap["active_trials"] <= snap["cap"]
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    threads.append(threading.Thread(target=reader))
    for th in threads:
        th.start()
    for th in threads:
        th.join(10.0)
    assert not errors
    assert len(table) == 0


# =============================================================================
# Task 2.2: AgenticRound integration, L1 retry priority, static parsing, events
# =============================================================================

class _StubRecorder:
    def __init__(self, engine: FakeEngine) -> None:
        self.engine = engine
        self.progress_table: Any = None
        self.zero_turn_ids: set[str] = set()

    def set_progress_table(self, table: Any) -> None:
        self.progress_table = table

    async def open(self, trajectory_id: str, sampling_params: Any, *, group_key: str | None = None) -> str:
        return f"http://unused/{trajectory_id}"

    async def close(self, trajectory_id: str) -> list[TokenTurn]:
        if trajectory_id in self.zero_turn_ids:
            return []
        v = self.engine.served_version()
        return [TokenTurn(prompt_ids=(1, 2), completion_ids=(3, 4), completion_logprobs=(-0.1, -0.2),
                          policy_version=v)]


def test_fast_lane_settings_static_parsing_and_session_host_checks():
    base = _spec(_section())
    assert ar.fast_lane_settings(base) is None

    disabled = copy.deepcopy(base)
    disabled["agentic"]["fast_lane"] = {"enabled": False, "max_share": 0.5}
    assert ar.fast_lane_settings(disabled) is None

    enabled = copy.deepcopy(base)
    enabled["agentic"]["fast_lane"] = {
        "enabled": True,
        "remaining_trials_threshold": 1,
        "version_lag_threshold": 2,
        "age_s_threshold": 120.0,
        "max_share": 0.3,
        "max_boost_s": 200.0,
        "priority_value": -2,
        "pass_vllm_priority": True,
        "reserve_slots": 1,
    }
    cfg = ar.fast_lane_settings(enabled)
    assert cfg is not None and cfg.enabled is True and cfg.reserve_slots == 1 and cfg.pass_vllm_priority is True
    assert sh.check_session_host_static(enabled) is not None

    # Disagreement between agentic.fast_lane and session_host.engines.fast_lane is refused.
    conflict = copy.deepcopy(enabled)
    conflict["session_host"]["engines"]["fast_lane"] = {"enabled": True, "max_share": 0.5}
    with pytest.raises(HarnessConfigError, match="differ"):
        ar.fast_lane_settings(conflict)
    with pytest.raises(sh.SessionHostError, match="differ"):
        sh.check_session_host_static(conflict)

    # Agreement between both locations passes.
    matching = copy.deepcopy(enabled)
    matching["session_host"]["engines"]["fast_lane"] = copy.deepcopy(enabled["agentic"]["fast_lane"])
    assert ar.fast_lane_settings(matching) == cfg
    parsed_host = sh.check_session_host_static(matching)
    assert parsed_host is not None and parsed_host.fast_lane == cfg

    # Invalid value in agentic.fast_lane rejected by check_prompts_static and check_session_host_static.
    bad = copy.deepcopy(base)
    bad["agentic"]["fast_lane"] = {"max_share": 0.0}
    with pytest.raises(HarnessConfigError):
        ar.fast_lane_settings(bad)
    with pytest.raises(sh.SessionHostError):
        sh.check_session_host_static(bad)
    with pytest.raises(entry.SamplerSpecError):
        entry.check_prompts_static(bad)

    # agent_engine_spec propagates pass_vllm_priority only when enabled.
    host_default = sh.parse_session_host(base)
    assert host_default is not None
    spec_default = sh.agent_engine_spec(base, host_default, host_default.static[0])
    assert "pass_vllm_priority" not in spec_default["engine"]["options"]

    spec_prio = sh.agent_engine_spec(enabled, sh.parse_session_host(enabled), host_default.static[0])
    assert spec_prio["engine"]["options"]["pass_vllm_priority"] is True


def test_agentic_round_fast_lane_retry_preempts_new_group_and_events(tmp_path: Path):
    """L1: g0 with 2/3 done and 1 infra-failed slot in retry_slots launches ahead of
    a queued started group g_mid and fresh group g_new when fast_lane is enabled."""
    engine = FakeEngine()
    engine.start(None, 1)
    events: list[tuple[str, dict[str, Any]]] = []
    launch_order: list[str] = []
    retry_gate = threading.Event()
    finish_gate = threading.Event()
    failed_once = {"g0_slot2": False}
    started_count = {"g0": 0, "g_mid": 0}
    g0_ready_to_retry = threading.Event()
    g_mid_started_one = threading.Event()

    recorder = _StubRecorder(engine)

    class _Harness:
        async def run(self, task, endpoint):
            tid = task.trajectory_id
            launch_order.append(tid)
            if "-g0-" in tid:
                started_count["g0"] += 1
                if tid.endswith("-2") and not failed_once["g0_slot2"]:
                    # Wait until g_mid has started 2 slots and g0's other 2 slots finish.
                    while not retry_gate.is_set():
                        await asyncio.sleep(0.002)
                    failed_once["g0_slot2"] = True
                    recorder.zero_turn_ids.add(tid)
                    # Infrastructure failure before any model call -> triggers retry!
                    return TrialVerdict(rewards={}, exception_type="EnvironmentStartTimeoutError",
                                        exception_message="sandbox start timed out")
                if "-a1" in tid:
                    # The retried tail of g0!
                    g0_ready_to_retry.set()
                    return TrialVerdict(rewards={"reward": 1.0})
                return TrialVerdict(rewards={"reward": 1.0})
            if "-g_mid-" in tid:
                started_count["g_mid"] += 1
                g_mid_started_one.set()
                while not finish_gate.is_set():
                    await asyncio.sleep(0.002)
                return TrialVerdict(rewards={"reward": 0.5})
            return TrialVerdict(rewards={"reward": 1.0})

    class _Prompts:
        def __call__(self, rollout_id: int):
            if rollout_id == 0:
                return [
                    PromptItem("g0", "task g0", metadata={"agent_task": dict(TASK)}),
                    PromptItem("g_mid", "task g_mid", metadata={"agent_task": dict(TASK)}),
                    PromptItem("g_new", "task g_new", metadata={"agent_task": dict(TASK)}),
                ]
            return []

    buffer = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)
    fl_cfg = FastLaneConfig(enabled=True, remaining_trials_threshold=1, max_share=0.5)
    rnd = AgenticRound(
        engine, GroupWriter(buffer, "s"), recorder=recorder, harness=_Harness(),
        max_in_flight=3, max_response_len=64, min_samples=1,
        task_defaults={"provider": "docker"}, prompts=_Prompts(),
        sampling=SamplingParams(max_tokens=8, n=3),
        emit=lambda ev, **f: events.append((ev, f)),
        provenance=Provenance("s", "cuda", "H100", "fake", "0", "bf16", "tp1"),
        infra_retries=1, infra_retry_backoff_s=0.0, wait_s=0.01,
        fast_lane=fl_cfg,
    )
    assert rnd.progress_table is not None

    def _drive():
        # Wait until g0's slots 0 & 1 finished and g_mid started 2 trials (so max_in_flight=3 is full:
        # 1 running from g0 slot 2 + 2 running from g_mid, while g_mid still has slot 2 in queue AND g_new is queued).
        _wait(lambda: g_mid_started_one.is_set() and started_count["g_mid"] >= 2)
        # Trigger infra failure on g0 slot 2 -> g0 has 2/3 done, 1 remaining (fast_lane active!),
        # and slot 2 enters retry_slots. Only 1 in-flight slot frees up; g0's retry MUST launch
        # before g_mid's remaining slot or g_new!
        retry_gate.set()
        _wait(lambda: g0_ready_to_retry.is_set())
        finish_gate.set()

    driver = threading.Thread(target=_drive, daemon=True)
    driver.start()
    try:
        rnd(0)
        rnd.flush()
    finally:
        driver.join(10.0)
        rnd.close()

    # Verify g0's retry (-a1) launched BEFORE g_mid's 3rd slot (-2) and before any g_new trial!
    retry_idx = next(i for i, tid in enumerate(launch_order) if "-g0-" in tid and "-a1" in tid)
    g_mid_slot2_idx = next(i for i, tid in enumerate(launch_order) if "-g_mid-" in tid and tid.endswith("-2"))
    g_new_idx = next(i for i, tid in enumerate(launch_order) if "-g_new-" in tid)
    assert retry_idx < g_mid_slot2_idx
    assert retry_idx < g_new_idx

    # Verify observability events and zero-leak cleanup.
    group_events = {f["prompt_id"]: f for ev, f in events if ev == GROUP_EVENT}
    assert group_events["g0"]["fast_lane"]["promoted"] is True
    assert group_events["g0"]["fast_lane"]["demoted"] is False
    round_events = [f for ev, f in events if ev == ROUND_EVENT]
    assert round_events and "fast_lane" in round_events[-1]["agentic"]
    assert round_events[-1]["agentic"]["fast_lane"]["promoted_groups_total"] >= 1
    assert len(rnd.progress_table) == 0


def test_agentic_round_disabled_fast_lane_has_zero_event_delta(tmp_path: Path):
    engine = FakeEngine()
    engine.start(None, 1)
    events: list[tuple[str, dict[str, Any]]] = []

    class _Harness:
        async def run(self, task, endpoint):
            return TrialVerdict(rewards={"reward": 1.0})

    class _Prompts:
        def __call__(self, rollout_id: int):
            return [PromptItem("p0", "task", metadata={"agent_task": dict(TASK)})] if rollout_id == 0 else []

    buffer = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)
    rnd = AgenticRound(
        engine, GroupWriter(buffer, "s"), recorder=_StubRecorder(engine), harness=_Harness(),
        max_in_flight=2, max_response_len=64, min_samples=1,
        task_defaults={"provider": "docker"}, prompts=_Prompts(),
        sampling=SamplingParams(max_tokens=8, n=2),
        emit=lambda ev, **f: events.append((ev, f)),
        provenance=Provenance("s", "cuda", "H100", "fake", "0", "bf16", "tp1"),
        wait_s=0.01,
    )
    assert rnd.progress_table is None
    try:
        rnd(0)
        rnd.flush()
    finally:
        rnd.close()

    group_events = [f for ev, f in events if ev == GROUP_EVENT]
    round_events = [f for ev, f in events if ev == ROUND_EVENT]
    assert len(group_events) == 1 and "fast_lane" not in group_events[0]
    assert len(round_events) >= 1 and all("fast_lane" not in f["agentic"] for f in round_events)


# =============================================================================
# Task 2.3: Gateway -> TurnSwitch -> EnginePool -> HostEngine -> VllmServerEngine
# =============================================================================

def test_engine_pool_priority_wait_queue_wakes_fast_lane_before_normal():
    """When an engine recovers from DOWN, a fast-lane waiter wakes and acquires
    the engine ahead of an earlier-arriving normal waiter."""
    order_log: list[tuple[str, int | None]] = []
    e0 = _PoolEngine("e0", order_log=order_log)
    pool = EnginePool({"e0": e0}, probe_interval_s=None, wait_limit_s=10.0, poll_s=1.0, threaded=False)
    pool.start(None, 5)
    pool.mark_down("e0", "outage")

    norm_done: dict[str, Any] = {}
    fast_done: dict[str, Any] = {}

    def run_norm():
        norm_done["route"] = pool.generate_tokens_routed(
            [[10, 20]], SAMPLING, affinity="t-norm", group_key="g-norm", fast_lane=False, priority=0).route

    def run_fast():
        fast_done["route"] = pool.generate_tokens_routed(
            [[99, 20]], SAMPLING, affinity="t-fast", group_key="g-fast", fast_lane=True, priority=-1).route

    t_norm = threading.Thread(target=run_norm, daemon=True)
    t_norm.start()
    _wait(lambda: pool.stats()["held_calls"] == 1)

    t_fast = threading.Thread(target=run_fast, daemon=True)
    t_fast.start()
    _wait(lambda: pool.stats()["held_calls"] == 2)

    # Bring e0 back UP: fast-lane waiter must wake and run first!
    pool.mark_up("e0")
    t_norm.join(10.0)
    t_fast.join(10.0)
    assert not t_norm.is_alive() and not t_fast.is_alive()
    assert norm_done["route"].engine_id == "e0"
    assert fast_done["route"].engine_id == "e0"
    assert order_log[0] == ("e0:99", -1)
    assert order_log[1] == ("e0:10", 0)
    assert pool.stats()["fast_lane_wait_wakeups"] >= 1
    assert pool.stats()["fast_lane_calls"] == 1
    pool.stop()


def test_engine_pool_priority_waiters_wake_on_stop():
    e0 = _PoolEngine("e0")
    pool = EnginePool({"e0": e0}, probe_interval_s=None, wait_limit_s=30.0, poll_s=5.0)
    pool.start(None, 5)
    pool.mark_down("e0", "down")
    err: list[BaseException] = []

    def wait_fast():
        try:
            pool.generate_tokens_routed(PROMPT, SAMPLING, fast_lane=True)
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)

    th = threading.Thread(target=wait_fast, daemon=True)
    th.start()
    _wait(lambda: pool.stats()["held_calls"] == 1)
    pool.stop()
    th.join(5.0)
    assert not th.is_alive()
    assert len(err) == 1 and isinstance(err[0], PoolStopped)


def test_engine_pool_reserve_slots_and_prefix_cache_affinity_preserved():
    """With reserve_slots=1 and group_overflow_inflight=3:
    1) normal sibling trials spill at inflight=2 (reserving 1 slot on e0);
    2) already-bound trajectory on e0 promoted to fast_lane STAYS on e0
       (migrated=False, engine_migrations=0) to preserve prefix cache;
    3) a new/retried fast-lane trajectory can spill to the lighter healthy peer."""
    e0 = _PoolEngine("e0")
    e1 = _PoolEngine("e1")
    pool = EnginePool(
        {"e0": e0, "e1": e1},
        probe_interval_s=None,
        group_affinity=True,
        group_overflow_inflight=3,
        fast_lane_reserve_slots=1,
    )
    pool.start(None, 5)

    # First call binds group g0 to e0 and trajectory t0 to e0.
    r0 = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t0", group_key="g0").route
    assert r0.engine_id == "e0" and not r0.migrated

    # Hold 2 normal calls in flight on e0 (hits normal effective cap 3 - 1 = 2).
    gate = threading.Event()
    e0.gate = gate
    hold_threads = []
    for k in ("t1", "t2"):
        th = threading.Thread(
            target=lambda aff=k: pool.generate_tokens_routed(PROMPT, SAMPLING, affinity=aff, group_key="g0"),
            daemon=True,
        )
        th.start()
        hold_threads.append(th)
    e0.wait_entered(3)  # 1 (r0) + 2 in flight on e0

    # A 3rd normal sibling trial of g0 sees e0 at 2 >= (3 - 1), so it spills to e1!
    r_norm_spill = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t3", group_key="g0", fast_lane=False).route
    assert r_norm_spill.engine_id == "e1" and not r_norm_spill.migrated

    # A new fast-lane trial of g0 sees e1 (inflight=0) strictly lighter than e0 (inflight=2),
    # so with reserve_slots > 0 it takes the low-concurrency peer e1 without overwriting primary.
    r_fast_new = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t4", group_key="g0", fast_lane=True).route
    assert r_fast_new.engine_id == "e1" and not r_fast_new.migrated

    # Meanwhile, already-bound t0 promoted to fast_lane STAYS on its healthy primary e0!
    bound_result: dict[str, Any] = {}

    def run_bound():
        bound_result["route"] = pool.generate_tokens_routed(
            PROMPT, SAMPLING, affinity="t0", group_key="g0", fast_lane=True).route

    t_bound = threading.Thread(target=run_bound, daemon=True)
    t_bound.start()
    e0.wait_entered(4)  # t0 entered e0!
    gate.set()
    for th in (*hold_threads, t_bound):
        th.join(10.0)

    assert bound_result["route"].engine_id == "e0"
    assert bound_result["route"].migrated is False
    assert pool.stats()["migrations"] == 0
    pool.stop()


def test_records_proxy_turn_switch_host_engine_priority_propagation(qwen):
    """End-to-end propagation: RecordingBackend -> TurnSwitch -> EnginePool -> HostEngine -> engine."""
    raw0 = _PoolEngine("e0")
    raw_legacy = _PoolEngine("e_legacy", accept_priority=False)
    hold = ReleaseHold()
    h0 = HostEngine(raw0, "e0", hold)
    h_legacy = HostEngine(raw_legacy, "e_legacy", hold)

    # HostEngine forwards priority when supported, omits when legacy.
    raw0.start(None, 1)
    raw_legacy.start(None, 1)
    h0.generate_tokens(PROMPT, SAMPLING, priority=-3)
    assert raw0.priorities == [-3]
    h_legacy.generate_tokens(PROMPT, SAMPLING, priority=-3)
    assert raw_legacy.calls == 1

    # Full gateway chain through TurnSwitch(EnginePool({HostEngine})).
    e_main = _PoolEngine("e0")
    pool = EnginePool({"e0": HostEngine(e_main, "e0", hold)}, probe_interval_s=None)
    pool.start(None, 7)
    switch = TurnSwitch(pool, wait_s=5.0)
    template = qwen
    table = GroupProgressTable(
        FastLaneConfig(enabled=True, remaining_trials_threshold=1, priority_value=-5, pass_vllm_priority=True),
        max_in_flight=8,
    )
    table.register_group("g-fast", rollout_id=0, total_trials=2)
    table.on_trial_start("g-fast", version=7)
    table.on_trial_start("g-fast", version=7)
    table.on_trial_done("g-fast", count=1)  # 1 remaining -> active fast lane!

    table.register_group("g-norm", rollout_id=1, total_trials=4)
    table.on_trial_start("g-norm", version=7)  # 4 remaining -> normal

    # Make the engine reply with valid assistant text under qwen template.
    stop_tok = template.spec.stop_tokens[0]
    e_main.token_reply = lambda prompt, i: list(template.encode(f"hello from model{stop_tok}"))

    proxy = RecordsProxy(switch, template, model="policy", signed_sampling=SIGNED, progress_table=table)
    recorder = ProxyTokenRecorder(proxy)
    assert recorder.proxy.backend.progress_table is table

    async def run_calls():
        proxy.open("traj-fast", group_key="g-fast")
        resp_f = await proxy.handle("responses", responses_body([user_item("hi")]), trajectory_id="traj-fast")
        assert resp_f["status"] == "completed"

        proxy.open("traj-norm", group_key="g-norm")
        resp_n = await proxy.handle("responses", responses_body([user_item("hi")]), trajectory_id="traj-norm")
        assert resp_n["status"] == "completed"

        # Sidecar call has no group_key -> receives no fast_lane and no priority.
        resp_sc = await proxy.handle("responses", responses_body([user_item("hi")]),
                                     trajectory_id="traj-fast", call_class="auxiliary")
        assert resp_sc["status"] == "completed"

    asyncio.run(run_calls())
    assert e_main.priorities == [-5, 0, None]
    assert pool.stats()["fast_lane_calls"] == 1
    assert table.group("g-fast").fast_lane_calls == 1
    assert table.group("g-fast").primary_engine_id == "e0"
    pool.stop()

    # Single non-routed engine (not EnginePool) also receives priority when pass_vllm_priority=True.
    single = _PoolEngine("solo")
    single.start(None, 3)
    single.token_reply = lambda prompt, i: list(template.encode(f"solo reply{stop_tok}"))
    proxy_single = RecordsProxy(single, template, model="policy", signed_sampling=SIGNED, progress_table=table)
    table.register_group("g-solo", rollout_id=2, total_trials=2)
    table.on_trial_start("g-solo", version=3)
    table.on_trial_start("g-solo", version=3)
    table.on_trial_done("g-solo", count=1)

    async def run_single():
        proxy_single.open("traj-solo", group_key="g-solo")
        resp = await proxy_single.handle("responses", responses_body([user_item("hi")]), trajectory_id="traj-solo")
        assert resp["status"] == "completed"

    asyncio.run(run_single())
    assert single.priorities == [-5]


def test_vllm_server_body_pass_vllm_priority_byte_isolation(tmp_path: Path):
    """INV-5: default pass_vllm_priority=False never adds 'priority' to /v1/completions;
    explicit pass_vllm_priority=True injects integer 'priority'."""
    cfg = ServerConfig(
        base_dir=str(tmp_path), card_model="H100", device_family="cuda",
        engine_version="vllm@0.9", precision="bf16", quant_scheme="bf16",
        topology="tp1", max_model_len=4096,
    )
    sampling = SamplingParams(max_tokens=16, temperature=0.7, top_p=0.95)

    # Default off: byte-identical body with or without priority argument.
    eng_off = VllmServerEngine(cfg, VllmOptions(tp=1))
    assert eng_off.options.pass_vllm_priority is False
    b_plain = eng_off._body([[1, 2, 3]], sampling)
    b_with_arg = eng_off._body([[1, 2, 3]], sampling, priority=-1)
    assert "priority" not in b_plain
    assert "priority" not in b_with_arg
    assert json.dumps(b_plain, sort_keys=True) == json.dumps(b_with_arg, sort_keys=True)

    # Verify generate_tokens request payload with pass_vllm_priority=False vs True.
    sent_off: list[dict[str, Any]] = []
    sent_on: list[dict[str, Any]] = []

    def fake_reply(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "choices": [{
                "index": 0, "text": "ok", "finish_reason": "stop",
                "logprobs": {"tokens": ["token_id:42"], "token_logprobs": [-0.1]},
                "prompt_token_ids": [1, 2, 3],
            }]
        }

    eng_off.call = lambda method, path, body=None: (sent_off.append(body), fake_reply(body))[1]  # type: ignore[method-assign]
    eng_off.generate_tokens([[1, 2, 3]], sampling, priority=-1)
    assert len(sent_off) == 1 and "priority" not in sent_off[0]

    eng_on = VllmServerEngine(cfg, VllmOptions(tp=1, pass_vllm_priority=True))
    eng_on.call = lambda method, path, body=None: (sent_on.append(body), fake_reply(body))[1]  # type: ignore[method-assign]
    eng_on.generate_tokens([[1, 2, 3]], sampling, priority=-1)
    eng_on.generate_tokens([[1, 2, 3]], sampling, priority=0)
    eng_on.generate_tokens([[1, 2, 3]], sampling)
    assert sent_on[0]["priority"] == -1
    assert sent_on[1]["priority"] == 0
    assert "priority" not in sent_on[2]


def test_fast_lane_orthogonal_with_group_affinity_and_xhw_guard():
    """C1 Group Affinity + Fast Lane + XhwGuard: bound fast-lane tails keep 0
    migrations, provenance stays intact, and XhwGuard design matrix remains
    well-conditioned (cond < 20) and quarantines a drifting engine."""
    e0 = _PoolEngine("e0", reply_fn=lambda p, _i: [0] * 64)
    e1 = _PoolEngine("e1", reply_fn=lambda p, _i: [1] * 64)
    pool = EnginePool(
        {"e0": e0, "e1": e1},
        probe_interval_s=None,
        group_affinity=True,
        group_overflow_slack=8,
        fast_lane_reserve_slots=1,
    )
    pool.start(None, 5)
    table = GroupProgressTable(
        FastLaneConfig(enabled=True, remaining_trials_threshold=2, max_share=0.25, reserve_slots=1),
        max_in_flight=16,
    )

    sim_sampling = SamplingParams(max_tokens=64)
    island_record = Provenance.of(pool.identity, sampler_id="host-0", sampling=sim_sampling).to_record()
    truth = {"e0": 0.02, "e1": 0.30}
    guard = xg.XhwGuard(window=3, min_rounds=2, action="quarantine", max_cond=20.0)

    quarantined_sources: set[str] = set()
    drift_source_key: str | None = None
    step_shares: list[dict[str, float]] = []
    all_sources: set[str] = set()
    total_migrations = 0

    try:
        for step in range(6):
            step_tokens: dict[str, float] = {}
            step_groups: dict[str, int] = {}
            # Odd/even groups per step naturally alternate across e0/e1 (same pattern as C1).
            for offset in range(3):
                g_idx = step * 3 + offset
                gkey = f"r{step}:p{g_idx}"
                table.register_group(gkey, rollout_id=step, total_trials=4)
                samples = []
                for t_idx in range(4):
                    aff = f"{gkey}/s{t_idx}"
                    table.on_trial_start(gkey, version=5, pool_version=5)
                    hint1 = table.call_hint(gkey, pool_version=5)
                    routed1 = pool.generate_tokens_routed(
                        PROMPT, sim_sampling, affinity=aff, group_key=gkey, fast_lane=hint1.fast_lane)
                    if t_idx >= 2:
                        table.on_trial_done(gkey, count=1, pool_version=5)
                    hint2 = table.call_hint(gkey, pool_version=5)
                    routed2 = pool.generate_tokens_routed(
                        PROMPT, sim_sampling, affinity=aff, group_key=gkey, fast_lane=hint2.fast_lane)
                    assert routed2.route.engine_id == routed1.route.engine_id
                    assert routed2.route.migrated is False
                    if t_idx < 2:
                        table.on_trial_done(gkey, count=1, pool_version=5)
                    turns = []
                    for r in (routed1, routed2):
                        comp = r.completions[0][0]
                        tprov = records_mod.turn_provenance(
                            pool, r.route, sampler_id="host-0", sampling=sim_sampling)
                        turns.append(TokenTurn(
                            prompt_ids=tuple(PROMPT[0]),
                            completion_ids=tuple(comp.token_ids),
                            completion_logprobs=tuple(comp.logprobs),
                            policy_version=r.route.version,
                            provenance=tprov,
                        ))
                    samples.append({"metadata": {"provenance": sample_provenance(island_record, turns)}})
                    pool.forget(aff)
                pool.forget_group(gkey)
                table.remove_group(gkey, pool_version=5)

                gprov = group_provenance(island_record, samples)
                total_migrations += int(gprov.get("engine_migrations", 0))
                g_tok_total = sum(int(e["tokens"]) for e in gprov["engines"].values())
                for k, v in xg.split_tokens(gprov, g_tok_total).items():
                    step_tokens[k] = step_tokens.get(k, 0.0) + v
                    all_sources.add(k)
                    if k.startswith("host-0@e1|"):
                        drift_source_key = k
                main_src = xg.group_source(gprov)
                step_groups[main_src] = step_groups.get(main_src, 0) + 1

            tot = sum(step_tokens.values())
            shares = {k: v / tot for k, v in step_tokens.items()}
            step_shares.append(shares)
            step_abs_diff = sum(truth[k.split("|")[0].split("@")[1]] * w for k, w in shares.items())
            event = guard.observe(
                step,
                step_tokens,
                {"train_rollout_logprob_abs_diff": step_abs_diff,
                 "train_rollout_kl": 0.002,
                 "sc_is_clipped": 0.001},
                source_groups=step_groups,
            )
            if event["actions"]:
                quarantined_sources.update(event["actions"])
                break
    finally:
        pool.stop()

    assert total_migrations == 0
    assert pool.stats()["migrations"] == 0
    assert pool.stats()["fast_lane_calls"] > 0
    assert len(table) == 0
    assert drift_source_key is not None
    assert drift_source_key in quarantined_sources
    # Design matrix stays full-rank and well-conditioned (cond << 20).
    sources = sorted(all_sources)
    mat = np.array([[row.get(s, 0.0) for s in sources] for row in step_shares], dtype=float)
    assert np.linalg.matrix_rank(mat) == len(sources)
    assert float(np.linalg.cond(mat)) < 20.0


def test_group_progress_cumulative_boost_across_displacement():
    """Cumulative boost time is preserved when a group is displaced and later re-promoted."""
    clock = _Clock(0.0)
    table = GroupProgressTable(
        FastLaneConfig(enabled=True, remaining_trials_threshold=2, max_share=0.25, max_boost_s=300.0),
        max_in_flight=4,  # cap = 1
        clock=clock,
    )
    table.register_group("g0", rollout_id=0, total_trials=4)
    for _ in range(4):
        table.on_trial_start("g0", version=5, pool_version=5)
    table.on_trial_done("g0", count=3, pool_version=5)  # remaining=1 -> promoted at t=0
    assert table.is_fast_lane("g0", pool_version=5)

    # At t=100, a higher-urgency group g1 (version lag 3) displaces g0.
    clock.now = 100.0
    table.register_group("g1", rollout_id=1, total_trials=4)
    for _ in range(4):
        table.on_trial_start("g1", version=2, pool_version=5)
    table.on_trial_done("g1", count=3, pool_version=5)
    assert table.active_group_keys(pool_version=5) == ["g1"]
    assert not table.is_fast_lane("g0", pool_version=5)
    assert table.group("g0").boost_elapsed_s == pytest.approx(100.0)

    # At t=150, g1 finishes and g0 is re-promoted with 200 s remaining in its 300 s budget.
    clock.now = 150.0
    table.remove_group("g1", pool_version=5)
    assert table.is_fast_lane("g0", pool_version=5)

    clock.now = 349.0
    assert table.is_fast_lane("g0", pool_version=5)
    clock.now = 350.0  # 100 + 200 == 300 s cumulative -> demoted!
    assert not table.is_fast_lane("g0", pool_version=5)
    assert table.group("g0").demoted is True


def test_records_proxy_fast_lane_without_pass_vllm_priority(qwen):
    """When pass_vllm_priority=False, RecordingBackend forwards fast_lane=True to EnginePool
    and never passes priority; legacy engines without priority still work cleanly."""
    raw = _PoolEngine("e0", accept_priority=False)
    pool = EnginePool({"e0": raw}, probe_interval_s=None)
    pool.start(None, 2)
    stop_tok = qwen.spec.stop_tokens[0]
    raw.token_reply = lambda prompt, i: list(qwen.encode(f"ok{stop_tok}"))
    table = GroupProgressTable(
        FastLaneConfig(enabled=True, remaining_trials_threshold=1, pass_vllm_priority=False),
        max_in_flight=4,
    )
    table.register_group("g0", rollout_id=0, total_trials=2)
    table.on_trial_start("g0", version=2)
    table.on_trial_start("g0", version=2)
    table.on_trial_done("g0", count=1)

    proxy = RecordsProxy(pool, qwen, model="policy", signed_sampling=SIGNED, progress_table=table)

    async def run_one():
        proxy.open("t0", group_key="g0")
        resp = await proxy.handle("responses", responses_body([user_item("hi")]), trajectory_id="t0")
        assert resp["status"] == "completed"

    asyncio.run(run_one())
    assert pool.stats()["fast_lane_calls"] == 1
    assert raw.calls == 1 and raw.priorities == []
    pool.stop()


def test_session_host_pool_wires_fast_lane_reserve_slots(monkeypatch):
    """session_host_pool forwards fast_lane_reserve_slots from spec when enabled, and 0 by default."""
    base = _spec(_section())
    monkeypatch.setattr(entry, "build_engine", lambda spec: _PoolEngine("e"))

    host_off = sh.parse_session_host(base)
    pool_off = entry.session_host_pool(base, host_off)
    assert pool_off.fast_lane_reserve_slots == 0
    pool_off.stop()

    with_fl = copy.deepcopy(base)
    with_fl["agentic"]["fast_lane"] = {"enabled": True, "reserve_slots": 2}
    host_on = sh.parse_session_host(with_fl)
    pool_on = entry.session_host_pool(with_fl, host_on)
    assert pool_on.fast_lane_reserve_slots == 2
    pool_on.stop()
