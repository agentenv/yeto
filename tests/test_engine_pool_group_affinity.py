"""Prompt-group affinity routing with watermark overflow and xhw_guard de-collinearization (CPU).

Covers:
- 4.1: ``group_key`` plumbing from ``AgenticRound`` -> ``TokenRecorder`` / ``ProxyTokenRecorder`` ->
  ``RecordsProxy`` -> ``RecordingBackend`` -> ``TurnSwitch`` -> ``EnginePool``, plus ``forget_group``
  cleanup and backward compatibility for legacy callers and recorders without ``group_key``.
- 4.2: ``EnginePool`` two-tier ``_pick`` (per-trajectory prefix-cache affinity > prompt-group primary
  engine with in-flight / slack / token watermarks > least-loaded fallback), non-overwriting overflow,
  strictly unchanged ``migrated`` / ``engine_migrations`` semantics, primary-down rebinding, LRU bound,
  and ``session_host.engines`` config parsing & pool wiring.
- 4.3: Joint ``EnginePool`` + ``XhwGuard`` integration tests for 2 and 4 engines (1 drifting),
  comparing condition numbers and quarantine decisions with group affinity off vs. on.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from test_records_proxy import SCRIPT, SIGNED, ScriptedModel, echo, qwen, responses_body, tool_output, user_item  # noqa: F401
from tests.test_session_host_spec import _section, _spec
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.agentic import TokenTurn, TrialVerdict
from yeto.rl.engine import engine_sampler_entry as entry
from yeto.rl.engine import session_host as sh
from yeto.rl.engine import xhw_guard as xg
from yeto.rl.engine.agentic_round import AgenticRound, group_provenance, sample_provenance
from yeto.rl.engine.buffer_payload import GroupWriter
from yeto.rl.engine.engine_pool import (
    DEFAULT_GROUP_AFFINITY,
    DEFAULT_GROUP_OVERFLOW_SLACK,
    EnginePool,
    Route,
    RoutedCompletions,
)
from yeto.rl.engine.engine_sampler import PromptItem
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_engine import EngineUnavailable, Provenance, SamplerEngineError, SamplingParams
from yeto.rl.engine.turn_switch import TurnSwitch
from yeto.rl.harness.gateway import records as records_mod
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import ProxyTokenRecorder

SAMPLING = SamplingParams(max_tokens=4)
PROMPT = [[1, 2, 3]]
TASK = {"instance_id": "fix-git", "agent_name": "codex"}


class _PoolEngine(FakeEngine):
    """Fake pool member with per-call gate, optional barrier, and customizable token reply."""

    pool_member = True

    def __init__(self, mark: int, *, reply_fn=None, **kw: Any) -> None:
        super().__init__(token_reply=reply_fn or (lambda prompt, i: [mark, mark]), **kw)
        self.mark = mark
        self.up = True
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.entered_count = 0
        self.calls = 0
        self.faults: list[BaseException] = []
        self._lock = threading.Lock()
        self._entered_cond = threading.Condition(self._lock)

    def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
        with self._entered_cond:
            self.calls += 1
            self.entered_count += 1
            self.entered.set()
            self._entered_cond.notify_all()
        if self.gate is not None:
            assert self.gate.wait(10)
        with self._lock:
            fault = self.faults.pop(0) if self.faults else None
        if fault is not None:
            raise fault
        return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    def wait_entered(self, count: int, timeout: float = 10.0) -> None:
        with self._entered_cond:
            assert self._entered_cond.wait_for(lambda: self.entered_count >= count, timeout=timeout)

    def healthy(self) -> bool:
        return self.up

    def check_health(self) -> None:
        if not self.up:
            raise EngineUnavailable("health: down")


def _make_pool(*marks: int, start: bool = True, **kw: Any) -> tuple[EnginePool, dict[str, _PoolEngine]]:
    engines = {f"e{m}": _PoolEngine(m) for m in marks}
    kw.setdefault("probe_interval_s", None)
    pool = EnginePool(engines, **kw)
    if start:
        pool.start(None, 5)
    return pool, engines


def _in_thread(fn):
    out: dict[str, Any] = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - passed back to test thread
            out["error"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, out


def _share_matrix_cond(rows: list[dict[str, float]], sources: list[str]) -> tuple[int, float]:
    """Column-normalized rank and condition number, matching xhw_guard._identifiability."""
    n = len(sources)
    index = {s: i for i, s in enumerate(sources)}
    x = np.zeros((len(rows), n), dtype=np.float64)
    for r, shares in enumerate(rows):
        for s, w in shares.items():
            x[r, index[s]] = w
    norms = np.linalg.norm(x, axis=0)
    xs = x / np.where(norms > 0, norms, 1.0)
    sv = np.linalg.svd(xs, compute_uv=False) if x.size else np.zeros(0)
    rank = int((sv > 1e-9 * (sv[0] if sv.size else 1.0)).sum()) if sv.size else 0
    cond = float(sv[0] / sv[-1]) if sv.size == n and sv.size and sv[-1] > 0 else math.inf
    return rank, cond


# ====================================================================== 4.1: group_key plumbing
class _SpyRecorder:
    """TokenRecorder supporting optional group_key and forget_group."""

    def __init__(self, *, empty_turns_for: set[str] | None = None) -> None:
        self.opened: list[tuple[str, str | None]] = []
        self.forgotten_groups: list[str] = []
        self.empty_turns_for = set(empty_turns_for or ())

    async def open(self, trajectory_id: str, sampling_params: dict[str, Any], *,
                   group_key: str | None = None) -> str:
        self.opened.append((trajectory_id, group_key))
        return f"http://unused/{trajectory_id}"

    async def close(self, trajectory_id: str) -> list[TokenTurn]:
        if trajectory_id in self.empty_turns_for:
            return []
        return [TokenTurn(prompt_ids=(1, 2), completion_ids=(3, 4), completion_logprobs=(-0.1, -0.2),
                          policy_version=0)]

    def forget_group(self, group_key: str) -> None:
        self.forgotten_groups.append(group_key)


class _LegacyRecorder:
    """Legacy 2-argument TokenRecorder with neither group_key nor forget_group."""

    def __init__(self) -> None:
        self.opened: list[str] = []

    async def open(self, trajectory_id: str, sampling_params: dict[str, Any]) -> str:
        self.opened.append(trajectory_id)
        return f"http://unused/{trajectory_id}"

    async def close(self, trajectory_id: str) -> list[TokenTurn]:
        return [TokenTurn(prompt_ids=(1, 2), completion_ids=(3, 4), completion_logprobs=(-0.1, -0.2),
                          policy_version=0)]


class _RetryOnceHarness:
    """Fails once with an infra error (no policy turns) on the targeted session before succeeding on retry."""

    def __init__(self, fail_once_substring: str | None = None, recorder: _SpyRecorder | None = None) -> None:
        self.fail_once = fail_once_substring
        self.recorder = recorder
        self.failed = False

    async def run(self, task, endpoint):
        if self.fail_once and not self.failed and self.fail_once in task.trajectory_id:
            self.failed = True
            if self.recorder is not None:
                self.recorder.empty_turns_for.add(task.trajectory_id)
            raise RuntimeError("sandbox startup failed")
        return TrialVerdict(rewards={"reward": 1.0})


def test_agentic_round_passes_group_key_across_trials_and_retries_and_forgets_on_end(tmp_path: Path):
    engine = FakeEngine()
    engine.start(None, 0)
    recorder = _SpyRecorder()
    harness = _RetryOnceHarness(fail_once_substring="-p0-1", recorder=recorder)
    sampling = SamplingParams(max_tokens=8, n=3)
    record = Provenance.of(engine.identity, sampler_id="s", sampling=sampling)
    buf = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)

    rnd = AgenticRound(
        engine,
        GroupWriter(buf, "s"),
        recorder=recorder,
        harness=harness,
        max_in_flight=4,
        max_response_len=64,
        min_samples=1,
        infra_retries=1,
        infra_retry_backoff_s=0.0,
        task_defaults={"provider": "docker"},
        prompts=lambda r: [
            PromptItem("p0", "task 0", metadata={"agent_task": dict(TASK)}),
            PromptItem("p1", "task 1", metadata={"agent_task": dict(TASK)}),
        ] if r == 0 else [],
        sampling=sampling,
        provenance=record,
        emit=lambda n, **f: None,
        release_poll_s=0.0,
        wait_s=0.005,
    )
    try:
        rnd(0)
        rnd.flush()
    finally:
        rnd.close()

    by_group: dict[str | None, list[str]] = {}
    for tid, gk in recorder.opened:
        by_group.setdefault(gk, []).append(tid)
    # p0 had 3 initial trials + 1 infra retry slot (-a1) => 4 opens all carrying "r0:p0"
    assert set(by_group) == {"r0:p0", "r0:p1"}
    assert len(by_group["r0:p0"]) == 4
    assert any(tid.endswith("-a1") for tid in by_group["r0:p0"])
    assert len(by_group["r0:p1"]) == 3
    # Both groups were explicitly forgotten when their trials ended
    assert sorted(recorder.forgotten_groups) == ["r0:p0", "r0:p1"]


def test_agentic_round_stays_compatible_with_legacy_recorder_without_group_key(tmp_path: Path):
    engine = FakeEngine()
    engine.start(None, 0)
    recorder = _LegacyRecorder()
    harness = _RetryOnceHarness()
    sampling = SamplingParams(max_tokens=8, n=2)
    record = Provenance.of(engine.identity, sampler_id="s", sampling=sampling)
    buf = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)

    rnd = AgenticRound(
        engine,
        GroupWriter(buf, "s"),
        recorder=recorder,
        harness=harness,
        max_in_flight=2,
        max_response_len=64,
        min_samples=1,
        task_defaults={"provider": "docker"},
        prompts=lambda r: [PromptItem("p0", "task 0", metadata={"agent_task": dict(TASK)})] if r == 0 else [],
        sampling=sampling,
        provenance=record,
        emit=lambda n, **f: None,
        release_poll_s=0.0,
        wait_s=0.005,
    )
    try:
        rnd(0)
        rnd.flush()
    finally:
        rnd.close()

    assert len(recorder.opened) == 2


def test_proxy_recorder_and_records_backend_plumb_group_key_through_turn_switch(qwen):  # noqa: F811
    pool, _ = _make_pool(0, 1)
    seen: list[tuple[str | None, str | None]] = []
    inner = pool.generate_tokens_routed

    def spy_routed(prompts, sampling, **kw):
        seen.append((kw.get("affinity"), kw.get("group_key")))
        return inner(prompts, sampling, **kw)

    pool.generate_tokens_routed = spy_routed
    switch = TurnSwitch(pool, wait_s=30.0)
    proxy = RecordsProxy(switch, qwen, model="policy", signed_sampling=SIGNED)
    recorder = ProxyTokenRecorder(proxy)

    async def scenario():
        # Legacy open without group_key works unchanged
        await recorder.open("legacy-t", SIGNED)
        await proxy.handle("responses", responses_body([user_item("legacy")]), trajectory_id="legacy-t")
        await recorder.close("legacy-t")

        # Two sibling trials in group g0, two in group g1
        for tid, gk in [("g0-0", "r0:p0"), ("g0-1", "r0:p0"), ("g1-0", "r0:p1"), ("g1-1", "r0:p1")]:
            await recorder.open(tid, SIGNED, group_key=gk)
            await proxy.handle("responses", responses_body([user_item(f"hi {tid}")]), trajectory_id=tid)

        # Sidecar call stays ungrouped (affinity=None, group_key=None)
        await proxy.handle("responses", responses_body([user_item("sidecar")]),
                           trajectory_id="g0-0", call_class="auxiliary")

        e_g0 = [proxy.records(tid)["sessions"][0]["samples"][0]["turns"][0]["provenance"]["engine_id"]
                for tid in ("g0-0", "g0-1")]
        e_g1 = [proxy.records(tid)["sessions"][0]["samples"][0]["turns"][0]["provenance"]["engine_id"]
                for tid in ("g1-0", "g1-1")]

        for tid in ("g0-0", "g0-1", "g1-0", "g1-1"):
            await recorder.close(tid)
        recorder.forget_group("r0:p0")
        assert "r0:p0" not in pool._group_affinity
        assert "r0:p1" in pool._group_affinity
        recorder.forget_group("r0:p1")
        assert "r0:p1" not in pool._group_affinity
        await recorder.aclose()
        return e_g0, e_g1

    e_g0, e_g1 = asyncio.run(scenario())
    # Legacy call did not send group_key
    assert seen[0][1] is None
    # Grouped calls carried their prompt group keys
    assert [gk for _, gk in seen[1:5]] == ["r0:p0", "r0:p0", "r0:p1", "r0:p1"]
    # Sidecar call had neither affinity nor group_key
    assert seen[5] == (None, None)
    # Group g0 clustered on one engine and g1 rotated to the other
    assert len(set(e_g0)) == 1 and len(set(e_g1)) == 1 and e_g0[0] != e_g1[0]


def test_recording_backend_compatible_with_legacy_routed_engine_without_group_key(qwen):  # noqa: F811
    class _LegacyRoutedEngine(FakeEngine):
        routes_calls = True

        def __init__(self):
            super().__init__(token_reply=ScriptedModel(qwen, SCRIPT))
            self.seen_affinities: list[str | None] = []

        def generate_tokens_routed(self, prompts, sampling, *, stop_token_ids=(), affinity=None):
            self.seen_affinities.append(affinity)
            completions = self.generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)
            return RoutedCompletions(completions=completions,
                                     route=Route(engine_id="legacy0", identity=self.identity, version=0))

        def forget(self, affinity: str) -> None:
            pass

    engine = _LegacyRoutedEngine()
    engine.start(None, 0)
    proxy = RecordsProxy(engine, qwen, model="policy", signed_sampling=SIGNED)
    proxy.open("t0", group_key="r0:p0")
    asyncio.run(proxy.handle("responses", responses_body([user_item("hello")]), trajectory_id="t0"))
    assert len(engine.seen_affinities) == 1 and engine.seen_affinities[0].startswith("t0/")
    proxy.forget("t0")
    proxy.forget_group("r0:p0")


# ====================================================================== 4.2: EnginePool two-tier _pick & watermarks
def test_group_affinity_clusters_sibling_trials_on_primary_and_rotates_next_group():
    pool, _ = _make_pool(0, 1)

    # Sequential G=4 for g0 all land on e0; G=4 for g1 rotate to e1; g2 rotates back to e0
    g0_engines = [pool.generate_tokens_routed(PROMPT, SAMPLING, affinity=f"g0-t{j}", group_key="g0").route.engine_id
                  for j in range(4)]
    g1_engines = [pool.generate_tokens_routed(PROMPT, SAMPLING, affinity=f"g1-t{j}", group_key="g1").route.engine_id
                  for j in range(4)]
    g2_engines = [pool.generate_tokens_routed(PROMPT, SAMPLING, affinity=f"g2-t{j}", group_key="g2").route.engine_id
                  for j in range(4)]

    assert g0_engines == ["e0"] * 4
    assert g1_engines == ["e1"] * 4
    assert g2_engines == ["e0"] * 4
    stats = pool.stats()
    assert stats["group_affinity_hits"] == 9  # 3 hits per group after the 1st binding trial
    assert stats["group_overflows"] == 0
    assert stats["migrations"] == 0


def test_group_overflow_inflight_spills_without_overwriting_primary_and_keeps_trajectory_prefix_cache():
    pool, engines = _make_pool(0, 1, group_overflow_inflight=2)

    # Hold 2 concurrent trials of g0 in flight on primary engine e0
    engines["e0"].gate = threading.Event()
    t0, out0 = _in_thread(lambda: pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t0", group_key="g0"))
    engines["e0"].wait_entered(1)
    t1, out1 = _in_thread(lambda: pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t1", group_key="g0"))
    engines["e0"].wait_entered(2)

    # Trial 2 of g0 arrives while e0 has inflight==2 (at watermark) and e1 is idle -> overflows to e1
    spill = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t2", group_key="g0")
    assert spill.route.engine_id == "e1"
    assert spill.route.migrated is False
    # Overflow did NOT overwrite g0's primary engine binding
    assert pool._group_affinity["g0"] == "e0"

    # Release e0 so e0 becomes completely idle
    engines["e0"].gate.set()
    t0.join(10)
    t1.join(10)
    assert out0["value"].route.engine_id == "e0" and out1["value"].route.engine_id == "e0"

    # Subsequent turn of overflowed trial g0-t2 stays on e1 (tier-1 single-trajectory prefix cache)
    turn2 = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t2", group_key="g0")
    assert turn2.route.engine_id == "e1"
    assert turn2.route.migrated is False

    # A brand-new trial g0-t3 still prefers g0's primary engine e0 (not overwritten by overflow)
    t3 = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t3", group_key="g0")
    assert t3.route.engine_id == "e0"
    assert t3.route.migrated is False

    stats = pool.stats()
    assert stats["group_overflows"] == 1
    assert stats["affinity_hits"] == 1
    assert stats["migrations"] == 0


def test_group_overflow_slack_adaptive_watermark_spills_when_ahead_of_peer():
    pool, engines = _make_pool(0, 1, group_overflow_inflight=None, group_overflow_slack=2)

    engines["e0"].gate = threading.Event()
    t0, _ = _in_thread(lambda: pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t0", group_key="g0"))
    engines["e0"].wait_entered(1)
    t1, _ = _in_thread(lambda: pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t1", group_key="g0"))
    engines["e0"].wait_entered(2)

    # e0.inflight (2) >= min_inflight (0) + slack (2) => spills to e1
    spill = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t2", group_key="g0")
    assert spill.route.engine_id == "e1"
    assert pool._group_affinity["g0"] == "e0"

    engines["e0"].gate.set()
    t0.join(10)
    t1.join(10)
    assert pool.stats()["group_overflows"] == 1 and pool.stats()["migrations"] == 0


def test_group_overflow_tokens_spills_on_prompt_token_watermark_and_restores_counter():
    pool, engines = _make_pool(0, 1, group_overflow_slack=8, group_overflow_tokens=100)
    long_prompt = [list(range(70))]
    medium_prompt = [list(range(50))]
    short_prompt = [list(range(20))]

    engines["e0"].gate = threading.Event()
    t0, _ = _in_thread(lambda: pool.generate_tokens_routed(long_prompt, SAMPLING, affinity="g0-t0", group_key="g0"))
    engines["e0"].wait_entered(1)
    assert pool._entries["e0"].inflight_tokens == 70

    # 70 + 50 = 120 > 100 -> spills to e1 even though inflight==1 < slack==8
    spill = pool.generate_tokens_routed(medium_prompt, SAMPLING, affinity="g0-t1", group_key="g0")
    assert spill.route.engine_id == "e1"
    assert pool._group_affinity["g0"] == "e0"

    # 70 + 20 = 90 <= 100 -> fits on primary e0
    t2, out2 = _in_thread(lambda: pool.generate_tokens_routed(short_prompt, SAMPLING, affinity="g0-t2", group_key="g0"))
    engines["e0"].wait_entered(2)
    assert pool._entries["e0"].inflight_tokens == 90

    engines["e0"].gate.set()
    t0.join(10)
    t2.join(10)
    assert out2["value"].route.engine_id == "e0"
    assert pool._entries["e0"].inflight_tokens == 0
    assert pool._entries["e1"].inflight_tokens == 0

    # inflight_tokens also restores cleanly on error
    engines["e0"].faults.append(SamplerEngineError("bad request"))
    with pytest.raises(SamplerEngineError, match="bad request"):
        pool.generate_tokens_routed(long_prompt, SAMPLING, affinity="g0-err", group_key="g0")
    assert pool._entries["e0"].inflight_tokens == 0


def test_primary_engine_down_rebinds_group_to_healthy_engine():
    pool, _ = _make_pool(0, 1)
    first = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t0", group_key="g0")
    assert first.route.engine_id == "e0" and pool._group_affinity["g0"] == "e0"

    pool.mark_down("e0", "node reclaimed")
    second = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t1", group_key="g0")
    assert second.route.engine_id == "e1"
    assert second.route.migrated is False  # brand-new trial, not a migration
    assert pool._group_affinity["g0"] == "e1"

    # Even after e0 comes back, new trials of g0 follow the rebound primary e1
    pool.mark_up("e0")
    third = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t2", group_key="g0")
    assert third.route.engine_id == "e1"


def test_group_affinity_disabled_falls_back_to_least_inflight():
    pool, engines = _make_pool(0, 1, group_affinity=False)
    engines["e0"].gate = threading.Event()
    t0, _ = _in_thread(lambda: pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t0", group_key="g0"))
    engines["e0"].wait_entered(1)

    # With group_affinity=False, g0-t1 goes to idle e1 immediately instead of clustering on e0
    second = pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="g0-t1", group_key="g0")
    assert second.route.engine_id == "e1"
    assert pool._group_affinity == {}

    engines["e0"].gate.set()
    t0.join(10)


def test_group_affinity_lru_bounded_and_forget_group():
    pool, _ = _make_pool(0, 1, affinity_capacity=3)
    for idx in range(5):
        pool.generate_tokens_routed(PROMPT, SAMPLING, affinity=f"t{idx}", group_key=f"g{idx}")
    assert list(pool._group_affinity.keys()) == ["g2", "g3", "g4"]

    # Touching g2 moves it to MRU so g3 is evicted next
    pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t2-b", group_key="g2")
    pool.generate_tokens_routed(PROMPT, SAMPLING, affinity="t5", group_key="g5")
    assert list(pool._group_affinity.keys()) == ["g4", "g2", "g5"]

    pool.forget_group("g2")
    assert "g2" not in pool._group_affinity
    pool.forget_group("nonexistent")  # idempotent


def test_engine_pool_rejects_invalid_group_overflow_args():
    for bad in (
        {"group_overflow_inflight": 0},
        {"group_overflow_inflight": -1},
        {"group_overflow_inflight": True},
        {"group_overflow_slack": 0},
        {"group_overflow_slack": False},
        {"group_overflow_tokens": 0},
        {"group_overflow_tokens": True},
    ):
        with pytest.raises(SamplerEngineError):
            _make_pool(0, 1, start=False, **bad)


def test_session_host_spec_parses_and_wires_group_affinity_options(tmp_path: Path):
    secret_file = tmp_path / "agent.secret"
    secret_file.write_text("test-secret\n", encoding="utf-8")

    # Defaults when omitted
    spec = _spec(_section())
    parsed = sh.parse_session_host(spec)
    assert parsed is not None
    assert parsed.group_affinity is DEFAULT_GROUP_AFFINITY
    assert parsed.group_overflow_inflight is None
    assert parsed.group_overflow_slack == DEFAULT_GROUP_OVERFLOW_SLACK
    assert parsed.group_overflow_tokens is None

    # Explicit overrides
    sec = _section()
    sec["engines"]["agent_secret"] = {"path": str(secret_file)}
    sec["engines"].update(
        group_affinity=False,
        group_overflow_inflight=6,
        group_overflow_slack=4,
        group_overflow_tokens=500_000,
    )
    parsed2 = sh.parse_session_host(_spec(sec))
    assert parsed2 is not None
    assert parsed2.group_affinity is False
    assert parsed2.group_overflow_inflight == 6
    assert parsed2.group_overflow_slack == 4
    assert parsed2.group_overflow_tokens == 500_000

    # Validation errors
    for key, bad_val in (
        ("group_affinity", "true"),
        ("group_affinity", 1),
        ("group_overflow_inflight", 0),
        ("group_overflow_inflight", True),
        ("group_overflow_slack", 0),
        ("group_overflow_tokens", -10),
        ("group_overflow_tokens", False),
    ):
        bad_sec = _section()
        bad_sec["engines"][key] = bad_val
        with pytest.raises(sh.SessionHostError, match=key):
            sh.parse_session_host(_spec(bad_sec))

    # Wired into session_host_pool -> HostEnginePool
    pool = entry.session_host_pool(_spec(sec), parsed2)
    try:
        assert pool.group_affinity is False
        assert pool.group_overflow_inflight == 6
        assert pool.group_overflow_slack == 4
        assert pool.group_overflow_tokens == 500_000
    finally:
        pool.stop()


# ====================================================================== 4.3: EnginePool + XhwGuard de-collinearization
def _simulate_pool_with_xhw_guard(*, num_engines: int, drift_engine: str, group_affinity: bool,
                                  num_steps: int = 8, groups_per_step: int = 3,
                                  trials_per_group: int = 4) -> dict[str, Any]:
    """Run ``EnginePool`` on concurrent trials of each prompt group and feed real
    ``group_provenance`` + ``xhw_guard`` token splits into ``XhwGuard``."""
    barrier_lock = threading.Lock()
    in_batch = {"count": 0, "target": trials_per_group}
    batch_ready = threading.Event()

    class _ConcurrentEngine(_PoolEngine):
        def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
            # Synchronize the G concurrent trials of one group so least-inflight
            # spreads them across engines when group_affinity=False.
            with barrier_lock:
                in_batch["count"] += 1
                if in_batch["count"] >= in_batch["target"]:
                    batch_ready.set()
            batch_ready.wait(timeout=2.0)
            return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    # Deterministic per-(group, trial, engine) token length (96..115) so an even spread
    # yields full-rank yet nearly-collinear rows (cond >> max_cond=20) with zero flakiness.
    def make_reply(mark: int):
        def reply(prompt, _i):
            seed = int(prompt[0]) if prompt else 0
            length = 96 + ((seed * 3 + mark * 7 + (seed // 4) * (mark + 2)) % 20)
            return [mark] * length

        return reply

    engines = {f"e{i}": _ConcurrentEngine(i, reply_fn=make_reply(i)) for i in range(num_engines)}
    pool = EnginePool(
        engines,
        probe_interval_s=None,
        group_affinity=group_affinity,
        group_overflow_slack=max(8, trials_per_group + 2),
    )
    pool.start(None, 1)

    sim_sampling = SamplingParams(max_tokens=128)
    island_record = Provenance.of(pool.identity, sampler_id="host-0", sampling=sim_sampling).to_record()
    # Scale drift so even an equal 1/M split crosses act_abs_diff (0.15) and forces xhw_guard
    # to confront the collinearity check instead of staying under warn due to dilution.
    drift_value = 0.30 if num_engines == 2 else 0.65
    truth = {f"e{i}": (drift_value if f"e{i}" == drift_engine else 0.02) for i in range(num_engines)}
    guard = xg.XhwGuard(window=3, min_rounds=2, action="quarantine", max_cond=20.0)

    group_share_rows: list[dict[str, float]] = []
    step_share_rows: list[dict[str, float]] = []
    quarantined_step: int | None = None
    quarantined_sources: set[str] = set()
    last_event: dict[str, Any] = {}
    total_migrations = 0
    drift_source_key: str | None = None
    all_source_keys: set[str] = set()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=trials_per_group) as executor:
            group_seq = 0
            for step in range(num_steps):
                step_tokens: dict[str, float] = {}
                step_groups: dict[str, int] = {}
                for _ in range(groups_per_step):
                    gkey = f"r{step}:p{group_seq}"
                    group_seq += 1
                    with barrier_lock:
                        in_batch["count"] = 0
                        batch_ready.clear()

                    def run_trial(j: int, gk: str = gkey, gidx: int = group_seq) -> dict[str, Any]:
                        prompt = [[gidx * 16 + j, 1, 2]]
                        routed = pool.generate_tokens_routed(
                            prompt, sim_sampling, affinity=f"{gk}/t{j}", group_key=gk,
                        )
                        comp = routed.completions[0][0]
                        tprov = records_mod.turn_provenance(
                            pool, routed.route, sampler_id="host-0", sampling=sim_sampling,
                        )
                        turn = TokenTurn(
                            prompt_ids=tuple(prompt[0]),
                            completion_ids=tuple(comp.token_ids),
                            completion_logprobs=tuple(comp.logprobs),
                            policy_version=routed.route.version,
                            provenance=tprov,
                        )
                        return {"metadata": {"provenance": sample_provenance(island_record, [turn])}}

                    futs = [executor.submit(run_trial, j) for j in range(trials_per_group)]
                    samples = [f.result(timeout=10.0) for f in futs]
                    pool.forget_group(gkey)

                    gprov = group_provenance(island_record, samples)
                    total_migrations += int(gprov.get("engine_migrations", 0))
                    g_tok_total = sum(int(e["tokens"]) for e in gprov["engines"].values())
                    g_split = xg.split_tokens(gprov, g_tok_total)
                    group_share_rows.append({k: v / g_tok_total for k, v in g_split.items()})
                    for k, v in g_split.items():
                        step_tokens[k] = step_tokens.get(k, 0.0) + v
                        all_source_keys.add(k)
                        if k.startswith(f"host-0@{drift_engine}|"):
                            drift_source_key = k
                    main_src = xg.group_source(gprov)
                    step_groups[main_src] = step_groups.get(main_src, 0) + 1

                tot = sum(step_tokens.values())
                shares = {k: v / tot for k, v in step_tokens.items()}
                step_share_rows.append(shares)
                # Compute weighted step abs_diff from per-engine ground-truth drift
                step_abs_diff = sum(
                    truth[k.split("|")[0].split("@")[1]] * w for k, w in shares.items()
                )
                last_event = guard.observe(
                    step,
                    step_tokens,
                    {"train_rollout_logprob_abs_diff": step_abs_diff,
                     "train_rollout_kl": 0.002,
                     "sc_is_clipped": 0.001},
                    source_groups=step_groups,
                )
                if last_event["actions"] and quarantined_step is None:
                    quarantined_step = step
                    quarantined_sources = set(last_event["actions"])
                    break
    finally:
        pool.stop()

    sources_sorted = sorted(all_source_keys)
    group_rank, group_cond = _share_matrix_cond(group_share_rows, sources_sorted)
    step_rank, step_cond = _share_matrix_cond(step_share_rows, sources_sorted)
    return {
        "group_rank": group_rank,
        "group_cond": group_cond,
        "step_rank": step_rank,
        "step_cond": step_cond,
        "quarantined_step": quarantined_step,
        "quarantined_sources": quarantined_sources,
        "drift_source_key": drift_source_key,
        "last_event": last_event,
        "total_migrations": total_migrations,
        "sources": sources_sorted,
    }


@pytest.mark.parametrize(
    ("num_engines", "drift_engine", "max_quarantine_step"),
    [
        (2, "e1", 5),  # within 2 windows (window=3): quarantined by step 3
        (4, "e3", 7),  # within 2-3 windows (window=3): quarantined by step 5
    ],
    ids=["2-engines", "4-engines"],
)
def test_xhw_guard_decollinearization_2_engines_and_4_engines(
    num_engines: int, drift_engine: str, max_quarantine_step: int,
):
    off = _simulate_pool_with_xhw_guard(
        num_engines=num_engines, drift_engine=drift_engine, group_affinity=False, num_steps=9,
    )
    on = _simulate_pool_with_xhw_guard(
        num_engines=num_engines, drift_engine=drift_engine, group_affinity=True, num_steps=9,
    )

    # Without group affinity: design matrix is ill-conditioned (cond >> 20) and xhw_guard
    # holds the drifting engine as collinear without quarantining.
    assert off["step_cond"] > 20.0
    assert off["quarantined_step"] is None
    assert off["last_event"]["actions"] == {}
    drift_row_off = off["last_event"]["sources"][off["drift_source_key"]]
    assert drift_row_off["level"] == "warn"
    assert {h["reason"] for h in drift_row_off.get("held", [])} == {"collinear"}

    # With group affinity: per-group share matrix is orthogonal (cond == 1.0),
    # step-level share matrix is full rank with cond << max_cond (20),
    # and ONLY the drifting engine is quarantined within 2-3 windows.
    assert on["total_migrations"] == 0
    assert on["group_rank"] == num_engines
    assert on["group_cond"] == pytest.approx(1.0, abs=1e-6)
    assert on["step_rank"] == num_engines
    assert on["step_cond"] < 5.0  # well below max_cond=20
    assert on["quarantined_step"] is not None and on["quarantined_step"] <= max_quarantine_step
    assert on["quarantined_sources"] == {on["drift_source_key"]}
    for src, row in on["last_event"]["sources"].items():
        if src == on["drift_source_key"]:
            assert row["action"] == "quarantine"
        else:
            assert row["action"] is None and row["level"] == "ok"


def test_xhw_guard_end_to_end_records_proxy_overflow_keeps_zero_migrations(qwen):  # noqa: F811
    """RecordsProxy + EnginePool with watermark overflow: sibling trials landing on
    different engines via overflow record zero engine_migrations and keep prefix cache."""
    pool, engines = _make_pool(0, 1, group_overflow_inflight=1)
    for eng in engines.values():
        eng.token_reply = ScriptedModel(qwen, SCRIPT)
    proxy = RecordsProxy(pool, qwen, model="policy", signed_sampling=SIGNED, sampler_id="host-0")
    island_record = Provenance.of(pool.identity, sampler_id="host-0", sampling=SamplingParams(max_tokens=256)).to_record()

    async def run_two_turns(tid: str, gk: str) -> list[TokenTurn]:
        proxy.open(tid, group_key=gk)
        items = [user_item(f"task {tid}")]
        for turn in range(2):
            resp = await proxy.handle("responses", responses_body(copy.deepcopy(items)), trajectory_id=tid)
            items += echo(resp["output"])
            for out in resp["output"]:
                if out["type"] == "function_call":
                    items.append(tool_output(out["call_id"], f"out {turn}"))
        rec = proxy.records(tid)
        proxy.close(tid)
        proxy.forget(tid)
        from yeto.rl.harness.gateway.recorder import turns_from_records
        return turns_from_records(rec)

    async def scenario():
        engines["e0"].gate = threading.Event()
        task0 = asyncio.create_task(run_two_turns("g0-t0", "r0:p0"))
        # Wait until g0-t0 turn 0 is running on e0 so g0-t1 overflows to e1
        await asyncio.to_thread(engines["e0"].wait_entered, 1)
        task1 = asyncio.create_task(run_two_turns("g0-t1", "r0:p0"))
        await asyncio.to_thread(engines["e1"].wait_entered, 1)
        engines["e0"].gate.set()
        turns0, turns1 = await asyncio.gather(task0, task1)
        proxy.forget_group("r0:p0")
        return turns0, turns1

    turns0, turns1 = asyncio.run(scenario())
    # t0 stayed on e0 for both turns; overflowed t1 stayed on e1 for both turns
    assert [t.provenance["engine_id"] for t in turns0] == ["e0", "e0"]
    assert [t.provenance["engine_id"] for t in turns1] == ["e1", "e1"]
    assert all("migrated" not in t.provenance for t in turns0 + turns1)

    s0 = {"metadata": {"provenance": sample_provenance(island_record, turns0)}}
    s1 = {"metadata": {"provenance": sample_provenance(island_record, turns1)}}
    gprov = group_provenance(island_record, [s0, s1])
    assert gprov["engine_migrations"] == 0
    assert set(gprov["engines"]) == {"e0", "e1"}
    assert pool.stats()["migrations"] == 0
    assert pool.stats()["group_overflows"] == 1
