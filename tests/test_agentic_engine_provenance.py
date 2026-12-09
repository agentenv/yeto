"""Per-turn engine provenance behind an engine pool and the records
proxy's affinity through the turn switch (CPU).

Real pieces: the records proxy (``RecordsProxy`` / ``RecordingBackend``),
:class:`TurnSwitch`, :class:`EnginePool`, ``agentic_samples`` / ``AgenticRound``
(``GroupWriter``, ``FileSampleBuffer``), the Miles buffer reader and the xhw guard.
Fakes: pool members over :class:`FakeEngine` that answer with a scripted model.
"""

from __future__ import annotations

import asyncio
import copy
import threading
import time
from types import SimpleNamespace as NS
from typing import Any

import pytest

from test_records_proxy import SCRIPT, SIGNED, ScriptedModel, echo, qwen, responses_body, tool_output, user_item  # noqa: F401
from yeto.rl.adapters.miles import buffer_rollout as br
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.agentic import TokenTurn, TrialVerdict, join_turns
from yeto.rl.engine import agentic_round as ar
from yeto.rl.engine import xhw_guard as xg
from yeto.rl.engine.agentic_round import AgenticRound, agentic_samples, group_provenance
from yeto.rl.engine.buffer_payload import GroupWriter, decode_group
from yeto.rl.engine.engine_pool import EnginePool
from yeto.rl.engine.engine_sampler import PromptItem
from yeto.rl.engine.resume import CheckpointStore
from yeto.rl.engine.sample_buffer import FileSampleBuffer
from yeto.rl.engine.sampler_engine import Provenance, SamplerEngineError, SamplingParams, routes_calls
from yeto.rl.engine.trainer_lifecycle import SampleIndexEntry
from yeto.rl.engine.turn_switch import TurnSwitch
from yeto.rl.harness.gateway import records as records_mod
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.recorder import turns_from_records

ITEM = PromptItem(prompt_id="p", prompt="x", label=None, metadata={})
ISLAND_SAMPLING = SamplingParams(max_tokens=256)
HW = ("device_family", "card_model", "engine", "engine_version", "precision")


class PoolMember(FakeEngine):
    """A fake attached engine the pool takes (``pool_member``) that can abort."""

    pool_member = True

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.aborts = 0

    def abort_generations(self) -> None:
        self.aborts += 1


def _pool(model, *, start: bool = True, **kw) -> tuple[EnginePool, dict[str, PoolMember]]:
    engines = {"e1": PoolMember(token_reply=model), "e2": PoolMember(token_reply=model)}
    kw.setdefault("probe_interval_s", None)
    pool = EnginePool(engines, **kw)
    if start:
        pool.start(None, 3)
    return pool, engines


def _island(engine) -> dict[str, str]:
    return Provenance.of(engine.identity, sampler_id="island-0", sampling=ISLAND_SAMPLING).to_record()


def _run_turns(proxy, trajectory_id: str, turns: int, *, between=None) -> None:
    """A Codex-like loop (test_records_proxy.run_codex) with ``between(turn)`` before each turn."""
    items = [user_item("read a.txt")]
    for turn in range(turns):
        if between is not None:
            between(turn)
        response = asyncio.run(proxy.handle("responses", responses_body(copy.deepcopy(items)),
                                            trajectory_id=trajectory_id))
        items += echo(response["output"])
        for out in response["output"]:
            if out["type"] == "function_call":
                items.append(tool_output(out["call_id"], f"result {turn}"))


def _spy_affinity(pool: EnginePool) -> list:
    seen: list = []
    inner = pool.generate_tokens_routed

    def routed(prompts, sampling, **kw):
        seen.append(kw.get("affinity"))
        return inner(prompts, sampling, **kw)

    pool.generate_tokens_routed = routed
    return seen


def _two_engine_trajectory(template):
    """Three turns of one session through TurnSwitch -> EnginePool: the first two on
    the engine the pool picked, then that engine is taken out (a node reclaim) and
    the third moves to the other engine."""
    pool, engines = _pool(ScriptedModel(template, SCRIPT))
    affinities = _spy_affinity(pool)
    switch = TurnSwitch(pool, wait_s=30.0)
    proxy = RecordsProxy(switch, template, model="policy", signed_sampling=SIGNED)

    def between(turn):
        if turn == 2:
            first = proxy.records("t")["sessions"][0]["samples"][0]["turns"][0]["provenance"]["engine_id"]
            pool.mark_down(first, "node reclaimed")

    _run_turns(proxy, "t", 3, between=between)
    return pool, engines, proxy, affinities


def _turns(records) -> list[dict]:
    return [t for s in records["sessions"] for seg in s["samples"] for t in seg["turns"]]


def _finished(turns, reward: float = 1.0):
    meta = {k: None for k in ("yeto_agent_outcome", "outcome_reason", "eval_report", "agent_metrics", "trial_dir")}
    return NS(trajectory=NS(reward=reward, to_metadata=lambda: meta, task=NS(task_id="t", trajectory_id="t-0")),
              segments=join_turns(turns), turns=turns, parts=())


# ---------------------------------------------------------------------- 4.4: affinity through the switch
def test_records_keeps_a_session_on_its_engine_through_the_switch_and_records_the_migration(qwen):
    pool, engines, proxy, affinities = _two_engine_trajectory(qwen)
    turns = _turns(proxy.records("t"))
    ids = [t["provenance"]["engine_id"] for t in turns]
    assert ids == ["e1", "e1", "e2"]  # least busy first, then the session's engine until it is taken out
    assert [t["provenance"].get("migrated") for t in turns] == [None, None, "true"]
    assert [len(engines["e1"].token_requests), len(engines["e2"].token_requests)] == [2, 1]
    # every call of the session carried one affinity key, through the switch to the pool
    assert len(affinities) == 3 and len(set(affinities)) == 1 and affinities[0].startswith("t/")
    stats = pool.stats()
    assert stats["affinity_hits"] == 1 and stats["migrations"] == 1
    route = pool.last_route(affinities[0])
    assert route.engine_id == "e2" and route.migrated and route.version == 3
    # each turn: the served engine's identity record, its engine id, its version
    base = Provenance.of(pool.identity, sampler_id="records-proxy", sampling=ISLAND_SAMPLING).to_record()
    for turn in turns:
        assert {k: v for k, v in turn["provenance"].items() if k not in ("engine_id", "migrated")} == base
        assert turn["policy_version"] == 3
    proxy.close("t")
    proxy.forget("t")  # the pool forgets the session's affinity and last route with it
    assert pool.last_route(affinities[0]) is None


def test_routes_calls_is_read_through_the_switch_and_only_from_a_pool():
    pool, _ = _pool(lambda prompt, i: [1], start=False)
    single = FakeEngine()
    assert routes_calls(pool) and routes_calls(TurnSwitch(pool, wait_s=1.0))
    assert not routes_calls(single) and not routes_calls(TurnSwitch(single, wait_s=1.0))


# ---------------------------------------------------------------------- 4.3: sample / group provenance
def test_a_trajectory_across_two_engines_sums_its_turns_into_the_sample_and_group_provenance(qwen):
    pool, _, proxy, _ = _two_engine_trajectory(qwen)
    turns = turns_from_records(proxy.records("t"))
    record = _island(pool)
    (sample,) = agentic_samples(ITEM, _finished(turns), version=3, provenance=record, group_index=0, index=0)
    prov = sample["metadata"]["provenance"]
    n1 = sum(len(t.completion_ids) for t in turns[:2])
    n2 = len(turns[2].completion_ids)
    hardware = {k: record[k] for k in HW}
    assert prov == {**record, "engines": {"e1": {"turns": 2, "tokens": n1, **hardware},
                                          "e2": {"turns": 1, "tokens": n2, **hardware}},
                    "engine_migrations": 1}
    assert n1 + n2 == sum(sample["loss_mask"])  # the engines' tokens are the trained tokens
    # the group's buffer entry: its samples summed
    other = copy.deepcopy(sample)
    other["metadata"]["provenance"]["engines"]["e2"].update(turns=4, tokens=40)
    group = group_provenance(record, [sample, other])
    assert group["engines"]["e1"] == {"turns": 4, "tokens": 2 * n1, **hardware}
    assert group["engines"]["e2"] == {"turns": 5, "tokens": n2 + 40, **hardware}
    assert group["engine_migrations"] == 2 and {k: group[k] for k in record} == record
    # the round reads the turn keys the records proxy writes
    assert ar.TURN_ENGINE_ID == records_mod.TURN_ENGINE_ID and ar.TURN_MIGRATED == records_mod.TURN_MIGRATED


def test_one_engine_records_and_samples_are_unchanged(qwen):
    """The single-engine path (examples/k31): the engine is called without routing
    keywords (FakeEngine.generate_tokens takes none: a keyword would raise), the
    turns have no engine keys, and the sample and group provenance are the island's
    record, key for key."""
    for wrap in (lambda e: e, lambda e: TurnSwitch(e, wait_s=30.0)):
        engine = FakeEngine(token_reply=ScriptedModel(qwen, SCRIPT))
        engine.start(None, 3)
        proxy = RecordsProxy(wrap(engine), qwen, model="policy", signed_sampling=SIGNED)
        _run_turns(proxy, "t", 3)
        records = proxy.records("t")
        expected = Provenance.of(engine.identity, sampler_id="records-proxy", sampling=ISLAND_SAMPLING).to_record()
        assert [t["provenance"] for t in _turns(records)] == [expected] * 3
        assert list(_turns(records)[0]["provenance"]) == list(expected)  # same keys, same order
        turns = turns_from_records(records)
        record = _island(engine)
        (sample,) = agentic_samples(ITEM, _finished(turns), version=3, provenance=record, group_index=0, index=0)
        assert sample["metadata"]["provenance"] == record and list(sample["metadata"]["provenance"]) == list(record)
        assert sorted(sample["metadata"]) == sorted(
            ["prompt_id", "task_id", "trajectory_id", "weight_version", "finish_reason", "prompt_tokens_known",
             "provenance", "agent_turns", "thinking_tokens", "agent"])
        assert group_provenance(record, [sample]) == record
        assert xg.split_tokens(record, 10, "s") == {xg.source_key(record, "s"): 10}
        assert xg.group_sources(record) == [xg.source_key(record)] and xg.group_source(record) == xg.source_key(record)
        proxy.forget("t")


# ---------------------------------------------------------------------- 4.3: xhw attribution per engine
def _engines(e1: int, e2: int, record: dict) -> dict:
    hardware = {k: record[k] for k in HW}
    return {**record, "engines": {"e1": {"turns": 1, "tokens": e1, **hardware},
                                  "e2": {"turns": 1, "tokens": e2, **hardware}}, "engine_migrations": 1}


def test_split_tokens_follows_the_engines_tokens_and_adds_up():
    record = _island(FakeEngine())
    prov = _engines(1, 2, record)
    k1, k2 = xg.engine_source_key(prov, "e1"), xg.engine_source_key(prov, "e2")
    assert k1 == "island-0@e1|fake|" + record["engine_version"] + "|" + record["card_model"]
    assert xg.split_tokens(prov, 10) == {k1: 3, k2: 7} and sum(xg.split_tokens(prov, 11).values()) == 11
    assert xg.group_sources(prov) == [k1, k2] and xg.group_source(prov) == k2  # most tokens
    assert xg.split_tokens(_engines(0, 5, record), 9) == {k2: 9}  # an engine with no token is no source
    assert xg.source_fields(k1)["sampler_id"] == "island-0@e1"


def test_xhw_attributes_the_mismatch_to_the_engine_that_served_the_turns():
    """The two engines serve the turns of the same groups in changing mixes; the
    step mismatch is e1's healthy numerics plus e2's drift by token share. The least
    squares solve over the per-engine sources names e2, not the island."""
    record = _island(FakeEngine())
    truth = {"e1": 0.02, "e2": 0.30}
    guard = xg.XhwGuard(window=4, min_rounds=2)
    event = None
    for rollout_id, (n1, n2) in enumerate([(900, 100), (600, 400), (300, 700), (100, 900)]):
        prov = _engines(n1, n2, record)
        shares = xg.split_tokens(prov, 1000)
        value = sum(truth[k.split("|")[0].split("@")[1]] * t / 1000 for k, t in shares.items())
        event = guard.observe(rollout_id, shares, {"train_rollout_logprob_abs_diff": value,
                                                   "train_rollout_kl": 0.001, "sc_is_clipped": 0.0})
    k1, k2 = xg.engine_source_key(prov, "e1"), xg.engine_source_key(prov, "e2")
    assert event["sources"][k2]["abs_diff"] == pytest.approx(0.30, abs=1e-6)
    assert event["sources"][k1]["abs_diff"] == pytest.approx(0.02, abs=1e-6)
    assert event["sources"][k2]["level"] == "act" and event["sources"][k1]["level"] == "ok"
    assert set(event["actions"]) == {k2} and event["actions"][k2]["action"] == "quarantine"


def _buffer(tmp_path, provenances):
    buf = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)
    for i, prov in enumerate(provenances):
        ref = buf.write_payload(f"s{i}", br.encode_group([{"tokens": [i], "reward": float(i % 2),
                                                          "rollout_log_probs": [-0.1]}]))
        buf.append(SampleIndexEntry(f"s{i}", 0, ref, tokens=10 + i, provenance=prov))
    return buf


def test_the_batch_reader_splits_a_several_engine_group_and_quarantines_it_by_its_main_engine(tmp_path):
    record = _island(FakeEngine())
    one, both = dict(record), _engines(3, 1, record)
    k, k1, k2 = xg.source_key(one), xg.engine_source_key(both, "e1"), xg.engine_source_key(both, "e2")
    entries = [one, both, both, both, one]
    reader = br.BatchReader(_buffer(tmp_path, entries), max_policy_age=4, prefetch=False, read_workers=1)
    out, rep = reader.take(0, 2, current_version=0)
    assert [p for p, _ in out] == [0, 1]
    assert rep.source_tokens == {k: 10, k1: 8, k2: 3}  # the 11 tokens of group 1 split 3:1
    assert rep.position_sources == {0: k, 1: k1} and rep.source_groups == {k: 1, k1: 1}
    reader.set_xhw_actions({k2: {"action": "quarantine", "until_round": 5}})  # not its main engine: trained
    out, rep = reader.take(1, 1, current_version=0)
    assert [p for p, _ in out] == [2] and rep.quarantined_groups == 0
    reader.set_xhw_actions({k1: {"action": "quarantine", "until_round": 5}})  # its main engine: passed over
    out, rep = reader.take(2, 1, current_version=0)
    assert [p for p, _ in out] == [4] and rep.quarantined_groups == 1


# ---------------------------------------------------------------------- 4.4: abort while waiting for an engine
def test_an_abort_while_a_call_waits_for_an_engine_sends_it_again_after_the_load_and_takes_nothing_out():
    pool, engines = _pool(lambda prompt, i: [7, 8], wait_limit_s=60.0, poll_s=0.01)
    pool.mark_down("e1", "reclaimed")
    pool.mark_down("e2", "reclaimed")  # no engine up: the call waits in the pool
    switch = TurnSwitch(pool, wait_s=0.0)
    out: dict = {}

    def call():
        try:
            out["value"] = switch.generate_tokens_routed([[1, 2, 3]], SamplingParams(max_tokens=4), affinity="s1")
        except BaseException as error:  # noqa: BLE001 - the test asserts on it
            out["error"] = error

    caller = threading.Thread(target=call, daemon=True)
    caller.start()
    deadline = time.monotonic() + 10
    while pool.stats()["waits"] < 1:
        assert time.monotonic() < deadline
        time.sleep(0.002)
    marked = pool.stats()["marked_down"]

    def load():  # the replacement node is back; the release loads on it
        pool.mark_up("e2")
        return pool.load("/remote/releases/v4", 4)

    switch.switch(load, seq=1)
    caller.join(10)
    assert "error" not in out, out
    routed = out["value"]
    assert routed.route.engine_id == "e2" and routed.completions[0][0].weight_version == 4
    assert switch.aborted_total == 1 and switch.resent_total == 1 and pool.stats()["aborted"] == 1
    states = pool.engine_states()
    assert pool.stats()["marked_down"] == marked and states["e2"]["state"] == "up"
    assert states["e1"]["down_by"] == "external"  # only the lifecycle manager's take-out


# ---------------------------------------------------------------------- the round writes the engines
class PoolRecorder:
    """Each harness turn is a model call through TurnSwitch -> EnginePool with the
    trial's affinity; its provenance is the records proxy's (turn_provenance)."""

    def __init__(self, switch: TurnSwitch) -> None:
        self.switch = switch
        self.turns: dict[str, list[TokenTurn]] = {}

    async def open(self, trajectory_id, sampling_params):
        self.turns[trajectory_id] = []
        return f"http://unused/{trajectory_id}"

    async def call(self, trajectory_id):
        turns = self.turns[trajectory_id]
        stream = list(turns[-1].prompt_ids + turns[-1].completion_ids) if turns else [1, 2]
        prompt = (*stream, 5) if turns else tuple(stream)
        routed = await asyncio.to_thread(self.switch.generate_tokens_routed, [list(prompt)],
                                         SamplingParams(max_tokens=4), affinity=trajectory_id)
        c = routed.completions[0][0]
        prov = records_mod.turn_provenance(self.switch, routed.route, sampler_id="records-proxy",
                                           sampling=SamplingParams(max_tokens=4))
        turns.append(TokenTurn(prompt_ids=prompt, completion_ids=c.token_ids, completion_logprobs=c.logprobs,
                               policy_version=c.weight_version, provenance=prov))

    async def close(self, trajectory_id):
        return self.turns.pop(trajectory_id)


class MoveHarness:
    """Two model calls per trial; between them the engine of the first is taken out."""

    def __init__(self, recorder: PoolRecorder, pool: EnginePool) -> None:
        self.recorder, self.pool = recorder, pool
        self.lock = threading.Lock()

    async def run(self, task, endpoint):
        tid = endpoint.rsplit("/", 1)[-1]
        await self.recorder.call(tid)
        with self.lock:
            first = self.recorder.turns[tid][0].provenance["engine_id"]
            if self.pool.engine_states()[first]["state"] == "up":
                self.pool.mark_down(first, "node reclaimed")
                self.pool.mark_up("e2" if first == "e1" else "e1")
        await self.recorder.call(tid)
        return TrialVerdict(rewards={"reward": 1.0})


def test_the_round_writes_the_engines_of_its_trials_into_the_group_entry_and_samples(tmp_path):
    pool, _ = _pool(lambda prompt, i: [8, 9], start=False)
    pool.start(None, 0)
    switch = TurnSwitch(pool, wait_s=30.0)
    recorder = PoolRecorder(switch)
    harness = MoveHarness(recorder, pool)
    sampling = SamplingParams(max_tokens=8, n=1)
    record = Provenance.of(pool.identity, sampler_id="s", sampling=sampling)
    buffer = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)
    rnd = AgenticRound(pool, GroupWriter(buffer, "s"), recorder=recorder, harness=harness, max_in_flight=1,
                       max_response_len=64, min_samples=1, task_defaults={"provider": "docker"},
                       prompts=lambda r: [PromptItem("a", "task a", metadata={
                           "agent_task": {"instance_id": "fix-git", "agent_name": "x"}})] if r == 0 else [],
                       sampling=sampling, provenance=record, emit=lambda n, **f: None, weight_switch="turn",
                       turn_switch=switch, release_poll_s=0.0, wait_s=0.005)
    rnd.release_pending = lambda: 9
    try:
        rnd(0)
        rnd.flush()
    finally:
        rnd.close()
    reader = FileSampleBuffer(CheckpointStore(tmp_path), batch_size=1)
    reader.refresh()
    (entry,) = [s.entry for s in reader.select("t", 100)]
    (sample,) = decode_group(reader.read_payload(entry.payload_ref))
    hardware = {k: record.to_record()[k] for k in HW}
    engines = {"e1": {"turns": 1, "tokens": 2, **hardware}, "e2": {"turns": 1, "tokens": 2, **hardware}}
    assert sample["metadata"]["provenance"] == {**record.to_record(), "engines": engines, "engine_migrations": 1}
    assert entry.provenance == {**record.to_record(), "engines": engines, "engine_migrations": 1}


# ---------------------------------------------------------------------- review fixes
def _cross_engine_buffer(tmp_path, mixes):
    record = _island(FakeEngine())
    return _buffer(tmp_path, [_engines(n1, n2, record) for n1, n2 in mixes]), record


@pytest.mark.parametrize("mixes", [[(5, 4), (4, 5), (5, 5), (4, 5)], [(9, 1), (8, 2), (9, 1), (7, 3)]],
                         ids=["balanced", "skewed"])
def test_quarantining_one_engine_does_not_empty_a_batch_of_cross_engine_groups(tmp_path, mixes):
    """Every group spans both engines (a pool spreads a group's sessions): a group is
    passed over only when its main engine is quarantined, never because any engine is."""
    buffer, record = _cross_engine_buffer(tmp_path, mixes)
    prov = _engines(1, 1, record)
    k1, k2 = xg.engine_source_key(prov, "e1"), xg.engine_source_key(prov, "e2")
    owners = [xg.group_source(_engines(n1, n2, record)) for n1, n2 in mixes]
    reader = br.BatchReader(buffer, max_policy_age=4, prefetch=False, read_workers=1)
    # quarantine the engine that is the main engine of the fewest groups
    target = k2 if owners.count(k2) <= owners.count(k1) else k1
    reader.set_xhw_actions({target: {"action": "quarantine", "until_round": 9}})
    out, rep = reader.take(0, len(mixes) - owners.count(target), current_version=0)
    assert [p for p, _ in out] == [i for i, o in enumerate(owners) if o != target]
    assert rep.quarantined_groups == owners[:out[-1][0] + 1].count(target)  # those passed over on the way
    assert set(rep.position_sources.values()) <= {k1, k2} - {target}


def _drift_rounds(guard, record, mixes, truth):
    event = None
    for rollout_id, (n1, n2) in enumerate(mixes):
        prov = _engines(n1, n2, record)
        shares = xg.split_tokens(prov, 1000)
        value = sum(truth[k.split("|")[0].split("@")[1]] * t / 1000 for k, t in shares.items())
        event = guard.observe(rollout_id, shares, {"train_rollout_logprob_abs_diff": value,
                                                   "train_rollout_kl": 0.001, "sc_is_clipped": 0.0},
                              source_groups={xg.group_source(prov): 4})
    return event, xg.engine_source_key(prov, "e1"), xg.engine_source_key(prov, "e2")


def test_the_guard_holds_a_quarantine_of_the_engine_every_group_belongs_to():
    """e1 is the main engine of every group: quarantining it would pass every group
    over (the readers' rule), so the guard holds it as would_empty_batch; e2 owns no
    group, so its quarantine passes nothing over and is applied."""
    record = _island(FakeEngine())
    mixes = [(950, 50), (800, 200), (650, 350), (550, 450)]  # e1 the main engine throughout
    event, k1, k2 = _drift_rounds(xg.XhwGuard(window=4, min_rounds=2), record, mixes, {"e1": 0.30, "e2": 0.02})
    assert event["sources"][k1]["level"] == "warn" and event["actions"] == {}
    assert {"metric": None, "reason": "would_empty_batch"} in event["sources"][k1]["held"]
    event, k1, k2 = _drift_rounds(xg.XhwGuard(window=4, min_rounds=2), record, mixes, {"e1": 0.02, "e2": 0.60})
    assert set(event["actions"]) == {k2}


def test_balanced_pool_shares_are_held_as_collinear_not_acted_on():
    """A pool spreads every group about evenly over its engines: the share matrix is
    nearly collinear and the drifting engine is held (warn), not quarantined."""
    record = _island(FakeEngine())
    mixes = [(500, 500), (510, 490), (490, 510), (505, 495), (495, 505)]
    event, k1, k2 = _drift_rounds(xg.XhwGuard(window=5, min_rounds=2), record, mixes, {"e1": 0.02, "e2": 0.60})
    assert event["actions"] == {} and event["sources"][k2]["level"] == "warn"
    assert {h["reason"] for h in event["sources"][k2]["held"]} == {"collinear"}


def test_the_miles_round_metadata_reports_the_groups_by_group_source(tmp_path):
    buffer, record = _cross_engine_buffer(tmp_path, [(3, 1), (1, 3)])
    reader = br.BatchReader(buffer, max_policy_age=4, prefetch=False, read_workers=1)
    groups, rep = reader.take(0, 2, current_version=0)
    _, meta = br.xhw_round(groups, rep, {}, std_normalized=False)
    prov = _engines(1, 1, record)
    assert meta["buffer_source_groups"] == {xg.engine_source_key(prov, "e1"): 1, xg.engine_source_key(prov, "e2"): 1}


def test_the_driver_hands_the_groups_by_group_source_to_the_guard():
    from yeto.rl.engine.driver import IslandDriver

    seen = []

    class Guard:
        action = "quarantine"

        def observe(self, rollout_id, tokens, metrics, **kw):
            seen.append(kw)
            return {"actions": {}, "sources": {}}

    d = NS(xhw_guard=Guard(), xhw_actions_sink=None, emit=lambda *a, **k: None)
    batch = NS(buffer_source_tokens={"a": 1}, buffer_source_groups={"a": 1}, buffer_source_stats=None,
               buffer_xhw_quarantined=0, buffer_xhw_downweighted=0)
    IslandDriver._guard_sources(d, 0, batch, {})
    assert seen == [{"source_groups": {"a": 1}}]


class BlockingMember(PoolMember):
    """Its next ``block`` calls wait until ``release`` is set or an abort ends them."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.block = 0
        self.release = threading.Event()
        self.entered = threading.Event()
        self._aborted = threading.Event()

    def generate_tokens(self, prompts, sampling, *, stop_token_ids=()):
        if self.block > 0:
            self.block -= 1
            self.entered.set()
            while not self.release.is_set():
                if self._aborted.is_set():
                    self._aborted.clear()
                    raise SamplerEngineError("vllm finish_reason 'abort'")
                time.sleep(0.002)
        return super().generate_tokens(prompts, sampling, stop_token_ids=stop_token_ids)

    def abort_generations(self) -> None:
        self.aborts += 1
        self._aborted.set()


def test_a_migrating_turn_aborted_at_a_switch_and_sent_again_is_still_a_migration(qwen):
    model = ScriptedModel(qwen, SCRIPT)
    engines = {"e1": BlockingMember(token_reply=model), "e2": BlockingMember(token_reply=model)}
    pool = EnginePool(engines, probe_interval_s=None)
    pool.start(None, 3)
    switch = TurnSwitch(pool, wait_s=0.0)
    proxy = RecordsProxy(switch, qwen, model="policy", signed_sampling=SIGNED)
    engines["e2"].block = 1  # the migrating call blocks on e2 until the switch aborts it

    def between(turn):
        if turn == 1:
            pool.mark_down("e1", "node reclaimed")

    runner = threading.Thread(target=_run_turns, args=(proxy, "t", 2), kwargs={"between": between}, daemon=True)
    runner.start()
    assert engines["e2"].entered.wait(10)
    switch.switch(lambda: pool.load("/remote/releases/v4", 4), seq=1)
    runner.join(10)
    assert not runner.is_alive() and switch.resent_total == 1
    turns = _turns(proxy.records("t"))
    assert [t["provenance"]["engine_id"] for t in turns] == ["e1", "e2"]
    assert [t["provenance"].get("migrated") for t in turns] == [None, "true"]
    (sample,) = agentic_samples(ITEM, _finished(turns_from_records(proxy.records("t"))), version=3,
                                provenance=_island(pool), group_index=0, index=0)
    assert sample["metadata"]["provenance"]["engine_migrations"] == 1 and pool.migrations == 1


def test_a_call_that_failed_on_the_new_engine_does_not_hide_the_next_calls_migration():
    engines = {"e1": PoolMember(token_reply=lambda p, i: [1]), "e2": PoolMember(token_reply=lambda p, i: [2])}
    pool = EnginePool(engines, probe_interval_s=None)
    pool.start(None, 3)
    sampling = SamplingParams(max_tokens=2)
    assert pool.generate_tokens_routed([[1]], sampling, affinity="s").route.engine_id == "e1"
    pool.mark_down("e1", "node reclaimed")
    inner = engines["e2"].generate_tokens
    engines["e2"].generate_tokens = lambda *a, **k: (_ for _ in ()).throw(SamplerEngineError("HTTP 400"))
    with pytest.raises(SamplerEngineError, match="HTTP 400"):  # a refused request: raised, nothing served
        pool.generate_tokens_routed([[1]], sampling, affinity="s")
    engines["e2"].generate_tokens = inner
    route = pool.generate_tokens_routed([[1]], sampling, affinity="s").route
    assert route.engine_id == "e2" and route.migrated and pool.migrations == 1
    again = pool.generate_tokens_routed([[1]], sampling, affinity="s").route
    assert not again.migrated and pool.stats()["affinity_hits"] == 1


def test_a_call_in_flight_when_its_key_is_forgotten_does_not_write_it_back():
    engines = {"e1": BlockingMember(token_reply=lambda p, i: [1]), "e2": BlockingMember(token_reply=lambda p, i: [2])}
    pool = EnginePool(engines, probe_interval_s=None)
    pool.start(None, 3)
    engines["e1"].block = 1
    out: dict = {}
    caller = threading.Thread(target=lambda: out.update(r=pool.generate_tokens_routed(
        [[1]], SamplingParams(max_tokens=2), affinity="s")), daemon=True)
    caller.start()
    assert engines["e1"].entered.wait(10)
    pool.forget("s")
    engines["e1"].release.set()
    caller.join(10)
    assert out["r"].route.engine_id == "e1"
    assert pool.last_route("s") is None and "s" not in pool._affinity
    # the key used again later is remembered as usual
    assert pool.generate_tokens_routed([[1]], SamplingParams(max_tokens=2), affinity="s").route.engine_id == "e1"
    assert pool.last_route("s").engine_id == "e1"
