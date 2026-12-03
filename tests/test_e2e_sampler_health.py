"""Sampler / dispense side of the end-to-end health fixes (CPU).

* a gateway outage does not use up a task's redo limit, and a retry backs off (11.1);
* a group lost wholly to the task's definition is dropped once, not requeued (11.2);
* an AgentENV sampler without the store dispenser, or with a sandbox cap below the
  group size, is refused at start (11.3; the planner version check is in
  test_agentic_engine_sampler.py);
* no ready task raises an alert with the reasons; one task id precedence (11.4);
* drop_zero_variance_groups works on the agentic path (11.5).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.test_agentic_round_streaming import Harness, Prompts, Recorder, _round
from tests.test_store_dispense import FakeObjects, _open, _rows, _slots, _status, _write
from yeto.rl.agentic import TrialVerdict
from yeto.rl.engine import agentic_round as ar
from yeto.rl.engine import store_dispense as sd
from yeto.rl.engine.agentic_round import GROUP_EVENT, ROUND_EVENT
from yeto.rl.engine.task_dispense import DispenseEnded

HK = "agentenv:gw1"


# ------------------------------------------------------------------ 11.1 gateway outage
def _aborted(exc_type: str, message: str):
    """A finished trial ABORTED before any model call (the shape infra_failure reads)."""
    from yeto.rl.agentic import Outcome

    verdict = TrialVerdict(rewards=None, exception_type=exc_type, exception_message=message)
    trajectory = SimpleNamespace(outcome=Outcome.ABORTED, reason=exc_type, verdict=verdict, error_detail="",
                                 reward=0.0)
    return SimpleNamespace(trajectory=trajectory, turns=(), segments=None)


def test_unreachable_definition_and_other_failures_are_told_apart():
    refused = _aborted("AgentenvError", "agentenv create failed: ConnectError: [Errno 111] Connection refused")
    proxy = _aborted("AgentenvError", "agentenv create failed: HTTP 502: bad gateway")
    timeout = _aborted("ComposeInfraError", "docker compose up did not run to completion: agentenv exec "
                                            "failed: ReadTimeout: timed out")
    answered = _aborted("AgentenvError", "agentenv create failed: HTTP 500: internal error")
    quota = _aborted("AgentenvQuotaError", "agentenv create failed: HTTP 429: rate limited")
    unhealthy = _aborted("ComposeDefinitionError", "docker compose up failed (1): container web is unhealthy")
    for result in (refused, proxy, timeout):
        assert ar.gateway_unreachable(result) and not ar.definition_error(result)
    for result in (answered, quota):
        assert ar.infra_failure(result) and not ar.gateway_unreachable(result)
    assert ar.definition_error(unhealthy) and not ar.gateway_unreachable(unhealthy)
    assert ar.infra_failure(unhealthy) is None  # never retried in place either


def test_retry_backoff_doubles_up_to_the_cap_less_what_the_trial_ran():
    assert [ar.retry_backoff(5.0, a) for a in (1, 2, 3, 4, 5)] == [5.0, 10.0, 20.0, 40.0, 60.0]
    assert ar.retry_backoff(5.0, 2, ran_s=4.0) == 6.0 and ar.retry_backoff(5.0, 1, ran_s=600) == 0.0
    assert ar.retry_backoff(0.0, 3) == 0.0


def test_a_five_minute_gateway_outage_exhausts_no_task(tmp_path):
    """Every group fails on an unreachable gateway for 5 (server) minutes: with the
    ``unreachable`` report no attempt counts toward max_redo (2), the sampler holds each
    released slot for a growing backoff, and once the gateway is back every task trains.
    The same failures reported as plain infra exhaust the tasks within three attempts."""
    store = FakeObjects()
    path = _write(tmp_path, _rows(3))
    s = _open(path, store, groups=3, config={"max_redo": 2})
    start = s._clock()
    attempts = 0
    while s._clock() - start < 300:
        spots = _slots(s(0))
        assert spots
        outcome = {p: {"reason": "below_min_samples"} for p in spots}
        out = s.written(0, [], requeue=spots, unreachable=spots, outcome=outcome)
        assert out["requeued"] == 0 and out["unreachable"] == len(spots)
        attempts += len(spots)
    assert attempts > 9  # more attempts than 3 tasks x (max_redo + 1): none counted
    totals = _status(store)["totals"]
    assert totals["exhausted"] == 0 and totals["trained"] == 0
    reasons = _status(store)["tasks"][0]["failure_reasons"]
    assert reasons and all(r.endswith("release:gateway_unreachable") for r in reasons)
    # the gateway is back: the next claims are the same tasks, written and trained
    trained: set[int] = set()
    while len(trained) < 3:
        spots = _slots(s(0))
        s.written(0, spots)
        trained.update(spots)
    with pytest.raises(DispenseEnded):
        s(0)
    totals = _status(store)["totals"]
    assert totals["trained"] == 3 and totals["exhausted"] == 0
    # before: the same outage reported as infra exhausts a task after max_redo + 1 attempts
    plain = FakeObjects()
    (tmp_path / "plain").mkdir()
    s2 = _open(_write(tmp_path / "plain", _rows(1)), plain, groups=1, config={"max_redo": 2})
    for _ in range(3):
        spots = _slots(s2(0))
        s2.written(0, [], requeue=spots, outcome={p: {"reason": "below_min_samples"} for p in spots})
    with pytest.raises(DispenseEnded):
        s2(0)
    assert _status(plain)["totals"]["exhausted"] == 1


def test_the_backoff_holds_a_released_slot_from_this_sampler_only(tmp_path):
    store = FakeObjects()
    path = _write(tmp_path, _rows(1))
    s = _open(path, store, groups=1)
    (spot,) = _slots(s(0))
    s.written(0, [], requeue=[spot], unreachable=[spot])
    assert s._cooling(spot) and s._claim(1)[0] == []  # held here for 30 s
    other = _open(path, store, holder="s1", groups=1)
    assert _slots(other(0)) == [spot]  # another sampler (another gateway path) may take it
    assert sd.unreachable_backoff(1) == 30.0 and sd.unreachable_backoff(3) == 120.0
    assert sd.unreachable_backoff(9) == sd.UNREACHABLE_BACKOFF_MAX_S


class _Failing(Harness):
    """Every trial of a prompt ABORTED with ``errors[prompt]`` (type, message) before any model call."""

    def __init__(self, errors):
        super().__init__({p: 0.0 for p in errors})
        self.errors = errors

    async def run(self, task, endpoint):
        prompt = next(p for p in self.errors if f"-{p}-" in task.trajectory_id)
        self.started.append(task.trajectory_id)
        exc_type, message = self.errors[prompt]
        return TrialVerdict(rewards=None, exception_type=exc_type, exception_message=message)


class _Recording(Prompts):
    def __init__(self, rounds):
        super().__init__(rounds, dispensed=True)
        self.kwargs: list[dict] = []
        self.written = self._written_kw

    def _written_kw(self, rollout_id, positions, *, unwritten="drop", keep=(), **kw):
        self.kwargs.append({"positions": list(positions), **kw})
        return {"rollout_id": rollout_id}


class _NoCalls(Recorder):
    """A trial that failed before the agent ran recorded no model call."""

    async def close(self, trajectory_id):
        await super().close(trajectory_id)
        return []


def _settle(tmp_path, harness, prompts, *, no_calls=False, **kw):
    rnd, engine, events = _round(tmp_path, harness, prompts, **kw)
    if no_calls:
        rnd.recorder = _NoCalls(engine)
    try:
        rnd(0)
        rnd.flush()
    finally:
        rnd.close()
    return events


def test_an_unreachable_group_is_reported_unreachable_and_its_retries_back_off(tmp_path):
    """The round classifies the losses: a group lost only to an unreachable gateway goes
    to the dispenser as ``unreachable`` (not counted), its in-place retries wait first;
    a gateway 5xx is still a counted infra requeue."""
    harness = _Failing({"down": ("AgentenvError", "agentenv create failed: ConnectError: refused"),
                        "five": ("AgentenvError", "agentenv create failed: HTTP 500: boom")})
    prompts = _Recording({0: ["down", "five"]})
    events = _settle(tmp_path, harness, prompts, no_calls=True, infra_retries=1, infra_retry_backoff_s=0.05)
    pos = prompts.positions
    by_prompt = {f["prompt_id"]: f for n, f in events if n == GROUP_EVENT}
    assert by_prompt["down"]["dropped_reason"] == "below_min_samples"
    assert by_prompt["down"]["gateway_unreachable_trials"] == 2
    calls = {tuple(c.get("requeue", ())): c for c in prompts.kwargs}
    down, five = calls[(pos["down"],)], calls[(pos["five"],)]
    assert down["unreachable"] == [pos["down"]]
    assert "unreachable" not in five and "dropped" not in five
    retries = [f for n, f in events if n == ar.RETRY_EVENT]
    assert retries and all(0 < f["backoff_s"] <= 0.05 for f in retries)  # less what the trial ran


# ------------------------------------------------------------------ 11.2 definition errors
def test_a_group_lost_wholly_to_its_definition_is_dropped_once(tmp_path):
    """Every trial of a task fails on its own compose project (a service unhealthy or
    exited): the group ends definition_error and the store dispenser settles the task
    dropped with that reason, once. A mixed group stays a counted infra requeue."""
    harness = _Failing({"hc": ("ComposeDefinitionError", "docker compose up failed (1): web is unhealthy"),
                        "exit": ("ComposeDefinitionError", "docker compose up failed (1): db exited (1)")})
    prompts = _Recording({0: ["hc", "exit"]})
    events = _settle(tmp_path, harness, prompts, no_calls=True, infra_retries=2)
    groups = {f["prompt_id"]: f for n, f in events if n == GROUP_EVENT}
    assert {groups[p]["dropped_reason"] for p in ("hc", "exit")} == {ar.GROUP_DEFINITION_ERROR}
    assert all(groups[p]["definition_error_trials"] == 2 and groups[p]["infra_retries"] == [0, 0]
               for p in ("hc", "exit"))
    for prompt in ("hc", "exit"):
        (call,) = [c for c in prompts.kwargs if prompts.positions[prompt] in c.get("dropped", ())]
        assert call["outcome"][prompts.positions[prompt]]["reason"] == ar.GROUP_DEFINITION_ERROR
    (round_event,) = [f for n, f in events if n == ROUND_EVENT and not f.get("flush")] or [
        f for n, f in events if n == ROUND_EVENT][:1]
    assert round_event["agentic"]["groups_below_min"] == 0


def test_the_store_dispenser_drops_a_definition_error_once_and_counts_a_5xx(tmp_path):
    store = FakeObjects()
    path = _write(tmp_path, _rows(2))
    s = _open(path, store, groups=2, config={"max_redo": 2})
    a, b = _slots(s(0))
    out = s.written(0, [], requeue=[a, b], dropped=[a],
                    outcome={a: {"reason": "definition_error"}, b: {"reason": "below_min_samples"}})
    assert out["dropped"] == 1 and out["requeued"] == 1
    tasks = {t["slot"]: t for t in _status(store)["tasks"]}
    assert tasks[a]["state"] == "dropped"
    assert tasks[b]["state"] == "queued" and tasks[b]["failure_reasons"] == ["0:infra:below_min_samples"]
    assert _slots(s(0)) == [b]  # the dropped task never goes out again


# ------------------------------------------------------------------ 11.3 start checks
def _gateway_spec(dispense):
    spec = {"sampler_id": "s0", "sampling": {"n": 8},
            "prompts": {"format": "agentic", "path": "/nonexistent", "input_key": "text", "groups_per_round": 1},
            "agentic": {"envs": {"run": "r", "hosts": [], "agentenv_gateways": [{"name": "gw1"}]},
                        "task_defaults": {"provider": "agentenv"}}}
    if dispense is not None:
        spec["prompts"]["dispense"] = dispense
    return spec


@pytest.mark.parametrize("dispense", [None, {"address": "127.0.0.1:1", "learner_id": 0},
                                      {"backend": "tcp", "address": "127.0.0.1:1"}])
def test_an_agentenv_gateway_without_the_store_dispenser_refuses_the_start(dispense):
    from yeto.rl.engine.engine_sampler_entry import SamplerSpecError, build_prompts, check_gateway_dispenser

    with pytest.raises(SamplerSpecError, match="AgentENV gateway.*gw1.*store dispenser"):
        build_prompts(_gateway_spec(dispense), {})
    check_gateway_dispenser(_gateway_spec({"backend": "store"}))  # the store dispenser passes
    no_gateway = _gateway_spec(None)
    no_gateway["agentic"]["envs"].pop("agentenv_gateways")
    check_gateway_dispenser(no_gateway)  # docker hosts: unchanged


def test_a_sandbox_cap_below_the_group_size_refuses_the_start():
    from yeto.sandbox.envs import EnvsConfig, EnvsError
    from yeto.sandbox.gate import SandboxGate

    class Limits:
        def __init__(self, limit):
            self.limit = limit

        def slots(self, provider):
            return None if self.limit is None else SimpleNamespace(limit=self.limit, held=0)

    cfg = EnvsConfig(run="r", hosts=[], tasksets=[])
    gateway = SimpleNamespace(name="gw1", max_sandboxes=4)
    gate = SandboxGate(None, cfg, host=None, group_size=8, provider="agentenv", gateway=gateway, limits=Limits(None))
    with pytest.raises(EnvsError, match=r"max_sandboxes is 4, below the group size sampling.n 8"):
        gate.check_room()
    gateway.max_sandboxes = 8
    gate.check_room()
    gate = SandboxGate(None, cfg, host=None, group_size=8, provider="agentenv", gateway=gateway, limits=Limits(6))
    with pytest.raises(EnvsError, match=r"HARBOR_MAX_SANDBOXES\) is 6, below the group size sampling.n 8"):
        gate.check_room()
    host = SimpleNamespace(name="h1", max_sandboxes=2)
    gate = SandboxGate(None, cfg, host=host, group_size=4, provider="remote-docker", limits=Limits(None))
    with pytest.raises(EnvsError, match=r"hosts\[h1\].max_sandboxes is 2"):
        gate.check_room()


def test_the_sampler_start_checks_the_room(tmp_path, monkeypatch):
    """store_dispensed_prompts runs the room check on the gate it builds."""
    from yeto.rl.engine import engine_sampler_entry as entry
    from yeto.sandbox import gate as gate_mod

    calls = []

    class Gate:
        def check_room(self):
            calls.append("room")
            raise gate_mod.EnvsError("max_sandboxes is 4, below the group size sampling.n 8")

        def check_docker(self):
            calls.append("docker")

    monkeypatch.setattr(gate_mod, "gate_from_spec", lambda *a, **k: Gate())
    spec = _gateway_spec({"backend": "store", "namespace": "run/dispense"})
    spec.update(store=str(tmp_path / "store"), prompts={**spec["prompts"], "path": str(_write(tmp_path, _rows(1)))})
    with pytest.raises(entry.SamplerSpecError, match="below the group size"):
        entry.store_dispensed_prompts(spec, environ={"YETO_SAMPLER_INCARNATION": "i0"})
    assert calls == ["room"]


# ------------------------------------------------------------------ 11.4 no ready task
def _manifest(objects, tasks):
    from yeto.sandbox import ready as ready_mod

    ready_mod.merge_write(objects, "sandbox/ready.json", "r", tasks=tasks)


def _entry(**kw):
    return {"hosts": {HK: {"prepared": True, "error": None, "infra_error": None, "digest": "sha256:d",
                           "validation": {"passed": True, "digest": "sha256:d"}, **kw}}}


class _ViewGate:
    def __init__(self, view):
        self._view = view
        self.host = None

    def view(self):
        return self._view

    def free_groups(self):
        return None

    def claimed(self, groups):
        pass


def test_no_ready_task_raises_an_alert_with_the_reasons(tmp_path):
    """Stage copies without warmup markers, or a manifest prepared under another gateway
    name: no task is ready. The dispenser says so (rl_dispense_no_ready_tasks, with the
    reasons and the manifest's hosts) instead of waiting silently; once, then again
    when the reasons change, and ``cleared`` once a task is ready."""
    from yeto.sandbox.agentenv_types import STAGED_MARKER
    from yeto.sandbox.gate import GatewayView

    objects = sd.DirObjects(tmp_path / "manifest")
    _manifest(objects, {"t0": _entry(), "t1": _entry(), "t2": {"hosts": {"agentenv:boat01": {"prepared": True}}}})
    doc = json.loads(objects.read("sandbox/ready.json"))
    tasks_dir = tmp_path / "tasks"
    for tid in ("t0", "t1"):
        (tasks_dir / tid).mkdir(parents=True)
    events = []
    store = FakeObjects()
    path = _write(tmp_path, _rows(3))
    view = GatewayView(doc, HK, tasks_dir=tasks_dir)
    s = _open(path, store, groups=1, gate=_ViewGate(view), emit=lambda e, **f: events.append((e, f)))
    assert s._claim(1)[0] == []
    alerts = [f for e, f in events if e == sd.NO_READY_EVENT]
    assert len(alerts) == 1 and alerts[0]["state"] == "none_ready"
    assert alerts[0]["reasons"] == {"marker_missing": 2, "gateway_not_in_manifest": 1}
    assert alerts[0]["examples"]["gateway_not_in_manifest"] == ["t2"]
    assert alerts[0]["manifest_hosts"] == ["agentenv:boat01", HK] and alerts[0]["host"] == HK
    s._claim(1)
    assert len([f for e, f in events if e == sd.NO_READY_EVENT]) == 1  # the same reasons: no repeat
    # markers of another gateway name, then of another digest: the reasons change
    for tid in ("t0", "t1"):
        (tasks_dir / tid / STAGED_MARKER).write_text(json.dumps({"host": "agentenv:boat01", "digest": "sha256:d"}))
    s.gate = _ViewGate(GatewayView(doc, HK, tasks_dir=tasks_dir))
    s._claim(1)
    assert [f for e, f in events if e == sd.NO_READY_EVENT][-1]["reasons"] == {
        "marker_other_gateway": 2, "gateway_not_in_manifest": 1}
    (tasks_dir / "t0" / STAGED_MARKER).write_text(json.dumps({"host": HK, "digest": "sha256:other"}))
    s.gate = _ViewGate(GatewayView(doc, HK, tasks_dir=tasks_dir))
    s._claim(1)
    assert [f for e, f in events if e == sd.NO_READY_EVENT][-1]["reasons"]["digest_mismatch"] == 1
    (tasks_dir / "t0" / STAGED_MARKER).write_text(json.dumps({"host": HK, "digest": "sha256:d"}))
    s.gate = _ViewGate(GatewayView(doc, HK, tasks_dir=tasks_dir))
    assert s._claim(1)[0] == [0]
    cleared = [f for e, f in events if e == sd.NO_READY_EVENT][-1]
    assert cleared["state"] == "cleared" and cleared["host"] == HK


def test_the_gate_and_the_trial_take_the_same_task_id():
    """A row with both names: task_id first, as AgentTask.from_mapping."""
    from yeto.rl.agentic import AgentTask

    row = {"metadata": {"instance_id": "miles-name", "task_id": "the-task", "agent": "pi", "provider": "docker"}}
    assert sd.row_task_id(row) == "the-task" == AgentTask.from_mapping(row["metadata"]).task_id
    assert sd.row_task_id({"metadata": {"instance_id": "only"}}) == "only"


# ------------------------------------------------------------------ 11.5 zero variance
class _Rewards(Harness):
    def __init__(self, rewards):
        super().__init__({p: 0.0 for p in rewards})
        self.rewards = rewards

    async def run(self, task, endpoint):
        prompt = next(p for p in self.rewards if f"-{p}-" in task.trajectory_id)
        j = int(task.trajectory_id.rsplit("-", 1)[1].split("_")[0])
        return TrialVerdict(rewards={"reward": self.rewards[prompt][j]})


@pytest.mark.parametrize("drop", [True, False])
def test_drop_zero_variance_groups_works_on_the_agentic_path(tmp_path, drop):
    harness = _Rewards({"flat": [0.0, 0.0], "ones": [1.0, 1.0], "mixed": [0.0, 1.0]})
    prompts = _Recording({0: ["flat", "ones", "mixed"]})
    events = _settle(tmp_path, harness, prompts, drop_zero_variance=drop)
    groups = {f["prompt_id"]: f for n, f in events if n == GROUP_EVENT}
    assert groups["mixed"]["written"]
    for prompt in ("flat", "ones"):
        assert groups[prompt]["written"] is (not drop)
        assert groups[prompt]["dropped_reason"] == ("zero_variance" if drop else None)
    agentic = [f["agentic"] for n, f in events if n == ROUND_EVENT]
    if drop:
        assert sum(a["zero_variance_groups"] for a in agentic) == 2 and agentic[-1]["zero_variance_groups_total"] == 2
        dropped = sorted(p for c in prompts.kwargs for p in c.get("dropped", ()))
        assert dropped == sorted(prompts.positions[p] for p in ("flat", "ones"))
    else:
        assert all("zero_variance_groups" not in a for a in agentic)


def test_the_spec_switch_reaches_the_agentic_round(tmp_path):
    """build_engine_sampler sets drop_zero_variance on whatever round it builds; the
    agentic round reads it at its settle (it was ignored there before)."""
    harness = _Rewards({"flat": [1.0, 1.0]})
    prompts = _Recording({0: ["flat"]})
    rnd, engine, events = _round(tmp_path, harness, prompts)
    rnd.drop_zero_variance = True  # what build_engine_sampler does with the spec's flag
    try:
        rnd(0)
        rnd.flush()
    finally:
        rnd.close()
    (group,) = [f for n, f in events if n == GROUP_EVENT]
    assert group["dropped_reason"] == "zero_variance" and not group["written"]
