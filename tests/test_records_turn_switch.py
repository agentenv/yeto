"""The records proxy behind a turn switch (``weight_switch: turn``, CPU): a turn
that waited at the closed gate through a load is recorded at the version it ran
on; a load inside one generation still fails the turn closed."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest

from test_records_proxy import SCRIPT, SIGNED, ScriptedModel, echo, engine_for, qwen, responses_body, tool_output, user_item  # noqa: F401
from yeto.rl.engine.turn_switch import TurnSwitch
from yeto.rl.harness.gateway.proxy import RecordsProxy
from yeto.rl.harness.gateway.records import RecordsMismatch


def _wait(predicate, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.002)


def test_a_turn_held_at_the_gate_through_a_load_is_recorded_at_the_new_version(qwen):
    engine = engine_for(ScriptedModel(qwen, SCRIPT))  # serves v3
    switch = TurnSwitch(engine, wait_s=30.0)
    proxy = RecordsProxy(switch, qwen, model="policy", signed_sampling=SIGNED)
    first = asyncio.run(proxy.handle("responses", responses_body([user_item("go")]), trajectory_id="t"))
    loading, release = threading.Event(), threading.Event()

    def load():
        loading.set()
        release.wait(10)
        engine.load(Path("r4"), 4)

    switching = threading.Thread(target=switch.switch, args=(load,), daemon=True)
    switching.start()
    _wait(loading.is_set)  # the gate is closed and the load runs
    items = [user_item("go")] + echo(first["output"]) + [tool_output("x", "a.txt")]
    second: dict = {}
    turn = threading.Thread(target=lambda: second.update(asyncio.run(
        proxy.handle("responses", responses_body(items), trajectory_id="t"))), daemon=True)
    turn.start()  # the proxy reads v3 before the call; the call waits at the gate
    _wait(lambda: switch._held == 1)
    release.set()
    switching.join(10)
    turn.join(10)
    assert second["status"] == "completed"
    records = proxy.records("t")
    versions = [t["policy_version"] for s in records["sessions"] for seg in s["samples"] for t in seg["turns"]]
    assert versions == [3, 4]


def test_a_load_inside_one_generation_still_fails_the_turn_closed(qwen):
    model = ScriptedModel(qwen, SCRIPT)
    engine = engine_for(model)

    def reply_then_reload(prompt, index):
        engine.start(None, 4)  # a load outside the switch, while the call runs
        return model(prompt, index)

    engine.token_reply = reply_then_reload
    proxy = RecordsProxy(TurnSwitch(engine, wait_s=30.0), qwen, model="policy", signed_sampling=SIGNED)
    with pytest.raises(RecordsMismatch, match="served version changed from 3 to 4 during the turn"):
        asyncio.run(proxy.handle("responses", responses_body([user_item("go")]), trajectory_id="t"))
