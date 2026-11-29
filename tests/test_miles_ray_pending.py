"""The Miles island's watch for Ray actors that cannot be placed (own-cluster rehearsal
F2: the TrainerController stayed PENDING_CREATION and the driver waited silently in
``RayWorkerManager.launch`` for the 1800 s stall timeout)."""

from __future__ import annotations

import io
import signal
import threading
import time

import pytest

from yeto.rl.adapters.miles import ray_pending as rp

TC = {"actor_id": "a1", "class_name": "TrainerController", "required_resources": {"CPU": 1.0}}
BUSY = {"actor_id": "a2", "class_name": "MegatronTrainRayActor", "required_resources": {"CPU": 0.4, "GPU": 0.4}}


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _watch(rows, free, *, limit=60.0, total=None):
    clock, events, out = Clock(), [], io.StringIO()
    watch = rp.PendingWatch(emit=events.append, limit=limit, pending=lambda: list(rows),
                            resources=lambda: (dict(free), dict(total or {"CPU": 4.0, "GPU": 1.0})),
                            clock=clock, interrupt=lambda: None, exit=lambda code: None, stream=out)
    return watch, clock, events, out


def test_an_actor_short_of_cpu_is_reported_after_the_limit():
    watch, clock, events, out = _watch([TC], {"CPU": 0.0, "GPU": 0.0})
    assert watch.poll() is None
    clock.now = 59.0
    assert watch.poll() is None and not events
    clock.now = 60.0
    error = watch.poll()
    assert isinstance(error, rp.RayActorsUnplaceable) and watch.error is error
    (event,) = events
    assert event["event"] == rp.EVENT and event["actors"] == ["TrainerController"]
    assert event["required"] == {"TrainerController": "{'CPU': 1}"} and event["ray_free"] == "{'CPU': 0, 'GPU': 0}"
    text = out.getvalue()
    assert "TrainerController asks {'CPU': 1}" in text and "stayed PENDING_CREATION for more than 60 s" in text
    assert "--tuning full" in text and rp.PENDING_ENV in text


def test_a_placed_actor_that_constructs_slowly_is_never_a_fault():
    """Ray reports an actor whose __init__ runs as PENDING_CREATION too: its resources fit."""
    watch, clock, events, _ = _watch([BUSY], {"CPU": 1.0, "GPU": 0.6})
    for t in (0.0, 600.0, 3600.0):
        clock.now = t
        assert watch.poll() is None
    assert not events


def test_the_timer_restarts_when_the_actor_becomes_placeable():
    rows, free = [TC], {"CPU": 0.0}
    watch, clock, events, _ = _watch(rows, free)
    watch.poll()
    clock.now = 50.0
    free["CPU"] = 1.0
    watch.poll()  # fits now: forgotten
    clock.now = 55.0
    free["CPU"] = 0.0
    watch.poll()
    clock.now = 100.0
    assert watch.poll() is None  # 45 s since it became short again
    clock.now = 115.0
    assert watch.poll() is not None


def test_a_failing_state_read_stops_nothing():
    def broken():
        raise RuntimeError("no dashboard")

    watch = rp.PendingWatch(emit=lambda e: None, limit=1.0, pending=broken, clock=Clock())
    assert watch.poll() is None


def test_limit_from_env():
    assert rp.limit_s({}) == rp.PENDING_S == 60.0
    assert rp.limit_s({rp.PENDING_ENV: "15"}) == 15.0
    assert rp.limit_s({rp.PENDING_ENV: "x"}) == 60.0
    off = rp.PendingWatch(emit=lambda e: None, limit=0)
    assert not off.enabled and off.start()._thread is None


def test_the_error_is_a_config_mismatch_leave():
    from yeto.rl.engine.leave_reason import leave_reason_for

    assert leave_reason_for(rp.RayActorsUnplaceable("x")).name == "CONFIG_MISMATCH"


def test_the_watch_ends_a_blocked_init_through_its_signal():
    """End to end on the main thread: a wait that never returns (the ray.get of F2) ends
    with RayActorsUnplaceable within the watch's limit, and the signal handler is restored."""
    from yeto.rl.adapters.miles.entry import _init_watching_ray
    from yeto.rl.engine.loop_runner import LoopRunner

    before = signal.getsignal(rp.WAKE_SIGNAL)
    events = []

    def factory(*, emit):
        return rp.PendingWatch(emit=emit, limit=0.2, poll_s=0.05, pending=lambda: [TC],
                               resources=lambda: ({"CPU": 0.0}, {"CPU": 4.0}),
                               exit=lambda code: None, stream=io.StringIO())

    async def init():
        end = time.monotonic() + 10  # a blocking wait, as Ray's get: signals are handled between its polls
        while time.monotonic() < end:
            time.sleep(0.01)
        return "never interrupted"

    started = time.monotonic()
    with pytest.raises(rp.RayActorsUnplaceable, match="TrainerController"):
        _init_watching_ray(LoopRunner(), init, emit=events.append, watch_factory=factory)
    assert time.monotonic() - started < 10
    assert [e["event"] for e in events] == [rp.EVENT]
    assert signal.getsignal(rp.WAKE_SIGNAL) is before


def test_a_normal_init_returns_and_stops_the_watch():
    from yeto.rl.adapters.miles.entry import _init_watching_ray
    from yeto.rl.engine.loop_runner import LoopRunner

    made = []

    def factory(*, emit):
        made.append(rp.PendingWatch(emit=emit, limit=60.0, poll_s=0.05, pending=lambda: [],
                                    exit=lambda code: None))
        return made[0]

    async def init():
        return "ok"

    assert _init_watching_ray(LoopRunner(), init, emit=lambda e: None, watch_factory=factory) == "ok"
    assert made[0]._done.is_set()
    made[0]._thread.join(timeout=5)
    assert not made[0]._thread.is_alive()


def test_off_the_main_thread_the_exit_after_the_grace_ends_it():
    codes = []
    watch = rp.PendingWatch(emit=lambda e: None, limit=0.05, poll_s=0.02, pending=lambda: [TC],
                            resources=lambda: ({"CPU": 0.0}, {"CPU": 4.0}), exit=codes.append,
                            exit_grace_s=0.05, stream=io.StringIO())
    t = threading.Thread(target=watch.start)
    t.start()
    t.join()
    watch._thread.join(timeout=5)
    from yeto.config_errors import CONFIG_ERROR_EXIT

    assert codes == [CONFIG_ERROR_EXIT]
