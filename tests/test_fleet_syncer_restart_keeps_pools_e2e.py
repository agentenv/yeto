"""A restart of the on-site syncer service never drains run up's sampler pools, end to end
on CPU (no cloud): run up's real rollout controller (two pools on fake providers, real
worker threads, the exit drain registered), the real syncer binary run as the service's
syncer, the service's heartbeat and syncer record in a directory run store, and the real
syncer launch (``fleet_syncer.watch_service``) watching that service.

Mid-run the service's syncer process exits (``systemctl restart`` of the unit: SIGTERM, the
heartbeat stops) and a new generation starts (a new syncer process, its own record and
heartbeat). The syncer launch must take it as a syncer down and up again, keep watching,
and nothing may stop a pool: no ``stopping every pool``, no member released, the controller
still running and still registered for its exit drain.

The rehearsal that reported it (the C6 evidence) showed the drain 19 s after the unit
restart; its cause was a ``yeto run down`` (SIGTERM to run up) 2 s before the drain, not the
restart. This test pins the restart half: the restart path stops nothing."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
import types
from pathlib import Path

import pytest

from syncer_build import build_syncer
from syncer_port import bound_port
from tests.test_rollout_island_pool import Clock, FakeFencer, FakeProvider, FakeRoute, quiet_elastic
from yeto.launch import fleet_syncer
from yeto.launch.pool import controller as rc
from yeto.launch.pool.island_pool import IslandPool, PoolConfig
from yeto.launch.pool.provider import ProviderPoolOps
from yeto.launch.pool.status import EventLog
from yeto.rl import island_launches
from yeto.rl.engine.object_store import DirectoryObjectStore

KEY = f"syncer-restart-key-{os.getpid()}"
HOST = "127.0.0.1"
STALE_S = 1.0  # fleet_syncer.SERVICE_STALE_S (90 s in a run): the restart outlasts it here
GRACE_S = 60.0  # --rl-fleet-syncer-grace-s (300 s by default): the restart is far shorter


@pytest.fixture(scope="module")
def syncer_binary() -> Path:
    return build_syncer()


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("YETO_ISLAND_HMAC_KEY", KEY)
    monkeypatch.setattr(fleet_syncer, "SERVICE_STALE_S", STALE_S)


@pytest.fixture
def active_controllers():
    before = list(rc._ACTIVE)
    yield
    with rc._ACTIVE_LOCK:
        rc._ACTIVE[:] = before


class Service:
    """The on-site syncer service: one syncer process per generation, its syncer record and a
    heartbeat thread, as ``yeto fleet service --role syncer`` writes them."""

    def __init__(self, binary: Path, tmp_path: Path, objects: DirectoryObjectStore) -> None:
        self.binary, self.tmp, self.objects = binary, tmp_path, objects
        self.tape = tmp_path / "syncer" / "tape.jsonl"
        self.tape.parent.mkdir()
        self.generation, self.proc, self.log = 0, None, None
        self.state = fleet_syncer.SERVICE_RUNNING
        self.beating = threading.Event()
        self.done = threading.Event()
        self.beater = threading.Thread(target=self._beat_loop, daemon=True)

    def start(self) -> None:
        self.generation += 1
        self.log = (self.tmp / f"syncer-{self.generation}.log").open("w")
        argv = [str(self.binary), "--port", "0", "--learners", "2", "--total-steps", "50",
                "--pipeline", "1", "--grace-ms", "0", "--sync-interval-steps", "0",
                "--delta-correction", "none", "--event-tape", str(self.tape)]
        self.proc = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT,
                                     env={**os.environ, "YETO_ISLAND_HMAC_KEY": KEY})
        port = bound_port(self.proc, log_file=self.tmp / f"syncer-{self.generation}.log")
        island_launches.write_syncer_record(
            self.objects, addr=f"{HOST}:{port}", syncer_epoch=0, learners=2, max_learners=3, run="r",
            extra={"service": HOST, "service_node": "site-s", "key_id": fleet_syncer.key_id(KEY),
                   "service_generation": self.generation})
        self.beat()
        self.beating.set()
        if not self.beater.is_alive():
            self.beater.start()

    def beat(self) -> None:
        fleet_syncer.write_service_status(self.objects, host=HOST, state=self.state, key=fleet_syncer.key_id(KEY),
                                          generation=self.generation, node="site-s")

    def _beat_loop(self) -> None:
        while not self.done.is_set():
            if self.beating.is_set():
                self.beat()
            time.sleep(0.1)

    def restart(self, down_s: float) -> None:
        """``systemctl restart`` of the unit: the syncer gets SIGTERM and exits, no heartbeat
        while it is down, then a new generation."""
        self.beating.clear()
        self.proc.send_signal(signal.SIGTERM)
        self.proc.wait(30)
        self.log.close()
        time.sleep(down_s)
        self.start()

    def finish(self) -> None:
        self.state = fleet_syncer.SERVICE_FINISHED
        self.beat()

    def close(self) -> None:
        self.done.set()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(30)
        if self.log is not None:
            self.log.close()


def _pool(name: str, provider: FakeProvider, clock: Clock) -> IslandPool:
    ops = ProviderPoolOps(provider, FakeRoute(), FakeFencer())
    config = PoolConfig(target=1, accounts=[0, 1], shard_base=name, elastic=quiet_elastic())
    return IslandPool.from_doc(None, config, ops, clock=clock, log=lambda _m: None,
                               events=EventLog(log=lambda _m: None, clock=clock))


def _wait(check, what: str, timeout: float = 30.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.timeout(180)
@pytest.mark.usefixtures("active_controllers")
def test_a_syncer_service_restart_never_drains_the_pools(tmp_path, syncer_binary):
    objects = DirectoryObjectStore(tmp_path / "store")
    clock = Clock()
    providers = {name: FakeProvider(name, clock) for name in ("pa", "pc")}
    pools = {f"i{i}-{name}": _pool(name, p, clock) for i, (name, p) in enumerate(providers.items())}
    controller_log: list[str] = []
    controller = rc.RolloutController(pools, interval=0.05, log=controller_log.append, pool_workers=True,
                                      restart_backoff_s=0, drain_on_exit=True)
    service = Service(syncer_binary, tmp_path, objects)
    watch_log: list[str] = []
    result: dict[str, object] = {}
    args = types.SimpleNamespace(rl_fleet_syncer_service=HOST, cluster_prefix="r",
                                 rl_checkpoint_store=str(tmp_path / "store"), rl_fleet_syncer_grace_s=GRACE_S,
                                 rl_syncer_epoch=None)

    def watch() -> None:
        try:
            result["code"] = fleet_syncer.watch_service(args, objects=objects, sleep=lambda _s: time.sleep(0.05),
                                                        poll_s=0.05, log=watch_log.append)
        except BaseException as error:  # noqa: BLE001 - reported by the test
            result["error"] = error

    controller.start()
    watcher = threading.Thread(target=watch, daemon=True)
    try:
        _wait(lambda: all(p.live() for p in pools.values()), "every pool to order its sampler")
        assert controller in rc.active()
        service.start()
        watcher.start()
        _wait(lambda: any("watching its heartbeat" in m for m in watch_log), "the syncer launch to take the service")
        first = service.proc.pid

        service.restart(down_s=3 * STALE_S)  # longer than a stale heartbeat, far shorter than the grace
        assert service.proc.pid != first and service.generation == 2
        _wait(lambda: any("up again" in m for m in watch_log), "the syncer launch to see the service up again")
        time.sleep(1.0)  # the controller ticks on meanwhile

        assert any("WARNING: fleet syncer" in m for m in watch_log)  # the restart was seen as a syncer down
        assert watcher.is_alive() and "code" not in result and "error" not in result  # still watching
        assert controller.stopped is None and controller in rc.active()
        assert not any("stopping every pool" in m for m in controller_log), controller_log
        assert all(not p.stopped and p.live() for p in pools.values())
        assert all(p.released == [] for p in providers.values())  # no sampler fenced or released

        service.finish()
        watcher.join(30)
        assert result.get("code") == 0, (result, watch_log)
        assert controller.stopped is None  # the syncer's end is run up's to act on, not a drain here
    finally:
        service.close()
        controller.stop("test end", join_s=5)
    assert all(not p.live() for p in pools.values())
