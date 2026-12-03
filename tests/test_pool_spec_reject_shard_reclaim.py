"""The pool chain of a refused sampler spec, of shard numbers a failed start used, and of
a trainer cleanup next to a running Modal sampler pool:

* ``pool --dry-run`` runs the sampler's own static spec check on every member's spec
  (the same function the sampler runs at start) and compares an agentic Modal pool's
  prompt rows with the task directories on its volume;
* a sampler that refused its spec fails the pool at the first one (no reorder);
* shard numbers of members that were never ready and wrote no group are given back; a
  pool truly out of numbers fails loudly, and ``yeto run up`` refuses it up front;
* a trainer's cleanup never stops the Modal app of a kept pool call; a pool whose app
  vanished deploys it again (or fails at once); the finished banner says what bills.

Fakes only: no Modal call, no machine, no socket."""

from __future__ import annotations

import enum
import json
from types import SimpleNamespace

import pytest

from tests.test_nc_pool_run import SPEC, _cfg
from tests.test_nc_pool_run import _env  # noqa: F401 - autouse: the National Compute env of the dry runs
from tests.test_rollout_island_pool import Clock, FakeProvider, make_pool, names
from tests.test_rollout_modal_provider import _failing_pool, _recording_sdk
from yeto.cost import cleanup as cl
from yeto.cost.ledger import ResourceLedger
from yeto.launch.nc import cli, pool_run
from yeto.launch.pool import island_pool as ip
from yeto.launch.pool import modal_provider as mp
from yeto.launch.pool.island_pool import GONE, Member
from yeto.rl import up
from yeto.rl.engine import engine_sampler_entry as entry

AGENTIC_SPEC = {**SPEC, "agentic": {"task_defaults": {"provider": "agentenv", "agent": "pi"}},
                "prompts": {"groups_per_round": 4, "format": "agentic", "path": "/mnt/m/e2e/prompts.jsonl",
                            "input_key": "prompt", "missing_tasks": "skip",
                            "dispense": {"backend": "store", "namespace": "task-dispense"}}}


# -- 11.21: one static spec check, run by the sampler and by the dry run ------------------

def test_the_dry_run_refuses_missing_tasks_skip_with_a_dispenser(tmp_path, capsys):
    _doc, path = _cfg(tmp_path, spec_doc=AGENTIC_SPEC)
    rc = cli.main(["pool", "--config", path, "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 1
    assert any(line.startswith("problem: ") and "prompts.missing_tasks skip does not apply with prompts.dispense"
               in line for line in out.splitlines()), out
    with pytest.raises(entry.SamplerSpecError, match="missing_tasks skip does not apply"):
        entry.check_spec_static({**AGENTIC_SPEC, "sampler_id": "s-0"})  # the sampler's start check, no tasks dir


def test_the_sampler_start_and_the_dry_run_run_the_same_static_check(tmp_path, monkeypatch, capsys):
    seen = []

    def refuse(spec):
        seen.append(spec.get("sampler_id"))
        raise entry.SamplerSpecError("refused by the one static check")

    monkeypatch.setattr(entry, "check_spec_static", refuse)
    cfg, _path = _cfg(tmp_path, target=2, accounts=[1, 4, 5])
    with pytest.raises(pool_run.ConfigError, match="member 0 .*refused by the one static check"):
        pool_run.check_sampler_spec(cfg)
    assert len(seen) == 1
    monkeypatch.setattr(entry, "check_spec_static", lambda spec: seen.append(spec.get("sampler_id")))
    pool_run.check_sampler_spec(cfg)
    assert len(seen) == 3 and seen[1] != seen[2]  # every member's own spec (its shard)
    monkeypatch.setattr(entry, "check_spec_static", refuse)
    with pytest.raises(entry.SamplerSpecError, match="one static check"):
        entry.run({**SPEC, "sampler_id": "s-0", "store": str(tmp_path / "store")}, environ={})
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({**SPEC, "sampler_id": "s-0"}))
    assert entry.main(["--spec", str(spec)]) == 2
    err = capsys.readouterr().err
    assert err.startswith(entry.SPEC_REJECTED_MARKER) and ip.is_spec_rejected(err)
    assert entry.SPEC_REJECTED_MARKER in ip.SPEC_REJECTED_MARKERS


class FakeVolume:
    """``VolumeReader`` over a dict: directory -> names of the directories in it, path -> bytes."""

    def __init__(self, dirs, files):
        self.dirs_of, self.files, self.listed = dirs, files, []

    def dirs(self, path):
        self.listed.append(path)
        if path not in self.dirs_of:
            raise FileNotFoundError(path)
        return set(self.dirs_of[path])

    def read(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]


def _modal_cfg(**provider):
    return {"provider": {"kind": "modal", "model_volume": "vol", "model_mount": "/mnt/m",
                         "tasks_dir": "/mnt/m/e2e/tasks", **provider}}


def _rows(*ids):
    return "\n".join(json.dumps({"prompt": "p", "metadata": {"task_id": i}}) for i in ids).encode()


def test_the_dry_run_compares_the_prompt_rows_with_the_volume_tasks_dir():
    spec = {**AGENTIC_SPEC, "prompts": {**AGENTIC_SPEC["prompts"], "missing_tasks": "error"}}
    volume = FakeVolume({"e2e/tasks": {"a", "b", "c"}}, {"e2e/prompts.jsonl": _rows("a", "b", "c", "gone", "gone")})
    lines, problems, notes = mp.task_dir_report(_modal_cfg(), spec, reader=volume)
    assert lines == [] and notes == []
    (problem,) = problems
    assert "2 of 5 prompt row(s) of /mnt/m/e2e/prompts.jsonl name 1 task(s) with no directory there: gone" in problem
    assert "upload those task directories" in problem
    skip = {**spec, "prompts": {**spec["prompts"], "missing_tasks": "skip"}}
    _l, problems, notes = mp.task_dir_report(_modal_cfg(), skip, reader=volume)
    assert problems == [] and "skip leaves those rows out" in notes[0]
    fine = FakeVolume(volume.dirs_of, {"e2e/prompts.jsonl": _rows("a", "c")})
    lines, problems, notes = mp.task_dir_report(_modal_cfg(), spec, reader=fine)
    assert problems == [] and lines == [
        "tasks_dir: 2 prompt row(s) of /mnt/m/e2e/prompts.jsonl name 2 task(s), each with a directory under "
        "tasks_dir /mnt/m/e2e/tasks on volume vol"]
    _l, problems, _n = mp.task_dir_report(_modal_cfg(tasks_dir="/mnt/m/nowhere"), spec, reader=fine)
    assert problems == ["tasks_dir /mnt/m/nowhere on volume vol: tasks_dir /mnt/m/nowhere is not on the volume"]
    assert mp.task_dir_report(_modal_cfg(), SPEC, reader=fine) == ([], [], [])  # not agentic: nothing to compare


def test_the_volume_listing_is_skipped_without_its_switch_and_never_fails_the_dry_run(monkeypatch):
    lines, problems, notes = mp.task_dir_report(_modal_cfg(), AGENTIC_SPEC, environ={mp.VOLUME_CHECK_ENV: "0"})
    assert (lines, problems) == ([], []) and "not compared" in notes[0]

    class Broken(FakeVolume):
        def dirs(self, path):
            raise RuntimeError("modal is down")

    _l, problems, notes = mp.task_dir_report(_modal_cfg(), AGENTIC_SPEC,
                                             reader=Broken({}, {"e2e/prompts.jsonl": _rows("a")}))
    assert problems == [] and "RuntimeError: modal is down" in notes[0]


def test_a_refused_spec_fails_the_pool_at_the_first_sampler(tmp_path):
    """The sampler exits 2 with the spec-rejected line: no other node can change that, so
    the pool fails at once (one spawn, no reorder), instead of after breaker_failures."""
    tail = ["[engine-sampler] spec rejected: prompts.missing_tasks skip does not apply with prompts.dispense"]
    pool, client, events, run = _failing_pool(tmp_path, tail, breaker_failures=3)
    run(12)
    assert len([x for x in client.log if x[0] == "spawn"]) == 1
    assert pool.failed and "refused its spec" in pool.failed and pool.halted
    failed = [e for e in events.events if e["event"].endswith("pool_failed")]
    assert failed and failed[0]["reason"] == "sampler_spec_rejected"
    assert any(e["event"] == "rl_breaker" and e.get("name") == "pool.provision_breaker" for e in events.events)


# -- 11.22: shard numbers a failed start used ---------------------------------------------

def _gone(ticket, shard, *, ready=False):
    return Member(1, ticket, shard, state=GONE, joined=ready, ever_ready=ready, end_reason="lost")


def _spent_pool(*members, written=(), limit=2):
    clock = Clock()
    pool, _r, _f = make_pool(FakeProvider("nc", clock), [1, 2, 3], target=1, clock=clock, shard_limit=limit)
    pool.members = list(members)
    pool.next_shard = limit
    pool.ops.data_path = lambda: SimpleNamespace(shard_written=lambda shard: shard in written)
    return pool


def test_a_rerun_after_failed_starts_orders_on_a_given_back_shard(tmp_path):
    """Both earlier members ended before their sampler was ever ready and wrote no group:
    their numbers come back (next_shard moves back) and the restarted pool orders."""
    pool = _spent_pool(_gone("t1", "smp-0"), _gone("t2", "smp-1"))
    assert ip.shard_room_refusal(pool) is None  # run up's preflight lets it go
    pool.tick()
    (member,) = pool.live()
    assert member.shard == "smp-0" and pool.next_shard == 1 and pool.free_shards == []
    assert "shards_reclaimed" in names(pool) and pool.failed is None


def test_a_hole_below_a_used_shard_is_kept_in_the_state(tmp_path):
    pool = _spent_pool(_gone("t1", "smp-0"), _gone("t2", "smp-1", ready=True), limit=2)
    pool.tick()
    (member,) = pool.live()
    assert member.shard == "smp-0" and pool.next_shard == 2
    pool.free_shards = [5]
    doc = pool.snapshot()
    assert doc["free_shards"] == [5]
    again = _spent_pool()
    again._load(json.loads(json.dumps(doc)), None)
    assert again.free_shards == [5]


def test_a_written_or_joined_shard_is_never_reused_and_running_out_fails_the_pool(tmp_path):
    pool = _spent_pool(_gone("t1", "smp-0"), _gone("t2", "smp-1", ready=True), written={"smp-0"})
    assert ip.shard_room_refusal(pool) is None  # the state alone cannot tell: the pool asks the store
    pool.tick()
    assert pool.live() == [] and pool.next_shard == 2
    assert pool.failed and "no shard number left" in pool.failed and pool.halted
    failed = [e for e in pool.events.events if e["event"].endswith("pool_failed")]
    assert failed[0]["reason"] == "shard_limit_exhausted"
    assert any(e["event"] == "rl_breaker" and e.get("action") == "halt" for e in pool.events.events)


def test_run_up_refuses_a_pool_with_no_shard_number_left(tmp_path):
    pool = _spent_pool(_gone("t1", "smp-0", ready=True), _gone("t2", "smp-1", ready=True))
    why = ip.shard_room_refusal(pool)
    assert why and "new run_prefix" in why and "reset the pool's state file" in why
    pool.stopped = "run down"
    with pytest.raises(up.RunUpRefused, match="every shard number under shard_limit 2"):
        up.Run.__new__(up.Run)._restart_stopped_pool("nc", pool)
    fresh = _spent_pool(_gone("t1", "smp-0"), _gone("t2", "smp-1"))
    fresh.stopped = "run down"
    fresh.events.run = "r"
    up.Run.__new__(up.Run)._restart_stopped_pool("nc", fresh)  # never-ready shards: may be given back
    assert fresh.stopped is None


# -- 11.23: a trainer cleanup next to a running Modal sampler pool ------------------------

class CleanupOps:
    def __init__(self):
        self.stopped, self.cancelled = [], []

    def modal_stop_app(self, app_id):
        self.stopped.append(app_id)

    def modal_cancel_call(self, call_id):
        self.cancelled.append(call_id)


def test_the_cleanup_never_stops_the_app_of_a_kept_pool_call(tmp_path):
    led = ResourceLedger(tmp_path / "resources.jsonl")
    led.created("modal_app", "ap-pool", "e2etb-l4", role="rollout", run="r")  # an old row: no pool mark
    led.created("modal_call", "fc-1", "rollout_sampler", ticket="e2etbl4-1", run="r", pool=True)
    led.created("modal_app", "ap-named", "other-pool-app")  # a call names it
    led.created("modal_call", "fc-2", "rollout_sampler", ticket="x-2", run="q", pool=True, app_name="other-pool-app")
    led.created("modal_app", "ap-trainer", "yeto-r-l0")
    ops, lines = CleanupOps(), []
    assert cl._cleanup_run("r", led, ops, dry_run=False, log=lines.append, include_pools=False)
    assert ops.stopped == ["ap-trainer"] and ops.cancelled == []
    assert any(line.startswith("[cleanup] keep modal_app:ap-pool") for line in lines)
    assert any(line.startswith("[cleanup] keep modal_app:ap-named") and "fc-2" in line for line in lines)
    assert cl.pool_owned(SimpleNamespace(kind="modal_app", attrs={"role": "rollout"}))


def test_a_pool_redeploys_an_app_stopped_from_outside_and_fails_when_it_stays_gone(capsys):
    class NotFoundError(Exception):
        pass

    deploys, spawns = [], []
    client = _recording_sdk({"image": "i", "secret": "s", "python": "python3"}, deploys, spawns)
    client.spawn({"shard": "a"})
    fn = client.modal.Function.from_name("x", "y")
    gone = [True]

    def from_name(app, name):
        if gone[0]:
            gone[0] = False
            raise NotFoundError(f"Lookup failed for Function 'rollout_sampler' from the '{app}' app: "
                                f"App '{app}' not found in environment 'main'.")
        return fn

    client.modal.Function.from_name = from_name
    assert client.spawn({"shard": "b"}) == "fc-2"
    assert len(deploys) == 2 and "deploying it again" in capsys.readouterr().out

    def never(app, name):
        raise NotFoundError(f"App '{app}' not found in environment 'main'.")

    client.modal.Function.from_name = never
    with pytest.raises(mp.AppVanished) as vanished:
        client.spawn({"shard": "c"})
    assert len(deploys) == 3
    clock = Clock()
    pool, _r, _f = make_pool(FakeProvider("nc", clock), [1, 2], target=1, clock=clock)
    pool._start_failed(Member(1, "t", "smp-0"), clock(), vanished.value)
    assert pool.failed and "app is gone" in pool.failed
    assert [e for e in pool.events.events if e["event"].endswith("pool_failed")][0]["reason"] == "provider_app_gone"


@pytest.mark.parametrize(("members", "said"), [
    ([{"state": "gone", "granted": 1.0}], "no machine of the modal sampler pool bills (every member has ended)"),
    ([{"state": "ready", "granted": 1.0}, {"state": "provisioning", "granted": None}],
     "1 machine(s) of the modal sampler pool still bill, 1 ordered and not billed yet"),
    ([{"state": "provisioning", "granted": None}], "no machine of the modal sampler pool bills yet"),
])
def test_the_finished_banner_says_what_the_pool_states_bill(members, said):
    run = up.Run.__new__(up.Run)
    run.pools = [SimpleNamespace(name="l4", kind=lambda: "modal")]
    run.pool_members = lambda: members
    assert said in run.finished_billing_phrase()


@pytest.mark.parametrize("end", ["succeeded", "failed", "breaker", "killed"])
def test_every_trainer_end_keeps_the_sampler_pool_app(tmp_path, monkeypatch, capsys, end):
    """Each way a trainer run ends reaches the same ledger cleanup: the launcher's backstop
    after SUCCEEDED or FAILED (``cli._backstop_cleanup``), a cost-guard breaker's force stop
    (``launch.idle`` / ``launch.budget``: ``CostGuard._default_force_stop``) and the reaper of
    a killed worker (``reaper.reap``). None of them stops the app of a kept pool call."""
    from yeto import cli as yeto_cli
    from yeto import runs
    from yeto.cost import guard, reaper

    led = ResourceLedger(tmp_path / "resources.jsonl")
    led.created("modal_app", "ap-pool", "e2etb-l4", role="rollout", run="r")  # written before the pool mark
    led.created("modal_call", "fc-1", "rollout_sampler", ticket="e2etbl4-1", run="r", pool=True)
    led.created("modal_app", "ap-trainer", "yeto-r-l0")
    ops = CleanupOps()
    monkeypatch.setattr(ResourceLedger, "for_run", classmethod(lambda cls, run, **kw: led))
    monkeypatch.setattr(cl, "ProductionCleanupOps", lambda: ops)
    if end in ("succeeded", "failed"):
        yeto_cli._backstop_cleanup("r", SimpleNamespace(keep=False))
    elif end == "breaker":
        guard.CostGuard._default_force_stop(SimpleNamespace(run="r", log=print), "launch.idle")
    else:
        monkeypatch.setattr(runs, "run_dir", lambda run: tmp_path / "run")
        assert reaper.reap("r", 4242, alive=lambda pid: False, sleep=lambda s: None, log=print) == 0
    out = capsys.readouterr().out
    assert ops.stopped == ["ap-trainer"] and ops.cancelled == []
    assert "keep modal_app:ap-pool" in out and "stopped app ap-pool" not in out


class _EntryType(enum.IntEnum):  # behaves like modal.volume.FileEntryType: str() is the number on 3.11+
    UNSPECIFIED = 0
    FILE = 1
    DIRECTORY = 2
    SYMLINK = 3


def _listing_reader(entries):
    reader = mp.VolumeReader.__new__(mp.VolumeReader)  # no modal.Volume.from_name
    reader.volume = SimpleNamespace(listdir=lambda path, recursive=False: entries)
    return reader


def test_the_volume_reader_reads_directories_from_the_int_enum_entry_type():
    """``FileEntryType`` is an IntEnum: ``str(FileEntryType.DIRECTORY)`` is "2" on Python
    3.11+, so a text match found no directory and every prompt row read as missing."""
    entries = [SimpleNamespace(path="e2e/tasks/a", type=_EntryType.DIRECTORY),
               SimpleNamespace(path="e2e/tasks/b/", type=_EntryType.DIRECTORY),
               SimpleNamespace(path="e2e/tasks/readme.md", type=_EntryType.FILE),
               SimpleNamespace(path="e2e/tasks/link", type=_EntryType.SYMLINK)]
    assert str(_EntryType.DIRECTORY) in ("2", "_EntryType.DIRECTORY")
    assert _listing_reader(entries).dirs("e2e/tasks") == {"a", "b"}
    spec = {**AGENTIC_SPEC, "prompts": {**AGENTIC_SPEC["prompts"], "missing_tasks": "error"}}
    reader = _listing_reader(entries)
    reader.read = lambda path: _rows("a", "b")
    lines, problems, _notes = mp.task_dir_report(_modal_cfg(), spec, reader=reader)
    assert problems == [] and "name 2 task(s), each with a directory" in lines[0]


def test_the_volume_reader_reads_the_real_modal_entry_type():
    volume = pytest.importorskip("modal.volume")
    entries = [volume.FileEntry(path="e2e/tasks/a", type=volume.FileEntryType.DIRECTORY, mtime=0, size=0),
               volume.FileEntry(path="e2e/tasks/x.txt", type=volume.FileEntryType.FILE, mtime=0, size=1)]
    assert _listing_reader(entries).dirs("e2e/tasks") == {"a"}
    assert mp.VolumeReader.is_dir(SimpleNamespace(type=2))  # a bare value of an SDK without the enum
    assert not mp.VolumeReader.is_dir(SimpleNamespace(type=1))
