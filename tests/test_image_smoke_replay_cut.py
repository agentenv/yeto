"""C5 (own-cluster rehearsal 2026-11-29, phase D): the trainer smoke of ``yeto image
adopt`` replays synthetic rollouts, and must prove the image's trainer trains, keeps a
round cut and resumes from it. CPU end to end: the smoke plan's own island env ->
the Miles config hook (num_rollout bound to the dumps) -> the replay dispatch (yeto
driver, not upstream train.py) -> the yeto island driver over fake ports whose
rollout reads the dump files -> the smoke's own checks on the launch output.

Real Miles is replaced where it cannot run on CPU: the trainer (FakeEngine) and the
round-cut store (a disk-backed stand-in with the RoundCutCheckpoint surface)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_image_smoke import _trainer_plan

from yeto.launch import image_smoke as sm
from yeto.rl.adapters.miles import config as miles_config
from yeto.rl.adapters.miles import entry
from yeto.rl.adapters.miles import island_entry as learner
from yeto.rl.adapters.miles import synth_rollout
from yeto.rl.engine.algorithm import AlgorithmSpec
from yeto.rl.engine.bridges import LocalOnlySync
from yeto.rl.engine.driver import EventTape, IslandDriver
from yeto.rl.engine.fake import FakeEngine, fake_capabilities
from yeto.rl.event_echo import ECHO_ENV

NAME = "base_model.model.layer.lora_A.weight"


def _island_env(plan) -> dict[str, str]:
    argv = list(next(s for s in plan.steps if s.name == "train").argv)
    pairs = [argv[i + 1] for i, a in enumerate(argv) if a == "--island-env"]
    return dict(p.split("=", 1) for p in pairs)


@pytest.fixture
def replay(tmp_path, monkeypatch):
    """The smoke's own synthetic spec, with the dump template under ``tmp_path``."""
    env = _island_env(_trainer_plan(tmp_path))
    assert env[sm.REPLAY_ENV] == sm.REPLAY_PATH
    template = str(tmp_path / "dumps" / "{rollout_id}.pt")
    monkeypatch.setenv(sm.SYNTH_ENV, env[sm.SYNTH_ENV])
    monkeypatch.setenv(sm.REPLAY_ENV, template)
    monkeypatch.delenv(learner.REPLAY_LOOP_ENV, raising=False)
    monkeypatch.setenv(ECHO_ENV, "1")  # the island echoes its tape to the launch output
    monkeypatch.setattr(miles_config, "_preprocess_runtime_attrs", lambda ns, launch: ns, raising=False)
    return SimpleNamespace(template=template, count=len(json.loads(env[sm.SYNTH_ENV])["lengths"]))


def _miles_args(num_rollout=64):
    """What Miles' parse_args hands the island after the test hook (debug_train_only
    follows load_debug_rollout_data in Miles' own validation)."""
    ns = SimpleNamespace(num_rollout=num_rollout)
    miles_config._apply_test_debug_rollout(ns)
    ns.debug_train_only = True
    return ns


class _Cuts:
    """Disk-backed stand-in for RoundCutCheckpoint (the surface LocalOnlySync and the
    driver call): a cut is ``round-cuts/<cut_id>/manifest.json`` + the tensors."""

    def __init__(self, store: Path, engine: FakeEngine):
        self.store, self.engine = store, engine
        self.resume_data_cursor = None

    def due(self, rollout_id, *, final=False):
        return bool(final)

    def prepare(self, driver, *, rollout_id, state, final=False):
        pass

    def save(self, driver, *, rollout_id, final=False, **_):
        if not self.due(rollout_id, final=final):
            return None
        cut_id = f"r{rollout_id:06d}"
        root = self.store / "round-cuts" / cut_id
        root.mkdir(parents=True)
        torch.save({k: v.clone() for k, v in self.engine.tensors.items()}, root / "tensors.pt")
        (root / "manifest.json").write_text(json.dumps({"cut_id": cut_id, "next_rollout_id": rollout_id,
                                                       "local_step": self.engine.scheduler_step}))
        (self.store / "LATEST").write_text(cut_id)
        return {"cut_id": cut_id, "final": final}

    def resume(self, driver):
        latest = self.store / "LATEST"
        if not latest.exists():
            return None
        cut_id = latest.read_text()
        root = self.store / "round-cuts" / cut_id
        manifest = json.loads((root / "manifest.json").read_text())
        for name, value in torch.load(root / "tensors.pt").items():
            self.engine.tensors[name].copy_(value)
        self.engine.scheduler_step = manifest["local_step"]
        driver.emit("rl_round_cut_restored", rollout_id=manifest["next_rollout_id"], cut_id=cut_id)
        return manifest


class _Objects:
    def __init__(self, root: Path):
        self.root = root

    def list(self, prefix):
        return [str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()]


def _launch(tmp_path, name, template, *, stop_after, store, capsys):
    """One launch of the smoke island: the yeto driver over fake ports, the rollout
    reading the replay dumps (a missing one raises FileNotFoundError, as Miles does)."""
    miles_args = _miles_args()
    sync, progress = entry.build_sync(miles_args, yeto_policy_sync=False)
    assert isinstance(sync, LocalOnlySync) and progress is None
    sync.stop_after = stop_after  # entry.compose_island: --rl-stop-after-rounds
    engine = FakeEngine(tensors={NAME: torch.zeros(1, 2)}, step_delta=1.0)
    sync.round_cuts = _Cuts(store, engine)
    reads = []
    generate = engine.rollout.generate

    def from_dump(rollout_id, **kw):
        with open(template.format(rollout_id=rollout_id), "rb"):
            reads.append(rollout_id)
        return generate(rollout_id, **kw)

    engine.rollout.generate = from_dump
    tape = tmp_path / f"{name}.jsonl"
    driver = IslandDriver(learner_id=0, rollout=engine.rollout, trainer=engine.trainer,
                          policy_state=engine.policy_state, publisher=engine.publisher,
                          placement=engine.placement, algorithm=AlgorithmSpec(), sync=sync,
                          events=EventTape(tape, 0), capabilities=fake_capabilities("miles-like"))
    capsys.readouterr()
    driver.run()
    return capsys.readouterr().out, reads, engine  # the echoed tape: what the smoke reads


def _write_dumps(replay):
    def writer(spec, template):
        for i in range(len(spec.lengths)):
            Path(template.format(rollout_id=i)).parent.mkdir(parents=True, exist_ok=True)
            Path(template.format(rollout_id=i)).write_bytes(b"dump")
        return 1

    ray = SimpleNamespace(is_initialized=lambda: True)
    return synth_rollout.write_test_synth_dumps(_miles_args(), writer=writer, ray_module=ray)


def test_the_smoke_replay_trains_cuts_and_resumes_through_the_yeto_driver(tmp_path, replay, capsys):
    assert _write_dumps(replay) == 1
    store = tmp_path / "store"
    train, train_reads, _ = _launch(tmp_path, "train", replay.template, stop_after=1, store=store, capsys=capsys)
    cut_id, why = sm.check_round_cut(train, _Objects(store))
    assert cut_id == "r000001", why
    resume, resume_reads, engine = _launch(tmp_path, "resume", replay.template, stop_after=2, store=store, capsys=capsys)
    assert sm.check_resume(resume, cut_id) == ""
    # every synthetic rollout replayed exactly once, none past the last dump
    assert train_reads + resume_reads == list(range(replay.count)) == [0, 1]
    # the resumed island continued from the cut: two rounds of the fake step in all
    assert torch.equal(engine.tensors[NAME], torch.full((1, 2), 2.0))


def test_without_the_bound_the_replay_reads_a_dump_never_written(tmp_path, replay, monkeypatch, capsys):
    """The rehearsal's failure (FileNotFoundError .../2.pt): num_rollout 64, no stop."""
    _write_dumps(replay)
    monkeypatch.setattr(synth_rollout, "bind_num_rollout", lambda args, environ=None: None)
    with pytest.raises(FileNotFoundError, match="2.pt"):
        _launch(tmp_path, "unbound", replay.template, stop_after=None, store=tmp_path / "store", capsys=capsys)


def test_num_rollout_is_bound_to_the_synthetic_rollouts(replay, monkeypatch):
    assert _miles_args(64).num_rollout == replay.count
    assert _miles_args(1).num_rollout == 1  # a smaller run keeps its own count
    assert _miles_args(None).num_rollout == replay.count
    monkeypatch.delenv(sm.SYNTH_ENV)  # a recorded dump: its size is the operator's
    assert _miles_args(64).num_rollout == 64


def test_the_replay_runs_the_yeto_driver_unless_upstream_is_asked(replay, monkeypatch):
    args = SimpleNamespace(miles_root="/nonexistent")
    assert learner._run_test_debug_rollout_replay(args, _miles_args()) is False
    monkeypatch.setenv(learner.REPLAY_LOOP_ENV, "bogus")
    with pytest.raises(ValueError, match="yeto or upstream"):
        learner._run_test_debug_rollout_replay(args, _miles_args())
    monkeypatch.setenv(learner.REPLAY_LOOP_ENV, "upstream")
    with pytest.raises(FileNotFoundError):  # it goes for Miles' train.py
        learner._run_test_debug_rollout_replay(args, _miles_args())


def test_run_ports_hands_the_replay_to_the_island_driver(replay, monkeypatch):
    calls = []
    monkeypatch.setattr(learner, "apply_ports_infra_switches", lambda args, miles_args: None)
    monkeypatch.setattr(entry, "run_ports_island", lambda miles_args, *a, **kw: calls.append(miles_args))
    args = SimpleNamespace(event_tape="/t", learner_id=0, model_revision="r", miles_root="/nonexistent")
    miles_args = _miles_args()
    vars(miles_args).update(yeto_rl_parameter_mode="full", yeto_rl_lora_config_hash="h", yeto_rl_layout_hash="l")
    learner._run_ports(args, miles_args, SimpleNamespace(), SimpleNamespace(), specs=(),
                       canonical_targets=(), yeto_policy_sync=False)
    assert calls == [miles_args] and miles_args.num_rollout == replay.count


def test_synthetic_dumps_are_written_only_for_a_synthetic_replay(replay, monkeypatch):
    written = []
    ray = SimpleNamespace(is_initialized=lambda: True)
    writer = lambda spec, template: written.append((len(spec.lengths), template)) or 3
    ns = _miles_args()
    assert synth_rollout.write_test_synth_dumps(ns, writer=writer, ray_module=ray) == 3
    assert written == [(replay.count, replay.template)]
    ns.debug_train_only = False
    assert synth_rollout.write_test_synth_dumps(ns, writer=writer, ray_module=ray) is None
    monkeypatch.delenv(sm.REPLAY_ENV)
    assert synth_rollout.write_test_synth_dumps(_miles_args(), writer=writer, ray_module=ray) is None
    assert len(written) == 1


def test_the_island_driver_writes_the_synthetic_dumps_after_ray_and_before_the_rollout(monkeypatch):
    from test_rl_infra_switches import drive_run_ports_island

    order = []
    monkeypatch.setattr(synth_rollout, "write_test_synth_dumps", lambda miles_args: order.append("dumps"))
    monkeypatch.setattr(entry, "check_island_init_releases", lambda miles_args: order.append("ray nodes ready"))
    calls, composed = drive_run_ports_island(monkeypatch)
    assert order == ["ray nodes ready", "dumps"]  # every node joined; then the rollout components
    assert "connect_island_ray" in calls and composed["rollout_executor"] == "EXECUTOR"
