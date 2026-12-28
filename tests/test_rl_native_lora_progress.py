"""Native Miles LoRA seeds keep the optimizer clock separate from the new rollout stream."""

import json
from types import SimpleNamespace

import pytest
import torch

from tests import rl_cut_fakes as fakes
from tests.test_rl_trainer_cut import RankGroup, _context, _expect, _trainer
from yeto.rl.adapters.miles import config
from yeto.rl.adapters.miles.cut_plugin import CutPluginError
from yeto.rl.adapters.miles.trainer import TrainStepError
from yeto.rl.engine.cut import CutProgress


def _trained_rank():
    rank = fakes.make_rank(0)
    for _ in range(18):
        fakes.train_step(rank, torch.ones(3, 6))
    return rank


def _native_rank():
    rank = _trained_rank()
    group = _trainer(RankGroup([rank]))
    group._args = SimpleNamespace(**{**vars(group._args), "global_batch_size": fakes.GBS})
    return rank, group


def test_native_seed_on_driver_first_two_rollouts(tmp_path, monkeypatch):
    from tests import test_rl_engine_selection as engine
    from tests.test_rl_a2_determinism_load_e2e import _Http, _island
    from yeto.rl.adapters.miles.cut_plugin import RESUME_STATE

    monkeypatch.setattr(fakes, "GBS", 128)
    rank = _trained_rank()
    backend = RankGroup([rank])

    class NativeActor(engine._Actor):
        async def run_plugin(self, fn_path, kwargs=None):
            if fn_path == RESUME_STATE:
                return await backend.run_plugin(fn_path, kwargs)
            return await super().run_plugin(fn_path, kwargs)

        async def train(self, rollout_id, pack):
            assert rank.opt_param_scheduler.num_steps == 2304 + rollout_id * 128
            fakes.train_step(rank, torch.ones(3, 6))
            return await super().train(rollout_id, pack)

    monkeypatch.setattr(engine, "_Actor", NativeActor)
    args = SimpleNamespace(num_steps_per_rollout=1, offload_train=False, offload_rollout=False,
                           eval_interval=None, global_batch_size=128, yeto_rl_resume_lora_optimizer=True)
    driver, runner = _island(tmp_path, monkeypatch, args, _Http([]))
    try:
        assert driver.local_step == 18
        assert driver.trainer._resume_cursor_confirmed
        assert driver.trainer._resume_reference.data_watermark == 0
        driver.run()
        assert driver.local_step == driver.trainer.optimizer_steps_total == 20
        assert driver.trainer._resume_reference is None
        assert rank.opt_param_scheduler.num_steps == 2560
    finally:
        runner.close()
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [e["rl/policy_token"].split(":")[1] for e in events if e["event"] == "rl_publication"] == ["0", "1", "2"]


def test_native_optimizer_continues_after_yeto_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(fakes, "GBS", 128)
    rank, trainer = _native_rank()
    assert trainer.native_lora_progress() == 18
    assert rank.opt_param_scheduler.num_steps == 2304
    fakes.train_step(rank, torch.ones(3, 6))
    trainer._check_first_step_after_resume(1)
    ctx = _context(tmp_path, progress=CutProgress(19, 2432, 128, 1, 1, "h"))
    trainer.save_cut(epoch=1, context=ctx)
    fakes.train_step(rank, torch.ones(3, 6))

    # The replacement first sees the same native adapter, then the later Yeto cut.
    new, replacement = _native_rank()
    assert replacement.native_lora_progress() == 18
    manifest = replacement.restore_cut("cut-a", epoch=1, root=str(tmp_path),
                                       expect=_expect(local_step=19, policy_version=1))
    assert manifest.progress.next_rollout_id == 1
    assert new.opt_param_scheduler.num_steps == 2432
    assert replacement.optimizer_steps_total == 19
    replacement.confirm_resumed_data_cursor(ctx.data)
    fakes.train_step(new, torch.ones(3, 6))
    replacement._check_first_step_after_resume(1)
    assert new.opt_param_scheduler.num_steps == 2560
    for name, tensor in fakes.params(rank).items():
        assert torch.equal(tensor, fakes.params(new)[name])


def test_seed_requires_live_adam_and_matching_scheduler():
    rank, trainer = _native_rank()
    rank.opt_param_scheduler.num_steps += 1
    with pytest.raises(TrainStepError, match="incompatible with batch"):
        trainer.native_lora_progress()
    rank.opt_param_scheduler.num_steps += fakes.GBS - 1
    with pytest.raises(TrainStepError, match="Adam step disagrees"):
        trainer.native_lora_progress()


def test_rewind_requires_an_untouched_seed():
    rank, trainer = _native_rank()
    trainer.native_lora_progress()
    old = SimpleNamespace(progress=SimpleNamespace(scheduler_samples=17 * fakes.GBS))
    with pytest.raises(TrainStepError, match="predates"):
        trainer._prepare_native_restore(old)
    fakes.train_step(rank, torch.ones(3, 6))
    newer = SimpleNamespace(progress=SimpleNamespace(scheduler_samples=20 * fakes.GBS))
    with pytest.raises(CutPluginError, match="advanced"):
        trainer._prepare_native_restore(newer)
    assert rank.opt_param_scheduler.num_steps == 19 * fakes.GBS


def test_native_optimizer_hyperparameters(monkeypatch):
    from tests.test_rl_dsv41_miles_upgrade import _dsv41_config
    from yeto.rl.engine.algorithm import AlgorithmSpec

    extras = "--adam-beta1 0.9 --adam-beta2 0.98 --weight-decay 0.1"
    monkeypatch.setenv(config.TRAIN_EXTRA_ENV, extras)
    launch = config.translate_run_config(_dsv41_config(), AlgorithmSpec(),
                                         extra_argv=("--lora-adapter-path", "/adapter"),
                                         resume_lora_optimizer=True)
    assert "--use-checkpoint-opt-param-scheduler" in launch.argv
    assert launch.argv[launch.argv.index("--start-rollout-id") + 1] == "0"
    assert "--no-load-optim" not in launch.argv
    assert "--finetune" not in launch.argv
    for flag, expected in (("--adam-beta1", "0.9"), ("--adam-beta2", "0.98"), ("--weight-decay", "0.1")):
        assert launch.argv.count(flag) == 1 and launch.argv[launch.argv.index(flag) + 1] == expected
