"""Offline trainer gates for SWE ctx262. Uses CPU adapters and synthetic token IDs."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

from tests import rl_cut_fakes as fakes
from tests.test_rl_trainer_cut import RankGroup, _context, _expect, _trainer
from yeto.rl.adapters.miles import buffer_rollout as br
from yeto.rl.adapters.miles import cut_plugin, entry
from yeto.rl.adapters.miles.native_seed import SEED_ENV, native_seed
from yeto.rl.adapters.miles.trainer import TrainStepError, _native_rank_layout
from yeto.rl.engine.bridges import LocalOnlySync
from yeto.rl.engine.cut import CutError, CutProgress
from yeto.rl.engine.round_cut import RoundCutError
from yeto.rl.harness.placeholder_logprob_mask import apply_to_groups


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    monkeypatch.setenv(SEED_ENV, "18:2304")
    monkeypatch.setattr(fakes, "GBS", 128)


def rank_and_trainer(count=18):
    rank = fakes.make_rank(0)
    for _ in range(count):
        fakes.train_step(rank, torch.ones(3, 6))
    trainer = _trainer(RankGroup([rank]))
    trainer._args = NS(**{**vars(trainer._args), "global_batch_size": 128})
    return rank, trainer


def test_seed_clock_first_update_and_restart(tmp_path):
    rank, group = rank_and_trainer()
    assert group.native_lora_progress() == 18
    fakes.train_step(rank, torch.ones(3, 6))
    group._check_first_step_after_resume(1)
    assert rank.opt_param_scheduler.num_steps == 2432
    ctx = _context(tmp_path, progress=CutProgress(19, 2432, 128, 1, 1, "h"))
    group.save_cut(epoch=1, context=ctx)
    new, replacement = rank_and_trainer()
    replacement.native_lora_progress()
    replacement.restore_cut("cut-a", epoch=1, root=str(tmp_path), expect=_expect(local_step=19, policy_version=1))
    replacement.confirm_resumed_data_cursor(ctx.data)
    fakes.train_step(new, torch.ones(3, 6))
    replacement._check_first_step_after_resume(1)
    assert new.opt_param_scheduler.num_steps == 2560


def test_mismatched_cut_clock_refused_before_rewind():
    rank, group = rank_and_trainer()
    group.native_lora_progress()
    with pytest.raises(TrainStepError, match="clock"):
        group._prepare_native_restore(NS(progress=CutProgress(20, 2560, 128, 1, 1, "h")))
    assert rank.opt_param_scheduler.num_steps == 2304


@pytest.mark.parametrize("field", ["exp_avg", "exp_avg_sq", "step", "bad_size", "missing_entry"])
@pytest.mark.parametrize("after", [False, True])
def test_every_owned_entry_is_required(field, after, monkeypatch):
    rank, group = rank_and_trainer()
    if after:
        group.native_lora_progress()
        fakes.train_step(rank, torch.ones(3, 6))
    original = rank._yeto_cut_backend.export_optimizer

    def damaged(*args, **kwargs):
        state = original(*args, **kwargs)
        entries = state["entries"]
        name = next(iter(entries))
        if field == "missing_entry":
            del entries[name]
        elif field == "bad_size":
            entries[name]["state"]["exp_avg"] = torch.zeros(1)
        else:
            del entries[name]["state"][field]
        return state

    monkeypatch.setattr(rank._yeto_cut_backend, "export_optimizer", damaged)
    with pytest.raises(CutError, match="native Adam"):
        group._check_first_step_after_resume(1) if after else group.native_lora_progress()


def test_wrong_seed_even_when_adam_agrees_with_scheduler():
    _, group = rank_and_trainer(17)
    with pytest.raises(CutError, match="step"):
        group.native_lora_progress()
    rank, group = rank_and_trainer()
    rank.opt_param_scheduler.num_steps = 2176
    with pytest.raises(TrainStepError, match="2304"):
        group.native_lora_progress()


def test_rank_without_owned_parameters_is_allowed():
    rank, group = rank_and_trainer()
    # An empty rank owns no ranges. The other worker covers both tensors.
    empty = fakes.make_rank(1)
    empty.optimizer.param_groups[0]["params"] = []
    empty.opt_param_scheduler.num_steps = 2304
    for i, actor in enumerate((rank, empty)):
        actor._yeto_cut_backend._coord.update(global_rank=i, dp=i, dp_size=2)
    group = _trainer(RankGroup([rank, empty]))
    group._args = NS(**{**vars(group._args), "global_batch_size": 128, "actor_num_gpus_per_node": 2})
    assert group.native_lora_progress() == 18
    fakes.train_step(rank, torch.ones(3, 6))
    empty.opt_param_scheduler.num_steps += 128
    group._check_first_step_after_resume(1)
    rank.optimizer.param_groups[0]["params"] = []
    empty.opt_param_scheduler.num_steps = rank.opt_param_scheduler.num_steps = 2304
    with pytest.raises(TrainStepError, match="ownership"):
        group.native_lora_progress()


def test_owned_partial_range_gap_and_duplicate_rank_rejected():
    reports = [dict(path=str(i), coord=dict(tp=0, pp=0, global_rank=i), adapter_names=["x"],
                    owned_ranges={"x": (i * 2, i * 2 + 2, 32)}) for i in range(16)]
    assert len(_native_rank_layout(reports, 16)) == 16
    reports[5]["owned_ranges"] = {}
    with pytest.raises(TrainStepError, match="gap"):
        _native_rank_layout(reports, 16)
    with pytest.raises(TrainStepError, match="one ownership"):
        _native_rank_layout([*reports[:-1], reports[0]], 16)


def test_fused_group_step_and_shard_tensors():
    rank, _ = rank_and_trainer()
    named = [(n, p) for n, p in rank.model[0].named_parameters() if p.requires_grad]
    state = cut_plugin.MilesCutBackend().export_optimizer(rank.optimizer, named)
    for e in state["entries"].values():
        e["hyper"]["step"] = e["scalars"].pop("step")
    assert len(cut_plugin._native_owned_ranges(rank, named, state, 18)) == 2


def test_seed_forwarded_to_ray_and_config_checked(monkeypatch):
    assert native_seed() == (18, 2304)
    out = {}
    ray = NS(is_initialized=lambda: False, init=lambda **kwargs: out.update(kwargs))
    supplied = {SEED_ENV: "18:2304", "YETO_RL_MEMBER_TABLE": "1", "YETO_RL_MEMBER_LANES": "swe-r"}
    entry.connect_island_ray(environ={"RAY_ADDRESS": "local", **supplied}, ray_module=ray)
    assert supplied.items() <= out["runtime_env"]["env_vars"].items()
    monkeypatch.setenv(SEED_ENV, "18:invalid")
    with pytest.raises(ValueError):
        native_seed()
    monkeypatch.delenv(SEED_ENV)
    assert native_seed() is None


@pytest.mark.parametrize("records,cut,local", [
    ([(3, "3")], None, "3"), ([(3, "3")], 2, "2"), ([(3, "3")], 4, "4"),
    ([(3, "wrong")], 3, "3"), ([(3, "3"), (3, "wrong")], 3, "3"), ([(0, "0")], None, "other"),
])
def test_mismatch_cannot_move_buffer_cursor(records, cut, local):
    sync = LocalOnlySync(200)
    sync.require_matching_release = True
    sync.resume_at(records[0][0])
    pointer = None if cut is None else dict(policy_version=cut, next_rollout_id=cut, policy_hash=str(cut))
    calls = []
    sync.round_cuts = NS(pointer=lambda: pointer, resume=lambda driver: calls.append(True) or pointer)
    driver = NS(published_policy_history=lambda: records,
                export_local_resident=lambda **kwargs: NS(policy_tensor_hash=lambda: local))
    with pytest.raises(RoundCutError):
        sync.start(driver)
    if records[0][0]:
        assert not calls


def test_fresh_and_legacy():
    sync = LocalOnlySync(200)
    sync.require_matching_release = True
    driver = NS(emit=lambda *a, **kw: None, export_local_resident=lambda **kw: NS(policy_tensor_hash=lambda: "0"))
    assert sync.start(driver).rollout_id == 0
    sync.require_matching_release = False
    sync.resume_at(3)
    sync.round_cuts = NS(resume=lambda driver: {"next_rollout_id": 2})
    assert sync.start(driver).rollout_id == 3


def sample(index, reward, *, stop=False, branch=False):
    meta = {"compaction": {"branch_leaf": True}} if branch else {}
    return dict(tokens=[1, 7 if stop else 8], response_length=1, loss_mask=[1],
                rollout_log_probs=[0.0 if stop else -1.0], index=index, reward=reward, metadata=meta)


def test_stop_only_trial_removed_before_centering_and_padding():
    args = NS()
    loader = lambda _: NS(eos_token_id=7)
    groups = [(1, [sample(0, 0, stop=True), sample(1, 0), sample(2, 1)]),
              (2, [sample(3, 1, stop=True), sample(4, 0), sample(5, 0)]),
              (3, [sample(6, 0), sample(7, 1, stop=True)])]
    stats = {}
    kept = br.prune_empty_swe_trials(groups, args=args, tokenizer_loader=loader, stats=stats)
    assert stats == {"empty_mask_trials": 3, "empty_mask_groups": 2}
    assert [row["index"] for row in kept[0][1]] == [1, 2]
    assert groups[0][1][0]["loss_mask"] == [1]
    assert len(kept) == 1
    assert len(br.padding_samples([kept[0][1]], 8 - br.trial_count(kept[0][1]), samples_per_group=8)) == 6


def test_sibling_sum_and_unexpected_mask_loss():
    group = [sample(1, 1, branch=True, stop=True), sample(1, 1, branch=True), sample(2, 0)]
    args = NS()
    loader = lambda _: NS(eos_token_id=7)
    assert br.prune_empty_swe_trials([(2, group)], args=args, tokenizer_loader=loader, stats={}) == [(2, group)]
    rows = [NS(**row) for row in group]
    apply_to_groups([rows], args=args, tokenizer_loader=loader)
    assert rows[0].loss_mask == [0]
    br.check_final_swe_masks([rows])
    rows[1].loss_mask = [0]
    with pytest.raises(br.SampleBufferRolloutError, match="last trained token"):
        br.check_final_swe_masks([rows])


def test_buffer_round_masks_before_reward_hook_and_pads_to_128(monkeypatch):
    from tests.test_rl_buffer_rollout import _import_plugin_with_stub_miles
    from yeto.rl.adapters.miles import rollout_meta_hook

    seen = []
    loader = lambda _: NS(eos_token_id=7)
    registry = {"filter": lambda args, data: apply_to_groups(data, args=args, tokenizer_loader=loader),
                "all": lambda args, data, _: seen.extend(len(group) for group in data)}
    plugin = _import_plugin_with_stub_miles(monkeypatch, registry)
    monkeypatch.setattr(rollout_meta_hook, "_load_miles_tokenizer", loader)
    monkeypatch.setattr(plugin, "record_round_metadata", lambda *a, **kw: None)
    monkeypatch.setattr(plugin, "Sample", NS(from_dict=lambda d: NS(**d)))
    monkeypatch.setattr(plugin, "RolloutFnTrainOutput", NS)
    monkeypatch.setattr(plugin, "offpolicy_source_event", lambda *a, **kw: {})
    monkeypatch.setattr(plugin, "flat_metrics", lambda source: {})
    groups = []
    for i in range(16):
        # Row 0 loses one failed sibling. Row 1 loses its sole positive sibling.
        group = [sample(j, float(j == 0), stop=(i, j) in ((0, 1), (1, 0))) for j in range(8)]
        for row in group:
            row.update(group_index=i, status="completed")
            row["metadata"].update(weight_version="4", prompt_tokens_known=True)
        groups.append((i, group))
    report = br.TakeReport(rollout_id=4, groups=16, stale_groups=0, start=0, end=16)
    reader = plugin._BufferRound.__new__(plugin._BufferRound)
    reader.args = NS(rollout_sample_filter_path="filter", rollout_all_samples_process_path="all")
    reader.groups, reader.samples_per_group = 16, 8
    reader.reader = NS(buffer=NS(read_cursor=16, shard_positions=lambda cursor: {}),
                       take=lambda rid, n, current_version: (groups, report))
    out = reader(NS(evaluation=False, rollout_id=4, weight_version=4))
    assert seen == [7] + [8] * 14
    assert sum(map(len, out.samples)) == 128
    assert all(group[0].remove_sample and group[0].loss_mask == [0] for group in out.samples[-9:])
    assert out.metrics["sample_buffer/empty_mask_trials"] == 2
    assert out.metrics["sample_buffer/empty_mask_groups"] == 1
    assert out.metrics["sample_buffer/padded_samples"] == 9
