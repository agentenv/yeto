"""Topology identity, optimizer restoration and native adapter collection."""

from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest
import torch

from tests.rl_cut_fakes import make_rank, train_step
from yeto.rl.adapters.miles import cut_plugin as cut
from yeto.rl.adapters.miles import native_slots_state as slots


@pytest.mark.parametrize("key", ["cp_size", "tp_size", "pp_size", "ep_size"])
def test_context_parallel_restore_only_on_identical_layout(tmp_path, key):
    args = SimpleNamespace(lora_rank=16, global_batch_size=4, context_parallel_size=8)
    coord = dict(global_rank=0, dp=0, dp_size=1, tp=0, tp_size=2, pp=0, pp_size=1,
                 cp=0, cp_size=8, ep=0, ep_size=16)
    assert not cut.config_problems(args)
    assert any("CP>1" in error for error in cut.config_problems(args, coord, reshard=True))
    assert cut.shard_name(coord) != cut.shard_name(dict(coord, cp=1))
    rank = make_rank(args=args, coord=coord)
    train_step(rank, torch.randn(3, 6))
    summary = cut.save_cut_shard(rank, directory=str(tmp_path), cut_id="same")
    assert summary["tuning"] == "lora" and summary["has_optimizer_state"]
    restore = dict(directory=str(tmp_path), files=[summary], cut_id="same")
    fresh = make_rank(1, args=args, coord=coord)
    result = cut.restore_cut_shard(fresh, **restore)
    assert result["state_digest"] == summary["state_digest"]
    other = make_rank(2, args=args, coord={**coord, key: coord[key] * 2})
    assert "same-shape" in cut.restore_cut_shard(other, **restore)["refused"]
    full = make_rank(3, args=args, coord=coord, full=True)
    assert "adapter-only" in cut.save_cut_shard(full, directory=str(tmp_path), cut_id="full")["refused"]


@pytest.mark.parametrize("suffix", ["lora_A", "lora_B", "lora_weight", "adapter.linear_in.weight",
                                    "adapter.linear_out.weight", "shared_outer.weight"])
def test_adapter_names(suffix):
    assert cut.is_adapter_param_name(f"layer.experts.{suffix}")
    assert not cut.is_adapter_param_name("layer.experts.linear_fc1.weight")


@pytest.mark.parametrize("rank", [0, 1])
def test_only_publisher_receives_large_adapter_objects(monkeypatch, rank):
    import torch.distributed as dist

    group = object()
    monkeypatch.setitem(sys.modules, "miles.backends.training_utils.checkpoint.adapter.adapter_state",
                        SimpleNamespace(gloo_group=lambda: group))
    for key, value in {"is_initialized": True, "get_rank": rank, "get_world_size": 2}.items():
        monkeypatch.setattr(dist, key, Mock(return_value=value))
    monkeypatch.setattr(dist, "all_reduce", lambda dst, **kwargs: dst.fill_(1))
    gather = Mock()
    fallback = Mock()
    monkeypatch.setattr(dist, "gather_object", gather)
    monkeypatch.setattr(dist, "all_gather_object", fallback)
    local = ["local"]
    result = slots.gloo_all_gather(local, is_main=rank == 1)
    gather.assert_called_once_with(local, [None, None] if rank == 1 else None, dst=1, group=group)
    assert len(result) == (2 if rank == 1 else 0)
    fallback.assert_not_called()
    monkeypatch.delattr(dist, "gather_object")
    slots.gloo_all_gather(local)
    fallback.assert_called_once_with([None, None], local, group=group)
