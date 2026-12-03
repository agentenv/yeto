"""6.7 F6 / F7: the synced-island checks of a generic (non-K3.1) model.

* F6: the syncer's host memory is checked from the model's parameter count
  (8 B x trainable parameters + the in-flight rounds), as for Kimi-K3.1.
* F7: at PP>1 the Miles stage split is planned offline (even, or
  ``run_config``'s uneven first/last split), so a ``--fragments`` mismatch is
  refused before anything is ordered; only a split the trainer's Miles argv sets
  itself stays a warning, naming why.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

from yeto.gpu_spec import parse_gpu_spec
from yeto.launch import diloco_preflight
from yeto.launch import fragment_preflight as fp
from yeto.launch_preflight import PreflightError
from yeto.rl.adapters.miles.models import dense_gpt_layout as L

# Qwen/Qwen3-0.6B config.json, the fields that shape parameters (rehearsal 6.7's model)
QWEN3_06 = {"attention_bias": False, "head_dim": 128, "hidden_size": 1024, "intermediate_size": 3072,
            "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
            "tie_word_embeddings": True, "vocab_size": 151936}


# -- F7: the stage split

def test_the_stage_split_is_miles_run_config_split():
    assert L.stage_layers(28, 1) == (28,) and L.stage_layers(28, 2) == (14, 14) and L.stage_layers(36, 4) == (9,) * 4
    for layers, pp in ((28, 3), (36, 5), (7, 2), (61, 4)):
        split = L.stage_layers(layers, pp)
        assert sum(split) == layers and len(split) == pp
        middle = layers // pp
        rem = layers - middle * pp
        assert (split[0], split[-1]) == (middle + (rem + 1) // 2, middle + rem // 2)  # run_config's uneven split
        assert all(s == middle for s in split[1:-1])
    with pytest.raises(L.DenseLayoutError):
        L.stage_layers(2, 3)


def test_the_rehearsal_pp2_layout_is_what_the_island_built():
    # rehearsal 6.7: Qwen3-0.6B at TP1 x PP2 with --rl-sync-matrix-merge rda (the decoupled preset)
    # built 4 fragments and sent 3,006,529,536 bytes in its INIT catch-up
    layout = L.offline_layout(QWEN3_06, tp=1, pp=2, minimum_fragments=2, matrix_merge="rda")
    assert layout.exact and layout.fragments == 4 and sum(layout.fragment_bytes) == 3_006_529_536


def test_an_uneven_split_is_planned_too():
    layout = L.offline_layout({**QWEN3_06, "num_hidden_layers": 27}, tp=1, pp=2, minimum_fragments=2)
    specs = L.rank_specs(L.DenseGeometry.from_hf_config({**QWEN3_06, "num_hidden_layers": 27}), tp=1, pp=2)
    stage0 = {s.name.split(".")[4] for s in specs if s.shard_id.startswith("tp0-of-1.pp0") and ".layers." in s.name}
    assert layout.exact and len(stage0) == 14  # the first stage takes the larger half


def _summary(fragments: int):
    return fp.LayoutSummary(tp=1, pp=2, fragments=fragments, ranks=2, fragment_bytes=(1,) * fragments,
                            layout_hash=None, exact=True)


def _fragment_args(monkeypatch, fragments: int, *, env: dict | None = None):
    monkeypatch.setattr(fp, "plan_offline", lambda args, **kw: (_summary(4), ""))
    monkeypatch.setattr(fp, "_in_scope", lambda args, trainers: True)
    monkeypatch.setattr(fp, "_trainer_islands", lambda args, per_island, specs: [(args, None)])
    monkeypatch.setattr(fp, "_card_free", lambda args: False)
    return SimpleNamespace(fragments=fragments, tensor_parallel=1, pipeline_parallel=2, model="Qwen/Qwen3-0.6B",
                           rl_sync_fragment_max_bytes=2 << 30, rl_sync_matrix_merge="rda", rl_backend="miles",
                           rl_model_recipe="generic", gpu="ssh:2x1xa10g", rl_node_inventory_nodes=None,
                           island_env=[f"{k}={v}" for k, v in (env or {}).items()])


def test_a_pp2_fragment_mismatch_is_refused_with_the_count(monkeypatch):
    args = _fragment_args(monkeypatch, 2)
    with pytest.raises(ValueError, match="Set --fragments 4"):
        fp.check_fragment_layout(args, [args], [None])
    fp.check_fragment_layout(_fragment_args(monkeypatch, 4), [None], [None])  # the right count: silent


def test_a_split_set_in_the_miles_argv_stays_a_warning_naming_why(monkeypatch, capsys):
    # an ssh: trainer's environment is its inventory env and --island-env (launch.island_env_view)
    args = _fragment_args(monkeypatch, 2, env={"YETO_MILES_TRAIN_EXTRA_ARGV": "--decoder-first-pipeline-num-layers 10"})
    fp.check_fragment_layout(args, [args], [None])
    err = capsys.readouterr().err
    assert "--fragments 2 may not match" in err
    assert "YETO_MILES_TRAIN_EXTRA_ARGV sets --decoder-first-pipeline-num-layers" in err


# -- F6: the syncer's host memory

def _syncer_args(memory: float, *, model: str = "Qwen/Qwen3-0.6B", **extra):
    return SimpleNamespace(**{"tuning": "full", "rl_sync_preset": "full-parameter", "rl_single_island_no_sync": False,
                              "rl_sample_role": "trainer", "rl_model_recipe": "generic", "model": model,
                              "fragments": 4, "syncer_memory": memory, "syncer_shards": None,
                              "preflight_memory": None, "preflight_memory_margin": None, "training_mode": "rl",
                              "seq_len": 2048, "rollout_max_response_len": 1024, "gpu": "ssh:2x1xa10g",
                              "pipeline_parallel": 2, **extra})


def _big(me):
    return me.arch_from_hf_config({**QWEN3_06, "architectures": ["Qwen3ForCausalLM"], "hidden_size": 5120,
                                   "intermediate_size": 25600, "num_hidden_layers": 64, "num_attention_heads": 64})


def test_a_generic_synced_launch_estimates_its_syncer_host(monkeypatch):
    from yeto import memory_estimate as me

    arch = me.arch_from_hf_config({**QWEN3_06, "architectures": ["Qwen3ForCausalLM"]})
    monkeypatch.setattr(me, "_resolve", lambda model: (arch, model, "test", QWEN3_06))
    specs = parse_gpu_spec("ssh:2x1xa10g")
    ok = diloco_preflight.syncer_memory(_syncer_args(16), specs, num_learners=1, out=io.StringIO())
    assert ok["verdict"] == "ok" and ok["trainable_params"] == int(arch.params)
    assert ok["resident_gib"] == pytest.approx(8 * arch.params / 1024 ** 3, abs=0.1)


def test_an_oversized_generic_syncer_is_a_warning_with_the_memory_it_needs(monkeypatch):
    """Advisory for a generic model (never a stop): --syncer-memory sizes a syncer VM only."""
    from yeto import memory_estimate as me

    monkeypatch.setattr(me, "_resolve", lambda model: (_big(me), model, "test", QWEN3_06))
    out = io.StringIO()
    record = diloco_preflight.syncer_memory(_syncer_args(32, model="big"), parse_gpu_spec("ssh:2x1xa10g"),
                                            num_learners=2, out=out)
    text = out.getvalue()
    assert record["verdict"] == "refuse" and record["min_syncer_memory_gb"] > 32
    assert "WARNING: syncer host memory (synced islands of big)" in text and "STOP" not in text
    assert f"raise --syncer-memory to at least {record['min_syncer_memory_gb']}" in text
    assert "train fewer parameters" in text and "advisory" in text


def test_the_k31_syncer_check_still_refuses(tmp_path):
    from test_k31_diloco_preflight import _args

    args = _args(tmp_path, num_trainable=256, ep=32, cp=4, syncer_memory=2048, syncer_shards=1,
                 preflight_memory=None)
    with pytest.raises(PreflightError, match="Kimi-K3.1 synced islands"):
        diloco_preflight.syncer_memory(args, [], num_learners=2)


def test_a_model_unknown_offline_is_not_checked(monkeypatch):
    from yeto import memory_estimate as me

    monkeypatch.setattr(me, "_resolve", lambda model: (None, model, "none", None))
    assert diloco_preflight.syncer_memory(_syncer_args(16, model="org/unknown"), [], num_learners=1) is None


# Qwen/Qwen3-4B config.json, the fields that shape parameters
QWEN3_4B = {"architectures": ["Qwen3ForCausalLM"], "attention_bias": False, "head_dim": 128, "hidden_size": 2560,
            "intermediate_size": 9728, "model_type": "qwen3", "num_attention_heads": 32, "num_hidden_layers": 36,
            "num_key_value_heads": 8, "tie_word_embeddings": True, "vocab_size": 151936}


def test_the_two_island_fleet_example_sizes_its_syncer(monkeypatch):
    """examples/fleet/run.two-islands.json (Qwen3-4B, two islands): its --syncer-memory holds
    the syncer's estimate without a warning; the 32 GB default would not."""
    import json
    from pathlib import Path

    from yeto import memory_estimate as me

    doc = json.loads((Path(__file__).resolve().parents[1] / "examples/fleet/run.two-islands.json").read_text())
    argv = doc["fleet"]["trainer_argv"]
    memory = float(argv[argv.index("--syncer-memory") + 1])
    arch = me.arch_from_hf_config(QWEN3_4B)
    monkeypatch.setattr(me, "_resolve", lambda model: (arch, model, "test", QWEN3_4B))
    specs = parse_gpu_spec("modal:1x2xh100")
    learners = len(doc["islands"])
    out = io.StringIO()
    record = diloco_preflight.syncer_memory(_syncer_args(memory, model="Qwen/Qwen3-4B", gpu="modal:1x2xh100"),
                                            specs, num_learners=learners, out=out)
    assert record["verdict"] == "ok" and out.getvalue() == ""
    default = diloco_preflight.syncer_memory(_syncer_args(32, model="Qwen/Qwen3-4B", gpu="modal:1x2xh100"),
                                             specs, num_learners=learners, out=io.StringIO())
    assert default["verdict"] == "refuse" and default["min_syncer_memory_gb"] <= memory
