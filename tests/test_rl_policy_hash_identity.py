"""The policy hash of a no-sync full-parameter island depends on the weights, not on the
bytes of the loaded directory's config.json, and a trainer started from a release checks
the weights it loaded against the release's hash before it trains.

Found in the 12-08 integration rehearsal: every release made by a trainer that started
from the original HF snapshot hashed differently once a restarted trainer loaded it (its
config.json is the one the HF export wrote again), while the sampler's logprob probes
showed the weights were the same; and nothing compared the loaded weights with the
release (``rl_trainer_init_from_release`` copied the record's hash).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from yeto.provenance import file_sha256
from yeto.rl.adapters.miles import island_entry
from yeto.rl.adapters.miles.release_plugin import restore_base_metadata
from yeto.rl.adapters.miles.sampler_island import LoadedReleaseCheck, ReleasingPublisher, _resume_single_trainer
from yeto.rl.engine.full_parameter_identity import (
    POLICY_DIGEST_KEY,
    POLICY_HASH_SCHEME,
    full_parameter_identity,
    island_config_identity,
)
from yeto.rl.engine.init_from_release import (
    NOT_COMPARED_CUT,
    NOT_COMPARED_LAYOUT,
    NOT_COMPARED_LEGACY_TRAINER,
    NOT_COMPARED_LOSSY,
    NOT_COMPARED_UNDECLARED,
    NOT_COMPARED_UNVERIFIED,
    InitFromReleaseError,
    check_loaded_release,
    prepare,
)
from yeto.rl.engine.policy_release import PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore

SEL = "a" * 64
PARTIAL = {"expert_selection_sha256": SEL, "partial_experts": {"model": "kimi_k31", "num_trainable": 2}}
# the original HF snapshot's config.json: transformers 4 keys, insertion order
HF_CONFIG = ('{\n  "architectures": ["Qwen3ForCausalLM"],\n  "hidden_size": 4,\n  "rope_theta": 1000000,\n'
             '  "torch_dtype": "bfloat16",\n  "transformers_version": "4.51.0"\n}\n')
LAYOUT = {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": None, "vpp": None, "pp_first": None, "pp_last": None,
          "nodes": 1, "gpus_per_node": 2}


def _snapshot(root: Path) -> Path:
    base = root / "snapshot"
    base.mkdir(parents=True)
    (base / "config.json").write_text(HF_CONFIG)
    (base / "model-1.safetensors").write_bytes(b"base")
    (base / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"layers.1.experts.0.w1": "model-1.safetensors",
                        "layers.1.experts.1.w1": "model-1.safetensors"}}))
    return base


def _exported_release(root: Path, base: Path) -> Path:
    """A release directory as the trainer writes it: Megatron-Bridge saves config.json in
    transformers 5's form, then restore_base_metadata puts back the keys it dropped and
    writes the file again (sorted keys): same model, other bytes."""
    release = root / "r2-v2"
    release.mkdir(parents=True)
    (release / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"], "hidden_size": 4, "dtype": "bfloat16",
        "rope_parameters": {"rope_theta": 1000000}, "transformers_version": "5.0.0"}))
    restore_base_metadata(release, base)
    assert (release / "config.json").read_bytes() != (base / "config.json").read_bytes()
    return release


def _miles_args(**overrides):
    values = dict(megatron_to_hf_mode="bridge", bf16=True, tensor_model_parallel_size=1,
                  pipeline_model_parallel_size=1, context_parallel_size=1, expert_model_parallel_size=1,
                  actor_num_nodes=1, actor_num_gpus_per_node=2, yeto_rl_release_manifest=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def _bind(model_path, *, base=None, round_cuts="off", resume_store=None, recipe="generic", miles_args=None):
    args = SimpleNamespace(rl_round_cuts=round_cuts, rl_resume_store=resume_store, rl_model_recipe=recipe)
    if base is not None:
        args.rl_init_base_model_path = str(base)  # island_entry: before --rl-init-from-release swaps it
    miles_args = miles_args or _miles_args()
    island_entry._bind_no_sync_full_parameter_identity(args, miles_args, str(model_path), "full")
    return miles_args


def _digest_block(**overrides):
    return {"scheme": POLICY_HASH_SCHEME, "export": "bf16", "layout": dict(LAYOUT), **overrides}


# ------------------------------------------------------------------ 1. identity
def test_the_same_weights_hash_alike_from_the_snapshot_and_from_a_yeto_release(tmp_path):
    pytest.importorskip("torch")
    from test_rl_full_parameter_local_state import REV, _ranks
    from test_rl_miles_adapter_state import FakeTrainGroup
    from yeto.rl.adapters.miles.state import MilesFullParameterLocalPolicyState

    base = _snapshot(tmp_path)
    release = _exported_release(tmp_path, base)
    first = _bind(base)  # the run's first trainer, from the snapshot
    restarted = _bind(release, base=base)  # --rl-init-from-release over --rl-round-cuts off
    assert (first.yeto_rl_lora_config_hash, first.yeto_rl_layout_hash) == \
        (restarted.yeto_rl_lora_config_hash, restarted.yeto_rl_layout_hash)
    block = first.yeto_rl_release_manifest[POLICY_DIGEST_KEY]
    assert block == restarted.yeto_rl_release_manifest[POLICY_DIGEST_KEY] == _digest_block()

    def policy_hash(config_hash, layout_hash):
        state = MilesFullParameterLocalPolicyState(actor_model=FakeTrainGroup(_ranks()), base_model_revision=REV,
                                                   config_hash=config_hash, expected_layout_hash=layout_hash)
        return state.export_digest(policy_version=2).policy_tensor_hash()

    before = policy_hash(first.yeto_rl_lora_config_hash, first.yeto_rl_layout_hash)
    assert policy_hash(restarted.yeto_rl_lora_config_hash, restarted.yeto_rl_layout_hash) == before
    # the rule before the fix bound the loaded directory's bytes: another hash for the same weights
    layout, config = full_parameter_identity(file_sha256(release / "config.json"))
    assert policy_hash(config, layout) != before


def test_a_first_start_binds_what_every_earlier_yeto_bound(tmp_path):
    """No release, or a partial-experts release (its overlay links the base's config.json):
    the identity is the base's raw bytes, as before, so no earlier hash changes."""
    base = _snapshot(tmp_path)
    legacy = full_parameter_identity(file_sha256(base / "config.json"))
    first = _bind(base, round_cuts="auto", resume_store="s3://store")  # round cuts on: unchanged too
    assert (first.yeto_rl_layout_hash, first.yeto_rl_lora_config_hash) == legacy
    store = PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    store.release(3, "h3", lambda d: _k31_release_files(d), manifest=PARTIAL)
    record = prepare(store, "latest", base, tmp_path / "init", expected_selection_sha256=SEL)
    overlay = Path(record["model_dir"])
    assert overlay != base and (overlay / "config.json").is_symlink()
    k31 = _bind(overlay, base=base, round_cuts="auto", resume_store="s3://store", recipe="kimi_k31")
    assert (k31.yeto_rl_layout_hash, k31.yeto_rl_lora_config_hash) == legacy


def test_round_cuts_that_may_be_restored_keep_the_legacy_identity(tmp_path):
    """A round cut's pointer holds the policy hash an earlier process took under the
    legacy rule and RoundCutCheckpoint.resume compares it with the restored weights:
    with a cut store wired, a release start keeps binding the loaded directory's bytes,
    and its releases declare no scheme (a later start never compares them)."""
    base = _snapshot(tmp_path)
    release = _exported_release(tmp_path, base)
    legacy = full_parameter_identity(file_sha256(release / "config.json"))
    bound = _bind(release, base=base, round_cuts="auto", resume_store="s3://store")
    assert (bound.yeto_rl_layout_hash, bound.yeto_rl_lora_config_hash) == legacy
    assert bound.yeto_rl_release_manifest is None
    # round cuts "auto" without a cut store wires no cut: the base's identity
    assert _bind(release, base=base, round_cuts="auto").yeto_rl_release_manifest[POLICY_DIGEST_KEY]
    # a base without config.json: the legacy rule, nothing declared
    bare = tmp_path / "bare"
    bare.mkdir()
    assert island_config_identity(release, bare).scheme is None
    with pytest.raises(ValueError, match="no config.json"):
        island_config_identity(bare)


def test_the_export_format_says_lossless_only_for_a_bf16_bridge_export(tmp_path):
    base = _snapshot(tmp_path)
    fmt = island_entry.release_export_format
    generic, k31 = SimpleNamespace(rl_model_recipe="generic"), SimpleNamespace(rl_model_recipe="kimi_k31")
    assert fmt(generic, _miles_args(), base) == "bf16"
    assert fmt(k31, _miles_args(megatron_to_hf_mode="raw"), base) == "mxfp4"
    assert fmt(generic, _miles_args(megatron_to_hf_mode="raw"), base) == "raw"
    assert fmt(generic, _miles_args(bf16=False), base) == "bridge-not-bf16"
    fp16 = tmp_path / "fp16"
    fp16.mkdir()
    (fp16 / "config.json").write_text(json.dumps({"text_config": {"torch_dtype": "float16"}}))
    assert fmt(generic, _miles_args(), fp16) == "bridge-float16"
    (fp16 / "config.json").write_text("{}")
    assert fmt(generic, _miles_args(), fp16) == "bridge-None"


# ------------------------------------------------------------------ 2. the check
def _record(**overrides):
    record = {"path": "r6-v6", "seq": 6, "version": 6, "policy_hash": "recorded", "model_dir": "/init/r6-v6",
              POLICY_DIGEST_KEY: _digest_block()}
    record.update(overrides)
    return record


def test_a_lossless_release_whose_hash_differs_stops_the_trainer():
    trainer = _digest_block()
    fields, error = check_loaded_release(_record(), "recorded", version=6, trainer_digest=trainer)
    assert error is None and fields["hash_compared"] and fields["hash_match"]
    fields, error = check_loaded_release(_record(), "loaded", version=6, trainer_digest=trainer)
    assert (fields["hash_compared"], fields["hash_match"], fields["not_compared_reason"]) == (True, False, None)
    assert isinstance(error, InitFromReleaseError)
    for part in ("r6-v6", "seq 6", "loaded", "recorded", "/init/r6-v6"):
        assert part in str(error)


def test_the_refusal_comes_before_the_weights_reach_the_engines_or_the_store(tmp_path):
    store = PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    store.release(4, "h4", lambda d: (d / "model.safetensors").write_bytes(b"w"),
                  manifest={POLICY_DIGEST_KEY: _digest_block()})
    record = prepare(store, "latest", _snapshot(tmp_path), tmp_path / "init")
    assert record[POLICY_DIGEST_KEY] == _digest_block()  # the release's declaration reaches the trainer
    events, published = [], []
    driver = SimpleNamespace(_max_policy_age=lambda: 2, emit=lambda name, **kw: events.append((name, kw)),
                             sync=SimpleNamespace(round_cuts=None))
    synced = _resume_single_trainer(driver, store, init_release=record, trainer_digest=_digest_block())
    inner = SimpleNamespace(publish=lambda state, **kw: published.append(state))
    publisher = ReleasingPublisher(inner, store, lambda version, directory: None, lambda: None,
                                   driver.emit, **synced)
    with pytest.raises(InitFromReleaseError, match="does not train from them"):
        publisher.publish(SimpleNamespace(policy_version=4, policy_tensor_hash=lambda: "other"))
    assert published == []
    [event] = [kw for name, kw in events if name == "rl_trainer_init_from_release"]
    assert (event["policy_hash"], event["loaded_policy_hash"], event["hash_match"]) == ("h4", "other", False)
    # the same release loaded right: published, checked once
    synced = _resume_single_trainer(driver, store, init_release=record, trainer_digest=_digest_block())
    publisher = ReleasingPublisher(inner, store, lambda version, directory: None, lambda: None,
                                   driver.emit, **synced)
    publisher.publish(SimpleNamespace(policy_version=4, policy_tensor_hash=lambda: "h4"))
    assert len(published) == 1 and publisher.loaded_release is None


@pytest.mark.parametrize("overrides, kwargs, reason", [
    ({POLICY_DIGEST_KEY: None}, {}, NOT_COMPARED_UNDECLARED),  # written before the check
    ({POLICY_DIGEST_KEY: {"scheme": 1}}, {}, NOT_COMPARED_UNDECLARED),
    ({POLICY_DIGEST_KEY: _digest_block(export="mxfp4")}, {}, NOT_COMPARED_LOSSY),  # Kimi-K3.1
    ({POLICY_DIGEST_KEY: _digest_block(export="raw")}, {}, NOT_COMPARED_LOSSY),
    ({POLICY_DIGEST_KEY: _digest_block(layout={**LAYOUT, "tp": 2})}, {}, NOT_COMPARED_LAYOUT),
    ({}, {"trainer_digest": None}, NOT_COMPARED_LEGACY_TRAINER),
    ({}, {"cut_restored": True}, NOT_COMPARED_CUT),
    ({}, {"version": 9}, NOT_COMPARED_CUT),  # a round cut ahead of the release: another version
    ({}, {"verified": False}, NOT_COMPARED_UNVERIFIED),
])
def test_lossy_earlier_and_other_releases_are_reported_not_refused(overrides, kwargs, reason):
    call = {"version": 6, "trainer_digest": _digest_block(), **kwargs}
    fields, error = check_loaded_release(_record(**overrides), "loaded", **call)
    assert error is None
    assert (fields["policy_hash"], fields["loaded_policy_hash"]) == ("recorded", "loaded")
    assert (fields["hash_compared"], fields["hash_match"], fields["not_compared_reason"]) == (False, None, reason)


def test_the_k31_mxfp4_path_is_never_refused(tmp_path):
    """The customer path: Kimi-K3.1 partial experts, MXFP4 QAT, --rl-round-cuts off, a
    restart from the newest release. Its releases declare the mxfp4 export, so a loaded
    hash that differs from the record (the MXFP4 experts load back dequantized) is
    reported with both hashes, never refused; the K3.1 manifest keys stay."""
    base = _snapshot(tmp_path)
    miles_args = _miles_args(megatron_to_hf_mode="raw", yeto_rl_release_manifest=dict(PARTIAL),
                             tensor_model_parallel_size=8, pipeline_model_parallel_size=3,
                             context_parallel_size=2, expert_model_parallel_size=16, actor_num_nodes=6,
                             actor_num_gpus_per_node=8)
    first = _bind(base, recipe="kimi_k31", miles_args=miles_args)
    manifest = first.yeto_rl_release_manifest
    assert manifest["expert_selection_sha256"] == SEL and manifest["partial_experts"] == PARTIAL["partial_experts"]
    assert manifest[POLICY_DIGEST_KEY]["export"] == "mxfp4"
    store = PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    store.release(7, "trained-v7", lambda d: _k31_release_files(d), manifest=manifest)
    record = prepare(store, "latest", base, tmp_path / "init", expected_selection_sha256=SEL)
    restarted = _bind(Path(record["model_dir"]), base=base, recipe="kimi_k31",
                      miles_args=_miles_args(**{**vars(miles_args), "yeto_rl_release_manifest": dict(PARTIAL)}))
    assert restarted.yeto_rl_lora_config_hash == first.yeto_rl_lora_config_hash
    events = []
    check = LoadedReleaseCheck(record, lambda name, **kw: events.append((name, kw)),
                               trainer_digest=restarted.yeto_rl_release_manifest[POLICY_DIGEST_KEY])
    check(SimpleNamespace(policy_version=7, policy_tensor_hash=lambda: "dequantized-v7"))
    [(name, event)] = events
    assert name == "rl_trainer_init_from_release"
    assert (event["policy_hash"], event["loaded_policy_hash"]) == ("trained-v7", "dequantized-v7")
    assert (event["hash_compared"], event["not_compared_reason"], event["release_export"]) == \
        (False, NOT_COMPARED_LOSSY, "mxfp4")


def _k31_release_files(directory: Path) -> None:
    (directory / "config.json").write_text('{"model_type": "kimi_k31"}')
    (directory / "release-model-00001.safetensors").write_bytes(b"experts")
    (directory / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"layers.1.experts.1.w1": "release-model-00001.safetensors"}}))
