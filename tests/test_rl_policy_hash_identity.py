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


def _bind(model_path, *, base=None, round_cuts="off", resume_store=None, recipe="generic", miles_args=None,
          elastic=False, cut_store=None):
    args = SimpleNamespace(rl_round_cuts=round_cuts, rl_resume_store=resume_store, rl_model_recipe=recipe,
                           rl_elastic=elastic, rl_island_cut_store=cut_store)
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
    assert not hasattr(first, "yeto_rl_legacy_policy_identity")  # one identity: nothing else to accept
    store = PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    store.release(3, "h3", lambda d: _k31_release_files(d), manifest=PARTIAL)
    record = prepare(store, "latest", base, tmp_path / "init", expected_selection_sha256=SEL)
    overlay = Path(record["model_dir"])
    assert overlay != base and (overlay / "config.json").is_symlink()
    k31 = _bind(overlay, base=base, round_cuts="auto", resume_store="s3://store", recipe="kimi_k31")
    assert (k31.yeto_rl_layout_hash, k31.yeto_rl_lora_config_hash) == legacy
    assert not hasattr(k31, "yeto_rl_legacy_policy_identity")


def test_an_island_that_may_restore_a_round_cut_hashes_with_the_base_and_keeps_the_legacy_identity(tmp_path):
    """A round cut's pointer holds the policy hash an earlier process took, perhaps under
    the legacy rule (the loaded directory's bytes), and RoundCutCheckpoint.resume compares
    it with the restored weights. With a cut store wired (or --rl-elastic) a release start
    still binds the base's identity and declares it in its releases; the legacy identity
    is kept beside it, for a cut of an earlier process to restore."""
    base = _snapshot(tmp_path)
    release = _exported_release(tmp_path, base)
    first = _bind(base)
    legacy = full_parameter_identity(file_sha256(release / "config.json"))
    for wiring in ({"resume_store": "s3://store"}, {"elastic": True}, {"cut_store": "s3://cuts"}):
        bound = _bind(release, base=base, round_cuts="auto", **wiring)
        assert (bound.yeto_rl_layout_hash, bound.yeto_rl_lora_config_hash) == \
            (first.yeto_rl_layout_hash, first.yeto_rl_lora_config_hash)
        assert bound.yeto_rl_release_manifest[POLICY_DIGEST_KEY] == _digest_block()
        assert bound.yeto_rl_legacy_policy_identity == legacy
        identity = island_config_identity(release, base, round_cuts_read=True)
        assert (identity.scheme, identity.source, identity.legacy_sha256) == \
            (POLICY_HASH_SCHEME, "base", file_sha256(release / "config.json"))
    # no cut is read (round cuts off, or no cut store): no legacy identity is kept
    for kwargs in ({"round_cuts": "auto"}, {"round_cuts": "off", "resume_store": "s3://store"}):
        bound = _bind(release, base=base, **kwargs)
        assert bound.yeto_rl_release_manifest[POLICY_DIGEST_KEY] == _digest_block()
        assert not hasattr(bound, "yeto_rl_legacy_policy_identity")
    # a base without config.json: the legacy rule, nothing declared
    bare = tmp_path / "bare"
    bare.mkdir()
    assert island_config_identity(release, bare).scheme is None
    assert island_config_identity(release, bare, round_cuts_read=True).legacy_sha256 is None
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


# ------------------------------------------------------------------ 3. round cuts of earlier processes
class _ShardActor:
    """``run_plugin`` of a one-rank full-parameter trainer over a round-cut rank
    (``state_plugin.export_full_digest``): the digest of that rank's weights."""

    def __init__(self, rank):
        self.rank = rank

    def run_plugin(self, path, kwargs=None):
        from test_rl_multinode_round_cut import _hash

        from yeto.rl.adapters.miles.state_plugin import EXPORT_FULL_DIGEST

        assert path == EXPORT_FULL_DIGEST
        return [{"policy_version": kwargs["policy_version"], "shard_hash": _hash(self.rank), "shard_bytes": 8,
                 "weights": {"version": 1}}]


def _full_state(rank, layout_hash, config_hash, legacy=None):
    """The policy state the Miles entry builds for a no-sync full-parameter island."""
    from yeto.rl.adapters.miles.entry import _policy_state_for

    return _policy_state_for(None, full_parameter=True, legacy_identity=legacy, actor_model=_ShardActor(rank),
                             base_model_revision="r" * 40, config_hash=config_hash,
                             expected_layout_hash=layout_hash, runner=None)


def _state_driver(rank, state, published=None, local_step=0):
    """The driver surface round cuts use, over a real policy state (its policy hash)."""
    from test_rl_multinode_round_cut import _Driver

    driver = _Driver(rank, published=published, local_step=local_step)
    driver.policy_state = state
    driver.export_local = state.export
    if published is not None:
        driver.published_state = state.export_digest(policy_version=published)
    driver.last_applied_lrs = [5e-6]
    return driver


def test_a_round_cut_written_before_the_fix_restores_and_the_island_hashes_with_scheme_2(tmp_path, monkeypatch):
    """A yeto before this fix, started from a release with round cuts on, bound the loaded
    directory's config.json into the policy hash of its cuts. This yeto, relaunched with the
    same flags, restores such a cut (the restored weights hash to the cut's hash under that
    legacy identity), hashes with the base's identity from then on (scheme 2, the hash a
    first start from the base gives the same weights), and its next cut restores plainly."""
    torch = pytest.importorskip("torch")
    from test_rl_resume_from_checkpoint import _cp, _cut, _Ledger, _rctl
    from test_rl_multinode_round_cut import _trainer

    from tests.rl_cut_fakes import make_rank, params, train_step
    from yeto.cloud import modal_ckpt_store as mcs
    from yeto.rl.engine import resume as rs

    monkeypatch.setenv(mcs.GUARD_DIR_ENV, str(tmp_path))
    base = _snapshot(tmp_path)
    release = _exported_release(tmp_path, base)
    store = rs.CheckpointStore(tmp_path / "store")
    # process B (earlier yeto): the legacy identity of the release directory
    legacy = full_parameter_identity(file_sha256(release / "config.json"))
    rank_b = make_rank(0)
    g = torch.Generator().manual_seed(3)
    for _ in range(2):
        train_step(rank_b, torch.randn(3, 6, generator=g))
    driver_b = _state_driver(rank_b, _full_state(rank_b, *legacy), published=2, local_step=2)
    cut_b = _cut(_cp(_rctl(tmp_path, "b", store), driver_b, _trainer(rank_b), _Ledger(2)), driver_b, rollout_id=2)
    legacy_hash = cut_b["policy_hash"]

    # process C (this yeto, the same flags): the base's identity, the legacy one kept
    bound = _bind(release, base=base, round_cuts="auto", resume_store="s3://store")
    rank_c = make_rank(9)
    state_c = _full_state(rank_c, bound.yeto_rl_layout_hash, bound.yeto_rl_lora_config_hash,
                          bound.yeto_rl_legacy_policy_identity)
    driver_c = _state_driver(rank_c, state_c)
    cp_c = _cp(_rctl(tmp_path, "c", store), driver_c, _trainer(rank_c), _Ledger(2))
    assert cp_c.resume(driver_c)["policy_hash"] == legacy_hash
    for n, v in params(rank_b).items():
        assert torch.equal(v, params(rank_c)[n])
    scheme2 = driver_c.export_local().policy_tensor_hash()
    assert scheme2 != legacy_hash
    [resumed] = [ev for name, ev in driver_c.events if name == "rl_resume"]
    assert resumed["checks"]["policy_hash"] == {"result": "same_under_earlier_identity", "cut": legacy_hash,
                                                "restored": scheme2}
    first = _bind(base)  # the run's first trainer, from the snapshot
    assert _full_state(rank_c, first.yeto_rl_layout_hash, first.yeto_rl_lora_config_hash).export_digest(
        policy_version=2).policy_tensor_hash() == scheme2
    assert bound.yeto_rl_release_manifest[POLICY_DIGEST_KEY] == _digest_block()  # its releases declare it

    # C trains a round and cuts: scheme 2 in the pointer; process D restores it plainly
    train_step(rank_c, torch.randn(3, 6, generator=g))
    driver_c.published_version, driver_c.local_step = 3, 3
    driver_c.published_state = state_c.export_digest(policy_version=3)
    cp_c.source.ledger = _Ledger(3)
    cut_c = _cut(cp_c, driver_c, rollout_id=3)
    assert cut_c["policy_hash"] == driver_c.published_state.policy_tensor_hash() != legacy_hash
    rank_d = make_rank(5)
    driver_d = _state_driver(rank_d, _full_state(rank_d, bound.yeto_rl_layout_hash, bound.yeto_rl_lora_config_hash,
                                                 bound.yeto_rl_legacy_policy_identity))
    _cp(_rctl(tmp_path, "d", store), driver_d, _trainer(rank_d), _Ledger(3)).resume(driver_d)
    [resumed] = [ev for name, ev in driver_d.events if name == "rl_resume"]
    assert resumed["checks"]["policy_hash"] == "same" and resumed["policy_hash"] == cut_c["policy_hash"]


def test_a_cut_of_other_weights_or_without_the_legacy_identity_is_refused(tmp_path, monkeypatch):
    """Only the cut's own weights restore: under the legacy identity the restored weights
    must hash to the cut's hash, and a policy state that keeps no earlier identity (every
    other island: LoRA, synced, verl, a first start) accepts the cut's hash alone."""
    torch = pytest.importorskip("torch")
    from test_rl_resume_from_checkpoint import _cp, _cut, _Ledger, _rctl
    from test_rl_multinode_round_cut import _trainer

    from tests.rl_cut_fakes import make_rank, train_step
    from yeto.cloud import modal_ckpt_store as mcs
    from yeto.rl.adapters.miles.round_cut import RoundCutError
    from yeto.rl.engine import resume as rs

    monkeypatch.setenv(mcs.GUARD_DIR_ENV, str(tmp_path))
    base = _snapshot(tmp_path)
    release = _exported_release(tmp_path, base)
    store = rs.CheckpointStore(tmp_path / "store")
    legacy = full_parameter_identity(file_sha256(release / "config.json"))
    rank_b = make_rank(0)
    train_step(rank_b, torch.randn(3, 6, generator=torch.Generator().manual_seed(3)))
    driver_b = _state_driver(rank_b, _full_state(rank_b, *legacy), published=1, local_step=1)
    _cut(_cp(_rctl(tmp_path, "b", store), driver_b, _trainer(rank_b), _Ledger(1)), driver_b, rollout_id=1)
    bound = _bind(release, base=base, round_cuts="auto", resume_store="s3://store")
    rank_c = make_rank(9)
    driver_c = _state_driver(rank_c, _full_state(rank_c, bound.yeto_rl_layout_hash, bound.yeto_rl_lora_config_hash))
    with pytest.raises(RoundCutError, match="restored trainer holds"):
        _cp(_rctl(tmp_path, "c", store), driver_c, _trainer(rank_c), _Ledger(1)).resume(driver_c)
    # a state that keeps the legacy identity, but the restored weights are not the cut's
    rank_d = make_rank(7)
    state_d = _full_state(rank_d, bound.yeto_rl_layout_hash, bound.yeto_rl_lora_config_hash,
                          bound.yeto_rl_legacy_policy_identity)
    driver_d = _state_driver(rank_d, state_d)
    trainer_d = _trainer(rank_d)
    restore = trainer_d.restore_cut

    def restore_then_drift(*args, **kwargs):
        manifest = restore(*args, **kwargs)
        train_step(rank_d, torch.randn(3, 6, generator=torch.Generator().manual_seed(11)))
        return manifest

    trainer_d.restore_cut = restore_then_drift
    with pytest.raises(RoundCutError, match="restored trainer holds"):
        _cp(_rctl(tmp_path, "d", store), driver_d, trainer_d, _Ledger(1)).resume(driver_d)


def test_only_the_no_sync_full_parameter_state_names_hashes_of_an_earlier_identity():
    """The round-cut restore asks the driver's policy state for the hashes of an earlier
    identity (round_cut._earlier_identity_hashes); every other state names none, so their
    restore check and their hashes are what they were."""
    torch = pytest.importorskip("torch")  # noqa: F841
    from yeto.rl.adapters.miles.full_parameter.session import MilesFullParameterPolicyState
    from yeto.rl.adapters.miles.state import MilesFullParameterLocalPolicyState, MilesPolicyState
    from yeto.rl.adapters.verl.full_parameter_stream import VerlFullParameterLocalState
    from yeto.rl.adapters.verl.megatron_ports import MegatronPolicyState
    from yeto.rl.adapters.verl.ports_impl import VerlPolicyState
    from yeto.rl.engine.fake import FakePolicyState
    from yeto.rl.engine.full_parameter_sync import FullParameterPolicyState
    from yeto.rl.engine.round_cut import _earlier_identity_hashes

    for cls in (MilesPolicyState, MilesFullParameterPolicyState, VerlFullParameterLocalState, MegatronPolicyState,
                VerlPolicyState, FakePolicyState, FullParameterPolicyState):
        assert not hasattr(cls, "earlier_identity_hashes"), cls
    assert callable(MilesFullParameterLocalPolicyState.earlier_identity_hashes)
    assert _earlier_identity_hashes(SimpleNamespace(policy_state=object()), "h") == ()
    assert _earlier_identity_hashes(SimpleNamespace(), "h") == ()


def test_the_full_parameter_policy_hash_formula_is_unchanged():
    """The no-sync full-parameter policy hash of given rank shards, with or without an
    earlier identity kept: sha256 of the prefix, revision, config hash, layout hash and
    the rank shards in order, as every earlier yeto computed it."""
    import hashlib

    from yeto.rl.engine.policy_digest import POLICY_TENSOR_PREFIX

    class _Ranks:
        def run_plugin(self, path, kwargs=None):
            return [{"policy_version": kwargs["policy_version"], "shard_hash": "s0", "shard_bytes": 4,
                     "weights": {"version": 1}},
                    {"policy_version": kwargs["policy_version"], "shard_hash": "s1", "shard_bytes": 4,
                     "weights": None}]

    from yeto.rl.adapters.miles.state import MilesFullParameterLocalPolicyState

    expected = hashlib.sha256(POLICY_TENSOR_PREFIX + b"rev" + b"cfg" + b"lay" + b"0:s0" + b"1:s1").hexdigest()
    for earlier in ((), (("legacy-layout", "legacy-cfg"),)):
        state = MilesFullParameterLocalPolicyState(actor_model=_Ranks(), base_model_revision="rev", config_hash="cfg",
                                                   expected_layout_hash="lay", earlier_identities=earlier)
        assert state.export_digest(policy_version=1).policy_tensor_hash() == expected
    legacy = hashlib.sha256(POLICY_TENSOR_PREFIX + b"rev" + b"legacy-cfg" + b"legacy-layout" + b"0:s0"
                            + b"1:s1").hexdigest()
    assert state.earlier_identity_hashes(expected) == (legacy,)
    assert state.earlier_identity_hashes("another hash") == ()  # not the last digest


def test_round_cuts_on_a_lossless_release_whose_hash_differs_stops_the_trainer(tmp_path):
    """The island that may restore a round cut now hashes with scheme 2, so a release start
    without a cut to restore checks the loaded weights like any other; with a restored cut
    the weights are the cut's (reported, not compared)."""
    base = _snapshot(tmp_path)
    release = _exported_release(tmp_path, base)
    bound = _bind(release, base=base, round_cuts="auto", resume_store="s3://store")
    trainer_digest = bound.yeto_rl_release_manifest[POLICY_DIGEST_KEY]
    store = PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    store.release(4, "h4", lambda d: (d / "model.safetensors").write_bytes(b"w"),
                  manifest={POLICY_DIGEST_KEY: _digest_block()})
    record = prepare(store, "latest", base, tmp_path / "init")
    events = []
    for resumed, refused in ((None, True), ({"cut_id": "c-1"}, False)):
        driver = SimpleNamespace(_max_policy_age=lambda: 2, emit=lambda name, **kw: events.append((name, kw)),
                                 sync=SimpleNamespace(round_cuts=SimpleNamespace(resumed=resumed)))
        synced = _resume_single_trainer(driver, store, init_release=record, trainer_digest=trainer_digest)
        check = synced["loaded_release"]
        state = SimpleNamespace(policy_version=4, policy_tensor_hash=lambda: "other")
        if refused:
            with pytest.raises(InitFromReleaseError, match="does not train from them"):
                check(state)
        else:
            check(state)
        event = events[-1][1]
        assert event["hash_compared"] is refused
        assert event["not_compared_reason"] == (None if refused else NOT_COMPARED_CUT)


# ------------------------------------------------------------------ 4. --rl-init-from-release-hash-check
def test_the_hash_check_refuses_by_default_and_warn_trains_on(tmp_path, capsys):
    trainer = _digest_block()
    for hash_check in (None, "refuse"):
        fields, error = check_loaded_release(_record(), "loaded", version=6, trainer_digest=trainer,
                                             hash_check=hash_check)
        assert isinstance(error, InitFromReleaseError)
        assert "hash_check" not in fields and "mismatch_allowed" not in fields  # the 8.3 event, unchanged
    fields, error = check_loaded_release(_record(), "loaded", version=6, trainer_digest=trainer, hash_check="warn")
    assert error is None
    assert (fields["hash_compared"], fields["hash_match"], fields["not_compared_reason"]) == (True, False, None)
    assert (fields["policy_hash"], fields["loaded_policy_hash"]) == ("recorded", "loaded")
    assert (fields["hash_check"], fields["mismatch_allowed"]) == ("warn", True)
    fields, error = check_loaded_release(_record(), "recorded", version=6, trainer_digest=trainer, hash_check="warn")
    assert error is None and fields["hash_match"] is True and fields["mismatch_allowed"] is False
    fields, error = check_loaded_release(_record(**{POLICY_DIGEST_KEY: _digest_block(export="mxfp4")}), "loaded",
                                         version=6, trainer_digest=trainer, hash_check="warn")
    assert error is None and fields["not_compared_reason"] == NOT_COMPARED_LOSSY and not fields["mismatch_allowed"]
    with pytest.raises(ValueError, match="hash-check"):
        check_loaded_release(_record(), "loaded", version=6, trainer_digest=trainer, hash_check="ignore")

    # through the trainer's first publication: published, the event marked, one warning line
    store = PolicyReleaseStore(CheckpointStore(tmp_path / "store"))
    store.release(4, "h4", lambda d: (d / "model.safetensors").write_bytes(b"w"),
                  manifest={POLICY_DIGEST_KEY: _digest_block()})
    record = prepare(store, "latest", _snapshot(tmp_path), tmp_path / "init")
    events, published = [], []
    driver = SimpleNamespace(_max_policy_age=lambda: 2, emit=lambda name, **kw: events.append((name, kw)),
                             sync=SimpleNamespace(round_cuts=None))
    synced = _resume_single_trainer(driver, store, init_release=record, trainer_digest=_digest_block(),
                                    hash_check="warn")
    inner = SimpleNamespace(publish=lambda state, **kw: published.append(state))
    publisher = ReleasingPublisher(inner, store, lambda version, directory: None, lambda: None,
                                   driver.emit, **synced)
    publisher.publish(SimpleNamespace(policy_version=4, policy_tensor_hash=lambda: "other"))
    assert len(published) == 1
    [event] = [kw for name, kw in events if name == "rl_trainer_init_from_release"]
    assert (event["policy_hash"], event["loaded_policy_hash"], event["hash_match"]) == ("h4", "other", False)
    assert (event["hash_check"], event["mismatch_allowed"]) == ("warn", True)
    warnings = [line for line in capsys.readouterr().out.splitlines() if "WARNING" in line]
    assert len(warnings) == 1
    for part in ("r1-v4", "seq 1", "other", "h4", "--rl-init-from-release-hash-check warn"):
        assert part in warnings[0]


def test_the_hash_check_flag_defaults_to_refuse():
    parser = island_entry.build_parser()
    [action] = [a for a in parser._actions if a.dest == "rl_init_from_release_hash_check"]
    assert (action.default, list(action.choices)) == ("refuse", ["refuse", "warn"])
    assert "lossless" in action.help
