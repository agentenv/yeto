"""End-to-end integration and verification pipeline for SGLang PRM-V6 (Task 4.1).

Covers:
1. Export a 64-bank Wave 1 archive in Miles quant_int4_g32 format alongside modified
   16-layer pre_attn weights checkpoint, verifying manifest parsing and SHA-256 integrity.
2. Load across simulated 2x8 (16 ranks) in HBM mode with --prm-cache-mode salt, run n=8
   concurrent OPD rollouts per prompt, serialize routed_experts (R3) + prm_routing, and
   validate through deserialize_opd_rollout_meta.
3. Merge 4 waves (256 banks) into a unified int4_sym_g32 archive, load across 2x8 (16 ranks)
   in ddr5_offload mode with Lookahead Delta_L = 2 async prefetch and --prm-cache-mode
   turn_composite, run multi-turn prefill + decode, and prove 100% elementwise parity
   (max_abs_diff == 0.0) against 3x8 (24 ranks) HBM mode with zero cross-bank KV cache poisoning.
4. Validate standalone docker build script with --validate-lock and --dry-run.
5. RadixKey object compatibility: verify PRMRadixKeyAdapter preserves custom key types
   having .token_ids and .extra_key (matching SGLang RadixKey contracts).

All code, comments, and docstrings are 100% pure English.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

from tests.test_sglang_prm_v6_int4_and_ddr5_prefetch import (
    MilesReferenceFusion,
    miles_reference_reader,
    miles_reference_route,
)
from tests.test_sglang_prm_v6_runtime_hook import (
    KimiK31ForConditionalGeneration,
    make_trained_artifacts,
)
from yeto.sglang_prm_v6 import site_hook
from yeto.sglang_prm_v6.archive_loader import (
    PRMArchiveManifest,
    create_prm_archive,
    export_miles_prm_archive,
    load_prm_manifest,
    load_prm_shards_for_rank,
    load_pre_attn_override,
    load_sealed_dense_state,
    merge_wave_archives,
    verify_manifest_sealed_digest,
)
from yeto.sglang_prm_v6.ddr5_prefetch_store import (
    LookaheadPrefetchEngine,
    PRMWeightStore,
    load_prm_ddr5_cuda_ext,
)
from yeto.sglang_prm_v6.int4_peer_swiglu import (
    DEFAULT_GROUP_SIZE,
    compute_slot_stride_bytes,
    fused_peer_swiglu_int4,
    pack_int4_sym_g32,
)
from yeto.sglang_prm_v6.io_protocol import (
    KEY_PRM_ROUTING,
    KEY_RETURN_PRM_ROUTING,
    KEY_ROUTED_EXPERTS,
    OPDRolloutMeta,
    deserialize_opd_rollout_meta,
    serialize_prm_routing,
)
from yeto.sglang_prm_v6.kimi_k31_prm_v6 import (
    KimiK31PRMModelOverlay,
    KimiK31PRMV6Config,
)
from yeto.sglang_prm_v6.prm_radix_wrapper import (
    CACHE_MODE_SALT,
    CACHE_MODE_TURN_COMPOSITE,
    PageAlignedRadixCache,
    PRMRadixKeyAdapter,
    RadixKey,
    TurnBankCache,
    compute_tokens_sha256,
    format_prm_cache_salt,
)
from yeto.sglang_prm_v6.opd_rollout_runner import (
    OPD_REPLAY_JSONL,
    OPDPromptSpec,
    OPDRolloutConfig,
    OPDRolloutRunner,
    iter_opd_replay_jsonl,
    sglang_prm_server_args,
)
from yeto.sglang_prm_v6.router_hyb13 import (
    ACTIVE_SLOTS_PER_LAYER,
    MOUNTED_LAYERS,
    SLOTS_PER_BANK,
    TOP_M_BANKS,
    TOTAL_BANKS,
    PRMArtifactError,
    Stage2LookaheadPKM,
)


class MockSGLangRadixKey:
    """Mock representing real sglang.srt.mem_cache.radix_cache.RadixKey."""

    def __init__(self, token_ids: Sequence[int], extra_key: Optional[str] = None, is_bigram: bool = False):
        self.token_ids = list(token_ids)
        self.extra_key = extra_key
        self.is_bigram = is_bigram

    def __len__(self) -> int:
        return len(self.token_ids)


# ==============================================================================
# Task 4.1 - Step 1: Export 64-bank Wave 1 archive in Miles format + pre_attn
# ==============================================================================


def test_task_4_1_step1_export_wave1_miles_archive_and_pre_attn() -> None:
    """Verify export of a 64-bank Wave 1 archive in Miles format + pre_attn override."""
    with tempfile.TemporaryDirectory() as tmpdir:
        archive_dir = Path(tmpdir) / "wave1_miles"
        pre_attn_file = Path(tmpdir) / "pre_attn_override.pt"

        # 1. Create synthetic 16-layer pre_attn override checkpoint
        hidden_size = 256
        state_dict: Dict[str, torch.Tensor] = {}
        for l_id in MOUNTED_LAYERS:
            state_dict[f"model.layers.{l_id}.self_attn.pre_attn.weight"] = torch.randn(hidden_size, hidden_size) * 0.02
        torch.save(state_dict, str(pre_attn_file))

        # 2. Export Miles-format archive
        export_miles_prm_archive(
            target_dir=archive_dir,
            num_banks=64,
            layers=list(MOUNTED_LAYERS),
            hidden_size=hidden_size,
            slots_per_bank=16,
            start_bank=0,
            pre_attn_override_file=str(pre_attn_file.name),
        )

        # Copy pre_attn checkpoint into archive_dir for self-contained archive
        import shutil

        shutil.copy2(pre_attn_file, archive_dir / pre_attn_file.name)

        # 3. Load and validate manifest
        manifest = load_prm_manifest(archive_dir)
        assert manifest.format == "prm_v6_int4_sym_g32"
        assert manifest.num_banks == 64
        assert manifest.active_bank_ids == list(range(64))
        assert manifest.mount_layers == list(MOUNTED_LAYERS)
        assert manifest.slots_per_bank == 16
        assert len(manifest.shards) == 16 * 64  # 16 layers x 64 banks

        # Verify first shard has valid SHA-256 and metadata
        first_shard = manifest.shards[0]
        assert "layer_idx" in first_shard
        assert "bank_id" in first_shard
        assert "file" in first_shard
        assert "sha256" in first_shard
        assert len(first_shard["sha256"]) == 64

        # 4. Load shards with strict SHA-256 verification
        store = load_prm_shards_for_rank(
            manifest=manifest,
            archive_dir=archive_dir,
            tp_rank=0,
            tp_world_size=16,
            storage_mode="hbm",
            verify_sha256=True,
        )
        assert len(store.layer_stores) == 16
        assert len(store.local_slot_ids) > 0

        # 5. Load and validate pre_attn weights
        loaded_pre_attn = load_pre_attn_override(archive_dir / pre_attn_file.name)
        assert len(loaded_pre_attn) == 16
        for l_id in MOUNTED_LAYERS:
            key = f"model.layers.{l_id}.self_attn.pre_attn.weight"
            assert key in loaded_pre_attn
            assert loaded_pre_attn[key].shape == (hidden_size, hidden_size)


# ==============================================================================
# Task 4.1 - Step 2: 2x8 (16 ranks) HBM + Salt Mode + n=8 OPD Rollouts + OPD Meta
# ==============================================================================


def test_task_4_1_step2_opd_rollout_concurrency_and_meta_serialization() -> None:
    """Test 2x8 (16 ranks) HBM mode with --prm-cache-mode salt and n=8 concurrent OPD rollouts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        archive_dir = Path(tmpdir) / "wave1_archive"
        hidden_size = 128
        slots_per_bank = 16

        export_miles_prm_archive(
            target_dir=archive_dir,
            num_banks=64,
            layers=list(MOUNTED_LAYERS),
            hidden_size=hidden_size,
            slots_per_bank=slots_per_bank,
            start_bank=0,
        )
        manifest = load_prm_manifest(archive_dir)

        # 1. Initialize simulated 2x8 (16 ranks) weight stores
        tp_world_size = 16
        stores = [
            load_prm_shards_for_rank(
                manifest=manifest,
                archive_dir=archive_dir,
                tp_rank=r,
                tp_world_size=tp_world_size,
                storage_mode="hbm",
                verify_sha256=True,
            )
            for r in range(tp_world_size)
        ]
        assert len(stores) == 16

        # Verify striped sharding invariant: all slots partitioned across 16 ranks
        all_loaded_slots = set()
        for r, store in enumerate(stores):
            for s_id in store.local_slot_ids:
                assert s_id % tp_world_size == r
                assert s_id not in all_loaded_slots, f"Slot {s_id} duplicated across ranks"
                all_loaded_slots.add(s_id)
        assert len(all_loaded_slots) == 64 * slots_per_bank

        # 2. Setup RadixCache in salt mode
        underlying_cache = PageAlignedRadixCache(page_size=16)
        adapter = PRMRadixKeyAdapter(radix_cache=underlying_cache, mode=CACHE_MODE_SALT, page_size=16)

        # Prompt setup: 32 system tokens, 64 user prompt tokens
        sys_tokens = list(range(100, 132))
        prompt_tokens = list(range(200, 264))
        full_prefix = sys_tokens + prompt_tokens  # 96 tokens
        prompt_sha256 = compute_tokens_sha256(full_prefix)
        cache_salt = format_prm_cache_salt(wave_id=1, sys_len=32, turn_prompt_sha256=prompt_sha256)

        # Pre-populate prefix in cache
        adapter.insert(full_prefix, value="cached_prompt_handle", cache_salt=cache_salt)

        # 3. Run n=8 concurrent OPD rollouts per prompt
        num_rollouts = 8
        seq_len = 128  # 32 sys + 64 prompt + 32 generated response

        def run_opd_rollout(rollout_idx: int) -> OPDRolloutMeta:
            # Different response tokens for each rollout
            response_tokens = [1000 + rollout_idx * 100 + i for i in range(32)]
            full_seq = full_prefix + response_tokens

            # Prefix match verification: should hit 96 aligned tokens (6 pages)
            val, matched_len = adapter.match_prefix(full_seq, cache_salt=cache_salt)
            assert matched_len == 96
            assert val == "cached_prompt_handle"

            # Route 4 banks from wave 1 (banks in [0, 64))
            banks = [(rollout_idx * 7 + k) % 64 for k in range(4)]
            prm_routing = serialize_prm_routing(
                system_prefix_len=32,
                seq_len=seq_len,
                turn_spans=[[32, seq_len]],
                stage1_banks=[banks],
            )

            # Generate synthetic routed_experts (R3) for 92 layers, topk=8
            rng = np.random.default_rng(seed=rollout_idx)
            routed_experts = rng.integers(0, 256, size=(seq_len, 92, 8), dtype=np.uint16)

            meta_info = {
                KEY_RETURN_PRM_ROUTING: True,
                KEY_PRM_ROUTING: prm_routing,
                KEY_ROUTED_EXPERTS: routed_experts,
            }

            # Deserialize and validate OPD rollout metadata
            opd_meta = deserialize_opd_rollout_meta(
                meta_info=meta_info,
                wave_active_banks=set(range(64)),
                num_moe_layers=92,
                topk=8,
            )
            return opd_meta

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_rollouts) as executor:
            futures = [executor.submit(run_opd_rollout, i) for i in range(num_rollouts)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        assert len(results) == num_rollouts
        for opd_meta in results:
            assert opd_meta.system_prefix_len == 32
            assert opd_meta.seq_len == seq_len
            assert not opd_meta.prm_active_mask[:32].any()  # System prompt strictly inactive
            assert opd_meta.prm_active_mask[32:].all()  # Turn tokens active
            assert opd_meta.prm_stage1_bank_ids.shape == (seq_len, 4)
            assert opd_meta.routed_experts is not None
            assert opd_meta.routed_experts.shape == (seq_len, 92, 8)


# ==============================================================================
# Task 4.1 - Step 3: Merge 4 Waves (256 Banks) + Parity: 2x8 DDR5 vs 3x8 HBM
# ==============================================================================


def test_task_4_1_step3_merge_4waves_and_parity_ddr5_vs_hbm() -> None:
    """Merge 4 waves into 256 banks and prove 100% elementwise parity between 2x8 DDR5 and 3x8 HBM."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base_dir = Path(tmpdir)
        hidden_size = 128
        slots_per_bank = 16

        # 1. Export 4 waves of 64 banks each (Wave 1: 0..63, Wave 2: 64..127, Wave 3: 128..191, Wave 4: 192..255)
        wave_layers = [27, 31, 35, 87]
        wave_dirs = []
        for w_idx in range(4):
            w_dir = base_dir / f"wave_{w_idx + 1}"
            export_miles_prm_archive(
                target_dir=w_dir,
                num_banks=64,
                layers=wave_layers,
                hidden_size=hidden_size,
                slots_per_bank=slots_per_bank,
                start_bank=w_idx * 64,
            )
            wave_dirs.append(w_dir)

        # 2. Merge 4 waves into unified 256-bank archive
        merged_dir = base_dir / "merged_256_banks"
        merge_wave_archives(wave_dirs=wave_dirs, output_dir=merged_dir)

        merged_manifest = load_prm_manifest(merged_dir)
        assert merged_manifest.num_banks == 256
        assert merged_manifest.active_bank_ids == list(range(256))
        assert len(merged_manifest.shards) == 4 * (len(wave_layers) * 64)

        # 3. Setup Mode A: 3x8 (24 ranks) in HBM mode (ground truth reference)
        tp_world_size_a = 24
        stores_a = [
            load_prm_shards_for_rank(
                manifest=merged_manifest,
                archive_dir=merged_dir,
                tp_rank=r,
                tp_world_size=tp_world_size_a,
                storage_mode="hbm",
                verify_sha256=False,
            )
            for r in range(tp_world_size_a)
        ]

        # 4. Setup Mode B: 2x8 (16 ranks) in ddr5_offload mode with Lookahead Delta_L = 2 async prefetch
        tp_world_size_b = 16
        stores_b = [
            load_prm_shards_for_rank(
                manifest=merged_manifest,
                archive_dir=merged_dir,
                tp_rank=r,
                tp_world_size=tp_world_size_b,
                storage_mode="ddr5_offload",
                verify_sha256=False,
            )
            for r in range(tp_world_size_b)
        ]

        # PKM modules shared for both modes
        pkm_modules = {layer_id: Stage2LookaheadPKM(hidden_size=hidden_size) for layer_id in MOUNTED_LAYERS}

        # Multi-turn prefill + decode sequence
        seq_len = 64
        system_len = 16
        x = torch.randn(seq_len, hidden_size)
        h_prev = torch.randn(seq_len, hidden_size)
        active_mask = torch.ones(seq_len, dtype=torch.bool)
        active_mask[:system_len] = False

        # Route to 4 banks across the 256-bank space
        bank_ids = torch.tensor([[12, 75, 140, 210]] * seq_len, dtype=torch.long)

        # Pre-instantiate engines for all ranks
        engines_a = [
            LookaheadPrefetchEngine(
                weight_store=stores_a[r],
                pkm_modules=pkm_modules,
                mounted_layers=MOUNTED_LAYERS,
            )
            for r in range(tp_world_size_a)
        ]
        engines_b = [
            LookaheadPrefetchEngine(
                weight_store=stores_b[r],
                pkm_modules=pkm_modules,
                mounted_layers=MOUNTED_LAYERS,
            )
            for r in range(tp_world_size_b)
        ]

        # Compare output across mounted layers
        for layer_id in (27, 31, 35, 87):
            # Mode A: Gather from 24 HBM ranks and reduce
            pkm = pkm_modules[layer_id]
            slot_ids, weights = pkm(h_prev, bank_ids)

            delta_a = torch.zeros(seq_len, hidden_size)
            for r in range(tp_world_size_a):
                engine_a = engines_a[r]
                raw_bytes_a, mask_a = engine_a.wait_and_fetch_layer_slots(layer_id, slot_ids)
                rank_delta_a = fused_peer_swiglu_int4(
                    x=x,
                    raw_slot_bytes=raw_bytes_a,
                    weights=weights,
                    hidden_size=hidden_size,
                    group_size=32,
                )
                delta_a += rank_delta_a

            # Mode B: Lookahead async prefetch from 16 DDR5 ranks and reduce
            delta_b = torch.zeros(seq_len, hidden_size)
            for r in range(tp_world_size_b):
                engine_b = engines_b[r]
                prev_layer = 25 if layer_id == 27 else layer_id - 4
                scheduled = engine_b.schedule_lookahead_prefetch(prev_layer, h_prev, bank_ids)
                assert scheduled == layer_id, f"Expected layer {layer_id} to be scheduled, got {scheduled}"

                raw_bytes_b, mask_b = engine_b.wait_and_fetch_layer_slots(layer_id, slot_ids)
                rank_delta_b = fused_peer_swiglu_int4(
                    x=x,
                    raw_slot_bytes=raw_bytes_b,
                    weights=weights,
                    hidden_size=hidden_size,
                    group_size=32,
                )
                delta_b += rank_delta_b

            # Assert 100% bit-exact parity between 24-rank HBM and 16-rank DDR5 offload!
            max_abs_diff = (delta_a - delta_b).abs().max().item()
            assert (
                max_abs_diff == 0.0
            ), f"Layer {layer_id} parity mismatch: max |diff| = {max_abs_diff} between HBM and DDR5 offload"

        # 5. Zero cross-bank KV cache poisoning in --prm-cache-mode turn_composite
        radix_cache = PageAlignedRadixCache(page_size=16)
        composite_adapter = PRMRadixKeyAdapter(radix_cache=radix_cache, mode=CACHE_MODE_TURN_COMPOSITE, page_size=16)

        sys_prefix = list(range(50, 82))  # 32 tokens
        req_a_turn = list(range(200, 248))  # 48 tokens
        req_b_turn = list(range(300, 348))  # 48 tokens

        req_a_tokens = sys_prefix + req_a_turn
        req_b_tokens = sys_prefix + req_b_turn

        # Insert Request A with Banks [10, 20, 30, 40]
        composite_adapter.insert(
            key=req_a_tokens,
            value="req_a_kv_handle",
            system_prefix_len=32,
            turn_spans=[[32, 80]],
            stage1_banks=[[10, 20, 30, 40]],
        )

        # Match Request B before registration: should hit only system prefix (32 tokens), not turn tokens!
        val_b, matched_b = composite_adapter.match_prefix(
            key=req_b_tokens,
            system_prefix_len=32,
            turn_spans=[[32, 80]],
        )
        assert matched_b == 32, f"Expected 32 tokens system hit, got {matched_b}"

        # Insert Request B with distinct Banks [70, 80, 90, 100]
        composite_adapter.insert(
            key=req_b_tokens,
            value="req_b_kv_handle",
            system_prefix_len=32,
            turn_spans=[[32, 80]],
            stage1_banks=[[70, 80, 90, 100]],
        )

        # Query Request A: full match on Request A
        val_a_query, matched_a_query = composite_adapter.match_prefix(
            key=req_a_tokens,
            system_prefix_len=32,
            turn_spans=[[32, 80]],
        )
        assert matched_a_query == 80
        assert val_a_query == "req_a_kv_handle"

        # Query Request B: full match on Request B
        val_b_query, matched_b_query = composite_adapter.match_prefix(
            key=req_b_tokens,
            system_prefix_len=32,
            turn_spans=[[32, 80]],
        )
        assert matched_b_query == 80
        assert val_b_query == "req_b_kv_handle"


# ==============================================================================
# Task 4.1 - Step 4: Standalone Docker Build Script Validation
# ==============================================================================


def test_task_4_1_step4_docker_build_script_lock_and_dry_run() -> None:
    """Verify docker/sampler-k31-prm/build.sh passes both --validate-lock and --dry-run."""
    build_script = Path(__file__).resolve().parent.parent / "docker" / "sampler-k31-prm" / "build.sh"
    assert build_script.is_file(), f"build.sh not found at {build_script}"

    # 1. Run --validate-lock
    res_val = subprocess.run(
        [str(build_script), "--validate-lock"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert res_val.returncode == 0, f"--validate-lock failed:\n{res_val.stderr}\n{res_val.stdout}"
    assert "[validate-lock] ok" in res_val.stdout.lower() or "verified against base" in res_val.stdout.lower()

    # 2. Run --dry-run
    res_dry = subprocess.run(
        [str(build_script), "--dry-run"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert res_dry.returncode == 0, f"--dry-run failed:\n{res_dry.stderr}\n{res_dry.stdout}"
    assert "[dry-run]" in res_dry.stdout.lower() and "completed successfully" in res_dry.stdout.lower()


# ==============================================================================
# Step 5: RadixKey Object Compatibility with SGLang RadixKey
# ==============================================================================


def test_radix_key_custom_object_compatibility() -> None:
    """Verify PRMRadixKeyAdapter seamlessly preserves custom objects having .token_ids and .extra_key."""
    radix_cache = PageAlignedRadixCache(page_size=16)
    adapter = PRMRadixKeyAdapter(radix_cache=radix_cache, mode=CACHE_MODE_SALT, page_size=16)

    # Use MockSGLangRadixKey mimicking sglang.srt.mem_cache.radix_cache.RadixKey
    mock_key = MockSGLangRadixKey(token_ids=list(range(100, 148)), extra_key="wave1_salt", is_bigram=False)

    # Insert using custom key object
    adapter.insert(mock_key, value="mock_handle")

    # Match using custom key object
    val, matched_len = adapter.match_prefix(mock_key)
    assert matched_len == 48
    assert val == "mock_handle"


# ==============================================================================
# k31-prm-v6-arch-audit-fixes 4.1 / 4.2: training artifacts -> SGLang mount -> OPD sampling
# ==============================================================================


def test_trained_artifacts_mount_route_like_training_and_feed_opd_sampling(tmp_path) -> None:
    """One sealed Wave-1 state end to end.

    Training writes router_hyb13.pt, the sealed dense state and an int4_sym_g32 archive sealed
    against it. The SGLang side must (1) refuse anything incomplete, (2) load all of it and write
    the trained pre_attn over the base model, (3) select the same 4 banks and 64-slot IDs as the
    training math and produce the same bypass output, at prefill and at decode, and (4) hand OPD
    sampling banks that come from that fitted router, attested per sample.
    """
    hidden, layers, banks, model_layers = 64, (5, 7), 8, 10
    geometry = dict(pkm_heads=4, pkm_grid_size=4, subkey_dim=8)  # 4 x 4 grid = 16 slots per bank
    art = make_trained_artifacts(tmp_path, hidden=hidden, num_banks=banks, layers=layers, pkm=geometry)
    wave_dirs = []
    for wave, start_bank in enumerate((0, 4)):
        wave_dirs.append(export_miles_prm_archive(
            tmp_path / f"wave_{wave + 1}", num_banks=4, layers=list(layers), hidden_size=hidden, slots_per_bank=16,
            start_bank=start_bank, sealed_dense_sha256=art.digests))
    archive = merge_wave_archives(wave_dirs, tmp_path / "merged")
    manifest = load_prm_manifest(archive)
    assert manifest.active_bank_ids == list(range(banks)) and manifest.sealed_dense_sha256 == art.digests
    sealed = load_sealed_dense_state(art.sealed_dense_path, expected_sha256=art.sealed_sha256_path, expected_layers=layers)
    assert verify_manifest_sealed_digest(manifest, sealed) == len(art.digests)

    # A wave trained against another dense state cannot be merged into this table.
    other = make_trained_artifacts(tmp_path, hidden=hidden, num_banks=banks, layers=layers, pkm=geometry, seed=1)
    foreign = export_miles_prm_archive(
        tmp_path / "foreign", num_banks=4, layers=list(layers), hidden_size=hidden, slots_per_bank=16,
        start_bank=4, sealed_dense_sha256=other.digests)
    with pytest.raises(PRMArtifactError, match="different sealed dense state"):
        merge_wave_archives([wave_dirs[0], foreign], tmp_path / "bad_merge")

    # ---- mount -----------------------------------------------------------------------------------------------
    cfg = KimiK31PRMV6Config(
        enabled=True, archive_dir=str(archive), hidden_size=hidden, num_banks=banks, mounted_layers=layers,
        slots_per_bank=16, router_path=art.router_path, sealed_dense_path=art.sealed_dense_path,
        sealed_sha256_path=art.sealed_sha256_path, **geometry)
    for missing in ("router_path", "sealed_dense_path", "archive_dir"):
        refused = KimiK31ForConditionalGeneration(num_layers=model_layers)
        with pytest.raises(PRMArtifactError, match="not set"):
            site_hook.attach_prm_overlay_to_model(refused, KimiK31PRMV6Config(**{**cfg.__dict__, missing: None}), stage1_layer=1)
        assert site_hook.OVERLAY_ATTR not in refused.__dict__

    model = KimiK31ForConditionalGeneration(num_layers=model_layers)
    site_hook.patch_model_class_for_prm_v6(type(model), force_enable=False)
    try:
        overlay = site_hook.attach_prm_overlay_to_model(model, cfg, stage1_layer=1)
        for layer in layers:
            trained = art.pre_attn[f"decoder.layers.{layer}.self_attention.weight"]
            assert torch.equal(model.model.layers[layer].self_attn.weight, trained)

        # ---- prefill: capture what the mounted layers saw, replay it through the training math ---------------
        seen: Dict[str, Dict[int, torch.Tensor]] = {"h": {}, "x": {}, "y": {}, "out": {}}
        hooks = [model.model.layers[1].register_forward_hook(
            lambda _m, _i, out: seen["h"].__setitem__(1, (out[0] + out[1]).detach()))]
        for layer in layers:
            hooks.append(model.model.layers[layer - 2].register_forward_hook(
                lambda _m, _i, out, _l=layer: seen["h"].__setitem__(_l, (out[0] + out[1]).detach())))
            mlp = model.model.layers[layer].mlp
            # registered after the PRM hooks: the pre-hook sees the MLP input, the hook the PRM-patched output
            hooks.append(mlp.register_forward_pre_hook(lambda _m, args, _l=layer: seen["x"].__setitem__(_l, args[0].detach())))
            hooks.append(mlp.register_forward_hook(lambda _m, _i, out, _l=layer: seen["out"].__setitem__(_l, out.detach())))

        T, sys_len = 14, 4
        input_ids = torch.randint(0, 1024, (T,), generator=torch.Generator().manual_seed(11))
        turns = [(4, 8, 9), (9, 12, 14)]
        batch = SimpleNamespace(forward_mode="extend", prm_system_prefix_len=sys_len, prm_turn_boundaries=turns)
        with torch.no_grad():
            model(input_ids, torch.arange(T), batch)
        last = overlay.__dict__["_yeto_last_routing"]
        assert last["delta_layers"] == list(layers)

        expected_banks = torch.zeros(T, 4, dtype=torch.long)
        for start, prompt_end, end in turns:
            expected_banks[start:end] = miles_reference_route(art.router_state, seen["h"][1], None, start, prompt_end)
        mask = torch.arange(T) >= sys_len
        assert torch.equal(last["bank_ids"], expected_banks) and torch.equal(last["active_mask"], mask)

        reference = MilesReferenceFusion()
        prefill_slots = {}
        for layer in layers:
            reader = art.readers[layer]
            ref_ids, ref_w, _, _ = miles_reference_reader(reader, seen["h"][layer], expected_banks, **geometry)
            slot_ids, weights = overlay.pkm_modules[str(layer)](seen["h"][layer], expected_banks)
            assert torch.equal(slot_ids, ref_ids) and torch.equal(weights, ref_w)  # 100% identical slot IDs
            assert int(slot_ids.max()) < banks * 16
            prefill_slots[layer] = slot_ids
            raw_bytes, hit = overlay.prefetch_engine.wait_and_fetch_layer_slots(layer, slot_ids)
            assert bool(hit.all())
            x = seen["x"][layer]
            y_base = torch.tanh(x @ model.model.layers[layer].mlp.weight)
            raw = fused_peer_swiglu_int4(x=x, raw_slot_bytes=raw_bytes, weights=weights, hidden_size=hidden)
            delta = reference(raw, art.centerers[layer]["ema_mean"], reader["gamma"], y_base, mask, layer)
            assert torch.count_nonzero(delta[sys_len:]) > 0 and torch.count_nonzero(delta[:sys_len]) == 0
            assert torch.allclose(seen["out"][layer], y_base + delta, rtol=1e-5, atol=1e-6)

        # ---- decode: one token at a time with the locked banks addresses the same slots ---------------------
        for layer in layers:
            pkm = overlay.pkm_modules[str(layer)]
            for t in range(sys_len, T):
                step_ids, _ = pkm(seen["h"][layer][t : t + 1], expected_banks[t : t + 1])
                assert torch.equal(step_ids, prefill_slots[layer][t : t + 1])
        for hook in hooks:
            hook.remove()

        # ---- OPD sampling: banks come from the loaded fitted router, and every sample proves it ---------------
        def transport(_endpoint, payload, _timeout):
            prm = payload["sampling_params"]["custom_params"]["prm_v6"]
            ids = payload["input_ids"]
            (start, end), = prm["turn_spans"]
            fb = SimpleNamespace(forward_mode="extend", prm_system_prefix_len=prm["system_prefix_len"],
                                 prm_turn_boundaries=[(start, end, end)])
            with torch.no_grad():
                model(torch.tensor(ids), torch.arange(len(ids)), fb)
            routing = site_hook.attest_prm_routing(site_hook.export_last_prm_routing(model))
            out = [1, 2, 3]
            routing["seq_len"] += len(out)
            routing["turn_spans"][-1][1] += len(out)  # the OPD turn continues into its sampled answer
            experts = np.zeros((len(ids) + len(out) - 1) * 2 * 2, dtype="<i4")
            return {"output_ids": out, "meta_info": {KEY_PRM_ROUTING: routing,
                                                      KEY_ROUTED_EXPERTS: base64.b64encode(experts.tobytes()).decode()}}

        opd_cfg = OPDRolloutConfig(
            endpoints=["sglang://group0"], output_dir=str(tmp_path / "opd"), wave_active_banks=tuple(range(banks)),
            n_samples=1, concurrency_per_endpoint=1, num_moe_layers=2, moe_topk=2, resume=False,
            prm_router_path=art.router_path, prm_sealed_dense_path=art.sealed_dense_path,
            prm_sealed_sha256_path=art.sealed_sha256_path, prm_archive_dir=str(archive))
        launch = sglang_prm_server_args(opd_cfg)
        assert launch[launch.index("--prm-router-path") + 1] == cfg.router_path
        assert launch[launch.index("--prm-sealed-dense-path") + 1] == cfg.sealed_dense_path
        prompt = OPDPromptSpec(prompt_id="p0", prompt_token_ids=input_ids.tolist(), system_prefix_len=sys_len)
        summary = OPDRolloutRunner(opd_cfg, transport=transport).run([prompt])
        assert summary["records_total"] == 1 and summary["records_rejected"] == 0
        record = next(iter_opd_replay_jsonl(tmp_path / "opd" / OPD_REPLAY_JSONL))
        opd_banks = miles_reference_route(art.router_state, seen["h"][1], None, sys_len, T).tolist()
        assert record["prm_stage1_bank_ids"][sys_len] == record["prm_stage1_bank_ids"][-1] == opd_banks

        # A sampler that loaded another router (or none) cannot feed this OPD run.
        wrong = dict(opd_cfg.__dict__, prm_router_path=other.router_path, output_dir=str(tmp_path / "opd_wrong"))
        rejected = OPDRolloutRunner(OPDRolloutConfig(**wrong), transport=transport).run([prompt])
        assert rejected["records_total"] == 0 and rejected["reject_reasons"] == {"router_attestation": 1}
    finally:
        site_hook.uninstall_runtime_hooks()
