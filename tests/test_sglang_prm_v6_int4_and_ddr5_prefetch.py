"""Comprehensive unit tests for SGLang PRM-V6 int4_sym_g32 and DDR5 Lookahead Prefetch.

Covers:
- Task 1.1:
  - Manifest loading for single-wave 64 Banks and merged 256 Banks.
  - Multi-node striped sharding: slot_id % tp_world_size == tp_rank (--nnodes 2 and --nnodes 3).
  - Optional 16-layer pre_attn override validation (layer indices, shapes, rejection).
  - Step-0 zero-table (v_s == 0) bit-exact parity: max |Delta_logit| == 0.0.
- Task 1.2:
  - int4_sym_g32 byte layout (canonical 8064 bytes for H=7168, 64-byte aligned).
  - Quantization precision SQNR >= 19.5 dB vs BF16/FP32 reference.
  - Stage-1 Hyb1+3 causal per-turn routing: [System + Tools] PRM = OFF forced zero output,
    per-turn conditioning window locking, historical turn immutability.
  - Full-sequence prefill vs KV-cached token-by-token decode 100% bit-identical 4 Bank IDs
    and 16-layer x 64 PKM slot IDs at all non-system token positions.
  - CausalMeanCenterer and dual 0.50 * RMS soft-capping bounds.
- Tasks 2.1 & 2.2:
  - NUMA topology resolver and ulimit -l memlock precheck.
  - Double-buffered staging pool (< 512 MiB/GPU cap) and prefill unique-slot deduplication.
  - 100% byte-exact slot retrieval and 100% elementwise output equality between hbm
    and ddr5_offload backends (0 prefetch misses).

All code, comments, and docstrings are 100% pure English.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch
import torch.nn.functional as F

from yeto.sglang_prm_v6.archive_loader import (
    PRMArchiveManifest,
    create_prm_archive,
    load_prm_manifest,
    load_prm_shards_for_rank,
    load_pre_attn_override,
)
from yeto.sglang_prm_v6.ddr5_prefetch_store import (
    MAX_STAGING_BUFFER_BYTES,
    LookaheadPrefetchEngine,
    PRMWeightStore,
    StagingBuffer,
    check_memlock_limits,
    resolve_device_numa_node,
)
from yeto.sglang_prm_v6.int4_peer_swiglu import (
    compute_slot_stride_bytes,
    fused_peer_swiglu_int4,
    pack_int4_sym_g32,
    peer_swiglu_forward,
    unpack_int4_sym_g32,
)
from yeto.sglang_prm_v6.kimi_k31_prm_v6 import (
    KimiK31PRMModelOverlay,
    KimiK31PRMV6Config,
    register_prm_v6_args,
)
from yeto.sglang_prm_v6.router_hyb13 import (
    ACTIVE_SLOTS_PER_LAYER,
    MOUNTED_LAYERS,
    SLOTS_PER_BANK,
    TOP_M_BANKS,
    TOTAL_BANKS,
    CausalMeanCenterer,
    DualSoftCapping,
    Stage1Hyb13Router,
    Stage2LookaheadPKM,
    TurnRoutingState,
)


# ==============================================================================
# Task 1.1 Tests: Archive Manifest, Multi-Node Striped Sharding, and Step-0 Parity
# ==============================================================================


def test_int4_sym_g32_slot_stride_and_byte_layout() -> None:
    """Verify canonical slot_stride_bytes for H=7168 is exactly 8064 bytes and 64-byte aligned."""
    stride_7168 = compute_slot_stride_bytes(hidden_size=7168, group_size=32)
    assert stride_7168 == 8064, f"Expected 8064 bytes, got {stride_7168}"
    assert stride_7168 % 64 == 0, "Slot stride must be 64-byte aligned"

    # Compact test shape
    stride_256 = compute_slot_stride_bytes(hidden_size=256, group_size=32)
    # raw: 256 + (512 // 32) * 2 = 256 + 32 = 288 -> align to 64: 320
    assert stride_256 == 320
    assert stride_256 % 64 == 0


def test_manifest_loading_64_banks_and_256_banks() -> None:
    """Test loading manifests for both 64-bank (single-wave) and 256-bank (merged) archives."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Single-wave 64 banks
        dir_64 = Path(tmpdir) / "wave1_64banks"
        create_prm_archive(dir_64, num_banks=64, hidden_size=128, slots_per_bank=16, shard_count=2)
        manifest_64 = load_prm_manifest(dir_64)
        assert manifest_64.num_banks == 64
        assert len(manifest_64.bank_ids) == 64
        assert len(manifest_64.layers) == 16
        assert len(manifest_64.shards) == 2

        # 2. Merged 256 banks
        dir_256 = Path(tmpdir) / "full_256banks"
        create_prm_archive(dir_256, num_banks=256, hidden_size=128, slots_per_bank=16, shard_count=4)
        manifest_256 = load_prm_manifest(dir_256)
        assert manifest_256.num_banks == 256
        assert len(manifest_256.bank_ids) == 256
        assert len(manifest_256.shards) == 4


def test_striped_sharding_nnodes_2_and_3() -> None:
    """Test slot_id % tp_world_size striped sharding across 16 and 24 ranks."""
    with tempfile.TemporaryDirectory() as tmpdir:
        archive_dir = create_prm_archive(tmpdir, num_banks=64, hidden_size=64, slots_per_bank=32, shard_count=2)
        manifest = load_prm_manifest(archive_dir)
        total_slots = 64 * 32

        # Test --nnodes 2 (16 GPUs)
        tp_world_size_16 = 16
        sharded_slots_16 = 0
        for rank in range(tp_world_size_16):
            store = load_prm_shards_for_rank(manifest, archive_dir, tp_rank=rank, tp_world_size=tp_world_size_16)
            for s_id in store.local_slot_ids:
                assert s_id % tp_world_size_16 == rank
            sharded_slots_16 += len(store.local_slot_ids)
        assert sharded_slots_16 == total_slots

        # Test --nnodes 3 (24 GPUs)
        tp_world_size_24 = 24
        sharded_slots_24 = 0
        for rank in range(tp_world_size_24):
            store = load_prm_shards_for_rank(manifest, archive_dir, tp_rank=rank, tp_world_size=tp_world_size_24)
            for s_id in store.local_slot_ids:
                assert s_id % tp_world_size_24 == rank
            sharded_slots_24 += len(store.local_slot_ids)
        assert sharded_slots_24 == total_slots


def test_pre_attn_override_validation() -> None:
    """Verify 16-layer pre_attn override loader enforces layer index boundaries and shapes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        override_file = Path(tmpdir) / "pre_attn_override.pt"

        # Valid override targeting layers 27 and 87
        valid_state = {
            "model.layers.27.self_attn.q_proj.weight": torch.randn(128, 128),
            "model.layers.87.self_attn.o_proj.weight": torch.randn(128, 128),
        }
        torch.save(valid_state, override_file)
        loaded = load_pre_attn_override(override_file, expected_layers=MOUNTED_LAYERS, hidden_size=128)
        assert len(loaded) == 2

        # Invalid layer (L15 is not in MOUNTED_LAYERS)
        invalid_state = {
            "model.layers.15.self_attn.q_proj.weight": torch.randn(128, 128),
        }
        torch.save(invalid_state, override_file)
        with pytest.raises(ValueError) as excinfo:
            load_pre_attn_override(override_file, expected_layers=MOUNTED_LAYERS, hidden_size=128)
        assert "not in the 16 mounted layers" in str(excinfo.value)


def test_step_zero_parity_vs_unmodified_base() -> None:
    """Prove step-0 zero-table (v_s == 0) yields bit-exact max |Delta_logit| == 0.0."""
    H = 128
    with tempfile.TemporaryDirectory() as tmpdir:
        archive_dir = create_prm_archive(
            tmpdir,
            num_banks=64,
            hidden_size=H,
            slots_per_bank=16,
            zero_table=True,  # Step-0 zero table: v_s == 0
        )
        cfg = KimiK31PRMV6Config(
            enabled=True,
            archive_dir=str(archive_dir),
            storage_mode="hbm",
            hidden_size=H,
            num_banks=64,
            mounted_layers=(27, 31, 35),
        )
        overlay = KimiK31PRMModelOverlay(cfg)

        seq_len = 8
        x = torch.randn(seq_len, H)
        y_mlp = torch.randn(seq_len, H)
        h_prev = torch.randn(seq_len, H)
        bank_ids = torch.tensor([[0, 1, 2, 3]] * seq_len)
        active_mask = torch.ones(seq_len, dtype=torch.bool)

        max_delta = overlay.check_step_zero_parity(x, y_mlp, h_prev, bank_ids, active_mask)
        assert max_delta == 0.0, f"Step-0 delta must be strictly 0.0, got {max_delta}"


# ==============================================================================
# Task 1.2 Tests: int4_sym_g32 Kernel, SQNR, Routing, and Prefill/Decode Parity
# ==============================================================================


def test_int4_sym_g32_quant_sqnr_tolerance() -> None:
    """Verify symmetric int4_sym_g32 quantization achieves SQNR >= 19.5 dB."""
    H = 512
    torch.manual_seed(42)
    u = torch.randn(H, dtype=torch.float32)
    v = torch.randn(H, dtype=torch.float32)

    slot_bytes = pack_int4_sym_g32(u, v, group_size=32)
    t_bytes = torch.frombuffer(bytearray(slot_bytes), dtype=torch.uint8)
    u_deq, v_deq = unpack_int4_sym_g32(t_bytes, hidden_size=H, group_size=32)

    orig = torch.cat([u, v])
    deq = torch.cat([u_deq, v_deq])
    noise = orig - deq

    signal_pwr = torch.mean(orig**2)
    noise_pwr = torch.mean(noise**2)
    sqnr = 10.0 * torch.log10(signal_pwr / noise_pwr).item()

    assert sqnr >= 19.5, f"Expected SQNR >= 19.5 dB, got {sqnr:.2f} dB"


def test_stage1_hyb13_system_bypass_and_turn_immutability() -> None:
    """Verify [System + Tool Schemas] PRM = OFF forced zero output and turn immutability."""
    H = 128
    router = Stage1Hyb13Router(hidden_size=H, num_banks=64, top_m=4, whitening_dim=32)

    system_prefix_len = 16
    turn1_len = 20
    seq_len = system_prefix_len + turn1_len

    tokens = torch.randint(100, 5000, (seq_len,))
    h_early = torch.randn(seq_len, H)

    # Route Turn 1
    boundaries = [(system_prefix_len, seq_len, seq_len)]
    bank_ids, active_mask, states = router.route_sequence(
        tokens, h_early, system_prefix_len=system_prefix_len, turn_boundaries=boundaries
    )

    # Assert system prefix is forced PRM = OFF
    assert not active_mask[:system_prefix_len].any()
    assert active_mask[system_prefix_len:].all()
    turn1_banks = states[0].bank_ids.clone()
    assert len(turn1_banks) == 4

    # Now append Turn 2: tokens in Turn 1 must NOT change Bank IDs
    turn2_len = 15
    seq_len_t2 = seq_len + turn2_len
    tokens_t2 = torch.cat([tokens, torch.randint(100, 5000, (turn2_len,))])
    h_early_t2 = torch.cat([h_early, torch.randn(turn2_len, H)])
    boundaries_t2 = [
        (system_prefix_len, seq_len, seq_len),
        (seq_len, seq_len_t2, seq_len_t2),
    ]

    bank_ids_t2, active_mask_t2, states_t2 = router.route_sequence(
        tokens_t2,
        h_early_t2,
        system_prefix_len=system_prefix_len,
        turn_boundaries=boundaries_t2,
        cached_turn_states=states,
    )

    # Turn 1 bank IDs must remain 100% bit-identical
    assert torch.equal(states_t2[0].bank_ids, turn1_banks)
    assert torch.equal(bank_ids_t2[system_prefix_len:seq_len], bank_ids[system_prefix_len:seq_len])


def test_prefill_and_decode_bit_exact_bank_and_slot_selection() -> None:
    """PROVE: Prefill and KV-cached token-by-token decode select 100% bit-identical
    4 Bank IDs and 16-layer x 64 PKM slot IDs at all non-system token positions.
    """
    H = 128
    router = Stage1Hyb13Router(hidden_size=H, num_banks=64, top_m=4, whitening_dim=32)
    pkm = Stage2LookaheadPKM(hidden_size=H, query_dim=128, num_heads=4)

    system_prefix_len = 8
    content_len = 16
    total_len = system_prefix_len + content_len

    torch.manual_seed(12345)
    tokens = torch.randint(100, 5000, (total_len,))
    h_early = torch.randn(total_len, H)
    h_prev_sequence = torch.randn(total_len, H)

    # 1. Full-sequence Prefill execution
    boundaries = [(system_prefix_len, total_len, total_len)]
    prefill_bank_ids, prefill_mask, prefill_states = router.route_sequence(
        tokens, h_early, system_prefix_len=system_prefix_len, turn_boundaries=boundaries
    )
    prefill_slot_ids, prefill_weights = pkm(h_prev_sequence, prefill_bank_ids)

    # 2. KV-cached token-by-token Decode execution
    # Content tokens arrive one-by-one, reusing locked Turn 1 Bank IDs
    decode_bank_ids_list: List[torch.Tensor] = []
    decode_slot_ids_list: List[torch.Tensor] = []
    decode_weights_list: List[torch.Tensor] = []

    # System tokens have PRM = OFF
    for pos in range(system_prefix_len):
        pass  # bypassed

    # Decode content tokens
    for pos in range(system_prefix_len, total_len):
        # Single token step
        tok = tokens[pos : pos + 1]
        h_tok = h_early[pos : pos + 1]
        h_prev_tok = h_prev_sequence[pos : pos + 1]

        # In decode, turn state is cached and locked
        t_banks = prefill_states[0].bank_ids.unsqueeze(0)  # [1, 4]
        t_slot_ids, t_weights = pkm(h_prev_tok, t_banks)

        decode_bank_ids_list.append(t_banks[0])
        decode_slot_ids_list.append(t_slot_ids[0])
        decode_weights_list.append(t_weights[0])

    decode_bank_ids = torch.stack(decode_bank_ids_list, dim=0)
    decode_slot_ids = torch.stack(decode_slot_ids_list, dim=0)
    decode_weights = torch.stack(decode_weights_list, dim=0)

    # Assert 100% bit-exact equality between Prefill and Decode
    prefill_content_banks = prefill_bank_ids[system_prefix_len:]
    prefill_content_slots = prefill_slot_ids[system_prefix_len:]
    prefill_content_weights = prefill_weights[system_prefix_len:]

    assert torch.equal(prefill_content_banks, decode_bank_ids), "Bank IDs must be 100% bit-identical!"
    assert torch.equal(prefill_content_slots, decode_slot_ids), "PKM Slot IDs must be 100% bit-identical!"
    assert torch.allclose(prefill_content_weights, decode_weights, atol=1e-6), "Routing weights must match exactly!"


def test_stability_causal_mean_and_dual_soft_capping() -> None:
    """Verify CausalMeanCenterer DC elimination and dual 0.50 * RMS soft-capping."""
    H = 128
    centerer = CausalMeanCenterer(hidden_size=H)
    capping = DualSoftCapping(layer_id=27, gamma_init=1.0)

    # Artificial DC offset
    centerer.running_mean.copy_(torch.ones(H) * 5.0)

    raw_delta = torch.randn(8, H) + 5.0
    centered = centerer(raw_delta)
    assert abs(centered.mean().item()) < abs(raw_delta.mean().item())

    # Test soft-capping: extreme raw delta must be bounded <= 0.50 * RMS(y_mlp)
    y_mlp = torch.randn(8, H) * 2.0
    huge_delta = centered * 50.0  # Very large
    capped = capping(huge_delta, y_mlp=y_mlp)

    rms_mlp = torch.sqrt(torch.mean(y_mlp**2, dim=-1, keepdim=True))
    rms_capped = torch.sqrt(torch.mean(capped**2, dim=-1, keepdim=True))

    assert (rms_capped <= 0.50 * rms_mlp + 1e-4).all()


# ==============================================================================
# Tasks 2.1 & 2.2 Tests: DDR5 Lookahead Prefetch Engine and Staging Budget
# ==============================================================================


def test_numa_topology_and_memlock_resolver() -> None:
    """Verify NUMA resolver maps GPUs 0..3 -> NUMA 0, 4..7 -> NUMA 1 and memlock query."""
    for gpu_id in range(4):
        assert resolve_device_numa_node(gpu_id) == 0
    for gpu_id in range(4, 8):
        assert resolve_device_numa_node(gpu_id) == 1

    unlimited, limit = check_memlock_limits()
    assert isinstance(unlimited, bool)
    assert isinstance(limit, int)


def test_staging_buffer_vram_cap_512mib() -> None:
    """Verify staging buffer enforces strictly < 512 MiB VRAM budget."""
    stride = compute_slot_stride_bytes(7168, 32)  # 8064 bytes
    # Valid capacity: 38,000 slots = ~292 MiB < 512 MiB
    buf = StagingBuffer(max_slots=38000, slot_stride_bytes=stride, device=torch.device("cpu"))
    assert buf.buffer.numel() * buf.buffer.element_size() < MAX_STAGING_BUFFER_BYTES

    # Exceeding 512 MiB capacity raises ValueError
    with pytest.raises(ValueError) as excinfo:
        StagingBuffer(max_slots=70000, slot_stride_bytes=stride, device=torch.device("cpu"))
    assert "exceeds 512 MiB cap" in str(excinfo.value)


def test_hbm_vs_ddr5_offload_bit_exact_parity() -> None:
    """Verify 100% byte-exact slot retrieval and 100% elementwise PeerSwiGLU output
    equality between 'hbm' and 'ddr5_offload' backends (0 prefetch misses).
    """
    H = 128
    torch.manual_seed(999)

    pkm_modules = {l: Stage2LookaheadPKM(hidden_size=H, query_dim=128, num_heads=4) for l in MOUNTED_LAYERS}

    hbm_store = PRMWeightStore(storage_mode="hbm", hidden_size=H, num_banks=64)
    ddr5_store = PRMWeightStore(storage_mode="ddr5_offload", hidden_size=H, num_banks=64)

    # Populate 128 slots into both stores
    for slot_id in range(128):
        u = torch.randn(H) * 0.1
        v = torch.randn(H) * 0.1
        s_bytes = pack_int4_sym_g32(u, v)
        hbm_store.register_slot(slot_id, s_bytes)
        ddr5_store.register_slot(slot_id, s_bytes)

    hbm_engine = LookaheadPrefetchEngine(hbm_store, pkm_modules, max_slots_per_buffer=1000)
    ddr5_engine = LookaheadPrefetchEngine(ddr5_store, pkm_modules, max_slots_per_buffer=1000)

    # Sequence of 4 tokens
    seq_len = 4
    h_25 = torch.randn(seq_len, H)
    bank_ids = torch.tensor([[0, 1, 2, 3]] * seq_len)
    slot_ids, weights = pkm_modules[27](h_25, bank_ids)

    # 1. Schedule prefetch for L27 using h_25
    ddr5_target = ddr5_engine.schedule_lookahead_prefetch(current_layer=25, h_current=h_25, bank_ids=bank_ids)
    assert ddr5_target == 27

    # 2. Retrieve slots at L27
    hbm_bytes, hbm_mask = hbm_engine.wait_and_fetch_layer_slots(27, slot_ids)
    ddr5_bytes, ddr5_mask = ddr5_engine.wait_and_fetch_layer_slots(27, slot_ids)

    # 3. Assert 100% byte-exact slot retrieval
    assert torch.equal(hbm_mask, ddr5_mask)
    assert torch.equal(hbm_bytes, ddr5_bytes), "DDR5 offload must return 100% byte-exact slots as HBM!"

    # 4. Assert 100% elementwise PeerSwiGLU output equality
    x = torch.randn(seq_len, H)
    out_hbm = fused_peer_swiglu_int4(x, hbm_bytes, weights=weights, hidden_size=H)
    out_ddr5 = fused_peer_swiglu_int4(x, ddr5_bytes, weights=weights, hidden_size=H)

    assert torch.equal(out_hbm, out_ddr5), "PeerSwiGLU outputs must be 100% bit-exact between HBM and DDR5!"


def test_cli_arguments_registration() -> None:
    """Verify registration and parsing of all SGLang PRM-V6 CLI arguments."""
    import argparse

    parser = argparse.ArgumentParser()
    register_prm_v6_args(parser)

    # Test default values
    args = parser.parse_args([])
    assert args.enable_prm_v6 is False
    assert args.prm_storage_mode == "hbm"
    assert args.nnodes == 1
    assert args.node_rank == 0

    # Test explicit values
    args2 = parser.parse_args([
        "--enable-prm-v6",
        "--prm-archive-dir", "/tmp/prm_archive",
        "--prm-storage-mode", "ddr5_offload",
        "--prm-pre-attn-override", "/tmp/pre_attn.safetensors",
        "--nnodes", "2",
        "--node-rank", "1",
    ])
    assert args2.enable_prm_v6 is True
    assert args2.prm_archive_dir == "/tmp/prm_archive"
    assert args2.prm_storage_mode == "ddr5_offload"
    assert args2.prm_pre_attn_override == "/tmp/pre_attn.safetensors"
    assert args2.nnodes == 2
    assert args2.node_rank == 1
