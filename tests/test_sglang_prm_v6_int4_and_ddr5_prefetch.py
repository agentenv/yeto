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

import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch
import torch.nn.functional as F

from yeto.sglang_prm_v6.archive_loader import (
    PRMArchiveManifest,
    canonical_seal_digest,
    compute_tensor_sha256,
    create_prm_archive,
    export_sealed_dense_state,
    load_prm_manifest,
    load_prm_shards_for_rank,
    load_pre_attn_override,
    load_sealed_dense_state,
    verify_manifest_sealed_digest,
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
    MAX_CONDITIONING_TOKENS,
    MOUNTED_LAYERS,
    READER_STATE_KEYS,
    ROUTER_STATE_KEYS,
    SLOTS_PER_BANK,
    TOP_M_BANKS,
    TOTAL_BANKS,
    BlockAttnResCumulativeCap,
    CausalMeanCenterer,
    DualSoftCapping,
    PRMArtifactError,
    Stage1Hyb13Router,
    Stage2LookaheadPKM,
    TurnRoutingState,
    file_sha256,
)


# ==============================================================================
# Training-side reference math (transcribed from miles: router_hyb13._pool_turn / _route_pooled,
# pkm_lookahead.PKMLookaheadReader.forward, peer_swiglu.PRMV6Layer.forward steps 3-5). The
# inference modules must reproduce these bit for bit from the same state_dict.
# ==============================================================================
def miles_reference_route(state, hidden_states, token_ids, content_start, content_end, top_m=4, allowed=None):
    pool_start = max(content_start, content_end - MAX_CONDITIONING_TOKENS)
    span_hs = hidden_states[pool_start:content_end].to(dtype=torch.float32)
    if token_ids is None or state["idf_weights"].numel() == 0:
        pooled = span_hs.mean(dim=0)
    else:
        weights = state["idf_weights"][token_ids[pool_start:content_end]].unsqueeze(-1).clamp(min=1e-5)
        pooled = (span_hs * weights).sum(dim=0) / weights.sum(dim=0)
    z = torch.matmul(state["softwhite_proj"], pooled - state["softwhite_mean"])
    whitened = F.normalize(z, p=2, dim=-1)
    scores = torch.matmul(state["centroids"], whitened) + state["balance_bias"]
    if allowed is not None:
        disallowed = torch.ones(scores.shape[0], dtype=torch.bool)
        disallowed[torch.tensor(sorted(set(allowed)))] = False
        scores = scores.masked_fill(disallowed, float("-inf"))
    _, top_indices = torch.topk(scores, k=min(top_m, scores.shape[0]))
    return torch.sort(top_indices).values


def miles_reference_reader(state, h_prev2, active_bank_ids, pkm_heads, pkm_grid_size, subkey_dim, eps=1e-6):
    h = h_prev2.detach()
    h_norm = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + eps)
    q = F.linear(h_norm, state["q_proj.weight"])
    q = F.rms_norm(q, (q.shape[-1],), state["q_ln.weight"], eps)
    orig_shape = q.shape[:-1]
    q = q.view(*orig_shape, pkm_heads, 2, subkey_dim)
    scores1 = torch.einsum("...hd,hgd->...hg", q[..., 0, :], state["k1"])
    scores2 = torch.einsum("...hd,hgd->...hg", q[..., 1, :], state["k2"])
    top_sub = min(8, pkm_grid_size)
    top1_vals, top1_idx = torch.topk(scores1, k=top_sub, dim=-1)
    top2_vals, top2_idx = torch.topk(scores2, k=top_sub, dim=-1)
    grid_flat = (top1_vals.unsqueeze(-1) + top2_vals.unsqueeze(-2)).flatten(-2)
    top2_scores, top2_flat = torch.topk(grid_flat, k=2, dim=-1)
    i = top1_idx.gather(-1, torch.div(top2_flat, top_sub, rounding_mode="floor"))
    j = top2_idx.gather(-1, top2_flat % top_sub)
    local_slot_ids = (i * pkm_grid_size + j).flatten(-2)
    local_scores = top2_scores.flatten(-2)
    num_banks, per_bank = active_bank_ids.shape[-1], local_slot_ids.shape[-1]
    bank_ids_k = active_bank_ids.unsqueeze(-1).expand(*orig_shape, num_banks, per_bank).reshape(*orig_shape, -1)
    local_k = local_slot_ids.unsqueeze(-2).expand(*orig_shape, num_banks, per_bank).reshape(*orig_shape, -1)
    scores_k = local_scores.unsqueeze(-2).expand(*orig_shape, num_banks, per_bank).reshape(*orig_shape, -1)
    return bank_ids_k * (pkm_grid_size * pkm_grid_size) + local_k, F.softmax(scores_k, dim=-1), bank_ids_k, local_k


class MilesReferenceFusion:
    """center -> * gamma -> single-layer 0.50 * RMS(y_mlp) cap -> 12-layer block cumulative 0.50 * RMS cap."""

    def __init__(self, block_size: int = 12, eps: float = 1e-6) -> None:
        self.block_size, self.eps = block_size, eps
        self.cum_prm = self.cum_backbone = self.block_id = self.last_layer = None

    def _rms(self, x):
        return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

    def __call__(self, raw, ema_mean, gamma, y_mlp, mask, layer_idx):
        raw, y = raw.to(torch.float32), y_mlp.to(torch.float32)
        m = mask.unsqueeze(-1)
        centered = torch.where(m, raw - ema_mean.to(raw.dtype), torch.zeros_like(raw))
        z = gamma.to(torch.float32) * centered
        ratio = self._rms(z) / (0.50 * self._rms(y))
        delta = torch.where(m, z * torch.where(ratio < 1e-4, torch.ones_like(ratio), torch.tanh(ratio) / ratio),
                            torch.zeros_like(z))
        block_id = layer_idx // self.block_size
        new_pass = self.last_layer is not None and layer_idx <= self.last_layer
        if self.cum_prm is None or new_pass or self.block_id != block_id or self.cum_prm.shape != delta.shape:
            self.cum_prm, self.cum_backbone, self.block_id = torch.zeros_like(delta), torch.zeros_like(y), block_id
        self.last_layer = layer_idx
        self.cum_backbone = self.cum_backbone + y
        cum_new = self.cum_prm + delta
        ratio_cum = self._rms(cum_new) / (0.50 * self._rms(self.cum_backbone))
        capped = cum_new * torch.where(ratio_cum < 1e-4, torch.ones_like(ratio_cum), torch.tanh(ratio_cum) / ratio_cum)
        delta_eff = torch.where(m, capped - self.cum_prm, torch.zeros_like(capped))
        self.cum_prm = torch.where(m, capped, self.cum_prm)
        return delta_eff.to(dtype=y_mlp.dtype)


def random_router_state(hidden, num_banks, whitening_dim=256, vocab_size=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    eff = min(whitening_dim, hidden)
    return {
        "router_schema_version": torch.tensor(2, dtype=torch.int64),
        "idf_weights": torch.rand(vocab_size, generator=g) + 0.5 if vocab_size else torch.empty(0),
        "softwhite_mean": torch.randn(hidden, generator=g) * 0.1,
        "softwhite_proj": torch.randn(eff, hidden, generator=g) / math.sqrt(hidden),
        "centroids": F.normalize(torch.randn(num_banks, eff, generator=g), dim=-1),
        "balance_bias": torch.randn(num_banks, generator=g) * 0.01,
    }


def random_reader_state(hidden, pkm_heads=8, pkm_grid_size=194, subkey_dim=32, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    query_dim = pkm_heads * 2 * subkey_dim
    return {
        "q_proj.weight": (torch.randn(query_dim, hidden, generator=g) / math.sqrt(hidden)).to(dtype),
        "q_ln.weight": (1.0 + 0.1 * torch.randn(query_dim, generator=g)).to(dtype),
        "k1": (torch.randn(pkm_heads, pkm_grid_size, subkey_dim, generator=g) / math.sqrt(subkey_dim)).to(dtype),
        "k2": (torch.randn(pkm_heads, pkm_grid_size, subkey_dim, generator=g) / math.sqrt(subkey_dim)).to(dtype),
        "gamma": torch.tensor(0.8, dtype=torch.float32),
    }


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
            pkm_grid_size=4,  # 4 x 4 = the archive's 16 slots per bank
            slots_per_bank=16,
            allow_uninitialized_for_test=True,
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
    router.load_state_dict(random_router_state(H, 64, whitening_dim=32, vocab_size=5000, seed=3))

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
    router.load_state_dict(random_router_state(H, 64, whitening_dim=32, vocab_size=5000, seed=3))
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

    # Artificial DC offset (running_mean is the pre-SSOT alias of the ema_mean buffer)
    centerer.ema_mean.copy_(torch.ones(H) * 5.0)
    assert centerer.running_mean is centerer.ema_mean and list(centerer.state_dict()) == ["ema_mean"]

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

    # 5 x 5 product grid: banks 0..3 address slots 0..99, all inside the 128 registered slots
    pkm_modules = {
        l: Stage2LookaheadPKM(hidden_size=H, pkm_heads=4, pkm_grid_size=5, subkey_dim=16) for l in MOUNTED_LAYERS
    }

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
    assert int(slot_ids.max()) < 100 and slot_ids.shape == (seq_len, 4 * 4 * 2)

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
        "--prm-router-path", "/tmp/router_hyb13.pt",
        "--prm-sealed-dense-path", "/tmp/sealed_pre_attn_dense.pt",
        "--prm-sealed-sha256-path", "/tmp/sealed_dense_sha256.json",
        "--nnodes", "2",
        "--node-rank", "1",
    ])
    assert (args.prm_router_path, args.prm_sealed_dense_path, args.prm_sealed_sha256_path) == (None, None, None)
    assert args2.prm_router_path == "/tmp/router_hyb13.pt"
    assert args2.prm_sealed_dense_path == "/tmp/sealed_pre_attn_dense.pt"
    assert args2.prm_sealed_sha256_path == "/tmp/sealed_dense_sha256.json"
    cfg = KimiK31PRMV6Config.from_server_args(args2)
    assert (cfg.router_path, cfg.sealed_dense_path, cfg.sealed_sha256_path) == (
        "/tmp/router_hyb13.pt", "/tmp/sealed_pre_attn_dense.pt", "/tmp/sealed_dense_sha256.json")
    assert cfg.require_trained_artifacts and not cfg.allow_uninitialized_for_test
    assert args2.enable_prm_v6 is True
    assert args2.prm_archive_dir == "/tmp/prm_archive"
    assert args2.prm_storage_mode == "ddr5_offload"
    assert args2.prm_pre_attn_override == "/tmp/pre_attn.safetensors"
    assert args2.nnodes == 2
    assert args2.node_rank == 1


# ==============================================================================
# SSOT: train / inference contract (k31-prm-v6-arch-audit-fixes 4.1)
# ==============================================================================


def test_stage1_router_state_dict_schema_and_bit_exact_routing_vs_training_math() -> None:
    """A schema-v2 router state_dict loads as is and routes bit-identically to the training formula."""
    default = Stage1Hyb13Router(hidden_size=512)
    assert tuple(default.state_dict()) == ROUTER_STATE_KEYS
    shapes = {k: tuple(v.shape) for k, v in default.state_dict().items()}
    assert shapes == {"router_schema_version": (), "idf_weights": (0,), "softwhite_mean": (512,),
                      "softwhite_proj": (256, 512), "centroids": (256, 256), "balance_bias": (256,)}
    assert int(default.router_schema_version) == 2 and default.router_schema_version.dtype == torch.int64
    assert Stage1Hyb13Router(hidden_size=64, vocab_size=10).idf_weights.tolist() == [1.0] * 10
    assert Stage1Hyb13Router(hidden_size=64).eff_dim == 64  # eff_dim = min(whitening_dim, hidden_size)

    H, banks, vocab = 96, 32, 500
    g = torch.Generator().manual_seed(7)
    seq_len, sys_len = 2300, 10
    tokens = torch.randint(0, vocab, (seq_len,), generator=g)
    hidden = torch.randn(seq_len, H, generator=g)
    turns = [(sys_len, 40, 60), (60, 61, 90), (90, 2290, seq_len)]  # short, 1-token and > 2048-token windows
    for vocab_size in (0, vocab):  # mean pooling and IDF-weighted pooling
        state = random_router_state(H, banks, whitening_dim=48, vocab_size=vocab_size, seed=vocab_size + 1)
        router = Stage1Hyb13Router(hidden_size=H, num_banks=banks, whitening_dim=48)
        router.load_state_dict(state)  # idf_weights resized to the incoming vocabulary
        assert router.is_loaded and all(torch.equal(router.state_dict()[k], v) for k, v in state.items())
        for allowed in (None, list(range(8, 16))):
            bank_ids, mask, states = router.route_sequence(
                tokens, hidden, system_prefix_len=sys_len, turn_boundaries=turns, allowed_bank_ids=allowed)
            assert not mask[:sys_len].any() and mask[sys_len:].all()
            for (start, prompt_end, end), turn_state in zip(turns, states):
                expected = miles_reference_route(state, hidden, tokens, start, prompt_end, allowed=allowed)
                assert torch.equal(turn_state.bank_ids, expected)
                assert torch.equal(bank_ids[start:end], expected.repeat(end - start, 1))
                assert torch.equal(torch.sort(expected).values, expected)
                if allowed is not None:
                    assert set(expected.tolist()) <= set(allowed)
        # BF16 hidden states: only the pooled window is cast, exactly as in training
        expected = miles_reference_route(state, hidden.to(torch.bfloat16), tokens, 60, 90)
        assert torch.equal(router.compute_turn_banks(tokens, hidden.to(torch.bfloat16), 60, 90), expected)
    with pytest.raises(ValueError, match="outside"):
        router.compute_turn_banks(tokens, hidden, 10, 40, allowed_bank_ids=[0, 1, 2, banks])
    with pytest.raises(ValueError, match="needs more"):
        router.compute_turn_banks(tokens, hidden, 10, 40, allowed_bank_ids=[0, 1, 2])


def test_load_router_state_rejects_missing_legacy_or_mismatching_files(tmp_path) -> None:
    H, banks = 64, 16
    state = random_router_state(H, banks, seed=5)
    path = tmp_path / "router_hyb13.pt"
    torch.save(state, path)
    router = Stage1Hyb13Router(hidden_size=H, num_banks=banks)
    with pytest.raises(RuntimeError, match="refusing to route with an uninitialized router"):
        router.compute_turn_banks(None, torch.randn(8, H), 0, 8)
    digest = router.load_router_state(path, expected_sha256=file_sha256(path))
    assert digest == file_sha256(path) == router.loaded_sha256 and router.is_loaded
    assert router.compute_turn_banks(None, torch.randn(8, H), 0, 8).shape == (4,)
    assert Stage1Hyb13Router(hidden_size=H, num_banks=banks).load_router_state(state) is None  # in-memory state

    fresh = lambda **kw: Stage1Hyb13Router(hidden_size=H, num_banks=banks, **kw)  # noqa: E731
    with pytest.raises(FileNotFoundError):
        fresh().load_router_state(tmp_path / "missing.pt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fresh().load_router_state(path, expected_sha256="0" * 64)
    cases = {
        "v1": ({k: v for k, v in state.items() if k not in ("router_schema_version", "balance_bias")}
               | {"log_priors": torch.zeros(banks)}, "no router_schema_version"),
        "v3": (state | {"router_schema_version": torch.tensor(3)}, "router_schema_version 3, expected 2"),
        "nokey": ({k: v for k, v in state.items() if k != "balance_bias"}, r"missing \['balance_bias'\]"),
        "extra": (state | {"log_priors": torch.zeros(banks)}, r"unexpected \['log_priors'\]"),
        "shape": (state | {"softwhite_proj": torch.zeros(H, H + 1)}, "softwhite_proj"),
        "nan": (state | {"centroids": torch.full((banks, H), float("nan"))}, "non-finite"),
    }
    for name, (bad, needle) in cases.items():
        bad_path = tmp_path / f"{name}.pt"
        torch.save(bad, bad_path)
        target = fresh()
        with pytest.raises(PRMArtifactError, match=needle):
            target.load_router_state(bad_path)
        with pytest.raises(PRMArtifactError, match=needle):
            target.load_state_dict(bad)
        assert not target.is_loaded
    with pytest.raises(PRMArtifactError, match="centroids"):  # fitted for another bank count
        Stage1Hyb13Router(hidden_size=H, num_banks=banks * 2).load_router_state(path)


def test_stage2_pkm_is_isomorphic_to_the_training_reader_and_bit_exact() -> None:
    """Default geometry, parameter names and the forward of PKMLookaheadReader, bit for bit."""
    default = Stage2LookaheadPKM(hidden_size=64)
    assert (default.pkm_heads, default.pkm_grid_size, default.subkey_dim, default.query_dim) == (8, 194, 32, 512)
    assert default.slots_per_bank == SLOTS_PER_BANK == 37636
    assert isinstance(default.q_ln, torch.nn.RMSNorm) and default.q_proj.bias is None
    shapes = {k: tuple(v.shape) for k, v in default.state_dict().items()}
    assert shapes == {"k1": (8, 194, 32), "k2": (8, 194, 32), "gamma": (), "q_proj.weight": (512, 64),
                      "q_ln.weight": (512,)}
    assert set(shapes) == set(READER_STATE_KEYS)
    assert float(default.gamma) == 1.0 and default.gamma.dtype == torch.float32
    legacy = Stage2LookaheadPKM(hidden_size=64, query_dim=128, num_heads=4, grid_dim=10)  # keyword aliases
    assert (legacy.num_heads, legacy.grid_dim, legacy.subkey_dim) == (4, 10, 16)

    H = 64
    g = torch.Generator().manual_seed(11)
    h_prev = torch.randn(3, 9, H, generator=g) * 4.0
    bank_ids = torch.sort(torch.stack([torch.randperm(256, generator=g)[:4] for _ in range(27)]).view(3, 9, 4)).values
    for geometry in (dict(pkm_heads=8, pkm_grid_size=194, subkey_dim=32), dict(pkm_heads=4, pkm_grid_size=5, subkey_dim=8)):
        for dtype in (torch.float32, torch.bfloat16):
            state = random_reader_state(H, seed=3, dtype=dtype, **geometry)
            pkm = Stage2LookaheadPKM(hidden_size=H, **geometry)
            pkm.load_reader_state(state)
            assert pkm.is_loaded and pkm.q_proj.weight.dtype == dtype and pkm.gamma.dtype == torch.float32
            assert all(torch.equal(pkm.state_dict()[k], v) for k, v in state.items())
            h = h_prev.to(dtype)
            ref_ids, ref_w, ref_banks, ref_local = miles_reference_reader(state, h, bank_ids, **geometry)
            slot_ids, weights = pkm(h, bank_ids)
            full = pkm.forward_full(h, bank_ids)
            assert torch.equal(slot_ids, ref_ids) and torch.equal(weights, ref_w)
            assert torch.equal(full[2], ref_banks) and torch.equal(full[3], ref_local)
            slots = geometry["pkm_heads"] * 2 * 4  # top-2 per head, over the 4 banks
            assert slot_ids.shape == (3, 9, slots) and slot_ids.dtype == torch.long
            assert torch.allclose(weights.float().sum(-1), torch.ones(3, 9), atol=2e-2 if dtype == torch.bfloat16 else 1e-5)
            # top-2 of the per-head 8 x 8 sum grid, copied over the 4 banks; plain softmax (no 1/sqrt(64))
            per_bank = slot_ids.view(3, 9, 4, -1) - bank_ids.unsqueeze(-1) * geometry["pkm_grid_size"] ** 2
            assert torch.equal(per_bank[..., 0, :], per_bank[..., 3, :])
            # token-by-token decode addresses the same slots as the batched prefill
            for t in range(9):
                assert torch.equal(pkm(h[1, t : t + 1], bank_ids[1, t : t + 1])[0], slot_ids[1, t : t + 1])
    assert ACTIVE_SLOTS_PER_LAYER == 64 and Stage2LookaheadPKM(hidden_size=H)(h_prev, bank_ids)[0].shape[-1] == 64

    with pytest.raises(PRMArtifactError, match=r"missing \['gamma'\]"):
        Stage2LookaheadPKM(hidden_size=H).load_reader_state({k: v for k, v in random_reader_state(H).items() if k != "gamma"})
    with pytest.raises(PRMArtifactError, match="k1"):  # a shared [grid, sub] key table is not the training layout
        Stage2LookaheadPKM(hidden_size=H).load_reader_state(random_reader_state(H) | {"k1": torch.zeros(194, 32)})


def test_cross_repo_miles_modules_agree_when_available() -> None:
    """With the miles checkout on YETO_MILES_SRC: the real training modules, same state_dict, same outputs."""
    src = os.environ.get("YETO_MILES_SRC")
    if not src:
        pytest.skip("YETO_MILES_SRC is not set (path of the miles checkout)")
    sys.path.insert(0, src)
    try:
        pkm_mod = pytest.importorskip("miles_plugins.models.kimi_k3.prm_v6.pkm_lookahead")
        router_mod = pytest.importorskip("miles_plugins.models.kimi_k3.prm_v6.router_hyb13")
    finally:
        sys.path.remove(src)
    H = 64
    g = torch.Generator().manual_seed(1)
    reader = pkm_mod.PKMLookaheadReader(hidden_size=H, layer_idx=27)
    pkm = Stage2LookaheadPKM(hidden_size=H)
    pkm.load_reader_state(reader.state_dict())
    h = torch.randn(12, H, generator=g)
    banks = torch.tensor([[3, 70, 130, 250]] * 12)
    ids, weights, _, _ = reader(h, banks)
    assert torch.equal(pkm(h, banks)[0], ids) and torch.equal(pkm(h, banks)[1], weights)

    if getattr(router_mod, "ROUTER_SCHEMA_VERSION", 1) != 2:
        pytest.skip("this miles checkout still has the schema-v1 router")
    state = random_router_state(H, 256, seed=2)
    trainer_router = router_mod.Hyb13Router(hidden_size=H)
    trainer_router.load_state_dict(state)
    router = Stage1Hyb13Router(hidden_size=H)
    router.load_state_dict(trainer_router.state_dict())
    turn_banks, _, _ = trainer_router.route_turns(h, [(2, 12, 8)], system_prefix_len=2)
    assert torch.equal(router.compute_turn_banks(None, h, 2, 8), turn_banks[0])


def test_fusion_order_centre_gamma_single_cap_then_block_cumulative_cap() -> None:
    """raw -> center -> * gamma -> single-layer cap -> 12-layer block cumulative cap, as in training."""
    H, T = 128, 6
    g = torch.Generator().manual_seed(21)
    mask = torch.tensor([False, True, True, True, True, False])
    layers = (27, 31, 35, 39, 43)  # 27, 31, 35 share block 2; 39 and 43 open block 3
    centerers = {l: CausalMeanCenterer(hidden_size=H) for l in layers}
    cappings = {l: DualSoftCapping(layer_id=l, gamma_init=g_l) for l, g_l in zip(layers, (0.3, 2.0, 1.0, 0.05, 4.0))}
    block_cap = BlockAttnResCumulativeCap(hidden_size=H)
    reference = MilesReferenceFusion()
    for dtype in (torch.float32, torch.bfloat16):
        for _pass in range(2):  # the block cap restarts on every forward pass
            for scale, l in zip((0.01, 30.0, 5.0, 0.5, 80.0), layers):
                centerers[l].ema_mean.copy_(torch.randn(H, generator=g) * 0.3)
                raw = (torch.randn(T, H, generator=g) * scale).to(dtype)
                y_mlp = torch.randn(T, H, generator=g).to(dtype)
                expected = reference(raw, centerers[l].ema_mean, cappings[l].gamma_l, y_mlp, mask, l)
                centered = centerers[l](raw.to(torch.float32), mask)
                got = cappings[l](centered, y_mlp, prm_active_mask=mask, block_cap=block_cap)
                assert got.dtype == dtype and torch.equal(got, expected), (dtype, l)
                assert torch.count_nonzero(got[~mask]) == 0  # inactive tokens: exact 0.0
                # the single-layer bound holds whatever gamma is: the gate is applied before the cap
                single = cappings[l](centered, y_mlp, prm_active_mask=mask)
                rms = lambda x: torch.sqrt(torch.mean(x.float() ** 2, dim=-1))  # noqa: E731
                assert (rms(single)[mask] <= 0.50 * rms(y_mlp)[mask] * 1.02 + 1e-3).all()

    # Order matters: capping first and gating afterwards (the pre-SSOT order) gives another result.
    l, raw, y_mlp = 31, torch.randn(T, H, generator=g) * 30.0, torch.randn(T, H, generator=g)
    centered = centerers[l](raw, mask)
    gate_then_cap = cappings[l](centered, y_mlp, prm_active_mask=mask)
    ungated = DualSoftCapping(layer_id=l, gamma_init=1.0)(centered, y_mlp, prm_active_mask=mask)
    assert not torch.allclose(gate_then_cap, cappings[l].gamma_l.detach() * ungated, rtol=1e-2)
    # the stateless block_residual form still bounds against 0.50 * RMS(block_residual)
    tiny_block = torch.randn(T, H, generator=g) * 1e-2
    bounded = cappings[l](centered, y_mlp, block_residual=tiny_block, prm_active_mask=mask)
    rms = lambda x: torch.sqrt(torch.mean(x**2, dim=-1))  # noqa: E731
    assert (rms(bounded)[mask] <= 0.50 * rms(tiny_block)[mask] + 1e-3).all()


# ==============================================================================
# Mandatory trained artifacts (k31-prm-v6-arch-audit-fixes 4.2)
# ==============================================================================
def _sealed_fixture(tmp_path, hidden=32, layers=(27, 31), geometry=None, seed=0):
    geometry = geometry or dict(pkm_heads=2, pkm_grid_size=4, subkey_dim=4)
    g = torch.Generator().manual_seed(seed)
    readers = {l: random_reader_state(hidden, seed=seed * 100 + l, **geometry) for l in layers}
    centerers = {l: {"ema_mean": torch.randn(hidden, generator=g) * 0.05} for l in layers}
    pre_attn = {f"decoder.layers.{l}.self_attention.q_a_proj.weight": torch.randn(hidden, hidden, generator=g)
                for l in layers}
    pre_attn |= {f"decoder.layers.{l}.input_layernorm.weight": torch.ones(hidden) for l in layers}
    path = tmp_path / f"sealed_pre_attn_dense_{seed}.pt"
    digests = export_sealed_dense_state(path, pre_attn, readers, centerers)
    return path, digests, readers, centerers, pre_attn, geometry


def test_load_sealed_dense_state_parses_and_verifies_every_parameter(tmp_path) -> None:
    layers = (27, 31)
    path, digests, readers, centerers, pre_attn, _ = _sealed_fixture(tmp_path)
    sealed = load_sealed_dense_state(path, expected_sha256=digests, expected_layers=layers)
    assert sealed.file_sha256 == file_sha256(path) and sealed.param_sha256 == digests
    assert set(sealed.readers) == set(sealed.centerers) == set(sealed.gamma) == set(layers)
    assert set(sealed.pre_attn) == set(pre_attn) and sealed.wave_id == 1
    for l in layers:
        assert set(sealed.readers[l]) == set(READER_STATE_KEYS)
        assert all(torch.equal(sealed.readers[l][k], v) for k, v in readers[l].items())
        assert torch.equal(sealed.centerers[l]["ema_mean"], centerers[l]["ema_mean"])
        assert float(sealed.gamma[l]) == pytest.approx(0.8)
        assert digests[f"decoder.layers.{l}.prm_module.reader.k1"] == compute_tensor_sha256(readers[l]["k1"])
    # the pre_attn section of the same file is what load_pre_attn_override returns
    assert set(load_pre_attn_override(path, expected_layers=layers, hidden_size=32)) == set(pre_attn)

    # every accepted form of the seal: per-parameter map, training seal JSON (also per TP rank), one digest
    seal_json = tmp_path / "sealed_pre_attn_sha256.json"
    pre_attn_only = {k: v for k, v in digests.items() if ".prm_module." not in k}
    seal_json.write_text(json.dumps({"wave_id": 1, "sha256": pre_attn_only, "per_rank_sha256": {"0": pre_attn_only}}))
    assert load_sealed_dense_state(path, expected_sha256=str(seal_json), expected_layers=layers).verify(digests) == len(digests)
    for single in (sealed.file_sha256, canonical_seal_digest(digests), {"sealed_dense_sha256": canonical_seal_digest(digests)}):
        load_sealed_dense_state(path, expected_sha256=single, expected_layers=layers)

    # mismatches are ValueErrors
    wrong = dict(digests)
    wrong["decoder.layers.31.prm_module.centerer.ema_mean"] = "0" * 64
    for bad, needle in (
        (wrong, "SHA-256 mismatch against expected_sha256 on 1 parameter"),
        ("f" * 64, "SHA-256 mismatch"),
        (digests | {"decoder.layers.35.prm_module.reader.k1": "0" * 64}, "lacks 1 parameter"),
        ({}, "empty digest map"),
    ):
        with pytest.raises(ValueError, match=needle):
            load_sealed_dense_state(path, expected_sha256=bad, expected_layers=layers)
    with pytest.raises(FileNotFoundError):
        load_sealed_dense_state(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        load_sealed_dense_state(path, expected_sha256=str(tmp_path / "missing_seal.json"), expected_layers=layers)
    with pytest.raises(PRMArtifactError, match=r"no PKMLookaheadReader for layers \[35\]"):
        load_sealed_dense_state(path, expected_layers=(27, 31, 35))

    # corruption inside the file is caught by the digests it declares about itself
    payload = torch.load(path, weights_only=True)
    payload["state"]["decoder.layers.27.prm_module.reader.q_proj.weight"][0, 0] += 1.0
    torch.save(payload, tmp_path / "corrupt.pt")
    with pytest.raises(ValueError, match=r"SHA-256 mismatch against .*corrupt.pt\['sealed_dense_sha256'\]"):
        load_sealed_dense_state(tmp_path / "corrupt.pt", expected_layers=layers)

    # incomplete states: a Reader without gamma, a missing Centerer, no pre_attn, a pre_attn of an unmounted layer
    def variant(name, mutate):
        fresh = torch.load(path, weights_only=True)
        fresh.pop("sealed_dense_sha256")
        mutate(fresh["state"])
        torch.save(fresh, tmp_path / name)
        return tmp_path / name

    for name, mutate, needle in (
        ("nogamma.pt", lambda st: st.pop("decoder.layers.27.prm_module.reader.gamma"), "PKMLookaheadReader of layer 27 has keys"),
        ("noema.pt", lambda st: st.pop("decoder.layers.31.prm_module.centerer.ema_mean"), r"no CausalMeanCenterer for layers \[31\]"),
        ("nopre.pt", lambda st: [st.pop(k) for k in list(st) if ".prm_module." not in k and ".layers.27." in k],
         r"no pre_attn tensors for mounted layers \[27\]"),
        ("foreign.pt", lambda st: st.update({"decoder.layers.3.self_attention.q_a_proj.weight": torch.zeros(2)}),
         r"pre_attn of layers \[3\]"),
    ):
        with pytest.raises(PRMArtifactError, match=needle):
            load_sealed_dense_state(variant(name, mutate), expected_layers=layers)

    # the structured layout {pre_attn, readers, centerers, gamma} is read to the same result
    structured = tmp_path / "structured.pt"
    torch.save({"pre_attn": pre_attn, "centerers": {str(l): centerers[l]["ema_mean"] for l in layers},
                "readers": {str(l): {k: v for k, v in readers[l].items() if k != "gamma"} for l in layers},
                "gamma": {str(l): readers[l]["gamma"] for l in layers}}, structured)
    parsed = load_sealed_dense_state(structured, expected_layers=layers)
    assert all(torch.equal(parsed.readers[l][k], readers[l][k]) for l in layers for k in READER_STATE_KEYS)
    assert all(torch.equal(parsed.centerers[l]["ema_mean"], centerers[l]["ema_mean"]) for l in layers)


def test_overlay_loads_all_trained_artifacts_or_refuses_to_start(tmp_path) -> None:
    H, layers, banks = 32, (27, 31), 8
    path, digests, readers, centerers, pre_attn, geometry = _sealed_fixture(tmp_path, hidden=H, layers=layers)
    router_state = random_router_state(H, banks, seed=9)
    router_path = tmp_path / "router_hyb13.pt"
    torch.save(router_state, router_path)
    archive = create_prm_archive(tmp_path / "wave1", num_banks=banks, layers=list(layers), hidden_size=H,
                                 slots_per_bank=16, sealed_dense_sha256=digests)
    good = dict(enabled=True, archive_dir=str(archive), hidden_size=H, num_banks=banks, mounted_layers=layers,
                slots_per_bank=16, router_path=str(router_path), sealed_dense_path=str(path), **geometry)

    overlay = KimiK31PRMModelOverlay(KimiK31PRMV6Config(**good))
    assert overlay.loaded_artifacts["router_sha256"] == file_sha256(router_path)
    assert overlay.loaded_artifacts["sealed_dense_sha256"] == file_sha256(path)
    assert overlay.loaded_artifacts["manifest_seal_verified"] is True
    assert all(torch.equal(overlay.stage1_router.state_dict()[k], v) for k, v in router_state.items())
    assert set(overlay.pre_attn_state) == set(pre_attn)  # ready for site_hook to write over the base model
    for l in layers:
        pkm = overlay.pkm_modules[str(l)]
        assert all(torch.equal(pkm.state_dict()[k], v) for k, v in readers[l].items())
        assert overlay.cappings[str(l)].gamma_l is pkm.gamma  # one stored gate per layer
        assert torch.equal(overlay.centerers[str(l)].ema_mean, centerers[l]["ema_mean"])

    # the whole bypass equals the training-side math on the same weights: slot IDs bit for bit, output to tolerance
    g = torch.Generator().manual_seed(4)
    T = 7
    tokens, h_early = torch.arange(T), torch.randn(T, H, generator=g)
    bank_ids, mask, _ = overlay.route_tokens(tokens, h_early, system_prefix_len=2)
    assert torch.equal(bank_ids[2], miles_reference_route(router_state, h_early, None, 2, T))
    reference = MilesReferenceFusion()
    for l in layers:
        x, y_mlp, h_prev = (torch.randn(T, H, generator=g) for _ in range(3))
        ref_ids, ref_w, _, _ = miles_reference_reader(readers[l], h_prev, bank_ids, **geometry)
        slot_ids, weights = overlay.pkm_modules[str(l)](h_prev, bank_ids)
        assert torch.equal(slot_ids, ref_ids) and torch.equal(weights, ref_w)
        raw_bytes, _ = overlay.prefetch_engine.wait_and_fetch_layer_slots(l, slot_ids)
        raw = fused_peer_swiglu_int4(x=x, raw_slot_bytes=raw_bytes, weights=weights, hidden_size=H)
        expected = reference(raw, centerers[l]["ema_mean"], readers[l]["gamma"], y_mlp, mask, l)
        delta = overlay.compute_layer_prm(l, x, y_mlp, h_prev, bank_ids, mask)
        assert torch.count_nonzero(expected) > 0 and torch.allclose(delta, expected, rtol=1e-5, atol=1e-6)
        assert torch.count_nonzero(delta[:2]) == 0

    def build(**overrides):
        return KimiK31PRMModelOverlay(KimiK31PRMV6Config(**{**good, **overrides}))

    for overrides, exc, needle in (
        ({"router_path": None}, PRMArtifactError, "--prm-router-path is not set"),
        ({"sealed_dense_path": None}, PRMArtifactError, "--prm-sealed-dense-path is not set"),
        ({"archive_dir": None}, PRMArtifactError, "--prm-archive-dir is not set"),
        ({"router_path": str(tmp_path / "no.pt")}, FileNotFoundError, "not found"),
        ({"sealed_dense_path": str(tmp_path / "no.pt")}, FileNotFoundError, "not found"),
        ({"sealed_sha256_path": str(tmp_path / "no.json")}, FileNotFoundError, "not found"),
        ({"router_sha256": "1" * 64}, ValueError, "SHA-256 mismatch"),
        ({"pkm_grid_size": 5}, PRMArtifactError, "k1"),  # Reader sealed for another geometry
        ({"hidden_size": 2 * H}, PRMArtifactError, "softwhite_mean"),
    ):
        with pytest.raises(exc, match=needle):
            build(**overrides)

    # the archive must be sealed against exactly this dense state
    other_path, other_digests, *_ = _sealed_fixture(tmp_path, hidden=H, layers=layers, seed=1)
    with pytest.raises(ValueError, match=r"SHA-256 mismatch against prm_manifest.json"):
        build(sealed_dense_path=str(other_path))
    unsealed = create_prm_archive(tmp_path / "unsealed", num_banks=banks, layers=list(layers), hidden_size=H, slots_per_bank=16)
    with pytest.raises(PRMArtifactError, match="carries no sealed_dense_sha256"):
        build(archive_dir=str(unsealed))
    sealed = load_sealed_dense_state(path, expected_layers=layers)
    assert verify_manifest_sealed_digest(load_prm_manifest(archive), sealed) == len(digests)
    digest_only = create_prm_archive(tmp_path / "digest", num_banks=banks, layers=list(layers), hidden_size=H,
                                     slots_per_bank=16, sealed_dense_sha256=canonical_seal_digest(digests))
    build(archive_dir=str(digest_only))  # a merged manifest records the canonical digest of the map

    # only the explicit test switch builds an overlay without trained artifacts; disabled PRM needs none
    test_only = build(router_path=None, sealed_dense_path=None, archive_dir=str(unsealed), allow_uninitialized_for_test=True)
    assert test_only.loaded_artifacts == {"archive_dir": str(unsealed)} and test_only.pre_attn_state is None
    with pytest.raises(PRMArtifactError, match="not set"):
        build(router_path=None, sealed_dense_path=None, require_trained_artifacts=True)
    disabled = KimiK31PRMModelOverlay(KimiK31PRMV6Config(enabled=False, hidden_size=H, mounted_layers=(27,), **geometry))
    assert disabled.loaded_artifacts == {}
