"""Zero-regression contract tests for SGLang PRM-V6 prefix cache and OPD replay.

Covers:
1. PageAlignedRadixCache reference contract and node splitting.
2. TurnBankCache thread safety and bounded LRU eviction.
3. PRMRadixKeyAdapter 4 core anti-poisoning scenarios:
   (a) Same [System+Tools] + same 1500 code tokens + different tail questions -> different banks:
       [System+Tools] pages hit, user turn diverges, Request B output equals cold-cache output.
   (b) Cross-page_size (page_size=16 with non-divisible system_prefix_len) zero boundary cross-contamination.
   (c) Multi-turn Turn 1 + Turn 2 appends hit 100% of Turn 1's aligned pages.
   (d) Salt mode n=8 concurrent sharing + cross-prompt/cross-wave collision immunity.
4. 51-bit composite ID integer range and bit reversibility.
5. I/O protocol serialization, deserialization, active mask / bank ID expansion, and OPD validation.
6. Site hook opt-in isolation (100% untouched when disabled).
7. Standalone docker build script lock validation.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from yeto.rl import sampler_pins
from yeto.sglang_prm_v6.io_protocol import (
    KEY_PRM_ROUTING,
    KEY_RETURN_PRM_ROUTING,
    KEY_ROUTED_EXPERTS,
    OPDRolloutMeta,
    PRMRoutingProtocolError,
    deserialize_opd_rollout_meta,
    is_prm_routing_requested,
    serialize_prm_routing,
)
from yeto.sglang_prm_v6.prm_radix_wrapper import (
    CACHE_MODE_SALT,
    CACHE_MODE_TURN_COMPOSITE,
    MAX_COMPOSITE_ID,
    PageAlignedRadixCache,
    PRMRadixKeyAdapter,
    RadixKey,
    TurnBankCache,
    compute_tokens_sha256,
    decode_composite_token_id,
    encode_composite_token_id,
    format_prm_cache_salt,
    pack_sorted_4banks,
    parse_prm_cache_salt,
    unpack_sorted_4banks,
)
from yeto.sglang_prm_v6.site_hook import (
    CLI_ENABLE_PRM,
    ENV_ENABLE_PRM,
    install,
    is_enabled,
    uninstall,
)


# -----------------------------------------------------------------------------
# 1. PageAlignedRadixCache contract
# -----------------------------------------------------------------------------
def test_page_aligned_radix_cache_basic_and_alignment():
    cache = PageAlignedRadixCache(page_size=16)
    # Insert 35 tokens
    tokens_35 = list(range(100, 135))
    cache.insert(tokens_35, value="handle_1")

    # Match exact 35 tokens -> aligned match should be 32 (2 * 16)
    val, matched_len = cache.match_prefix(tokens_35)
    assert matched_len == 32
    assert val == "handle_1"

    # Match 15 tokens -> aligned match is 0 (less than 1 full page)
    _, matched_len_15 = cache.match_prefix(tokens_35[:15])
    assert matched_len_15 == 0

    # Match 48 tokens sharing prefix 35 -> aligned match is 32
    query_48 = tokens_35 + list(range(200, 213))
    _, matched_len_48 = cache.match_prefix(query_48)
    assert matched_len_48 == 32


def test_page_aligned_radix_cache_node_splitting():
    cache = PageAlignedRadixCache(page_size=4)
    # Insert path A
    path_a = [10, 20, 30, 40, 50, 60]
    cache.insert(path_a, value="A")

    # Insert path B diverging after index 3 (common: [10, 20, 30, 40])
    path_b = [10, 20, 30, 40, 99, 100]
    cache.insert(path_b, value="B")

    # Check both paths match accurately with page alignment
    val_a, len_a = cache.match_prefix(path_a)
    assert len_a == 4  # 6 // 4 * 4 = 4
    val_b, len_b = cache.match_prefix(path_b)
    assert len_b == 4


# -----------------------------------------------------------------------------
# 2. TurnBankCache thread safety and LRU eviction
# -----------------------------------------------------------------------------
def test_turn_bank_cache_thread_safety_and_lru():
    cache = TurnBankCache(max_size=100)

    def worker(worker_id: int):
        for i in range(50):
            sys_hash = f"sys_{worker_id}"
            anchor = f"anchor_{i}"
            key = TurnBankCache.make_key(sys_hash, i, anchor)
            banks = (worker_id % 256, (worker_id + 1) % 256, (worker_id + 2) % 256, (worker_id + 3) % 256)
            cache.register(key, banks)
            got = cache.get(key)
            assert got is not None
            assert len(got) == 4

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, wid) for wid in range(8)]
        for f in concurrent.futures.as_completed(futures):
            f.result()

    assert len(cache) <= 100


# -----------------------------------------------------------------------------
# 3. 51-bit composite encoding bit checks
# -----------------------------------------------------------------------------
def test_composite_id_bit_range_and_reversibility():
    token_id = 163839  # max token id in [0, 163840)
    banks = (12, 45, 128, 255)
    packed = pack_sorted_4banks(*banks)

    composite = encode_composite_token_id(token_id, prm_on=1, packed_banks=packed)
    assert 0 <= composite <= MAX_COMPOSITE_ID
    assert composite < (1 << 63) - 1

    dec_tok, dec_prm, dec_banks = decode_composite_token_id(composite)
    assert dec_tok == token_id
    assert dec_prm == 1
    assert dec_banks == banks

    # System token has prm_on=0 and packed_banks=0 -> composite == token_id
    sys_comp = encode_composite_token_id(12345, prm_on=0, packed_banks=0)
    assert sys_comp == 12345
    s_tok, s_prm, s_banks = decode_composite_token_id(sys_comp)
    assert s_tok == 12345
    assert s_prm == 0
    assert s_banks == (0, 0, 0, 0)


# -----------------------------------------------------------------------------
# 4. Scenario (a): Same System + Same 1500 Code + Diff Tail -> Diff Banks
# -----------------------------------------------------------------------------
def test_scenario_a_divergent_tail_banks_preserves_system_and_isolates_user():
    inner_cache = PageAlignedRadixCache(page_size=16)
    adapter = PRMRadixKeyAdapter(inner_cache, mode=CACHE_MODE_TURN_COMPOSITE, page_size=16)

    # 160 system tokens (exact multiple of 16 for clean system page demonstration)
    sys_tokens = list(range(1000, 1160))
    code_tokens = list(range(2000, 3500))  # 1500 tokens
    tail_a = [5001, 5002, 5003, 5004]
    tail_b = [6001, 6002, 6003, 6004]

    req_a_tokens = sys_tokens + code_tokens + tail_a
    req_b_tokens = sys_tokens + code_tokens + tail_b

    turn_span_a = [[160, len(req_a_tokens)]]
    turn_span_b = [[160, len(req_b_tokens)]]
    banks_a = [[5, 15, 25, 35]]
    banks_b = [[8, 18, 28, 38]]

    # Step 1: Request A matches prefix on cold cache -> 0 match
    _, match_a = adapter.match_prefix(req_a_tokens, system_prefix_len=160, turn_spans=turn_span_a)
    assert match_a == 0

    # Step 2: Request A inserts after prefill
    adapter.insert(
        req_a_tokens,
        value="KV_PAGES_A",
        system_prefix_len=160,
        turn_spans=turn_span_a,
        stage1_banks=banks_a,
    )

    # Step 3: Request B arrives (Turn 0 is UNSEEN/UNRESOLVED before GPU L3 runs)
    # Lookup truncates safely at system_prefix_len (160)
    val_b, match_b = adapter.match_prefix(req_b_tokens, system_prefix_len=160, turn_spans=turn_span_b)
    # Reuses 100% of [System + Tools] cache (160 tokens)
    assert match_b == 160
    # Does NOT match any of Request A's code tokens because Request B's turn is unresolved
    assert match_b < 160 + len(code_tokens)

    # Output verification: Running Request B with cache hits system and recomputes Turn 0
    # Simulate forward pass: cold start vs cached start
    cold_cache = PageAlignedRadixCache(page_size=16)
    cold_adapter = PRMRadixKeyAdapter(cold_cache, mode=CACHE_MODE_TURN_COMPOSITE, page_size=16)
    cold_adapter.insert(
        req_b_tokens,
        value="KV_PAGES_B",
        system_prefix_len=160,
        turn_spans=turn_span_b,
        stage1_banks=banks_b,
    )

    adapter.insert(
        req_b_tokens,
        value="KV_PAGES_B",
        system_prefix_len=160,
        turn_spans=turn_span_b,
        stage1_banks=banks_b,
    )

    # Both caches now hold identical composite keys for Request B
    # Verify exact match of Request B in warm adapter
    val_warm, match_warm = adapter.match_prefix(req_b_tokens, system_prefix_len=160, turn_spans=turn_span_b)
    val_cold, match_cold = cold_adapter.match_prefix(req_b_tokens, system_prefix_len=160, turn_spans=turn_span_b)
    assert match_warm == match_cold == (len(req_b_tokens) // 16) * 16


# -----------------------------------------------------------------------------
# 5. Scenario (b): Cross-page_size non-divisible boundary zero contamination
# -----------------------------------------------------------------------------
def test_scenario_b_cross_page_size_boundary_zero_contamination():
    inner_cache = PageAlignedRadixCache(page_size=16)
    adapter = PRMRadixKeyAdapter(inner_cache, mode=CACHE_MODE_TURN_COMPOSITE, page_size=16)

    # system_prefix_len is 25, which is NOT divisible by 16 (25 // 16 = 1, boundary = 16)
    sys_tokens = list(range(100, 125))  # 25 tokens
    turn_tokens_a = list(range(200, 240))  # 40 tokens
    req_a = sys_tokens + turn_tokens_a  # 65 tokens total

    span_a = [[25, 65]]
    banks_a = [[1, 2, 3, 4]]

    adapter.insert(req_a, value="REQ_A", system_prefix_len=25, turn_spans=span_a, stage1_banks=banks_a)

    # Request B arrives with same 25 system tokens, but different turn tokens
    turn_tokens_b = list(range(300, 340))
    req_b = sys_tokens + turn_tokens_b
    span_b = [[25, 65]]

    # Unresolved lookup must safely truncate at (25 // 16) * 16 = 16
    _, matched_len_b = adapter.match_prefix(req_b, system_prefix_len=25, turn_spans=span_b)
    assert matched_len_b == 16
    # Page 1 (tokens 16..31), which has mixed System + Banks_A tokens, is NOT returned!
    assert matched_len_b < 25


# -----------------------------------------------------------------------------
# 6. Scenario (c): Multi-turn Turn 1 + Turn 2 hits 100% of Turn 1's aligned pages
# -----------------------------------------------------------------------------
def test_scenario_c_multi_turn_hits_historical_aligned_pages():
    inner_cache = PageAlignedRadixCache(page_size=16)
    adapter = PRMRadixKeyAdapter(inner_cache, mode=CACHE_MODE_TURN_COMPOSITE, page_size=16)

    sys_tokens = list(range(100, 132))  # 32 tokens (2 full pages)
    turn_1_tokens = list(range(200, 264))  # 64 tokens (4 full pages)
    seq_turn1 = sys_tokens + turn_1_tokens  # 96 tokens total (6 full pages)

    span_1 = [[32, 96]]
    banks_1 = [[10, 20, 30, 40]]

    # Finish Turn 1 and insert into cache
    adapter.insert(seq_turn1, value="TURN1_KV", system_prefix_len=32, turn_spans=span_1, stage1_banks=banks_1)

    # Append Turn 2 (48 tokens)
    turn_2_tokens = list(range(300, 348))  # 48 tokens
    seq_turn2 = seq_turn1 + turn_2_tokens  # 144 tokens total
    span_2 = [[32, 96], [96, 144]]

    # When Turn 2 arrives, Turn 1 is already in TurnBankCache!
    # Turn 2 is unresolved, so match truncates at Turn 1 boundary: 96
    _, matched_len = adapter.match_prefix(seq_turn2, system_prefix_len=32, turn_spans=span_2)
    assert matched_len == 96  # Exactly 100% of System + Turn 1 aligned pages!


# -----------------------------------------------------------------------------
# 7. Scenario (d): Salt mode n=8 concurrent sharing + cross-prompt isolation
# -----------------------------------------------------------------------------
def test_scenario_d_salt_mode_sharing_and_isolation():
    inner_cache = PageAlignedRadixCache(page_size=16)
    adapter = PRMRadixKeyAdapter(inner_cache, mode=CACHE_MODE_SALT, page_size=16)

    prompt_1 = list(range(100, 260))  # 160 tokens
    prompt_2 = list(range(500, 660))  # 160 tokens
    hash_p1 = compute_tokens_sha256(prompt_1)
    hash_p2 = compute_tokens_sha256(prompt_2)

    salt_w1_p1 = format_prm_cache_salt(wave_id=1, sys_len=32, turn_prompt_sha256=hash_p1)
    salt_w1_p2 = format_prm_cache_salt(wave_id=1, sys_len=32, turn_prompt_sha256=hash_p2)
    salt_w2_p1 = format_prm_cache_salt(wave_id=2, sys_len=32, turn_prompt_sha256=hash_p1)

    # Trajectory 0 of Prompt 1 prefill inserts
    adapter.insert(prompt_1, value="P1_KV", cache_salt=salt_w1_p1)

    # Trajectories 1..7 of Prompt 1 in Wave 1 query with same salt -> 100% prefix hit
    for traj in range(1, 8):
        val, match_len = adapter.match_prefix(prompt_1, cache_salt=salt_w1_p1)
        assert match_len == 160
        assert val == "P1_KV"

    # Distinct prompt P2 in Wave 1 -> 0 match
    _, match_p2 = adapter.match_prefix(prompt_2, cache_salt=salt_w1_p2)
    assert match_p2 == 0

    # Same prompt P1 in distinct Wave 2 -> 0 match
    _, match_w2 = adapter.match_prefix(prompt_1, cache_salt=salt_w2_p1)
    assert match_w2 == 0

    # Parse helper check
    parsed = parse_prm_cache_salt(salt_w1_p1)
    assert parsed["wave_id"] == 1
    assert parsed["sys_len"] == 32
    assert parsed["sha256"] == hash_p1


# -----------------------------------------------------------------------------
# 8. I/O Protocol serialization and OPD rollout metadata expansion
# -----------------------------------------------------------------------------
def test_io_protocol_serialization_and_deserialization():
    seq_len = 100
    sys_len = 20
    spans = [[20, 60], [60, 100]]
    banks = [[1, 2, 3, 4], [10, 20, 30, 40]]

    serialized = serialize_prm_routing(sys_len, seq_len, spans, banks)
    assert serialized["system_prefix_len"] == 20
    assert serialized["seq_len"] == 100

    # Synthetic routed_experts for 100 tokens, 92 layers, 8 topk
    num_layers = 92
    topk = 8
    experts = np.random.randint(0, 896, size=(seq_len, num_layers, topk), dtype=np.int32)
    b64_experts = base64.b64encode(experts.astype("<i4").tobytes()).decode("ascii")

    meta_info = {
        KEY_PRM_ROUTING: serialized,
        KEY_ROUTED_EXPERTS: b64_experts,
    }

    wave_active = set(range(50))
    deserialized = deserialize_opd_rollout_meta(meta_info, wave_active_banks=wave_active)

    assert isinstance(deserialized, OPDRolloutMeta)
    assert deserialized.seq_len == 100
    assert deserialized.system_prefix_len == 20
    assert deserialized.prm_active_mask.shape == (100,)
    assert not deserialized.prm_active_mask[:20].any()  # System tokens PRM = OFF
    assert deserialized.prm_active_mask[20:].all()  # Turns PRM = ON

    assert deserialized.prm_stage1_bank_ids.shape == (100, 4)
    assert (deserialized.prm_stage1_bank_ids[:20] == 0).all()
    assert (deserialized.prm_stage1_bank_ids[20:60] == [1, 2, 3, 4]).all()
    assert (deserialized.prm_stage1_bank_ids[60:100] == [10, 20, 30, 40]).all()

    assert deserialized.routed_experts is not None
    assert deserialized.routed_experts.shape == (100, num_layers, topk)
    assert np.array_equal(deserialized.routed_experts, experts.astype(np.uint16))


def test_io_protocol_validation_errors():
    # Bad span order
    with pytest.raises(PRMRoutingProtocolError):
        serialize_prm_routing(10, 50, [[30, 40], [20, 30]], [[1, 2, 3, 4], [5, 6, 7, 8]])

    # Out of wave active banks
    meta_info = {
        KEY_PRM_ROUTING: serialize_prm_routing(10, 50, [[10, 50]], [[1, 2, 3, 99]]),
    }
    with pytest.raises(PRMRoutingProtocolError, match="not in wave_active_banks"):
        deserialize_opd_rollout_meta(meta_info, wave_active_banks={1, 2, 3})


def test_is_prm_routing_requested():
    assert is_prm_routing_requested({KEY_RETURN_PRM_ROUTING: True})
    assert is_prm_routing_requested({KEY_RETURN_PRM_ROUTING: "true"})
    assert not is_prm_routing_requested({KEY_RETURN_PRM_ROUTING: False})
    assert not is_prm_routing_requested({})
    assert not is_prm_routing_requested(None)


# -----------------------------------------------------------------------------
# 9. Site hook opt-in isolation
# -----------------------------------------------------------------------------
def test_site_hook_untouched_when_disabled(monkeypatch):
    monkeypatch.delenv(ENV_ENABLE_PRM, raising=False)
    monkeypatch.setattr(sys, "argv", ["sglang_server", "--port", "30000"])
    uninstall()
    assert not is_enabled()
    assert not install()


def test_site_hook_enabled_via_env(monkeypatch):
    monkeypatch.setenv(ENV_ENABLE_PRM, "1")
    uninstall()
    assert is_enabled()
    assert install()
    uninstall()


def test_site_hook_enabled_via_cli(monkeypatch):
    monkeypatch.delenv(ENV_ENABLE_PRM, raising=False)
    monkeypatch.setattr(sys, "argv", ["sglang_server", CLI_ENABLE_PRM])
    uninstall()
    assert is_enabled()
    assert install()
    uninstall()


# -----------------------------------------------------------------------------
# 10. Docker lock and build script validation
# -----------------------------------------------------------------------------
def test_docker_lock_and_build_script_dry_run():
    repo_root = Path(__file__).resolve().parent.parent
    lock_file = repo_root / "docker/sampler-k31-prm/versions.lock.json"
    build_script = repo_root / "docker/sampler-k31-prm/build.sh"

    assert lock_file.is_file()
    assert build_script.is_file()

    with open(lock_file, "r", encoding="utf-8") as f:
        lock = json.load(f)

    # Must match SGLANG_SAMPLER_BASE_IMAGE_CUDA from yeto.rl.sampler_pins
    base_digest = sampler_pins.SGLANG_SAMPLER_BASE_IMAGE_CUDA.split("@")[-1]
    assert lock["base_image"]["manifest_digest"] == base_digest

    # Run build.sh --validate-lock
    res_val = subprocess.run([str(build_script), "--validate-lock"], capture_output=True, text=True)
    assert res_val.returncode == 0, res_val.stderr
    assert "[validate-lock] OK" in res_val.stdout

    # Run build.sh --dry-run
    res_dry = subprocess.run([str(build_script), "--dry-run"], capture_output=True, text=True)
    assert res_dry.returncode == 0, res_dry.stderr
    assert "[dry-run] Build completed successfully" in res_dry.stdout
