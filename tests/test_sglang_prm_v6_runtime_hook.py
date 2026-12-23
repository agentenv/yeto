"""Task 5.1 / 5.2 (yeto side): PRM-V6 SGLang runtime hooks and the OPD rollout runner.

Covers:
1. ServerArgs CLI injection (fake SGLang module + the real installed ``sglang.srt.server_args``
   parser when importable): --enable-prm-v6 / --prm-* parse, defaults fallback, env export,
   idempotency, uninstall.
2. Wrapped ``RadixCache.match_prefix`` / ``insert`` on an SGLang-API-shaped cache: system
   prefix shared, different-bank content isolated, salt namespaces, request-private sentinel
   for unresolved turns, owner consistency inside ``cache_unfinished_req``, bigram keys,
   zero-touch when disabled, fail-closed on subclasses overriding the tree methods.
3. ``KimiK31PRMModelOverlay`` mounted through the model registry hook: forward hooks fire on
   all mounted layers, inactive tokens bit-identical, step-0 zero table bit-exact, online
   Stage-1 routing exported to ``meta_info["prm_routing"]`` and round-tripped via io_protocol.
4. ``sitecustomize.py`` gating on ``YETO_SGLANG_PRM_V6=1`` and lazy import arming.
5. ``versions.lock.json`` packs ``sitecustomize.py`` and the runner; build.sh validates.
6. ``OPDRolloutRunner`` end to end against 12 mock SGLang endpoint groups over HTTP: JSONL
   contract, per-bank coverage, out-of-wave rejection, resume, b64 encoding, CLI.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import os
import runpy
import subprocess
import sys
import threading
from collections import Counter, namedtuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from yeto.sglang_prm_v6 import site_hook
from yeto.sglang_prm_v6.archive_loader import create_prm_archive, export_sealed_dense_state
from yeto.sglang_prm_v6.int4_peer_swiglu import pack_int4_sym_g32
from yeto.sglang_prm_v6.io_protocol import KEY_PRM_ROUTING, deserialize_opd_rollout_meta
from yeto.sglang_prm_v6.kimi_k31_prm_v6 import (
    KimiK31PRMModelOverlay,
    KimiK31PRMV6Config,
    parse_prm_active_banks,
    register_prm_v6_args,
)
from yeto.sglang_prm_v6.opd_rollout_runner import (
    OPD_REPLAY_FIELDS,
    OPD_REPLAY_JSONL,
    OPD_SUMMARY_JSON,
    OPDPromptSpec,
    OPDRolloutConfig,
    OPDRolloutRunner,
    decode_routed_experts,
    iter_opd_replay_jsonl,
    validate_opd_replay_record,
)
from yeto.sglang_prm_v6.opd_rollout_runner import (
    main as runner_main,
)
from yeto.sglang_prm_v6.opd_rollout_runner import sglang_prm_server_args
from yeto.sglang_prm_v6.prm_radix_wrapper import (
    PRMRadixKeyAdapter,
    decode_composite_token_id,
    encode_composite_token_id,
    pack_sorted_4banks,
)
from yeto.sglang_prm_v6.router_hyb13 import (
    MOUNTED_LAYERS,
    PRMArtifactError,
    Stage1Hyb13Router,
    Stage2LookaheadPKM,
    file_sha256,
)

ROOT = Path(__file__).resolve().parents[1]
H = 64


@pytest.fixture(autouse=True)
def _clean_runtime(monkeypatch):
    # The patched from_cli_args exports YETO_SGLANG_* for spawned schedulers; snapshot and
    # restore them by hand (monkeypatch.delenv does not undo variables set later).
    saved = {k: v for k, v in os.environ.items() if k.startswith("YETO_SGLANG_")}
    for key in saved:
        del os.environ[key]
    monkeypatch.setattr(sys, "argv", ["pytest"])
    site_hook.uninstall_runtime_hooks()
    yield
    site_hook.uninstall_runtime_hooks()
    for key in [k for k in os.environ if k.startswith("YETO_SGLANG_")]:
        del os.environ[key]
    os.environ.update(saved)


# =============================================================================
# Fake SGLang modules (API-shaped after sglang 0.5.x)
# =============================================================================
def make_fake_server_args_module() -> ModuleType:
    mod = ModuleType("fake_sglang_server_args")

    @dataclasses.dataclass
    class ServerArgs:
        model_path: str | None = None
        nnodes: int = 1
        node_rank: int = 0
        tp_size: int = 1
        disable_cuda_graph: bool = False
        disable_radix_cache: bool = False
        radix_cache_backend: str | None = None
        enable_hierarchical_cache: bool = False
        enable_lmcache: bool = False
        enable_flexkv: bool = False
        enable_session_radix_cache: bool = False
        enable_unified_cache_external_linker: bool = False

        @staticmethod
        def add_cli_args(parser: argparse.ArgumentParser) -> None:
            parser.add_argument("--model-path", type=str, default=None)
            parser.add_argument("--nnodes", type=int, default=1)
            parser.add_argument("--node-rank", type=int, default=0)
            parser.add_argument("--tp-size", type=int, default=1)
            parser.add_argument("--disable-cuda-graph", action="store_true")
            parser.add_argument("--disable-radix-cache", action="store_true")
            parser.add_argument("--radix-cache-backend", type=str, default=None)
            parser.add_argument("--enable-hierarchical-cache", action="store_true")
            parser.add_argument("--enable-lmcache", action="store_true")
            parser.add_argument("--enable-flexkv", action="store_true")
            parser.add_argument("--enable-session-radix-cache", action="store_true")
            parser.add_argument("--enable-unified-cache-external-linker", action="store_true")

        @classmethod
        def from_cli_args(cls, args: argparse.Namespace) -> ServerArgs:
            attrs = [f.name for f in dataclasses.fields(cls)]
            return cls(**{a: getattr(args, a) for a in attrs})

    def prepare_server_args(argv: list[str]) -> ServerArgs:
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        return ServerArgs.from_cli_args(parser.parse_args(argv))

    mod.ServerArgs = ServerArgs
    mod.prepare_server_args = prepare_server_args
    mod.get_global_server_args = lambda: None
    return mod


class RadixKey:
    def __init__(self, token_ids, extra_key=None, is_bigram=False):
        self.token_ids = token_ids
        self.extra_key = extra_key
        self.is_bigram = is_bigram

    def __len__(self):
        return len(self.token_ids)


@dataclasses.dataclass
class MatchPrefixParams:
    key: RadixKey
    cow_mamba: bool = False
    req: Any = None


@dataclasses.dataclass
class InsertParams:
    key: RadixKey
    value: torch.Tensor | None = None
    chunked: bool = False
    priority: int = 0


MatchResult = namedtuple("MatchResult", ["device_indices", "last_device_node", "last_host_node"])


@dataclasses.dataclass
class InsertResult:
    prefix_len: int


@dataclasses.dataclass
class CacheInitParams:
    page_size: int = 1
    disable: bool = False


def make_fake_radix_module() -> ModuleType:
    """Same call contract as sglang.srt.mem_cache.radix_cache.RadixCache (params objects,
    page alignment, extra_key namespaces, value tensors aligned with key positions)."""
    mod = ModuleType("fake_sglang_radix_cache")

    class RadixCache:
        def __init__(self, params: CacheInitParams):
            self.page_size = params.page_size
            self.disable = params.disable
            self.store: dict[Any, list[tuple]] = {}
            self.seen_insert_keys: list[RadixKey] = []
            self.seen_match_keys: list[RadixKey] = []

        def _common(self, a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n

        def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
            key = params.key
            self.seen_match_keys.append(key)
            ids = list(key.token_ids)
            ids = ids[: len(ids) // self.page_size * self.page_size]
            best, best_vals = 0, []
            for tokens, values in self.store.get(key.extra_key, []):
                n = self._common(tokens, ids)
                n = n // self.page_size * self.page_size
                if n > best:
                    best, best_vals = n, values[:n]
            return MatchResult(torch.tensor(best_vals, dtype=torch.int64), None, None)

        def insert(self, params: InsertParams) -> InsertResult:
            key = params.key
            self.seen_insert_keys.append(key)
            value = params.value
            if value is None:
                value = torch.tensor(key.token_ids, dtype=torch.int64)
            assert len(value) == len(key.token_ids), "value must stay aligned with key positions"
            prefix = 0
            for tokens, _ in self.store.get(key.extra_key, []):
                prefix = max(prefix, self._common(tokens, key.token_ids))
            self.store.setdefault(key.extra_key, []).append((tuple(key.token_ids), value.tolist()))
            return InsertResult(prefix_len=prefix)

        def cache_finished_req(self, req, is_insert: bool = True):
            token_ids = (req.origin_input_ids + req.output_ids)
            keys = token_ids[: len(token_ids) // self.page_size * self.page_size]
            values = torch.tensor(req.kv_indices[: len(keys)], dtype=torch.int64)
            return self.insert(InsertParams(key=RadixKey(keys, req.extra_key), value=values))

        def cache_unfinished_req(self, req, chunked=False):
            keys = req.fill_ids[: len(req.fill_ids) // self.page_size * self.page_size]
            values = torch.tensor(req.kv_indices[: len(keys)], dtype=torch.int64)
            self.insert(InsertParams(key=RadixKey(keys, req.extra_key), value=values))
            # SGLang re-matches its own just-inserted key and relies on the full length.
            result = self.match_prefix(MatchPrefixParams(key=RadixKey(keys, req.extra_key)))
            assert len(result.device_indices) == len(keys), "owner re-match must cover the inserted key"
            return result

    class HiRadixCache(RadixCache):
        def match_prefix(self, params):  # overrides the tree method -> cannot be protected
            return super().match_prefix(params)

    mod.RadixCache = RadixCache
    mod.HiRadixCache = HiRadixCache
    return mod


def make_req(prompt, output=(), *, prm=None, extra_key=None, kv_base=1000):
    tokens = list(prompt) + list(output)
    custom = {"prm_v6": prm} if prm is not None else None
    return SimpleNamespace(
        origin_input_ids=list(prompt),
        output_ids=list(output),
        fill_ids=tokens,
        extra_key=extra_key,
        kv_indices=list(range(kv_base, kv_base + len(tokens))),
        sampling_params=SimpleNamespace(custom_params=custom),
    )


SYS = list(range(100, 116))  # 16 system/tool tokens == 4 pages of 4
TURN = list(range(500, 516))  # identical user content in both requests
BANKS_A = (1, 2, 3, 4)
BANKS_B = (5, 6, 7, 8)


def prm_ctx(banks=None, spans=((16, 32),), salt=None):
    ctx: dict[str, Any] = {"system_prefix_len": 16, "turn_spans": [list(s) for s in spans]}
    if banks is not None:
        ctx["stage1_banks"] = [list(banks)] * len(spans)
    if salt is not None:
        ctx["cache_salt"] = salt
    return ctx


# =============================================================================
# 1. ServerArgs CLI injection
# =============================================================================
def test_server_args_cli_injection_defaults_and_env_export(monkeypatch, tmp_path):
    archive_dir = tmp_path / "wave1"
    archive_dir.mkdir()
    art = make_trained_artifacts(tmp_path, layers=(27,))
    pre_attn_file = tmp_path / "pre_attn.safetensors"
    pre_attn_file.write_bytes(b"")
    mod = make_fake_server_args_module()
    status = site_hook.install_runtime_hooks({site_hook.TARGET_SERVER_ARGS: mod})
    assert status == {site_hook.TARGET_SERVER_ARGS: "patched"}
    assert site_hook.install_runtime_hooks({site_hook.TARGET_SERVER_ARGS: mod}) == {
        site_hook.TARGET_SERVER_ARGS: "already-patched"
    }

    args = mod.prepare_server_args(
        [
            "--model-path", "/models/k31",
            "--enable-prm-v6",
            "--prm-archive-dir", str(archive_dir),
            "--prm-storage-mode", "ddr5_offload",
            "--prm-active-banks", "0-63",
            "--prm-radix-mode", "salt",
            "--prm-pre-attn-override", str(pre_attn_file),
            "--nnodes", "2",  # SGLang's own flag: no argparse conflict, value preserved
            "--node-rank", "1",
            *artifact_cli(art),
        ]
    )
    assert args.enable_prm_v6 is True
    assert args.prm_archive_dir == str(archive_dir)
    # The trained-artifact flags are injected into ServerArgs and mirrored for spawned schedulers.
    assert args.prm_router_path == art.router_path and args.prm_sealed_dense_path == art.sealed_dense_path
    assert args.prm_sealed_sha256_path == art.sealed_sha256_path
    assert os.environ[site_hook.ENV_ARG_PREFIX + "PRM_ROUTER_PATH"] == art.router_path
    assert os.environ[site_hook.ENV_ARG_PREFIX + "PRM_SEALED_DENSE_PATH"] == art.sealed_dense_path
    assert os.environ[site_hook.ENV_ARG_PREFIX + "PRM_SEALED_SHA256_PATH"] == art.sealed_sha256_path
    from_env = KimiK31PRMV6Config.from_server_args(site_hook._server_args_from_env())
    assert (from_env.router_path, from_env.sealed_dense_path, from_env.sealed_sha256_path) == (
        art.router_path, art.sealed_dense_path, art.sealed_sha256_path)
    assert args.prm_storage_mode == "ddr5_offload"
    assert parse_prm_active_banks(args.prm_active_banks) == tuple(range(64))
    assert args.prm_radix_mode == "salt"
    assert args.prm_pre_attn_override == str(pre_attn_file)
    assert (args.nnodes, args.node_rank) == (2, 1)
    # Spawned scheduler processes inherit the switch through the environment.
    assert os.environ[site_hook.ENV_ENABLE_PRM] == "1"
    assert args.disable_radix_cache is True  # forced fail-closed until UnifiedRadixCache adapter lands
    assert os.environ[site_hook.ENV_DISABLE_RADIX_CACHE] == "1"
    assert os.environ[site_hook.ENV_CACHE_MODE] == "salt"
    assert os.environ[site_hook.ENV_ARG_PREFIX + "PRM_ARCHIVE_DIR"] == str(archive_dir)
    assert site_hook.is_runtime_enabled() and site_hook.get_cache_mode() == "salt"

    cfg = KimiK31PRMV6Config.from_server_args(args)
    assert cfg.enabled and cfg.storage_mode == "ddr5_offload" and cfg.active_banks == tuple(range(64))
    assert (cfg.nnodes, cfg.node_rank, cfg.radix_mode) == (2, 1, "salt")
    assert cfg.router_path == art.router_path and cfg.sealed_dense_path == art.sealed_dense_path
    assert cfg.require_trained_artifacts and not cfg.allow_uninitialized_for_test and cfg.must_load_trained_artifacts

    # --enable-prm-v6 without a trained artifact (or with a path that does not exist) fails at argument time.
    base_cli = ["--enable-prm-v6", "--prm-archive-dir", str(archive_dir)]
    for cli, needle in (
        (base_cli, "--prm-router-path is not set"),
        (base_cli + ["--prm-router-path", art.router_path], "--prm-sealed-dense-path is not set"),
        (["--enable-prm-v6", *artifact_cli(art)], "--prm-archive-dir is not set"),
        (base_cli + ["--prm-router-path", str(tmp_path / "nope.pt"), "--prm-sealed-dense-path", art.sealed_dense_path],
         "does not exist"),
    ):
        with pytest.raises(ValueError, match=needle):
            mod.prepare_server_args(cli)

    # Explicit radix/external prefix-cache flags conflict with --enable-prm-v6 and fail closed.
    valid_prm_cli = ["--enable-prm-v6", "--prm-archive-dir", str(archive_dir), *artifact_cli(art)]
    for bad_flag in (
        ["--radix-cache-backend", "flexkv"],
        ["--enable-hierarchical-cache"],
        ["--enable-lmcache"],
        ["--enable-flexkv"],
        ["--enable-session-radix-cache"],
        ["--enable-unified-cache-external-linker"],
    ):
        with pytest.raises(ValueError, match=r"forces --disable-radix-cache.*refusing conflicting flags"):
            mod.prepare_server_args(valid_prm_cli + bad_flag)
    # Explicit --no-disable-radix-cache in sys.argv is also refused when --enable-prm-v6 is set.
    monkeypatch.setattr(sys, "argv", ["sglang", "--enable-prm-v6", "--no-disable-radix-cache"])
    with pytest.raises(ValueError, match="--no-disable-radix-cache"):
        mod.prepare_server_args(valid_prm_cli)
    monkeypatch.setattr(sys, "argv", ["pytest"])

    # Without --enable-prm-v6, radix cache flags remain completely untouched.
    stock_radix = mod.prepare_server_args(["--radix-cache-backend", "flexkv"])
    assert stock_radix.enable_prm_v6 is False and stock_radix.disable_radix_cache is False
    assert stock_radix.radix_cache_backend == "flexkv"

    # Default-value fallback: instances built without the PRM flags still resolve every field.
    plain = mod.ServerArgs()
    assert plain.enable_prm_v6 is False and plain.prm_radix_mode == "turn_composite"
    assert plain.prm_archive_dir is None and plain.prm_storage_mode == "hbm"
    assert plain.prm_router_path is None and plain.prm_sealed_dense_path is None
    assert plain.prm_sealed_sha256_path is None
    legacy = mod.prepare_server_args(["--prm-cache-mode", "turn_composite"])  # alias kept
    assert legacy.prm_radix_mode == "turn_composite" and legacy.enable_prm_v6 is False

    site_hook.uninstall_runtime_hooks()
    assert not hasattr(mod.ServerArgs, "enable_prm_v6")
    with pytest.raises(SystemExit):
        mod.prepare_server_args(["--enable-prm-v6"])


def test_register_prm_v6_args_skips_existing_options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nnodes", type=int, default=7)
    registered = register_prm_v6_args(parser)
    assert "nnodes" not in registered and "enable_prm_v6" in registered and "prm_radix_mode" in registered
    ns = parser.parse_args(["--prm-active-banks", "0,5,9-11"])
    assert ns.nnodes == 7
    assert parse_prm_active_banks(ns.prm_active_banks) == (0, 5, 9, 10, 11)
    with pytest.raises(ValueError):
        parse_prm_active_banks("10-3")
    with pytest.raises(ValueError):
        parse_prm_active_banks("256")


def test_real_sglang_server_args_parser_accepts_prm_flags():
    try:
        import sglang.srt.server_args as real
    except Exception as exc:  # pragma: no cover - environment without sglang
        pytest.skip(f"sglang.srt.server_args not importable: {exc}")
    original_add = real.ServerArgs.__dict__["add_cli_args"]
    status = site_hook.install_runtime_hooks({site_hook.TARGET_SERVER_ARGS: real})
    assert status[site_hook.TARGET_SERVER_ARGS] in ("patched", "already-patched")
    parser = argparse.ArgumentParser()
    real.ServerArgs.add_cli_args(parser)
    ns = parser.parse_args(
        ["--model-path", "m", "--enable-prm-v6", "--prm-archive-dir", "/a", "--prm-radix-mode", "salt", "--nnodes", "3",
         "--prm-router-path", "/r.pt", "--prm-sealed-dense-path", "/d.pt", "--prm-sealed-sha256-path", "/s.json"]
    )
    assert ns.enable_prm_v6 and ns.prm_archive_dir == "/a" and ns.prm_radix_mode == "salt" and ns.nnodes == 3
    assert (ns.prm_router_path, ns.prm_sealed_dense_path, ns.prm_sealed_sha256_path) == ("/r.pt", "/d.pt", "/s.json")
    site_hook.uninstall_runtime_hooks()
    assert real.ServerArgs.__dict__["add_cli_args"] is original_add
    assert not hasattr(real.ServerArgs, "prm_archive_dir")


# =============================================================================
# 2. RadixCache interception
# =============================================================================
def _enabled_cache(monkeypatch, mode="turn_composite", page_size=4):
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    monkeypatch.setenv(site_hook.ENV_CACHE_MODE, mode)
    mod = make_fake_radix_module()
    assert site_hook.install_runtime_hooks({site_hook.TARGET_RADIX_CACHE: mod}) == {site_hook.TARGET_RADIX_CACHE: "patched"}
    cache = mod.RadixCache(CacheInitParams(page_size=page_size))
    return mod, cache


def test_wrapped_radix_turn_composite_shares_system_prefix_and_isolates_banks(monkeypatch):
    _, cache = _enabled_cache(monkeypatch)
    adapter = cache.__dict__[site_hook.ADAPTER_ATTR]
    assert isinstance(adapter, PRMRadixKeyAdapter) and adapter.mode == "turn_composite" and adapter.page_size == 4

    req_a = make_req(SYS + TURN, prm=prm_ctx(BANKS_A), kv_base=1000)
    cache.cache_finished_req(req_a)
    stored = cache.seen_insert_keys[-1].token_ids
    assert len(stored) == 32
    assert stored[:16] == SYS  # PRM-off system prefix keeps plain ids == composite(t, 0, 0)
    assert stored[16:] == [encode_composite_token_id(t, 1, pack_sorted_4banks(*BANKS_A)) for t in TURN]
    assert all(decode_composite_token_id(c) == (t, 1, BANKS_A) for c, t in zip(stored[16:], TURN))

    # Same system prefix + same content routed to different banks: system pages hit, content isolated.
    req_b = make_req(SYS + TURN, prm=prm_ctx(BANKS_B), kv_base=2000)
    hit_b = cache.match_prefix(MatchPrefixParams(key=RadixKey(SYS + TURN), req=req_b))
    assert hit_b.device_indices.tolist() == list(range(1000, 1016))

    # Same banks: the full page-aligned prefix is reused.
    req_a2 = make_req(SYS + TURN, prm=prm_ctx(BANKS_A), kv_base=3000)
    hit_a2 = cache.match_prefix(MatchPrefixParams(key=RadixKey(SYS + TURN), req=req_a2))
    assert hit_a2.device_indices.tolist() == list(range(1000, 1032))

    # Unresolved banks (different content, no TurnBankCache entry): lookup stops at the turn start.
    other = list(range(700, 716))
    req_c = make_req(SYS + other, prm=prm_ctx(None), kv_base=4000)
    hit_c = cache.match_prefix(MatchPrefixParams(key=RadixKey(SYS + other), req=req_c))
    assert hit_c.device_indices.tolist() == list(range(1000, 1016))
    assert len(cache.seen_match_keys[-1].token_ids) == 16

    # Unresolved banks but same turn content: banks come from the adapter's TurnBankCache (A).
    req_d = make_req(SYS + TURN, prm=prm_ctx(None), kv_base=5000)
    hit_d = cache.match_prefix(MatchPrefixParams(key=RadixKey(SYS + TURN), req=req_d))
    assert len(hit_d.device_indices) == 32

    # Unannotated request: PRM-off plain ids -> shares the system prefix only.
    hit_plain = cache.match_prefix(MatchPrefixParams(key=RadixKey(SYS + TURN)))
    assert hit_plain.device_indices.tolist() == list(range(1000, 1016))


def test_wrapped_radix_matches_reference_adapter_encoding(monkeypatch):
    """The runtime wrapper produces exactly PRMRadixKeyAdapter's composite keys."""
    _, cache = _enabled_cache(monkeypatch, page_size=1)
    reference_seen: list[Any] = []

    class Recorder:
        def insert(self, key, value=None):
            reference_seen.append(list(key.token_ids))

    ref = PRMRadixKeyAdapter(Recorder(), mode="turn_composite", page_size=1)
    tokens = SYS + TURN + list(range(800, 808))
    spans = [(16, 32), (32, 40)]
    ref.insert(tokens, system_prefix_len=16, turn_spans=spans, stage1_banks=[BANKS_A, BANKS_B])
    cache.insert(InsertParams(key=RadixKey(tokens)), system_prefix_len=16, turn_spans=spans, stage1_banks=[BANKS_A, BANKS_B])
    assert cache.seen_insert_keys[-1].token_ids == reference_seen[-1]


def test_wrapped_radix_insert_preserves_positions_and_private_sentinel(monkeypatch):
    _, cache = _enabled_cache(monkeypatch)
    gap = [900, 901, 902, 903]
    tokens = SYS + TURN + gap + list(range(600, 608))
    spans = ((16, 32), (36, 44))
    # Turn 1 banks known, turn 2 unknown at insert time.
    ctx = {"system_prefix_len": 16, "turn_spans": [list(s) for s in spans], "stage1_banks": [list(BANKS_A), None]}
    req = make_req(tokens, prm=ctx, kv_base=1000)
    cache.cache_finished_req(req)
    stored = cache.seen_insert_keys[-1].token_ids
    assert len(stored) == len(tokens)  # value tensor stays aligned: no truncation, no KV leak
    assert stored[32:36] == gap  # PRM-off gap keeps plain ids
    private = [decode_composite_token_id(c) for c in stored[36:44]]
    assert all(flag == 1 and banks[0] == 255 and banks[0] > banks[1] for _, flag, banks in private)
    assert [t for t, _, _ in private] == list(range(600, 608))

    # Another request with the same unresolved turn can never reach the private pages.
    req2 = make_req(tokens, prm=dict(ctx), kv_base=7000)
    hit = cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens), req=req2))
    assert len(hit.device_indices) == 36


def test_cache_unfinished_req_owner_rematch_is_consistent(monkeypatch):
    _, cache = _enabled_cache(monkeypatch)
    ctx = {"system_prefix_len": 16, "turn_spans": [[16, 32]]}  # banks unknown -> private
    req = make_req(SYS + TURN, prm=ctx, kv_base=1000)
    result = cache.cache_unfinished_req(req)  # asserts full-length owner re-match internally
    assert result.device_indices.tolist() == list(range(1000, 1032))
    # Chunked prefill: a later call on the same request keeps the same (sticky) encoding.
    req.fill_ids = SYS + TURN + [1, 2, 3, 4]
    req.kv_indices = list(range(1000, 1036))
    cache.cache_unfinished_req(req)
    first, second = cache.seen_insert_keys[0].token_ids, cache.seen_insert_keys[1].token_ids
    assert second[:32] == first


def test_wrapped_radix_salt_mode_namespaces(monkeypatch):
    _, cache = _enabled_cache(monkeypatch, mode="salt")
    salt_p1 = "prm_v6|w=1|sys=16|sha256=aaa"
    salt_p2 = "prm_v6|w=1|sys=16|sha256=bbb"
    cache.cache_finished_req(make_req(SYS + TURN, prm=prm_ctx(salt=salt_p1), extra_key="lora7", kv_base=1000))
    assert cache.seen_insert_keys[-1].extra_key == f"lora7|{salt_p1}"
    assert cache.seen_insert_keys[-1].token_ids == SYS + TURN
    same = make_req(SYS + TURN, prm=prm_ctx(salt=salt_p1), extra_key="lora7")
    hit = cache.match_prefix(MatchPrefixParams(key=RadixKey(SYS + TURN, "lora7"), req=same))
    assert len(hit.device_indices) == 32  # n=8 rollouts of one prompt share
    other = make_req(SYS + TURN, prm=prm_ctx(salt=salt_p2), extra_key="lora7")
    assert len(cache.match_prefix(MatchPrefixParams(key=RadixKey(SYS + TURN, "lora7"), req=other)).device_indices) == 0
    unsalted = cache.match_prefix(MatchPrefixParams(key=RadixKey(SYS + TURN, "lora7")))
    assert len(unsalted.device_indices) == 0


def test_wrapped_radix_bigram_keys(monkeypatch):
    _, cache = _enabled_cache(monkeypatch, page_size=1)
    tokens = SYS + TURN
    pairs = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
    with site_hook.prm_request_scope(site_hook.PRMRequestCacheContext.from_mapping(prm_ctx(BANKS_A))):
        cache.insert(InsertParams(key=RadixKey(pairs, is_bigram=True), value=torch.arange(len(pairs))))
    stored = cache.seen_insert_keys[-1]
    assert stored.is_bigram and len(stored.token_ids) == len(pairs)
    assert stored.token_ids[14] == (tokens[14], tokens[15])
    assert stored.token_ids[15] == (tokens[15], encode_composite_token_id(tokens[16], 1, pack_sorted_4banks(*BANKS_A)))


def test_radix_untouched_when_prm_disabled():
    mod = make_fake_radix_module()
    site_hook.install_runtime_hooks({site_hook.TARGET_RADIX_CACHE: mod})
    cache = mod.RadixCache(CacheInitParams(page_size=4))
    assert site_hook.ADAPTER_ATTR not in cache.__dict__
    params = MatchPrefixParams(key=RadixKey(SYS + TURN), req=make_req(SYS + TURN, prm=prm_ctx(BANKS_A)))
    cache.match_prefix(params)
    assert cache.seen_match_keys[-1] is params.key  # zero-overhead passthrough: same object
    ins = InsertParams(key=RadixKey(SYS + TURN))
    cache.insert(ins)
    assert cache.seen_insert_keys[-1] is ins.key


def test_radix_subclass_override_fails_closed(monkeypatch):
    mod, _ = _enabled_cache(monkeypatch)
    with pytest.raises(RuntimeError, match="overrides match_prefix/insert"):
        mod.HiRadixCache(CacheInitParams(page_size=4))
    monkeypatch.setenv(site_hook.ENV_ALLOW_UNPATCHED_CACHE, "1")
    mod.HiRadixCache(CacheInitParams(page_size=4))


# =============================================================================
# 3. Model overlay mounting and prm_routing export
# =============================================================================
class FakeMLP(nn.Module):
    def __init__(self, hidden: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(torch.randn(hidden, hidden, generator=g) * 0.05)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.tanh(hidden_states @ self.weight)


class FakeAttn(nn.Module):
    """Stand-in for a layer's pre_attn: identity at base (an exact no-op), so only a trained override shows."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.eye(hidden))  # no RNG draw: seeded tests keep their streams

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states @ self.weight


class FakeDecoderLayer(nn.Module):
    """SGLang DeepseekV2DecoderLayer call shape: (positions, hidden, forward_batch, residual) -> (hidden, residual)."""

    def __init__(self, hidden: int, seed: int) -> None:
        super().__init__()
        self.self_attn = FakeAttn(hidden)
        self.mlp = FakeMLP(hidden, seed)

    def forward(self, positions, hidden_states, forward_batch, residual):
        residual = hidden_states if residual is None else hidden_states + residual
        normed = residual / (residual.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        return self.mlp(self.self_attn(normed)), residual


class FakeInner(nn.Module):
    def __init__(self, hidden: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(1024, hidden)
        torch.nn.init.normal_(self.embed_tokens.weight, std=1.0, generator=torch.Generator().manual_seed(7))
        self.layers = nn.ModuleList([FakeDecoderLayer(hidden, seed=i) for i in range(num_layers)])


class KimiK31ForConditionalGeneration(nn.Module):
    def __init__(self, config: Any = None, num_layers: int = 88) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=H)
        self.model = FakeInner(H, num_layers)

    def forward(self, input_ids, positions, forward_batch):
        hidden, residual = self.model.embed_tokens(input_ids), None
        for layer in self.model.layers:
            hidden, residual = layer(positions, hidden, forward_batch, residual)
        return hidden + residual


def make_fake_registry_module(model_cls: type) -> ModuleType:
    mod = ModuleType("fake_sglang_models_registry")

    @dataclasses.dataclass
    class _ModelRegistry:
        models: dict[str, Any] = dataclasses.field(default_factory=dict)

        def resolve_model_cls(self, architectures):
            for arch in architectures:
                if arch in self.models:
                    return self.models[arch], arch
            raise ValueError("unsupported")

    mod.ModelRegistry = _ModelRegistry(models={"KimiK31ForConditionalGeneration": model_cls, "LlamaForCausalLM": nn.Linear})
    return mod


def make_archive(tmp_path: Path, num_banks: int, zero: bool, layers=None) -> Path:
    """Archive with real 37636-slot banks; non-zero tables reuse one packed slot (fast)."""
    out = tmp_path / ("zero" if zero else "rand")
    create_prm_archive(out, num_banks=num_banks, hidden_size=H, slots_per_bank=37636, zero_table=True, layers=layers)
    if not zero:
        g = torch.Generator().manual_seed(0)
        slot = bytes(pack_int4_sym_g32(torch.randn(H, generator=g) * 0.1, torch.randn(H, generator=g) * 0.1))
        manifest = json.loads((out / "prm_manifest.json").read_text())
        for shard in manifest["shards"]:
            (out / shard["filename"]).write_bytes(slot * shard["num_slots"])
    return out


def make_router_state(hidden: int, num_banks: int, whitening_dim: int = 256, vocab_size: int = 0, seed: int = 0):
    """A fitted-looking schema-v2 router state_dict (the layout miles' router_hyb13.pt has)."""
    g = torch.Generator().manual_seed(seed)
    eff = min(whitening_dim, hidden)
    return {
        "router_schema_version": torch.tensor(2, dtype=torch.int64),
        "idf_weights": torch.rand(vocab_size, generator=g) + 0.5 if vocab_size else torch.empty(0),
        "softwhite_mean": torch.randn(hidden, generator=g) * 0.1,
        "softwhite_proj": torch.randn(eff, hidden, generator=g) / hidden**0.5,
        "centroids": torch.nn.functional.normalize(torch.randn(num_banks, eff, generator=g), dim=-1),
        "balance_bias": torch.randn(num_banks, generator=g) * 0.01,
    }


def make_trained_artifacts(
    tmp_path: Path,
    archive: Path | None = None,
    *,
    hidden: int = H,
    num_banks: int = 256,
    layers=MOUNTED_LAYERS,
    seed: int = 0,
    pkm: dict[str, int] | None = None,
) -> SimpleNamespace:
    """router_hyb13.pt + sealed dense state (training layout: ``decoder.layers.N.*``) + seal JSON.

    With ``archive`` its manifest is stamped with the sealed digests, as the training export does.
    """
    out = tmp_path / f"trained_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(1000 + seed)
    router_state = make_router_state(hidden, num_banks, seed=seed)
    router_path = out / "router_hyb13.pt"
    torch.save(router_state, router_path)
    readers, centerers, pre_attn = {}, {}, {}
    for layer in layers:
        reader = Stage2LookaheadPKM(hidden_size=hidden, **(pkm or {}))
        state = {k: torch.randn(v.shape, generator=g) * 0.2 for k, v in reader.state_dict().items()}
        state["q_ln.weight"] = torch.ones_like(state["q_ln.weight"])
        state["gamma"] = torch.tensor(0.75)
        readers[layer] = state
        centerers[layer] = {"ema_mean": torch.randn(hidden, generator=g) * 0.01}
        pre_attn[f"decoder.layers.{layer}.self_attention.weight"] = (
            torch.eye(hidden) + torch.randn(hidden, hidden, generator=g) * 0.05
        )
    sealed_path = out / "sealed_pre_attn_dense.pt"
    digests = export_sealed_dense_state(sealed_path, pre_attn, readers, centerers)
    seal_path = out / "sealed_dense_sha256.json"
    seal_path.write_text(json.dumps({"wave_id": 1, "sha256": digests}))
    if archive is not None:
        manifest_path = Path(archive) / "prm_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["sealed_dense_sha256"] = digests
        manifest_path.write_text(json.dumps(manifest))
    return SimpleNamespace(
        router_path=str(router_path), sealed_dense_path=str(sealed_path), sealed_sha256_path=str(seal_path),
        digests=digests, router_state=router_state, readers=readers, centerers=centerers, pre_attn=pre_attn,
        router_sha256=file_sha256(router_path), sealed_dense_sha256=file_sha256(sealed_path),
    )


def artifact_cli(art: SimpleNamespace) -> list[str]:
    return [
        "--prm-router-path", art.router_path,
        "--prm-sealed-dense-path", art.sealed_dense_path,
        "--prm-sealed-sha256-path", art.sealed_sha256_path,
    ]  # fmt: skip


def _batch(**kw):
    return SimpleNamespace(forward_mode="extend", **kw)


def test_registry_hook_mounts_overlay_and_forward_participates(tmp_path, monkeypatch):
    archive = make_archive(tmp_path, num_banks=4, zero=False)
    art = make_trained_artifacts(tmp_path, archive)
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    monkeypatch.setenv(site_hook.ENV_DISABLE_CUDA_GRAPH, "1")  # what from_cli_args exports for the schedulers
    monkeypatch.setenv(site_hook.ENV_DISABLE_RADIX_CACHE, "1")  # forced by from_cli_args (fail-closed)
    monkeypatch.setenv(site_hook.ENV_ARG_PREFIX + "PRM_ARCHIVE_DIR", str(archive))
    monkeypatch.setenv(site_hook.ENV_ARG_PREFIX + "PRM_ROUTER_PATH", art.router_path)
    monkeypatch.setenv(site_hook.ENV_ARG_PREFIX + "PRM_SEALED_DENSE_PATH", art.sealed_dense_path)
    monkeypatch.setenv(site_hook.ENV_ARG_PREFIX + "PRM_SEALED_SHA256_PATH", art.sealed_sha256_path)

    class Model(KimiK31ForConditionalGeneration):
        pass

    Model.__name__ = "KimiK31ForConditionalGeneration"
    registry_mod = make_fake_registry_module(Model)
    status = site_hook.install_runtime_hooks({site_hook.TARGET_MODEL_REGISTRY: registry_mod})
    assert status == {site_hook.TARGET_MODEL_REGISTRY: "patched"}
    model_cls, arch = registry_mod.ModelRegistry.resolve_model_cls(["KimiK31ForConditionalGeneration"])
    assert model_cls.__dict__.get("_yeto_prm_v6_patched") is True

    model = model_cls()
    overlay = model.__dict__[site_hook.OVERLAY_ATTR]
    assert isinstance(overlay, KimiK31PRMModelOverlay) and overlay.enabled
    assert overlay.config.archive_dir == str(archive) and overlay.config.hidden_size == H
    assert overlay.prefetch_engine is not None
    # Every trained artifact was really loaded by the mount hook (nothing is randomly initialized).
    assert overlay.stage1_router.is_loaded and overlay.loaded_artifacts["router_sha256"] == art.router_sha256
    assert overlay.loaded_artifacts["sealed_dense_sha256"] == art.sealed_dense_sha256
    assert overlay.loaded_artifacts["manifest_seal_verified"] is True
    assert overlay.loaded_artifacts["pre_attn_tensors_applied"] == len(MOUNTED_LAYERS)
    assert site_hook.loaded_prm_artifacts()["router_sha256"] == art.router_sha256
    for key, value in art.router_state.items():
        assert torch.equal(overlay.stage1_router.state_dict()[key], value)
    for layer in MOUNTED_LAYERS:
        pkm = overlay.pkm_modules[str(layer)]
        for key, value in art.readers[layer].items():
            assert torch.equal(pkm.state_dict()[key], value), (layer, key)
        assert overlay.cappings[str(layer)].gamma_l is pkm.gamma and float(pkm.gamma) == 0.75
        assert torch.equal(overlay.centerers[str(layer)].ema_mean, art.centerers[layer]["ema_mean"])
        trained = art.pre_attn[f"decoder.layers.{layer}.self_attention.weight"]
        assert torch.equal(model.model.layers[layer].self_attn.weight, trained)  # pre_attn override took effect
    assert torch.equal(model.model.layers[26].self_attn.weight, torch.eye(H))  # unmounted layers untouched
    assert not any("prm" in name or "overlay" in name for name, _ in model.named_modules())
    assert not any("pkm" in k or "stage1" in k for k in model.state_dict())

    torch.manual_seed(0)
    T = 12
    input_ids = torch.randint(0, 1024, (T,))
    positions = torch.arange(T)
    with torch.no_grad():
        # PRM-V6 active + no PRM inputs: fail closed instead of silently serving the base model.
        with pytest.raises(RuntimeError, match="received no PRM inputs"):
            model(input_ids, positions, _batch())
        monkeypatch.delenv(site_hook.ENV_ENABLE_PRM)
        base = model(input_ids, positions, _batch())  # PRM off: plain forward
        monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
        forced = torch.tensor([[0, 1, 2, 3]] * T)
        mask = torch.ones(T, dtype=torch.bool)
        mask[:4] = False
        out = model(input_ids, positions, _batch(prm_stage1_bank_ids=forced, prm_active_mask=mask))
    last = overlay.__dict__["_yeto_last_routing"]
    assert last["delta_layers"] == list(MOUNTED_LAYERS)
    assert torch.equal(out[:4], base[:4]), "PRM-off system tokens must stay bit-identical"
    assert not torch.equal(out[4:], base[4:]), "PRM delta must reach the active tokens"
    assert torch.isfinite(out).all()

    # Model classes outside the PRM architecture list are untouched.
    assert "_yeto_prm_v6_patched" not in nn.Linear.__dict__
    site_hook.uninstall_runtime_hooks()
    assert "_yeto_prm_v6_patched" not in Model.__dict__


def test_prm_model_refuses_cuda_graphs(tmp_path, monkeypatch):
    """CUDA graph replay skips ForwardBatch.init_new and the Python forward: PRM-V6 needs --disable-cuda-graph."""
    archive = make_archive(tmp_path, num_banks=4, zero=False)
    art = make_trained_artifacts(tmp_path, archive)
    monkeypatch.setenv(site_hook.ENV_ARG_PREFIX + "PRM_ARCHIVE_DIR", str(archive))
    server_args_mod = make_fake_server_args_module()
    site_hook.install_runtime_hooks({site_hook.TARGET_SERVER_ARGS: server_args_mod})

    # The parsed flag is mirrored for spawned schedulers (which may lack the global server args).
    with_graphs = server_args_mod.prepare_server_args(
        ["--enable-prm-v6", "--prm-archive-dir", str(archive), *artifact_cli(art)])
    assert with_graphs.disable_cuda_graph is False and os.environ[site_hook.ENV_DISABLE_CUDA_GRAPH] == "0"
    assert not site_hook.cuda_graph_disabled()
    with pytest.raises(RuntimeError, match="--disable-cuda-graph"):
        site_hook.assert_cuda_graph_disabled()

    class Model(KimiK31ForConditionalGeneration):
        pass

    site_hook.patch_model_class_for_prm_v6(Model)
    with pytest.raises(RuntimeError, match=r"CUDA graphs are on.*Relaunch the sampler with --disable-cuda-graph"):
        Model()  # refused before the original __init__ (the weight load)

    no_graphs = server_args_mod.prepare_server_args(
        ["--enable-prm-v6", "--prm-archive-dir", str(archive), "--disable-cuda-graph", *artifact_cli(art)])
    assert no_graphs.disable_cuda_graph is True and os.environ[site_hook.ENV_DISABLE_CUDA_GRAPH] == "1"
    model = Model()
    assert isinstance(model.__dict__[site_hook.OVERLAY_ATTR], KimiK31PRMModelOverlay)

    # The global SGLang server args, when present, decide over the environment mirror.
    monkeypatch.setattr(server_args_mod, "get_global_server_args", lambda: with_graphs)
    monkeypatch.setitem(sys.modules, site_hook.TARGET_SERVER_ARGS, server_args_mod)
    assert not site_hook.cuda_graph_disabled()
    with pytest.raises(RuntimeError, match="--disable-cuda-graph"):
        Model()
    monkeypatch.setattr(server_args_mod, "get_global_server_args", lambda: no_graphs)
    assert site_hook.cuda_graph_disabled() and site_hook.OVERLAY_ATTR in Model().__dict__
    # PRM-V6 off: CUDA graphs are none of its business.
    monkeypatch.setattr(server_args_mod, "get_global_server_args", lambda: SimpleNamespace(disable_cuda_graph=False))
    os.environ.pop(site_hook.ENV_ENABLE_PRM)  # set by from_cli_args; the autouse fixture restores the env
    assert site_hook.OVERLAY_ATTR not in Model().__dict__


def test_prm_model_refuses_active_radix_cache(tmp_path, monkeypatch):
    """Fail closed against unwrapped UnifiedRadixCache / PureSWA / LMCache / FlexKV when radix cache is on."""
    archive = make_archive(tmp_path, num_banks=4, zero=False)
    art = make_trained_artifacts(tmp_path, archive)
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    monkeypatch.setenv(site_hook.ENV_DISABLE_CUDA_GRAPH, "1")
    monkeypatch.setenv(site_hook.ENV_ARG_PREFIX + "PRM_ARCHIVE_DIR", str(archive))
    monkeypatch.setenv(site_hook.ENV_ARG_PREFIX + "PRM_ROUTER_PATH", art.router_path)
    monkeypatch.setenv(site_hook.ENV_ARG_PREFIX + "PRM_SEALED_DENSE_PATH", art.sealed_dense_path)
    monkeypatch.setenv(site_hook.ENV_ARG_PREFIX + "PRM_SEALED_SHA256_PATH", art.sealed_sha256_path)

    server_args_mod = make_fake_server_args_module()
    site_hook.install_runtime_hooks({site_hook.TARGET_SERVER_ARGS: server_args_mod})

    class Model(KimiK31ForConditionalGeneration):
        pass

    site_hook.patch_model_class_for_prm_v6(Model)

    # Without ENV_DISABLE_RADIX_CACHE / --disable-radix-cache: refused before weight load.
    with pytest.raises(RuntimeError, match="radix prefix caching is not disabled"):
        Model()

    # Programmatic ServerArgs with disable_radix_cache=False (bypassing from_cli_args): refused.
    with_radix = server_args_mod.ServerArgs(disable_cuda_graph=True, disable_radix_cache=False)
    monkeypatch.setattr(server_args_mod, "get_global_server_args", lambda: with_radix)
    monkeypatch.setitem(sys.modules, site_hook.TARGET_SERVER_ARGS, server_args_mod)
    with pytest.raises(RuntimeError, match="radix prefix caching is not disabled"):
        Model()

    # Conflicting backend even if disable_radix_cache=True: refused.
    with_backend = server_args_mod.ServerArgs(
        disable_cuda_graph=True, disable_radix_cache=True, radix_cache_backend="flexkv"
    )
    monkeypatch.setattr(server_args_mod, "get_global_server_args", lambda: with_backend)
    with pytest.raises(RuntimeError, match="--radix-cache-backend='flexkv'"):
        Model()

    # Forced/configured disable_radix_cache=True with no conflicting backend: allowed.
    no_radix = server_args_mod.ServerArgs(disable_cuda_graph=True, disable_radix_cache=True)
    monkeypatch.setattr(server_args_mod, "get_global_server_args", lambda: no_radix)
    assert site_hook.OVERLAY_ATTR in Model().__dict__

    # Explicit opt-out escape hatch works when needed.
    monkeypatch.setattr(server_args_mod, "get_global_server_args", lambda: with_radix)
    monkeypatch.setenv(site_hook.ENV_ALLOW_UNPATCHED_CACHE, "1")
    assert site_hook.OVERLAY_ATTR in Model().__dict__


def test_overlay_step0_zero_table_is_bit_exact(tmp_path):
    archive = make_archive(tmp_path, num_banks=4, zero=True, layers=[5, 7])
    model = KimiK31ForConditionalGeneration(num_layers=10)
    site_hook.patch_model_class_for_prm_v6(type(model), force_enable=False)
    cfg = KimiK31PRMV6Config(enabled=True, archive_dir=str(archive), hidden_size=H, num_banks=4, mounted_layers=(5, 7),
                             allow_uninitialized_for_test=True)
    overlay = site_hook.attach_prm_overlay_to_model(model, cfg, stage1_layer=1)
    assert site_hook.attach_prm_overlay_to_model(model, cfg) is overlay  # idempotent
    assert overlay.loaded_artifacts == {"archive_dir": str(archive)} and site_hook.loaded_prm_artifacts() == overlay.loaded_artifacts
    T = 10
    input_ids = torch.randint(0, 1024, (T,), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        base = model(input_ids, torch.arange(T), _batch())
        out = model(input_ids, torch.arange(T), _batch(prm_system_prefix_len=3))
    assert overlay.__dict__["_yeto_last_routing"]["delta_layers"] == [5, 7]
    assert torch.equal(out, base), "step-0 zero table must be bit-exact against the base model"


def test_online_stage1_routing_exports_meta_info_prm_routing(tmp_path):
    archive = make_archive(tmp_path, num_banks=8, zero=False, layers=[5, 7])
    art = make_trained_artifacts(tmp_path, archive, num_banks=8, layers=(5, 7))
    model = KimiK31ForConditionalGeneration(num_layers=10)
    site_hook.patch_model_class_for_prm_v6(type(model), force_enable=False)
    cfg = KimiK31PRMV6Config(enabled=True, archive_dir=str(archive), hidden_size=H, num_banks=8, mounted_layers=(5, 7),
                             router_path=art.router_path, sealed_dense_path=art.sealed_dense_path,
                             sealed_sha256_path=art.sealed_sha256_path)
    overlay = site_hook.attach_prm_overlay_to_model(model, cfg, stage1_layer=1)
    T, sys_len = 14, 4
    input_ids = torch.randint(0, 1024, (T,), generator=torch.Generator().manual_seed(11))
    turns = [(4, 8, 9), (9, 12, 14)]
    captured: dict[str, torch.Tensor] = {}
    handle = model.model.layers[1].register_forward_hook(
        lambda _m, _i, output: captured.__setitem__("h", (output[0] + output[1]).detach()))
    with torch.no_grad():
        base = model(input_ids, torch.arange(T), _batch())
        out = model(input_ids, torch.arange(T), _batch(prm_system_prefix_len=sys_len, prm_turn_boundaries=turns))
    handle.remove()
    last = overlay.__dict__["_yeto_last_routing"]
    assert last["delta_layers"] == [5, 7]
    # The online banks come from the loaded fitted router: the training-side formula on its state_dict.
    reference = Stage1Hyb13Router(hidden_size=H, num_banks=8)
    reference.load_state_dict(art.router_state)
    for (start, prompt_end, end), state in zip(turns, sorted(last["turn_states"], key=lambda st: st.turn_start)):
        pooled = captured["h"][start:prompt_end].to(torch.float32).mean(dim=0)
        z = torch.matmul(art.router_state["softwhite_proj"], pooled - art.router_state["softwhite_mean"])
        scores = torch.matmul(art.router_state["centroids"], torch.nn.functional.normalize(z, p=2, dim=-1))
        expected = torch.sort(torch.topk(scores + art.router_state["balance_bias"], k=4).indices).values
        assert torch.equal(state.bank_ids, expected)
        assert torch.equal(last["bank_ids"][start:end], expected.repeat(end - start, 1))
        assert torch.equal(reference.compute_turn_banks(input_ids, captured["h"], start, prompt_end), expected)
    assert site_hook.attest_prm_routing({}) == {
        "router_sha256": art.router_sha256, "sealed_dense_sha256": art.sealed_dense_sha256}
    assert torch.equal(out[:sys_len], base[:sys_len]) and not torch.equal(out[sys_len:], base[sys_len:])

    routing = site_hook.export_last_prm_routing(model)
    assert routing["system_prefix_len"] == sys_len and routing["seq_len"] == T
    assert routing["turn_spans"] == [[4, 9], [9, 14]]
    meta_info: dict[str, Any] = {}
    site_hook.inject_prm_routing_meta_info(meta_info, {"return_prm_routing": False}, routing)
    assert KEY_PRM_ROUTING not in meta_info
    site_hook.inject_prm_routing_meta_info(
        meta_info, {"sampling_params": {"custom_params": {"prm_v6": {"return_prm_routing": True}}}}, routing
    )
    meta = deserialize_opd_rollout_meta(meta_info, wave_active_banks=range(8))
    assert np.array_equal(meta.prm_active_mask, last["active_mask"].numpy())
    assert np.array_equal(meta.prm_stage1_bank_ids.astype(np.int64)[meta.prm_active_mask], last["bank_ids"].numpy()[meta.prm_active_mask])

    # Per-token export without spans (maximal runs) round-trips the same arrays.
    derived = site_hook.prm_routing_from_per_token(last["bank_ids"], last["active_mask"], sys_len)
    meta2 = deserialize_opd_rollout_meta({KEY_PRM_ROUTING: derived})
    assert np.array_equal(meta2.prm_stage1_bank_ids, meta.prm_stage1_bank_ids)


def test_enabled_prm_refuses_to_mount_without_valid_trained_artifacts(tmp_path):
    """Missing file / legacy router / incomplete or tampered dense state / unsealed archive: start-up fails."""
    archive = make_archive(tmp_path, num_banks=4, zero=True, layers=[5, 7])
    art = make_trained_artifacts(tmp_path, archive, num_banks=4, layers=(5, 7))
    good = dict(enabled=True, archive_dir=str(archive), hidden_size=H, num_banks=4, mounted_layers=(5, 7),
                router_path=art.router_path, sealed_dense_path=art.sealed_dense_path,
                sealed_sha256_path=art.sealed_sha256_path)

    def mount(**overrides):
        model = KimiK31ForConditionalGeneration(num_layers=10)
        overlay = site_hook.attach_prm_overlay_to_model(model, KimiK31PRMV6Config(**{**good, **overrides}), stage1_layer=1)
        return model, overlay

    model, overlay = mount()
    assert overlay.stage1_router.is_loaded and overlay.pre_attn_applied and site_hook.OVERLAY_ATTR in model.__dict__

    for overrides, exc, needle in (
        ({"router_path": None}, PRMArtifactError, "--prm-router-path is not set"),
        ({"sealed_dense_path": None}, PRMArtifactError, "--prm-sealed-dense-path is not set"),
        ({"archive_dir": None}, PRMArtifactError, "--prm-archive-dir is not set"),
        ({"router_path": str(tmp_path / "missing.pt")}, FileNotFoundError, "router file not found"),
        ({"sealed_dense_path": str(tmp_path / "missing.pt")}, FileNotFoundError, "sealed dense state file not found"),
        ({"router_sha256": "0" * 64}, ValueError, "SHA-256 mismatch"),
        ({"num_banks": 8}, PRMArtifactError, "centroids"),  # router fitted for another bank count
        ({"mounted_layers": (5, 7, 9)}, PRMArtifactError, r"no PKMLookaheadReader for layers \[9\]"),
    ):
        model = KimiK31ForConditionalGeneration(num_layers=10)
        with pytest.raises(exc, match=needle):
            site_hook.attach_prm_overlay_to_model(model, KimiK31PRMV6Config(**{**good, **overrides}), stage1_layer=1)
        assert site_hook.OVERLAY_ATTR not in model.__dict__  # nothing half-mounted

    # A version-1 router (log_priors, square projection) is refused, never loaded partially.
    legacy = tmp_path / "router_v1.pt"
    torch.save({"softwhite_mean": torch.zeros(H), "softwhite_proj": torch.eye(H), "centroids": torch.zeros(4, H),
                "log_priors": torch.zeros(4), "idf_weights": torch.empty(0)}, legacy)
    with pytest.raises(PRMArtifactError, match="no router_schema_version"):
        mount(router_path=str(legacy))

    # A dense state whose tensors differ from the training seal.
    tampered = tmp_path / "tampered.pt"
    payload = torch.load(art.sealed_dense_path, weights_only=True)
    payload["state"]["decoder.layers.5.prm_module.reader.k1"] += 1e-3
    payload.pop("sealed_dense_sha256")
    torch.save(payload, tampered)
    with pytest.raises(ValueError, match="SHA-256 mismatch against expected_sha256"):
        mount(sealed_dense_path=str(tampered))
    with pytest.raises(ValueError, match=r"SHA-256 mismatch against prm_manifest.json"):
        mount(sealed_dense_path=str(tampered), sealed_sha256_path=None)

    # An archive whose manifest carries no seal cannot be tied to the dense state.
    manifest_path = archive / "prm_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sealed_dense_sha256"] = None
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(PRMArtifactError, match="carries no sealed_dense_sha256"):
        mount()
    # ... and an unloaded router never routes, even if someone gets an overlay built in test mode.
    _, test_overlay = mount(router_path=None, sealed_dense_path=None, sealed_sha256_path=None,
                            allow_uninitialized_for_test=True)
    test_overlay.stage1_router.allow_uninitialized_for_test = False
    with pytest.raises(RuntimeError, match="refusing to route with an uninitialized router"):
        test_overlay.route_tokens(torch.arange(6), torch.randn(6, H), system_prefix_len=2)


def test_pre_attn_override_is_applied_survives_load_weights_and_is_verified(tmp_path):
    """load_pre_attn_override is really called at mount: the base model's pre_attn holds the trained values,
    SGLang's later ``load_weights`` cannot undo it silently, and a stale override stops the first forward."""
    archive = make_archive(tmp_path, num_banks=4, zero=True, layers=[5, 7])
    art = make_trained_artifacts(tmp_path, archive, num_banks=4, layers=(5, 7))

    class Model(KimiK31ForConditionalGeneration):
        def load_weights(self, weights=None):  # SGLang fills the base checkpoint after __init__
            with torch.no_grad():
                for layer in self.model.layers:
                    layer.self_attn.weight.copy_(torch.eye(H))

    base_model = KimiK31ForConditionalGeneration(num_layers=10)
    model = Model(num_layers=10)
    assert site_hook.patch_model_class_for_prm_v6(Model, force_enable=False) is True
    cfg = KimiK31PRMV6Config(enabled=True, archive_dir=str(archive), hidden_size=H, num_banks=4, mounted_layers=(5, 7),
                             router_path=art.router_path, sealed_dense_path=art.sealed_dense_path)
    overlay = site_hook.attach_prm_overlay_to_model(model, cfg, stage1_layer=1)
    trained = {layer: art.pre_attn[f"decoder.layers.{layer}.self_attention.weight"] for layer in (5, 7)}
    assert overlay.pre_attn_applied == {
        f"decoder.layers.{layer}.self_attention.weight": f"model.layers.{layer}.self_attn.weight" for layer in (5, 7)}
    for layer in range(10):
        expected = trained.get(layer, torch.eye(H))
        assert torch.equal(model.model.layers[layer].self_attn.weight, expected)

    T = 8
    ids = torch.randint(0, 1024, (T,), generator=torch.Generator().manual_seed(2))
    inactive = dict(prm_stage1_bank_ids=torch.zeros(T, 4, dtype=torch.long), prm_active_mask=torch.zeros(T, dtype=torch.bool))
    with torch.no_grad():
        base = base_model(ids, torch.arange(T), _batch())
        # PRM delta off for every token: the only difference to the base model is the trained pre_attn.
        out = model(ids, torch.arange(T), _batch(**inactive))
    assert not torch.equal(out, base)

    # The base weights are loaded after the mount: a direct overwrite is caught by the next first forward ...
    Model.load_weights.__wrapped__(model)
    overlay.__dict__["_yeto_pre_attn_verified"] = False
    assert torch.equal(model.model.layers[5].self_attn.weight, torch.eye(H))
    with torch.no_grad(), pytest.raises(PRMArtifactError, match="no longer hold the trained values"):
        model(ids, torch.arange(T), _batch(**inactive))
    # ... and the patched load_weights writes the override again.
    model.load_weights()
    assert torch.equal(model.model.layers[5].self_attn.weight, trained[5])
    with torch.no_grad():
        assert torch.equal(model(ids, torch.arange(T), _batch(**inactive)), out)

    # An override that does not fit the serving model is refused as a whole (nothing written).
    wide = tmp_path / "wide.pt"
    torch.save({"model.layers.5.self_attn.weight": torch.zeros(H, 2 * H)}, wide)
    fresh = KimiK31ForConditionalGeneration(num_layers=10)
    with pytest.raises(PRMArtifactError, match="has shape"):
        site_hook.attach_prm_overlay_to_model(
            fresh, dataclasses.replace(cfg, pre_attn_override_path=str(wide)), stage1_layer=1)
    assert torch.equal(fresh.model.layers[5].self_attn.weight, torch.eye(H))
    unmounted = tmp_path / "unmounted.pt"
    torch.save({"model.layers.6.self_attn.weight": torch.zeros(H, H)}, unmounted)
    with pytest.raises(ValueError, match="not in the 16 mounted layers"):
        site_hook.attach_prm_overlay_to_model(
            fresh, dataclasses.replace(cfg, pre_attn_override_path=str(unmounted)), stage1_layer=1)
    site_hook.uninstall_runtime_hooks()
    assert "__wrapped__" not in vars(Model.load_weights)


def test_model_not_mounted_when_prm_disabled(tmp_path):
    registry_mod = make_fake_registry_module(type("KimiK31ForConditionalGeneration", (KimiK31ForConditionalGeneration,), {}))
    site_hook.install_runtime_hooks({site_hook.TARGET_MODEL_REGISTRY: registry_mod})
    model_cls, _ = registry_mod.ModelRegistry.resolve_model_cls(["KimiK31ForConditionalGeneration"])
    model = model_cls(num_layers=4)
    assert site_hook.OVERLAY_ATTR not in model.__dict__
    T = 5
    ids = torch.arange(T)
    with torch.no_grad():
        assert torch.equal(model(ids, ids, _batch(prm_system_prefix_len=1)), model(ids, ids, _batch()))


# =============================================================================
# 4. sitecustomize gating and lazy arming
# =============================================================================
@pytest.mark.parametrize("flag,expected", [(None, 0), ("0", 0), ("true", 0), ("1", 1)])
def test_sitecustomize_gates_runtime_hooks_on_env(monkeypatch, flag, expected):
    calls: list[Any] = []
    monkeypatch.setattr(site_hook, "install_runtime_hooks", lambda *a, **k: calls.append((a, k)) or {})
    for name in ("YETO_DSV4_EXPERT_CLONE", "YETO_DSV4_CLONE_ONLY_LORA_PORTS", "YETO_DSV4_EXPERT_FULL_PORTS",
                 "YETO_PARTIAL_EXPERTS_SELECTION", "YETO_WEIGHT_UPDATE_NCCL_CHANNELS", "YETO_SGLANG_MXFP4_INPLACE",
                 "YETO_TMS_POST_PAUSE_IDLE_S"):
        monkeypatch.delenv(name, raising=False)
    if flag is None:
        monkeypatch.delenv(site_hook.ENV_INSTALL_RUNTIME, raising=False)
    else:
        monkeypatch.setenv(site_hook.ENV_INSTALL_RUNTIME, flag)
    runpy.run_path(str(ROOT / "sitecustomize.py"), run_name="_sitecustomize_prm_v6_test")
    assert len(calls) == expected
    if expected:
        assert calls[0] == ((), {})


def test_install_runtime_hooks_arms_lazy_import(tmp_path, monkeypatch):
    status = site_hook.install_runtime_hooks([site_hook.TARGET_RADIX_CACHE]) if site_hook.TARGET_RADIX_CACHE not in sys.modules else None
    if status is not None:
        assert status == {site_hook.TARGET_RADIX_CACHE: "armed"}
        assert any(isinstance(f, site_hook._PRMRuntimeFinder) for f in sys.meta_path)
    site_hook.uninstall_runtime_hooks()
    assert not any(isinstance(f, site_hook._PRMRuntimeFinder) for f in sys.meta_path)

    pkg = tmp_path / "prmfake_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "radix_cache.py").write_text(
        "class RadixCache:\n"
        "    def __init__(self, page_size=1):\n        self.page_size = page_size\n"
        "    def match_prefix(self, key):\n        return key\n"
        "    def insert(self, key, value=None):\n        return key\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    site_hook._arm_lazy_patch("prmfake_pkg.radix_cache", site_hook.patch_radix_cache_module)
    try:
        import importlib

        mod = importlib.import_module("prmfake_pkg.radix_cache")
        assert mod.RadixCache.__dict__.get("_yeto_prm_v6_patched") is True
        assert site_hook.ADAPTER_ATTR in mod.RadixCache().__dict__
        assert not any(isinstance(f, site_hook._PRMRuntimeFinder) for f in sys.meta_path)
    finally:
        sys.modules.pop("prmfake_pkg.radix_cache", None)
        sys.modules.pop("prmfake_pkg", None)


def test_legacy_install_still_gated(monkeypatch):
    site_hook.uninstall()
    assert not site_hook.install()
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    assert site_hook.install()
    site_hook.uninstall()


# =============================================================================
# 5. Image lock
# =============================================================================
def test_versions_lock_packs_sitecustomize_and_runner():
    lock = json.loads((ROOT / "docker/sampler-k31-prm/versions.lock.json").read_text())
    files = lock["overlay"]["files"]
    for rel in ("sitecustomize.py", "yeto/sglang_prm_v6/opd_rollout_runner.py", "yeto/sglang_prm_v6/site_hook.py"):
        assert rel in files
        assert f"/opt/yeto/src/{rel}" in lock["required_files"]
    assert lock["required_files"] == [f"/opt/yeto/src/{f}" for f in files]
    assert all((ROOT / f).is_file() for f in files)
    res = subprocess.run([str(ROOT / "docker/sampler-k31-prm/build.sh"), "--validate-lock"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "[validate-lock] OK" in res.stdout


# =============================================================================
# 6. OPD rollout runner end to end
# =============================================================================
L_MOE, TOPK, OUT_LEN = 4, 2, 6


def _mock_banks(primary: int) -> list[int]:
    return sorted({primary % 64, (primary + 1) % 64, (primary + 2) % 64, (primary + 3) % 64})


class _MockSGLang(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []
    lock = threading.Lock()
    attest: dict[str, str] = {}  # what a PRM-V6 server stamps: the artifacts it loaded

    def log_message(self, *args):  # silence
        pass

    def do_POST(self):
        assert self.path.endswith("/generate")
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.lock:
            self.calls.append({"path": self.path, "payload": payload})
        prm = payload["sampling_params"]["custom_params"]["prm_v6"]
        ids = payload["input_ids"]
        k = int(payload["rid"].split("#")[1])
        out = [(ids[-1] + 17 * (k + 1) + j) % 1000 for j in range(OUT_LEN)]
        seq_len = len(ids) + len(out)
        sys_len = prm["system_prefix_len"]
        primary = ids[sys_len]  # mock: the first content token names the primary bank
        banks = [70, 71, 72, 73] if primary == 63 else _mock_banks(primary)  # bank 70: outside wave
        experts = (np.arange((seq_len - 1) * L_MOE * TOPK) % 128).astype("<i4")
        body = {
            "output_ids": out,
            "meta_info": {
                "prm_routing": {
                    "system_prefix_len": sys_len,
                    "seq_len": seq_len,
                    "turn_spans": [[sys_len, seq_len]],
                    "stage1_banks": [banks],
                    **self.attest,
                },
                "routed_experts": base64.b64encode(experts.tobytes()).decode(),
            },
        }
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def mock_sglang():
    _MockSGLang.calls = []
    _MockSGLang.attest = {}
    class _Server(ThreadingHTTPServer):
        request_queue_size = 256  # 12 groups x concurrency in flight
        daemon_threads = True

    server = _Server(("127.0.0.1", 0), _MockSGLang)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _prompts(primaries, sys_len=3):
    modes = ["thinking", "non_thinking", "code_math", "agent_tool"]
    return [
        OPDPromptSpec(
            prompt_id=f"p{i}",
            prompt_token_ids=[11, 12, 13][:sys_len] + [b] + [200 + i, 300 + i],
            mode=modes[i % 4],
            primary_bank_id=b,
            system_prefix_len=sys_len,
        )
        for i, b in enumerate(primaries)
    ]


def test_opd_rollout_runner_end_to_end_12_groups(tmp_path, mock_sglang):
    endpoints = [f"{mock_sglang}/group{g}" for g in range(12)]  # 24 nodes = 12 x (2x8 B200)
    primaries = list(range(0, 60, 2)) + [63]  # p30 routes outside the wave -> rejected
    cfg = OPDRolloutConfig(
        endpoints=endpoints,
        output_dir=str(tmp_path / "opd"),
        wave_id=1,
        wave_active_banks=tuple(range(64)),
        n_samples=2,
        concurrency_per_endpoint=3,
        num_moe_layers=L_MOE,
        moe_topk=TOPK,
        retry_backoff_s=0.0,
    )
    summary = OPDRolloutRunner(cfg).run(_prompts(primaries))

    # Every request carried the PRM / R3 switches and the salt namespace.
    assert len(_MockSGLang.calls) == 2 * len(primaries)
    for call in _MockSGLang.calls:
        p = call["payload"]
        assert p["return_routed_experts"] is True and p["return_prm_routing"] is True
        assert p["extra_key"].startswith("prm_v6|w=1|sys=3|sha256=")
        assert p["sampling_params"]["custom_params"]["prm_v6"]["cache_salt"] == p["extra_key"]
    assert {c["path"].split("/")[1] for c in _MockSGLang.calls} == {f"group{g}" for g in range(12)}

    records = list(iter_opd_replay_jsonl(tmp_path / "opd" / OPD_REPLAY_JSONL))
    assert len(records) == 2 * (len(primaries) - 1)
    assert len({r["sample_id"] for r in records}) == len(records)
    for r in records:
        assert tuple(r.keys()) == OPD_REPLAY_FIELDS
        validate_opd_replay_record(r, range(64))
        assert len(r["token_ids"]) == 6 + OUT_LEN and r["turn_spans"] == [[3, 12]]
        assert r["prm_active_mask"] == [False] * 3 + [True] * 9
        assert decode_routed_experts(r["routed_experts"]).shape == (11, L_MOE, TOPK)
        assert r["prm_stage1_bank_ids"][5] == _mock_banks(r["primary_bank_id"])

    assert summary["records_total"] == len(records) and summary["records_rejected"] == 2
    assert summary["reject_reasons"] == {"bank_out_of_wave": 2}
    assert summary["num_endpoint_groups"] == 12
    assert sum(g["requested"] for g in summary["endpoint_groups"]) == 2 * len(primaries)
    assert all(g["requested"] > 0 for g in summary["endpoint_groups"])
    # Coverage recomputed from the JSONL matches the report.
    active = Counter()
    for r in records:
        for b in set(x for row, m in zip(r["prm_stage1_bank_ids"], r["prm_active_mask"]) if m for x in row):
            active[b] += sum(1 for row, m in zip(r["prm_stage1_bank_ids"], r["prm_active_mask"]) if m and b in row)
    cov = summary["bank_coverage"]
    assert len(cov) == 64
    assert all(cov[str(b)]["active_tokens"] == active.get(b, 0) for b in range(64))
    assert cov["0"]["primary_samples"] == 2 and cov["0"]["primary_routed_tokens"] == 18
    assert summary["banks_without_active_tokens"] == [b for b in range(64) if active.get(b, 0) == 0]
    assert summary["mode_sample_counts"]["thinking"] > 0 and not summary["coverage_ok"]
    on_disk = json.loads((tmp_path / "opd" / OPD_SUMMARY_JSON).read_text())
    assert on_disk["bank_coverage"] == cov

    # Resume after a crash that tore the last line: no duplicates, nothing resampled.
    path = tmp_path / "opd" / OPD_REPLAY_JSONL
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"sample_id": "torn')
    _MockSGLang.calls = []
    again = OPDRolloutRunner(cfg).run(_prompts(primaries))
    assert again["records_resumed"] == len(records) and again["records_total"] == len(records)
    assert len(_MockSGLang.calls) == 2  # only the two rejected samples are retried
    assert len(list(iter_opd_replay_jsonl(path))) == len(records)


def test_opd_rollout_runner_b64_and_failures(tmp_path, mock_sglang):
    cfg = OPDRolloutConfig(
        endpoints=[mock_sglang, "http://127.0.0.1:9"],  # group 1 is unreachable
        output_dir=str(tmp_path / "opd"),
        wave_active_banks=tuple(range(64)),
        n_samples=1,
        num_moe_layers=L_MOE,
        moe_topk=TOPK,
        routed_experts_encoding="b64",
        max_retries=1,
        retry_backoff_s=0.0,
        request_timeout_s=5.0,
        resume=False,
    )
    summary = OPDRolloutRunner(cfg).run(_prompts([4, 8, 12, 16]))
    records = list(iter_opd_replay_jsonl(tmp_path / "opd" / OPD_REPLAY_JSONL))
    assert len(records) == 2 and summary["reject_reasons"] == {"request_failed": 2}
    field = records[0]["routed_experts"]
    assert field["encoding"] == "b64_le_int32" and field["shape"] == [11, L_MOE, TOPK]
    validate_opd_replay_record(records[0], range(64))

    # A wrong MoE geometry is rejected, never written.
    bad = OPDRolloutRunner(dataclasses.replace(cfg, endpoints=[mock_sglang], num_moe_layers=5, output_dir=str(tmp_path / "bad")))
    assert bad.run(_prompts([4]))["reject_reasons"] == {"routed_experts_shape": 1}


def test_opd_rollout_runner_cli_with_stratifier_plan(tmp_path, mock_sglang):
    plan = {
        "wave_id": 1,
        "shards": [
            {
                "shard_id": s,
                "prompts": [
                    {
                        "prompt_id": f"s{s}p{j}",
                        "mode": "code_math",
                        "token_count": 6,
                        "primary_bank": 8 * s + j,
                        "prompt_text": "",
                        "metadata": {"prompt_token_ids": [11, 12, 13, 8 * s + j, 5, 6], "system_prefix_len": 3},
                    }
                    for j in range(2)
                ],
            }
            for s in range(3)
        ],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    out = tmp_path / "cli"
    art = make_trained_artifacts(tmp_path, layers=(27,))
    _MockSGLang.attest = {"router_sha256": art.router_sha256, "sealed_dense_sha256": art.sealed_dense_sha256}
    cli = [
        "--endpoints", ",".join(f"{mock_sglang}/g{g}" for g in range(3)),
        "--prompts", str(plan_path),
        "--output-dir", str(out),
        "--wave-active-banks", "0-23",
        "--n-samples", "2",
        "--num-moe-layers", str(L_MOE),
        "--moe-topk", str(TOPK),
    ]  # fmt: skip
    # An OPD run never starts without the fitted router and the sealed dense state.
    for partial in (cli, cli + ["--prm-router-path", art.router_path]):
        with pytest.raises(SystemExit) as excinfo:
            runner_main(partial)
        assert excinfo.value.code == 2 and not out.exists()
    with pytest.raises(FileNotFoundError, match="router file not found"):
        runner_main(cli + ["--prm-router-path", str(tmp_path / "nope.pt"), "--prm-sealed-dense-path", art.sealed_dense_path])
    assert len(_MockSGLang.calls) == 0
    rc = runner_main(cli + artifact_cli(art))
    summary = json.loads((out / OPD_SUMMARY_JSON).read_text())
    assert summary["prm_artifacts"] == {
        "router_path": art.router_path, "router_sha256": art.router_sha256,
        "sealed_dense_path": art.sealed_dense_path, "sealed_dense_sha256": art.sealed_dense_sha256}
    assert summary["records_total"] == 12 and summary["records_rejected"] == 0
    assert rc == 2  # banks 0..23 are not all covered -> coverage gate exit code
    groups = {g["group"]: g["requested"] for g in summary["endpoint_groups"]}
    assert groups == {0: 4, 1: 4, 2: 4}  # stratifier shard i -> endpoint group i


# =============================================================================
# 7. HTTP response channel: Req.customized_info -> meta_info["prm_routing"]
# =============================================================================
class FakeReq:
    """The Req fields SGLang's output path reads."""

    def __init__(self, rid, input_ids, sampling_params):
        self.rid = rid
        self.origin_input_ids = list(input_ids)
        self.output_ids: list[int] = []
        self.sampling_params = SimpleNamespace(custom_params=(sampling_params or {}).get("custom_params"))
        self.customized_info = None
        self.send_token_offset = 0
        self._finished = False

    def finished(self):
        return self._finished


def make_fake_output_classes():
    """SchedulerOutputStreamer.stream_output / TokenizerManager._handle_batch_output with SGLang's
    customized_info logic (scheduler_components/output_streamer.py + tokenizer_manager.py)."""

    class SchedulerOutputStreamer:
        def __init__(self, is_generation: bool = True):
            self.is_generation = is_generation
            self.sent = []

        def stream_output(self, reqs, return_logprob, skip_req=None):
            if self.is_generation:
                self._stream_output_generation(reqs, return_logprob, skip_req=skip_req)

        def _stream_output_generation(self, reqs, return_logprob, skip_req=None, is_idle_batch=False):
            rids, output_ids, customized_info = [], [], {}
            for req in reqs:
                if req is skip_req or not req.finished():
                    continue
                output_ids_ = req.output_ids
                send_token_offset = req.send_token_offset
                rids.append(req.rid)
                output_ids.append(output_ids_[send_token_offset:])
                req.send_token_offset = len(output_ids_)
                if req.customized_info is not None:
                    for k, v in req.customized_info.items():
                        customized_info.setdefault(k, []).append(v[send_token_offset : len(output_ids_)])
            self.sent.append(SimpleNamespace(rids=rids, output_ids=output_ids, customized_info=customized_info))

    class TokenizerManager:
        def __init__(self):
            self.outputs = {}

        def _handle_batch_output(self, recv_obj):
            for i, rid in enumerate(recv_obj.rids):
                meta_info = {"id": rid}
                if getattr(recv_obj, "customized_info", None):
                    for k, v in recv_obj.customized_info.items():
                        meta_info[k] = v[i]
                self.outputs[rid] = {"output_ids": recv_obj.output_ids[i], "meta_info": meta_info}

    return SchedulerOutputStreamer, TokenizerManager


def test_target_scheduler_output_points_to_real_output_streamer_module():
    assert site_hook.TARGET_SCHEDULER_OUTPUT == "sglang.srt.managers.scheduler_components.output_streamer"
    assert site_hook.TARGET_SCHEDULER_OUTPUT in site_hook.DEFAULT_TARGET_MODULES
    assert site_hook.TARGET_SCHEDULER_OUTPUT in site_hook.SCHEDULER_TARGET_MODULES


def test_real_sglang_output_streamer_hook_if_importable():
    try:
        import sglang.srt.managers.scheduler_components.output_streamer as real
    except Exception as exc:  # pragma: no cover - environment without sglang 0.5.x output_streamer
        pytest.skip(f"sglang.srt.managers.scheduler_components.output_streamer not importable: {exc}")
    assert hasattr(real, "SchedulerOutputStreamer")
    original_stream = real.SchedulerOutputStreamer.__dict__["stream_output"]
    status = site_hook.install_runtime_hooks({site_hook.TARGET_SCHEDULER_OUTPUT: real})
    assert status[site_hook.TARGET_SCHEDULER_OUTPUT] in ("patched", "already-patched")
    assert site_hook.missing_runtime_hooks() == {}
    site_hook.uninstall_runtime_hooks()
    assert real.SchedulerOutputStreamer.__dict__["stream_output"] is original_stream


def test_response_channel_lands_prm_routing_in_meta_info(monkeypatch):
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    sched_cls, tok_cls = make_fake_output_classes()
    assert site_hook.patch_response_meta_info_for_prm_v6(sched_cls, tok_cls) is True
    assert site_hook.patch_response_meta_info_for_prm_v6(sched_cls, tok_cls) is False  # idempotent
    scheduler, tokenizer = sched_cls(), tok_cls()

    ctx = {"system_prefix_len": 3, "turn_spans": [[3, 6]], "stage1_banks": [[9, 2, 5, 1]], "return_prm_routing": True}
    prm_req = FakeReq("a", [11, 12, 13, 1, 2, 3], {"custom_params": {"prm_v6": ctx}})
    plain_req = FakeReq("b", [11, 12, 13, 4], {})  # unflagged request in the same batch
    unrequested = FakeReq("c", [11, 12, 13, 5, 6, 7], {"custom_params": {"prm_v6": dict(ctx, return_prm_routing=False)}})
    for req, out in ((prm_req, [7, 8, 9, 10]), (plain_req, [1]), (unrequested, [2, 3])):
        req.output_ids, req._finished = out, True
    scheduler.stream_output([prm_req, plain_req, unrequested], False)
    tokenizer._handle_batch_output(scheduler.sent[-1])

    meta = tokenizer.outputs["a"]["meta_info"]
    assert meta[KEY_PRM_ROUTING] == {
        "system_prefix_len": 3,
        "seq_len": 10,
        "turn_spans": [[3, 10]],  # the OPD turn extends over its generated answer
        "stage1_banks": [[1, 2, 5, 9]],
    }
    decoded = deserialize_opd_rollout_meta(meta, wave_active_banks=range(64))
    assert decoded.prm_active_mask.tolist() == [False] * 3 + [True] * 7
    assert tokenizer.outputs["b"]["meta_info"][KEY_PRM_ROUTING] is None  # aligned padding, no payload
    assert tokenizer.outputs["c"]["meta_info"][KEY_PRM_ROUTING] is None

    # An explicit forward-side routing wins over the context banks (also verify keyword reqs= call).
    req = FakeReq("d", [11, 12, 13, 1], {"custom_params": {"prm_v6": {"system_prefix_len": 3, "turn_spans": [[3, 4]], "return_prm_routing": True}}})
    req.output_ids, req._finished = [5, 6], True
    assert site_hook.prm_routing_for_request(req) is None  # banks unknown: nothing fabricated
    site_hook.set_request_prm_routing(req, {"system_prefix_len": 3, "seq_len": 6, "turn_spans": [[3, 6]], "stage1_banks": [[0, 1, 2, 3]]})
    scheduler.stream_output(reqs=[req], return_logprob=False)
    tokenizer._handle_batch_output(scheduler.sent[-1])
    assert tokenizer.outputs["d"]["meta_info"][KEY_PRM_ROUTING]["stage1_banks"] == [[0, 1, 2, 3]]

    site_hook.uninstall_runtime_hooks()
    assert "_yeto_prm_v6_patched" not in sched_cls.__dict__ and "_yeto_prm_v6_patched" not in tok_cls.__dict__


def test_response_channel_feeds_opd_rollout_runner(tmp_path, monkeypatch):
    """Runner -> (request through the patched scheduler/tokenizer output path) -> JSONL."""
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    sched_mod, tok_mod = ModuleType("fake_output_streamer"), ModuleType("fake_tok_mgr")
    sched_mod.SchedulerOutputStreamer, tok_mod.TokenizerManager = make_fake_output_classes()
    status = site_hook.install_runtime_hooks(
        {site_hook.TARGET_SCHEDULER_OUTPUT: sched_mod, site_hook.TARGET_TOKENIZER_MANAGER: tok_mod}
    )
    assert set(status.values()) == {"patched"}
    site_hook.assert_runtime_hooks_complete()
    scheduler, tokenizer = sched_mod.SchedulerOutputStreamer(), tok_mod.TokenizerManager()
    lock = threading.Lock()

    def transport(endpoint, payload, timeout_s):
        assert payload["return_prm_routing"] is True and payload["return_routed_experts"] is True
        req = FakeReq(payload["rid"], payload["input_ids"], payload["sampling_params"])
        req.output_ids = [(req.origin_input_ids[-1] + j) % 1000 for j in range(OUT_LEN)]
        req._finished = True
        with lock:
            scheduler.stream_output([req], False)
            tokenizer._handle_batch_output(scheduler.sent[-1])
            out = tokenizer.outputs[req.rid]
        seq_len = len(req.origin_input_ids) + len(req.output_ids)
        experts = (np.arange((seq_len - 1) * L_MOE * TOPK) % 64).astype("<i4")
        out["meta_info"]["routed_experts"] = base64.b64encode(experts.tobytes()).decode()
        return out

    prompts = _prompts([4, 8, 12])
    for p in prompts:
        p.stage1_banks = [_mock_banks(p.primary_bank_id)]  # OPD wave-forced banks
    cfg = OPDRolloutConfig(
        endpoints=["sched://g0", "sched://g1"],
        output_dir=str(tmp_path / "opd"),
        wave_active_banks=tuple(range(64)),
        n_samples=2,
        num_moe_layers=L_MOE,
        moe_topk=TOPK,
        resume=False,
    )
    summary = OPDRolloutRunner(cfg, transport=transport).run(prompts)
    assert summary["records_rejected"] == 0 and summary["records_total"] == 6
    records = list(iter_opd_replay_jsonl(tmp_path / "opd" / OPD_REPLAY_JSONL))
    for r in records:
        validate_opd_replay_record(r, range(64))
        assert r["turn_spans"] == [[3, 12]] and r["prm_stage1_bank_ids"][-1] == _mock_banks(r["primary_bank_id"])
    assert summary["bank_coverage"]["4"]["primary_routed_tokens"] == 18


# =============================================================================
# 8. OPD sampling reuses the loaded fitted router and the sealed dense state
# =============================================================================
def test_opd_sampler_launch_flags_always_carry_router_and_sealed_dense(tmp_path, capsys):
    art = make_trained_artifacts(tmp_path, layers=(27,))
    cfg = OPDRolloutConfig(
        endpoints=["http://x"], output_dir=str(tmp_path / "o"), wave_active_banks=tuple(range(64)),
        prm_router_path=art.router_path, prm_sealed_dense_path=art.sealed_dense_path,
        prm_sealed_sha256_path=art.sealed_sha256_path, prm_archive_dir="/workspace/prm_waves/wave_1",
    )
    flags = sglang_prm_server_args(cfg)
    assert flags == OPDRolloutRunner(cfg).server_prm_args()
    assert flags[0] == "--enable-prm-v6" and "--disable-cuda-graph" in flags
    assert flags[flags.index("--prm-router-path") + 1] == art.router_path
    assert flags[flags.index("--prm-sealed-dense-path") + 1] == art.sealed_dense_path
    assert flags[flags.index("--prm-sealed-sha256-path") + 1] == art.sealed_sha256_path
    assert flags[flags.index("--prm-active-banks") + 1] == "0-63"
    assert flags[flags.index("--prm-radix-mode") + 1] == "salt"
    # The flags parse on the patched SGLang ServerArgs and reach the model mount config unchanged.
    mod = make_fake_server_args_module()
    site_hook.install_runtime_hooks({site_hook.TARGET_SERVER_ARGS: mod})
    archive_dir = tmp_path / "wave"
    archive_dir.mkdir()
    flags[flags.index("--prm-archive-dir") + 1] = str(archive_dir)
    mounted = KimiK31PRMV6Config.from_server_args(mod.prepare_server_args(flags))
    assert (mounted.router_path, mounted.sealed_dense_path) == (art.router_path, art.sealed_dense_path)
    assert mounted.active_banks == tuple(range(64)) and mounted.must_load_trained_artifacts

    for missing in ({"prm_router_path": ""}, {"prm_sealed_dense_path": ""}):
        with pytest.raises(ValueError, match="cannot be started without"):
            sglang_prm_server_args(dataclasses.replace(cfg, **missing))
        with pytest.raises(ValueError, match="cannot be started without"):
            OPDRolloutRunner(dataclasses.replace(cfg, **missing))
    # A seal that does not match the dense state stops the run before any request.
    bad_seal = tmp_path / "bad_seal.json"
    bad_seal.write_text(json.dumps({"sha256": {name: "0" * 64 for name in art.digests}}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        OPDRolloutRunner(dataclasses.replace(cfg, prm_sealed_sha256_path=str(bad_seal)))

    rc = runner_main(["--endpoints", "http://x", "--prompts", "unused.jsonl", "--output-dir", str(tmp_path / "p"),
                      "--print-sglang-prm-args", *artifact_cli(art)])
    printed = json.loads(capsys.readouterr().out)
    assert rc == 0 and printed[:5] == [
        "--enable-prm-v6", "--prm-router-path", art.router_path, "--prm-sealed-dense-path", art.sealed_dense_path]


def test_opd_runner_rejects_samples_not_routed_by_the_loaded_fitted_router(tmp_path, mock_sglang):
    art = make_trained_artifacts(tmp_path, layers=(27,))
    other = make_trained_artifacts(tmp_path, layers=(27,), seed=1)
    assert other.router_sha256 != art.router_sha256 and other.sealed_dense_sha256 != art.sealed_dense_sha256

    def run(name, prompts):
        cfg = OPDRolloutConfig(
            endpoints=[mock_sglang], output_dir=str(tmp_path / name), wave_active_banks=tuple(range(64)), n_samples=1,
            num_moe_layers=L_MOE, moe_topk=TOPK, resume=False,
            prm_router_path=art.router_path, prm_sealed_dense_path=art.sealed_dense_path,
        )
        return OPDRolloutRunner(cfg).run(prompts)

    good = {"router_sha256": art.router_sha256, "sealed_dense_sha256": art.sealed_dense_sha256}
    _MockSGLang.attest = dict(good)
    ok = run("ok", _prompts([4, 8]))
    assert ok["records_total"] == 2 and ok["records_rejected"] == 0 and ok["prm_artifacts"]["router_sha256"] == art.router_sha256

    # Server routed online with another (or no) router: prompts without pre-filled stage1_banks are rejected.
    for attest in (dict(good, router_sha256=other.router_sha256), {"sealed_dense_sha256": art.sealed_dense_sha256}):
        _MockSGLang.attest = attest
        forced = _prompts([4])[0]
        forced.stage1_banks = [_mock_banks(4)]
        mixed = run("router", [forced] + _prompts([4, 8])[1:])
        assert mixed["records_total"] == 1 and mixed["reject_reasons"] == {"router_attestation": 1}
    # Server loaded another sealed dense state, or attests nothing (random initialization): nothing is kept.
    for attest in (dict(good, sealed_dense_sha256=other.sealed_dense_sha256), {}):
        _MockSGLang.attest = attest
        forced = _prompts([4])[0]
        forced.stage1_banks = [_mock_banks(4)]
        none = run("dense", [forced] + _prompts([4, 8])[1:])
        assert none["records_total"] == 0 and none["reject_reasons"] == {"sealed_dense_attestation": 2}


def test_response_channel_stamps_the_loaded_artifacts(tmp_path, monkeypatch):
    """The scheduler output path attests the router / dense state the mounted overlay really loaded."""
    archive = make_archive(tmp_path, num_banks=4, zero=True, layers=[5, 7])
    art = make_trained_artifacts(tmp_path, archive, num_banks=4, layers=(5, 7))
    model = KimiK31ForConditionalGeneration(num_layers=10)
    cfg = KimiK31PRMV6Config(enabled=True, archive_dir=str(archive), hidden_size=H, num_banks=4, mounted_layers=(5, 7),
                             router_path=art.router_path, sealed_dense_path=art.sealed_dense_path)
    site_hook.attach_prm_overlay_to_model(model, cfg, stage1_layer=1)
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    sched_cls, tok_cls = make_fake_output_classes()
    site_hook.patch_response_meta_info_for_prm_v6(sched_cls, tok_cls)
    scheduler, tokenizer = sched_cls(), tok_cls()
    ctx = {"system_prefix_len": 3, "turn_spans": [[3, 6]], "stage1_banks": [[3, 2, 1, 0]], "return_prm_routing": True}
    req = FakeReq("a", [11, 12, 13, 1, 2, 3], {"custom_params": {"prm_v6": ctx}})
    req.output_ids, req._finished = [7, 8], True
    scheduler.stream_output([req], False)
    tokenizer._handle_batch_output(scheduler.sent[-1])
    routing = tokenizer.outputs["a"]["meta_info"][KEY_PRM_ROUTING]
    assert routing["router_sha256"] == art.router_sha256 and routing["sealed_dense_sha256"] == art.sealed_dense_sha256
    assert deserialize_opd_rollout_meta({KEY_PRM_ROUTING: routing}).stage1_banks == [[0, 1, 2, 3]]
    site_hook.detach_prm_overlay_from_model(model)
    assert site_hook.loaded_prm_artifacts() == {} and site_hook.attest_prm_routing({}) == {}


def test_assert_runtime_hooks_complete_fails_closed_on_lazy_untriggered_and_missing_modules(tmp_path, monkeypatch):
    """Fail-closed: unpatched/missing target modules, missing classes, or untriggered lazy hooks must raise."""
    # 1. Calling assert_runtime_hooks_complete without installing any hooks fails when PRM is enabled.
    site_hook.assert_runtime_hooks_complete()  # PRM-V6 off: no-op
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    with pytest.raises(RuntimeError, match=r"sglang\.srt\.managers\.scheduler_components\.output_streamer"):
        site_hook.assert_runtime_hooks_complete()

    # 2. Armed lazy hook for TARGET_SCHEDULER_OUTPUT that never triggered fails closed (cannot silently pass).
    monkeypatch.delenv(site_hook.ENV_ENABLE_PRM)
    monkeypatch.delitem(sys.modules, site_hook.TARGET_SCHEDULER_OUTPUT, raising=False)
    status = site_hook.install_runtime_hooks([site_hook.TARGET_SCHEDULER_OUTPUT])
    assert status == {site_hook.TARGET_SCHEDULER_OUTPUT: "armed"}
    site_hook.assert_runtime_hooks_complete()  # PRM-V6 off: fine
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    with pytest.raises(RuntimeError, match=r"output_streamer.*lazy hook"):
        site_hook.assert_runtime_hooks_complete()
    site_hook.uninstall_runtime_hooks()

    # 3. Module imported without expected SchedulerOutputStreamer class fails closed.
    empty_mod = ModuleType(site_hook.TARGET_SCHEDULER_OUTPUT)
    status = site_hook.install_runtime_hooks({site_hook.TARGET_SCHEDULER_OUTPUT: empty_mod})
    assert status == {site_hook.TARGET_SCHEDULER_OUTPUT: "missing"}
    assert f"{site_hook.TARGET_SCHEDULER_OUTPUT}.SchedulerOutputStreamer" in site_hook.missing_runtime_hooks()
    with pytest.raises(RuntimeError, match="SchedulerOutputStreamer"):
        site_hook.assert_runtime_hooks_complete()
    site_hook.uninstall_runtime_hooks()

    # 4. Lazy import of a real module path matching TARGET_SCHEDULER_OUTPUT patches on import and passes.
    pkg_root = tmp_path / "fake_sglang_tree"
    mod_dir = pkg_root / "sglang" / "srt" / "managers" / "scheduler_components"
    mod_dir.mkdir(parents=True)
    for rel in (
        "sglang",
        "sglang/srt",
        "sglang/srt/managers",
        "sglang/srt/managers/scheduler_components",
    ):
        (pkg_root / rel / "__init__.py").write_text("")
    (mod_dir / "output_streamer.py").write_text(
        "class SchedulerOutputStreamer:\n"
        "    def stream_output(self, reqs, return_logprob, skip_req=None):\n"
        "        return list(reqs)\n"
    )
    saved_sglang = {k: v for k, v in sys.modules.items() if k == "sglang" or k.startswith("sglang.")}
    for k in list(saved_sglang):
        sys.modules.pop(k, None)
    monkeypatch.syspath_prepend(str(pkg_root))
    try:
        import importlib

        status = site_hook.install_runtime_hooks([site_hook.TARGET_SCHEDULER_OUTPUT])
        assert status == {site_hook.TARGET_SCHEDULER_OUTPUT: "armed"}
        # Before import, lazy hook has not fired -> must fail closed even though module exists on sys.path!
        with pytest.raises(RuntimeError, match="lazy hook still pending"):
            site_hook.assert_runtime_hooks_complete()
        # Once imported, _PRMRuntimeFinder patches SchedulerOutputStreamer.stream_output -> passes!
        loaded = importlib.import_module(site_hook.TARGET_SCHEDULER_OUTPUT)
        assert loaded.SchedulerOutputStreamer.__dict__.get("_yeto_prm_v6_patched") is True
        assert hasattr(loaded.SchedulerOutputStreamer.stream_output, "__wrapped__")
        assert not any(isinstance(f, site_hook._PRMRuntimeFinder) for f in sys.meta_path)
        site_hook.assert_runtime_hooks_complete()

        # 5. Scheduler process (allow_deferred_tokenizer=True): passes when all 5 scheduler targets are
        # patched and tokenizer_manager exists as an importable spec, fails if output_streamer is missing
        # or tokenizer_manager does not exist.
        site_hook.uninstall_runtime_hooks()
        (pkg_root / "sglang" / "srt" / "managers" / "tokenizer_manager.py").write_text(
            "class TokenizerManager:\n    def _handle_batch_output(self, recv_obj):\n        return recv_obj\n"
        )
        server_mod = make_fake_server_args_module()
        radix_mod = make_fake_radix_module()
        reg_mod = make_fake_registry_module(type("KimiK31ForConditionalGeneration", (KimiK31ForConditionalGeneration,), {}))
        fb_mod = ModuleType("fake_fb")

        class _FB:
            @classmethod
            def init_new(cls, batch, runner):
                return cls()

        fb_mod.ForwardBatch = _FB
        site_hook.install_runtime_hooks({
            site_hook.TARGET_SERVER_ARGS: server_mod,
            site_hook.TARGET_RADIX_CACHE: radix_mod,
            site_hook.TARGET_MODEL_REGISTRY: reg_mod,
            site_hook.TARGET_SCHEDULER_OUTPUT: loaded,
            site_hook.TARGET_FORWARD_BATCH: fb_mod,
        })
        site_hook.install_runtime_hooks([site_hook.TARGET_TOKENIZER_MANAGER])
        # Direct call fails because tokenizer_manager lazy hook has not triggered yet:
        with pytest.raises(RuntimeError, match="tokenizer_manager.*lazy hook still pending"):
            site_hook.assert_runtime_hooks_complete()
        # Model.__init__ in Scheduler process allows deferred tokenizer_manager when its spec exists:
        site_hook.assert_runtime_hooks_complete(allow_deferred_tokenizer=True)
        # If tokenizer_manager module does not exist, even allow_deferred_tokenizer=True fails closed:
        (pkg_root / "sglang" / "srt" / "managers" / "tokenizer_manager.py").unlink()
        importlib.invalidate_caches()
        with pytest.raises(RuntimeError, match="tokenizer_manager.*target module not found"):
            site_hook.assert_runtime_hooks_complete(allow_deferred_tokenizer=True)
    finally:
        site_hook.uninstall_runtime_hooks()
        for k in [k for k in sys.modules if k == "sglang" or k.startswith("sglang.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_sglang)


def test_response_channel_legacy_scheduler_output_mixin_fallback(monkeypatch):
    """Explicitly passed legacy SchedulerOutputProcessorMixin.stream_output_generation still works."""
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")

    class SchedulerOutputProcessorMixin:
        def __init__(self):
            self.sent = []

        def stream_output_generation(self, reqs, return_logprob):
            self.sent.append([getattr(r, "customized_info", None) for r in reqs])

    assert site_hook.patch_response_meta_info_for_prm_v6(scheduler_output_cls=SchedulerOutputProcessorMixin) is True
    ctx = {"system_prefix_len": 3, "turn_spans": [[3, 6]], "stage1_banks": [[0, 1, 2, 3]], "return_prm_routing": True}
    req = FakeReq("legacy", [11, 12, 13, 1, 2, 3], {"custom_params": {"prm_v6": ctx}})
    req.output_ids, req._finished = [7, 8], True
    sched = SchedulerOutputProcessorMixin()
    sched.stream_output_generation([req], False)
    assert sched.sent[-1][0][site_hook.PRM_ROUTING_INFO_KEY][-1]["stage1_banks"] == [[0, 1, 2, 3]]
