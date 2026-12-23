"""PRM-V6 SGLang ForwardBatch producer, fail-closed forward and API-drift tolerant hooks.

* ``ForwardBatch.init_new`` writes per-token ``prm_stage1_bank_ids`` / ``prm_active_mask`` /
  ``prm_system_prefix_len`` from each request's ``custom_params["prm_v6"]`` context (forced
  banks), or the online Stage-1 inputs for a lone prefill, and refuses anything it cannot
  produce exactly.
* A PRM-mounted model forward with PRM-V6 active but no inputs raises; with PRM-V6 off it
  is the plain forward.
* Every SGLang internal a hook needs is looked up with ``getattr``: a missing one only warns
  at install time and is fatal only once ``--enable-prm-v6`` is active.
"""

from __future__ import annotations

import logging
import os
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from tests.test_sglang_prm_v6_runtime_hook import (
    FakeReq,
    H,
    KimiK31ForConditionalGeneration,
    make_archive,
)
from yeto.sglang_prm_v6 import site_hook
from yeto.sglang_prm_v6.kimi_k31_prm_v6 import KimiK31PRMV6Config


@pytest.fixture(autouse=True)
def _clean_runtime(monkeypatch):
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


def _req(rid: str, prompt: list[int], ctx: dict[str, Any] | None, output: list[int] | None = None) -> FakeReq:
    req = FakeReq(rid, prompt, {"custom_params": {"prm_v6": ctx}} if ctx is not None else {})
    req.output_ids = list(output or [])
    return req


CTX = {"system_prefix_len": 3, "turn_spans": [[3, 6]], "stage1_banks": [[9, 2, 5, 1]], "return_prm_routing": True}


# =============================================================================
# Pure producer
# =============================================================================
def test_forced_banks_for_a_mixed_extend_batch():
    prm = _req("a", [11, 12, 13, 1, 2, 3], CTX)
    plain = _req("b", [11, 12, 13, 4], None)
    out = site_hook.build_forward_batch_prm_inputs([prm, plain], [(0, 6), (0, 4)])
    assert out["prm_turn_boundaries"] is None and out["prm_system_prefix_len"] is None  # two requests
    assert out["prm_active_mask"] == [False] * 3 + [True] * 3 + [False] * 4
    assert out["prm_stage1_bank_ids"] == [[0, 0, 0, 0]] * 3 + [[1, 2, 5, 9]] * 3 + [[0, 0, 0, 0]] * 4


def test_prefix_cache_window_and_decode_extend_the_last_turn():
    req = _req("a", [11, 12, 13, 1, 2, 3], CTX, output=[7, 8])
    # Prefix cache hit on the system prefix: the forward covers positions [3, 6).
    out = site_hook.build_forward_batch_prm_inputs([req], [(3, 6)])
    assert out["prm_active_mask"] == [True] * 3 and out["prm_system_prefix_len"] == 3
    # Decode step of position 7 (a generated token): the OPD turn continues over its answer.
    out = site_hook.build_forward_batch_prm_inputs([req], [(7, 8)])
    assert out["prm_active_mask"] == [True] and out["prm_stage1_bank_ids"] == [[1, 2, 5, 9]]


def test_explicit_request_routing_wins_over_context_banks():
    req = _req("a", [11, 12, 13, 1], {"system_prefix_len": 3, "turn_spans": [[3, 4]], "return_prm_routing": True})
    site_hook.set_request_prm_routing(
        req, {"system_prefix_len": 3, "seq_len": 6, "turn_spans": [[3, 6]], "stage1_banks": [[3, 2, 1, 0]]}
    )
    out = site_hook.build_forward_batch_prm_inputs([req], [(0, 6)])
    assert out["prm_active_mask"] == [False] * 3 + [True] * 3
    assert out["prm_stage1_bank_ids"][3:] == [[0, 1, 2, 3]] * 3


def test_online_routing_inputs_for_a_lone_prefill_relative_to_its_window():
    ctx = {"system_prefix_len": 4, "turn_spans": [[4, 8], [8, 12]], "return_prm_routing": True}
    req = _req("a", list(range(12)), ctx)
    out = site_hook.build_forward_batch_prm_inputs([req], [(0, 12)])
    assert out["prm_stage1_bank_ids"] is None and out["prm_active_mask"] is None
    assert out["prm_system_prefix_len"] == 4 and out["prm_turn_boundaries"] == [(4, 8, 8), (8, 12, 12)]
    # System prefix served from the radix cache: positions shift into the window.
    out = site_hook.build_forward_batch_prm_inputs([req], [(4, 12)])
    assert out["prm_system_prefix_len"] == 0 and out["prm_turn_boundaries"] == [(0, 4, 4), (4, 8, 8)]


@pytest.mark.parametrize("reqs_windows, needle", [
    # unknown banks in a multi-request batch
    (lambda: ([_req("a", list(range(8)), {"system_prefix_len": 4, "turn_spans": [[4, 8]]}),
               _req("b", [1, 2], None)], [(0, 8), (0, 2)]), "alone in its prefill"),
    # chunked prefill cuts the unknown turn
    (lambda: ([_req("a", list(range(8)), {"system_prefix_len": 4, "turn_spans": [[4, 8]]})], [(0, 6)]),
     "does not hold them whole"),
    # decode of a turn whose banks were never resolved
    (lambda: ([_req("a", list(range(8)), {"system_prefix_len": 4, "turn_spans": [[4, 8]]}, output=[1])], [(8, 9)]),
     "does not hold them whole"),
])
def test_producer_fails_closed_when_inputs_cannot_be_exact(reqs_windows, needle):
    reqs, windows = reqs_windows()
    with pytest.raises(RuntimeError, match=needle):
        site_hook.build_forward_batch_prm_inputs(reqs, windows)


# =============================================================================
# ForwardBatch.init_new patch
# =============================================================================
def make_fake_forward_batch_module() -> ModuleType:
    mod = ModuleType("fake_forward_batch_info")

    class ForwardBatch:
        def __init__(self, forward_mode: str, input_ids: torch.Tensor) -> None:
            self.forward_mode = forward_mode
            self.input_ids = input_ids

        @classmethod
        def init_new(cls, batch: Any, model_runner: Any) -> "ForwardBatch":
            return cls(batch.forward_mode, batch.input_ids)

    mod.ForwardBatch = ForwardBatch
    return mod


def _worker_batch(reqs, mode="extend", prefix=None, extend=None, seq=None):
    ids = torch.arange(sum(extend) if extend else len(reqs))
    return SimpleNamespace(reqs=reqs, forward_mode=mode, input_ids=ids, extend_prefix_lens=prefix,
                           extend_seq_lens=extend, seq_lens_cpu=torch.tensor(seq) if seq else None)


def test_init_new_patch_writes_tensors_only_when_prm_enabled(monkeypatch):
    mod = make_fake_forward_batch_module()
    status = site_hook.install_runtime_hooks({site_hook.TARGET_FORWARD_BATCH: mod})
    assert status == {site_hook.TARGET_FORWARD_BATCH: "patched"}
    assert site_hook.install_runtime_hooks({site_hook.TARGET_FORWARD_BATCH: mod}) == {
        site_hook.TARGET_FORWARD_BATCH: "already-patched"}
    runner = SimpleNamespace(device=torch.device("cpu"))
    req = _req("a", [11, 12, 13, 1, 2, 3], CTX)

    fb = mod.ForwardBatch.init_new(_worker_batch([req], prefix=[0], extend=[6]), runner)
    assert not hasattr(fb, "prm_stage1_bank_ids")  # PRM-V6 off: untouched

    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    fb = mod.ForwardBatch.init_new(_worker_batch([req], prefix=[0], extend=[6]), runner)
    assert fb.prm_stage1_bank_ids.dtype == torch.long and fb.prm_stage1_bank_ids.shape == (6, 4)
    assert fb.prm_active_mask.tolist() == [False] * 3 + [True] * 3 and fb.prm_system_prefix_len == 3
    req.output_ids = [5]
    fb = mod.ForwardBatch.init_new(_worker_batch([req], mode="decode", seq=[7]), runner)
    assert fb.prm_stage1_bank_ids.tolist() == [[1, 2, 5, 9]]

    site_hook.uninstall_runtime_hooks()
    assert "_yeto_prm_v6_patched" not in mod.ForwardBatch.__dict__


def test_end_to_end_online_routing_locks_banks_for_decode(tmp_path, monkeypatch):
    """init_new -> online Stage-1 prefill -> banks locked on the request -> forced decode + prm_routing."""
    archive = make_archive(tmp_path, num_banks=8, zero=False, layers=[5, 7])
    model = KimiK31ForConditionalGeneration(num_layers=10)
    site_hook.patch_model_class_for_prm_v6(type(model), force_enable=False)
    cfg = KimiK31PRMV6Config(
        enabled=True,
        archive_dir=str(archive),
        hidden_size=H,
        num_banks=8,
        mounted_layers=(5, 7),
        allow_uninitialized_for_test=True,
    )
    site_hook.attach_prm_overlay_to_model(model, cfg, stage1_layer=1)
    mod = make_fake_forward_batch_module()
    site_hook.patch_forward_batch_for_prm_v6(mod)
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    runner = SimpleNamespace(device=torch.device("cpu"))

    T, sys_len = 12, 4
    prompt = torch.randint(0, 1024, (T,), generator=torch.Generator().manual_seed(5)).tolist()
    req = _req("a", prompt, {"system_prefix_len": sys_len, "turn_spans": [[sys_len, T]], "return_prm_routing": True})
    prefill = mod.ForwardBatch.init_new(_worker_batch([req], prefix=[0], extend=[T]), runner)
    assert prefill.prm_stage1_bank_ids is None and prefill.prm_turn_boundaries == [(sys_len, T, T)]
    with torch.no_grad():
        model(torch.tensor(prompt), torch.arange(T), prefill)
    ctx = site_hook.request_context_from_req(req)
    assert set(ctx.locked_banks) == {0} and len(ctx.locked_banks[0]) == 4

    req.output_ids = [17]
    decode = mod.ForwardBatch.init_new(_worker_batch([req], mode="decode", seq=[T + 1]), runner)
    assert decode.prm_stage1_bank_ids.tolist() == [list(ctx.locked_banks[0])]
    with torch.no_grad():
        model(torch.tensor([17]), torch.tensor([T]), decode)
    req._finished = True
    routing = site_hook.prm_routing_for_request(req)
    assert routing["turn_spans"] == [[sys_len, T + 1]] and routing["stage1_banks"] == [list(ctx.locked_banks[0])]


# =============================================================================
# Fail-closed forward
# =============================================================================
def test_forward_without_inputs_raises_only_when_prm_is_active(tmp_path, monkeypatch):
    archive = make_archive(tmp_path, num_banks=4, zero=True, layers=[5, 7])
    model = KimiK31ForConditionalGeneration(num_layers=10)
    site_hook.patch_model_class_for_prm_v6(type(model), force_enable=False)
    cfg = KimiK31PRMV6Config(
        enabled=True,
        archive_dir=str(archive),
        hidden_size=H,
        num_banks=4,
        mounted_layers=(5, 7),
        allow_uninitialized_for_test=True,
    )
    site_hook.attach_prm_overlay_to_model(model, cfg, stage1_layer=1)
    ids = torch.arange(6)
    plain_batch = SimpleNamespace(forward_mode="extend")
    with torch.no_grad():
        base = model(ids, ids, plain_batch)  # PRM-V6 off: transparent
        monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
        with pytest.raises(RuntimeError, match="Refusing to serve the base model silently"):
            model(ids, ids, plain_batch)
        inactive = SimpleNamespace(forward_mode="extend", prm_stage1_bank_ids=torch.zeros(6, 4, dtype=torch.long),
                                   prm_active_mask=torch.zeros(6, dtype=torch.bool))
        assert torch.equal(model(ids, ids, inactive), base)  # all-inactive producer output == base


def test_stage_prm_routing_is_inert_without_enable_prm(monkeypatch):
    req = _req("a", [11, 12, 13, 1, 2, 3], CTX, output=[7])
    req._finished = True
    site_hook._stage_prm_routing([req])
    assert req.customized_info is None
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    site_hook._stage_prm_routing([req])
    assert req.customized_info[site_hook.PRM_ROUTING_INFO_KEY][-1]["stage1_banks"] == [[1, 2, 5, 9]]


# =============================================================================
# API drift: getattr-guarded hooks
# =============================================================================
def test_missing_sglang_internals_warn_at_install_and_fail_only_when_enabled(monkeypatch, caplog):
    radix_mod, sched_mod, tok_mod, fb_mod = (ModuleType(n) for n in ("r", "s", "t", "f"))

    class RadixCache:  # insert() renamed upstream
        def __init__(self, page_size=1):
            self.page_size = page_size

        def match_prefix(self, key):
            return key

    class SchedulerOutputStreamer:  # no stream_output
        pass

    class TokenizerManager:  # no _handle_batch_output
        pass

    class ForwardBatch:  # no init_new
        pass

    radix_mod.RadixCache, sched_mod.SchedulerOutputStreamer = RadixCache, SchedulerOutputStreamer
    tok_mod.TokenizerManager, fb_mod.ForwardBatch = TokenizerManager, ForwardBatch
    with caplog.at_level(logging.WARNING, logger=site_hook.__name__):
        status = site_hook.install_runtime_hooks({
            site_hook.TARGET_RADIX_CACHE: radix_mod,
            site_hook.TARGET_SCHEDULER_OUTPUT: sched_mod,
            site_hook.TARGET_TOKENIZER_MANAGER: tok_mod,
            site_hook.TARGET_FORWARD_BATCH: fb_mod,
        })
    assert set(status.values()) == {"missing"}  # nothing patched, nothing raised
    assert set(site_hook.missing_runtime_hooks()) == {
        "RadixCache.insert", "SchedulerOutputStreamer.stream_output",
        "TokenizerManager._handle_batch_output", "ForwardBatch.init_new"}
    assert "SGLang API drift" in caplog.text
    assert RadixCache().match_prefix([1]) == [1]  # untouched class keeps working

    site_hook.assert_runtime_hooks_complete()  # PRM-V6 off: fine
    monkeypatch.setenv(site_hook.ENV_ENABLE_PRM, "1")
    with pytest.raises(RuntimeError, match="RadixCache.insert"):
        site_hook.assert_runtime_hooks_complete()

    class Model(KimiK31ForConditionalGeneration):
        pass

    site_hook.patch_model_class_for_prm_v6(Model)
    with pytest.raises(RuntimeError, match="--disable-cuda-graph"):
        Model(num_layers=2)  # CUDA graphs on: refused before the weight load
    monkeypatch.setenv(site_hook.ENV_DISABLE_CUDA_GRAPH, "1")
    monkeypatch.setenv(site_hook.ENV_DISABLE_RADIX_CACHE, "1")
    with pytest.raises(RuntimeError, match="missing or unpatched internals"):
        Model(num_layers=2)  # building the PRM model is where the drift becomes fatal

    site_hook.uninstall_runtime_hooks()
    assert site_hook.missing_runtime_hooks() == {}


def test_model_class_without_forward_is_skipped_not_crashed():
    class NoForward:
        def __init__(self):
            pass

    assert site_hook.patch_model_class_for_prm_v6(NoForward) is False
    assert "NoForward.forward" in site_hook.missing_runtime_hooks()
