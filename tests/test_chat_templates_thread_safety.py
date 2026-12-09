"""Thread-safety stress tests for :class:`yeto.rl.harness.chat_templates.ChatTemplate`.

Verifies that 8 concurrent worker threads sharing one ``ChatTemplate`` instance
never hit dict-mutation races, LRU byte-accounting drift, lazy-init races, or
cross-thread token contamination, and produce token-for-token identical outputs
to serial execution.
"""

from __future__ import annotations

import json
import sys
import threading
import types
from dataclasses import dataclass
from typing import Any

import pytest
from hf_assets import require_hf_repo

from yeto.rl.harness.chat_templates import TEMPLATES, ChatTemplate, TemplateSpec, parse_kimi_k3


@dataclass(frozen=True)
class _Segment:
    text: str
    allow_special: bool


def _make_synthetic_segment_module(name: str) -> tuple[types.ModuleType, type]:
    """In-process ``segment_encoding=True`` tokenizer + module (no external files)."""
    mod = types.ModuleType(name)
    O, C, S, E = "<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"
    specials = {O: 1000, C: 1001, S: 1002, E: 1003}

    def build_chat_segments(messages, *, tools=None, add_generation_prompt=True, thinking=True, **kwargs):
        segs: list[_Segment] = []
        if tools:
            segs.append(_Segment(f"{O}tools_def{S}", True))
            segs.append(_Segment(json.dumps(tools, sort_keys=True), False))
            segs.append(_Segment(f"{C}tools_def{S}", True))
        for msg in messages:
            role = msg["role"]
            segs.append(_Segment(f'{O}message role="{role}"{S}', True))
            if msg.get("reasoning_content") is not None:
                segs.append(_Segment(f"{O}think{S}", True))
                segs.append(_Segment(str(msg["reasoning_content"]), False))
                segs.append(_Segment(f"{C}think{S}", True))
            segs.append(_Segment(str(msg.get("content", "")), False))
            segs.append(_Segment(f"{C}message{S}{E}", True))
        if add_generation_prompt:
            segs.append(_Segment(f'{O}message role="assistant"{S}{O}think{S}' if thinking
                                 else f'{O}message role="assistant"{S}{O}response{S}', True))
        return segs

    class SyntheticSegTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            if text in specials:
                return [specials[text]]
            return [ord(ch) + 10 for ch in text]

        def _encode_text_piece(self, text: str, *, allow_special_tokens: bool) -> list[int]:
            if allow_special_tokens:
                out: list[int] = []
                i = 0
                while i < len(text):
                    matched = next((tok for tok in specials if text.startswith(tok, i)), None)
                    if matched is not None:
                        out.append(specials[matched])
                        i += len(matched)
                    else:
                        out.append(ord(text[i]) + 10)
                        i += 1
                return out
            # Plain text encodes markers as ordinary characters, never control ids.
            return [ord(ch) + 10 for ch in text]

        def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
            inv = {v: k for k, v in specials.items()}
            return "".join(inv[i] if i in inv else chr(i - 10) for i in ids)

    SyntheticSegTokenizer.__module__ = name
    mod.build_chat_segments = build_chat_segments  # type: ignore[attr-defined]
    mod.SyntheticSegTokenizer = SyntheticSegTokenizer  # type: ignore[attr-defined]
    return mod, SyntheticSegTokenizer


def test_chat_template_memo_lock_is_reentrant_rlock(monkeypatch):
    mod_name = "_yeto_test_synth_seg_lock"
    mod, tok_cls = _make_synthetic_segment_module(mod_name)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    spec = TemplateSpec(name="synth_seg", tokenizer="synth", parser=parse_kimi_k3,
                        stop_tokens=("<|end_of_msg|>",), template_kwargs={"thinking": True},
                        thinking_kwarg="thinking", segment_encoding=True)
    template = ChatTemplate(spec, tok_cls())
    assert isinstance(template._memo_lock, type(threading.RLock()))
    assert template._pieces_lock is template._memo_lock
    # Reentrant acquisition on the same thread must not deadlock.
    with template._memo_lock:
        with template._memo_lock:
            assert template._pieces_bytes == 0


def test_segment_encoding_8_thread_concurrent_stress_matches_serial(monkeypatch):
    """8 threads concurrently render/encode/evict PIECE_MEMO with distinct histories
    and tool schemas; every token matches serial execution and LRU accounting stays exact."""
    mod_name = "_yeto_test_synth_seg_stress"
    mod, tok_cls = _make_synthetic_segment_module(mod_name)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    spec = TemplateSpec(name="synth_seg_stress", tokenizer="synth", parser=parse_kimi_k3,
                        stop_tokens=("<|end_of_msg|>",), template_kwargs={"thinking": True},
                        thinking_kwarg="thinking", segment_encoding=True)
    template = ChatTemplate(spec, tok_cls())
    # Tight byte cap forces constant LRU eviction while 8 threads contend on _pieces.
    monkeypatch.setattr(template, "PIECE_MEMO_BYTES", 2048)

    n_threads = 8
    iterations = 25
    workloads: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    for tid in range(n_threads):
        tools = [{"type": "function", "function": {"name": f"tool_{tid}", "description": f"desc {tid}"}}]
        messages = [
            {"role": "system", "content": "shared system prompt across all trajectories"},
            {"role": "user", "content": f"task {tid}: inspect <|close|> marker literally " + ("abc " * (20 + tid))},
            {"role": "assistant", "reasoning_content": f"thought {tid}", "content": f"step {tid}"},
            {"role": "user", "content": f"follow-up {tid} " + (f"seg{tid}_" * 30)},
        ]
        workloads.append((messages, tools))

    # Serial reference on a fresh uncontended template.
    ref_template = ChatTemplate(spec, tok_cls())
    expected: list[tuple[str, list[int], str, list[int], list[int]]] = []
    for messages, tools in workloads:
        full = ref_template.render(messages, tools=tools, add_generation_prompt=True)
        full_ids = ref_template.encode(full)
        prefix = ref_template.render(messages[:-1], tools=tools, add_generation_prompt=True)
        tail = full[full.index("<|end_of_msg|>", len(prefix)) + len("<|end_of_msg|>"):]
        tail_ids = ref_template.encode(tail)
        plain_ids = ref_template.text_ids(messages[-1]["content"])
        expected.append((full, full_ids, tail, tail_ids, plain_ids))

    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def worker(tid: int) -> None:
        messages, tools = workloads[tid]
        exp_full, exp_full_ids, exp_tail, exp_tail_ids, exp_plain_ids = expected[tid]
        try:
            barrier.wait(timeout=10)
            for _ in range(iterations):
                got_full = template.render(messages, tools=tools, add_generation_prompt=True)
                assert got_full == exp_full
                assert template.encode(got_full) == exp_full_ids
                assert template.encode(exp_tail) == exp_tail_ids
                assert template.text_ids(messages[-1]["content"]) == exp_plain_ids
                assert template.decode(exp_full_ids) == exp_full
        except BaseException as exc:  # noqa: BLE001 - capture assertion/race failures across threads
            with errors_lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive()

    assert not errors, f"concurrent thread failures: {errors!r}"
    assert template._pieces_bytes <= template.PIECE_MEMO_BYTES
    assert template._pieces_bytes == sum(
        sys.getsizeof(t) + sys.getsizeof(ids) + 160 for (t, _), ids in template._pieces.items()
    )


@pytest.mark.parametrize("name", ["qwen3", "glm5"])
def test_hf_chat_template_8_thread_concurrent_stress_matches_serial(name: str):
    """8 threads concurrently call render/encode/decode/parse on one HF ChatTemplate."""
    template = ChatTemplate.load(name, tokenizer_path=require_hf_repo(TEMPLATES[name].tokenizer))
    n_threads = 8
    iterations = 10

    workloads = []
    for tid in range(n_threads):
        tools = [{"type": "function", "function": {
            "name": f"shell_{tid}", "description": f"run command {tid}",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
        }}]
        messages = [
            {"role": "system", "content": f"You are agent {tid}."},
            {"role": "user", "content": f"Run step {tid} and summarize file_{tid}.txt."},
            {"role": "assistant", "reasoning_content": f"thinking about {tid}", "content": "",
             "tool_calls": [{"id": f"c_{tid}", "type": "function",
                             "function": {"name": f"shell_{tid}", "arguments": json.dumps({"cmd": f"cat f{tid}"})}}]},
            {"role": "tool", "tool_call_id": f"c_{tid}", "content": f"payload-{tid} " * 40},
        ]
        workloads.append((messages, tools))

    expected = []
    for messages, tools in workloads:
        rendered = template.render(messages, tools=tools, add_generation_prompt=True)
        ids = template.encode(rendered)
        decoded = template.decode(ids)
        expected.append((rendered, ids, decoded))

    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def worker(tid: int) -> None:
        messages, tools = workloads[tid]
        exp_rendered, exp_ids, exp_decoded = expected[tid]
        try:
            barrier.wait(timeout=10)
            for _ in range(iterations):
                rendered = template.render(messages, tools=tools, add_generation_prompt=True)
                assert rendered == exp_rendered
                ids = template.encode(rendered)
                assert ids == exp_ids
                assert template.decode(ids) == exp_decoded
        except BaseException as exc:  # noqa: BLE001
            with errors_lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
        assert not t.is_alive()

    assert not errors, f"concurrent HF template failures: {errors!r}"


def test_checkpoint_encoder_lazy_load_is_thread_safe(tmp_path):
    """8 threads hitting a fresh checkpoint_encoder template load the encoder module once."""
    enc_dir = tmp_path / "encoding"
    enc_dir.mkdir()
    counter_file = tmp_path / "exec_count.txt"
    (enc_dir / "encoding.py").write_text(
        "from pathlib import Path\n"
        f"p = Path({str(counter_file)!r})\n"
        "p.write_text((p.read_text() if p.exists() else '') + '1\\n')\n"
        "def encode_messages(conv, **kw):\n"
        "    return '|'.join(f\"{m['role']}:{m['content']}\" for m in conv)\n",
        encoding="utf-8",
    )

    class _Tok:
        name_or_path = str(tmp_path)

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return [1] if text == "<eos>" else [ord(c) for c in text]

        def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids)

    spec = TemplateSpec(name="synth_enc", tokenizer="synth", parser=lambda text, **kw: {"role": "assistant", "content": text},
                        stop_tokens=("<eos>",), checkpoint_encoder="encoding/encoding.py")
    template = ChatTemplate(spec, _Tok())

    barrier = threading.Barrier(8)
    out: list[str] = []
    out_lock = threading.Lock()
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            barrier.wait(timeout=10)
            rendered = template.render([{"role": "user", "content": f"hi-{i}"}], add_generation_prompt=True)
            with out_lock:
                out.append(rendered)
        except BaseException as exc:  # noqa: BLE001
            with out_lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert not errors
    assert sorted(out) == [f"user:hi-{i}" for i in range(8)]
    assert counter_file.read_text().splitlines() == ["1"]
