"""Sampler engine adapters: implementations of the neutral
:class:`~yeto.rl.engine.sampler_engine.SamplerEngine` port.

* ``sglang-server`` (:mod:`.sglang_server`): an SGLang HTTP server, PPU stage 1;
* ``vllm-server`` (:mod:`.vllm_server`): a vLLM OpenAI-compatible server
  (vllm-ascend on 910B, stage 2; upstream vLLM main on CUDA / ROCm for Kimi-K3.1);
* ``vllm-remote`` (:mod:`.vllm_remote`): a vLLM server that runs elsewhere; the
  adapter attaches to its URL and never starts or stops it;
* ``vllm-agent`` (:mod:`.vllm_agent`): a vLLM server on an engine node whose engine
  agent fetches and loads the releases; generations go to the server, loads to the agent;
* ``fake`` (:mod:`.fake`): deterministic in-memory engine for CPU tests.

Vendor facts (patches, environment variables, launch flags, weight-name maps)
live only here. This package does not import another backend adapter.
"""

from __future__ import annotations

import importlib
from typing import Any

# adapter name -> "module:class"; imported on use so that a host without httpx
# or the engine package can still import this package.
ENGINE_ADAPTERS = {
    "sglang-server": "yeto.rl.adapters.sampler_engines.sglang_server:SGLangServerEngine",
    "vllm-server": "yeto.rl.adapters.sampler_engines.vllm_server:VllmServerEngine",
    "vllm-remote": "yeto.rl.adapters.sampler_engines.vllm_remote:VllmRemoteEngine",
    "vllm-agent": "yeto.rl.adapters.sampler_engines.vllm_agent:AgentEngine",
    "fake": "yeto.rl.adapters.sampler_engines.fake:FakeEngine",
}


def engine_class(name: str) -> Any:
    """The adapter class registered under ``name``; unknown -> ValueError."""
    try:
        target = ENGINE_ADAPTERS[name]
    except KeyError:
        raise ValueError(f"unknown sampler engine {name!r} (known: {sorted(ENGINE_ADAPTERS)})") from None
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)
