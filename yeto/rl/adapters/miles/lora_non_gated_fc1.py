"""Canonical LoRA on a non-gated ``linear_fc1`` (Nemotron-H's squared-ReLU MLP).

Miles (``miles/backends/megatron_utils/lora/target_modules.py``, radixark/miles v0.2.0)
turns HF LoRA targets into Megatron-Bridge targets. Under ``--lora-type canonical_lora``
it splits a fused fc1 into ``linear_fc1_gate`` / ``linear_fc1_up`` only when Bridge
fuses two HF projections into it (``_splits_canonically``). A non-gated fc1 has one HF
source (Nemotron-H ``mixer.up_proj``, also ``mixer.shared_experts.up_proj``), so Miles
hands Bridge the bare ``linear_fc1``, which Bridge's ``CanonicalLoRA`` refuses
("Canonical LoRA does not support target 'linear_fc1'", OCX phase G, Nano 4B try6).

Bridge itself (radixark/Megatron-Bridge a0c6d6e09, pinned by that image) already adapts
a non-gated fc1 when it is named ``linear_fc1_up``: ``CanonicalLoRA.transform`` wraps the
whole fc1 in one ``LoRALinear`` ("non-gated linear_fc1 has no gate/up to split", test
``test_canonical_lora_keeps_non_gated_linear_fc1_fused``), and the adapter exports as
the HF ``up_proj`` pair PEFT predicts (``lora_A [r, hidden]``, ``lora_B [ffn, r]``).

:func:`install` makes Miles name that one case ``linear_fc1_up``. Every other input
(gated fc1 from gate_proj + up_proj, a packed gate_up_proj, expert fc1, plain LoRA,
qkv, Mamba in_proj / out_proj) goes to Miles' own function unchanged; the patched case
is one Miles refused before, so no model that trained before sees a different target.
"""

from __future__ import annotations

from collections.abc import Collection
from types import ModuleType

from yeto.rl.adapters.miles.models.partial_experts.hooks import install_once, install_or_defer

TARGET_MODULES = "miles.backends.megatron_utils.lora.target_modules"
NON_GATED_UP_LEAF = "up_proj"


def _hf_leaf(checkpoint_parameter: str) -> str:
    return checkpoint_parameter.removesuffix(".weight").rsplit(".", 1)[-1]


def non_gated_fc1(megatron_module: str, checkpoint_parameters: Collection[str],
                  selected: Collection[str], *, canonical: bool) -> bool:
    """A canonical-LoRA target on a dense fc1 that Bridge fills from ``up_proj`` alone."""

    return (
        canonical
        and megatron_module.endswith(".linear_fc1")
        and ".experts." not in megatron_module
        and len(checkpoint_parameters) == 1
        and set(selected) == set(checkpoint_parameters)
        and _hf_leaf(next(iter(checkpoint_parameters))) == NON_GATED_UP_LEAF
    )


def _patch(module: ModuleType) -> None:
    original = module._resolve_adapter_targets

    def _resolve_adapter_targets(megatron_module, checkpoint_parameters, selected, *, canonical):
        if non_gated_fc1(megatron_module, checkpoint_parameters, selected, canonical=canonical):
            return [f"{megatron_module}_up"]
        return original(megatron_module, checkpoint_parameters, selected, canonical=canonical)

    _resolve_adapter_targets.__wrapped__ = original
    module._resolve_adapter_targets = _resolve_adapter_targets


def install_on_target_modules(module: ModuleType) -> None:
    install_once(module, _patch, namespace="yeto_non_gated_fc1")


def install() -> None:
    """Patch Miles' target resolution now, or when it is first imported (sitecustomize)."""

    install_or_defer(TARGET_MODULES, install_on_target_modules)


__all__ = ["NON_GATED_UP_LEAF", "TARGET_MODULES", "install", "install_on_target_modules", "non_gated_fc1"]
