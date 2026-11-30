"""The HF LoRA target layout of Nemotron-H (``model_type == "nemotron_h"``) for Miles.

Miles keeps one HF LoRA target layout per model family
(``miles/utils/lora/hf_lora_targets.py``, ``_HF_LORA_MODELS``). Its adapter slots, and
with them every LoRA adapter save and export, need it: ``--save``, ``--save-hf`` and the
release exporter (``release_plugin.write_lora_adapter``). The pinned fork defines none for
Nemotron-H, so a LoRA buffer trainer (``--rl-sample-role trainer --tuning lora``, which
always passes ``--save-hf``) stops in argument validation: "LoRA --save, --save-hf, eval
snapshots and --lora-adapter-path need the HF LoRA target layout of
model_type='nemotron_h'" (OCX phase I, Nemotron-3 Nano 4B LoRA trainer island). The
image adopt smoke never reached it: its replay does not pass ``--save-hf``.

:func:`install` adds the layout when Miles has none (a fork that defines one keeps its
own). The modules are the native transformers ``NemotronHForCausalLM`` parameter names
Miles reads (``HfWeightMapping.from_config``), under ``model.layers.*``:

* attention (``*`` layers): ``mixer.q_proj`` / ``k_proj`` / ``v_proj`` / ``o_proj``;
* Mamba-2 (``M`` layers): ``mixer.in_proj`` only. PEFT refuses LoRA on the Mamba
  ``out_proj`` (HF's fused Mamba-2 kernel reads ``out_proj.weight`` directly), the same
  rule as ``yeto.rl.export`` (#968);
* the squared-ReLU MLP (``-`` layers): ``mixer.up_proj`` / ``mixer.down_proj`` (no gate).

MoE layers (``E``) are refused: their adapter export has not been checked on a real
Nemotron-H MoE checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import ModuleType
from typing import Any

from yeto.rl.adapters.miles.models.partial_experts.hooks import install_once, install_or_defer

HF_LORA_TARGETS = "miles.utils.lora.hf_lora_targets"
MODEL_TYPE = "nemotron_h"

ATTENTION = ("mixer.q_proj", "mixer.k_proj", "mixer.v_proj", "mixer.o_proj")
MAMBA = ("mixer.in_proj",)
DENSE_MLP = ("mixer.up_proj", "mixer.down_proj")

# native NemotronHConfig.layers_block_type names -> hybrid_override_pattern characters
_BLOCK_CHARS = {"mamba": "M", "attention": "*", "mlp": "-", "moe": "E"}


class NemotronHLayoutError(ValueError):
    pass


def layer_kinds(config: Mapping[str, Any]) -> set[str]:
    """The layer kinds of a Nemotron-H config, as hybrid_override_pattern characters."""
    pattern = config.get("hybrid_override_pattern")
    if isinstance(pattern, str) and pattern:
        return set(pattern)
    blocks = config.get("layers_block_type")
    if isinstance(blocks, (list, tuple)) and blocks:
        unknown = sorted({str(block) for block in blocks} - set(_BLOCK_CHARS))
        if unknown:
            raise NemotronHLayoutError(f"Nemotron-H layers_block_type has unknown kinds {unknown}")
        return {_BLOCK_CHARS[str(block)] for block in blocks}
    raise NemotronHLayoutError("Nemotron-H config names no layer kinds "
                               "(neither hybrid_override_pattern nor layers_block_type)")


def nemotron_h_targets(config: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(attention group, MLP group) of a Nemotron-H config, Miles' ``build_groups`` form."""
    kinds = layer_kinds(config)
    if "E" in kinds:
        raise NemotronHLayoutError("Nemotron-H MoE layers (E): no LoRA adapter layout is defined for them")
    attention = (ATTENTION if "*" in kinds else ()) + (MAMBA if "M" in kinds else ())
    mlp = DENSE_MLP if "-" in kinds else ()
    return attention, mlp


def _patch(module: ModuleType) -> None:
    if MODEL_TYPE in module._HF_LORA_MODELS:
        return
    module._HF_LORA_MODELS[MODEL_TYPE] = module._HfLoraModelSpec(nemotron_h_targets)


def install_on_hf_lora_targets(module: ModuleType) -> None:
    install_once(module, _patch, namespace="yeto_nemotron_h_layout")


def install() -> None:
    """Add the layout now, or when Miles' layout table is first imported (sitecustomize)."""

    install_or_defer(HF_LORA_TARGETS, install_on_hf_lora_targets)


__all__ = ["ATTENTION", "DENSE_MLP", "HF_LORA_TARGETS", "MAMBA", "MODEL_TYPE", "NemotronHLayoutError",
           "install", "install_on_hf_lora_targets", "layer_kinds", "nemotron_h_targets"]
