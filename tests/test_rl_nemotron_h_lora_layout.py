"""The Nemotron-H HF LoRA target layout yeto adds to Miles (lora_nemotron_h_layout).

OCX phase I (Nemotron-3 Nano 4B LoRA trainer island): Miles' argument validation refused
the trainer's --save-hf, as the pinned fork defines no HF LoRA target layout for
nemotron_h. These tests use the checkpoint configs only (no weights) on CPU:

* the layout's groups per layer kind, both config forms, MoE refused;
* every layout entry selects real nn.Linear modules of the native model, and the
  modules it selects are exactly the ones yeto's PEFT export adapts (all-linear);
* the patch adds the layout once, keeps a layout Miles already has, and
  sitecustomize arms it only where Miles is installed.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import json
import logging
import subprocess
import sys
import textwrap
import types
from collections.abc import Callable
from pathlib import Path

import pytest

from yeto.rl.adapters.miles import lora_nemotron_h_layout as layout

FIXTURES = Path(__file__).parent / "fixtures" / "nemotron_h"
NANO4B = FIXTURES / "nemotron3_nano_4b_dfaf35de_config.json"
NANO30B = FIXTURES / "nemotron3_nano_30b_a3b_bf77c317_config.json"
REPO = Path(__file__).resolve().parents[1]
PREFIX = "model.layers.*"


def _config(path: Path) -> dict:
    return json.loads(path.read_text())


def test_nano4b_groups():
    attention, mlp = layout.nemotron_h_targets(_config(NANO4B))
    assert attention == ("mixer.q_proj", "mixer.k_proj", "mixer.v_proj", "mixer.o_proj", "mixer.in_proj")
    assert mlp == ("mixer.up_proj", "mixer.down_proj")
    assert "mixer.out_proj" not in attention  # PEFT's Mamba rule (#968)


@pytest.mark.parametrize("pattern,attention,mlp", [
    ("M*M*", layout.ATTENTION + layout.MAMBA, ()),
    ("MMMM", layout.MAMBA, layout.DENSE_MLP[:0]),
    ("*-*-", layout.ATTENTION, layout.DENSE_MLP),
    ("M-M-", layout.MAMBA, layout.DENSE_MLP),
])
def test_groups_follow_the_layer_kinds(pattern, attention, mlp):
    assert layout.nemotron_h_targets({"hybrid_override_pattern": pattern}) == (attention, mlp)


def test_native_layers_block_type_form_agrees_with_the_pattern():
    pattern = _config(NANO4B)["hybrid_override_pattern"]
    names = {"M": "mamba", "*": "attention", "-": "mlp"}
    native = {"layers_block_type": [names[c] for c in pattern]}
    assert layout.nemotron_h_targets(native) == layout.nemotron_h_targets({"hybrid_override_pattern": pattern})


@pytest.mark.parametrize("config", [
    {"hybrid_override_pattern": "ME*E"},
    {"layers_block_type": ["mamba", "moe"]},
])
def test_moe_layers_are_refused(config):
    with pytest.raises(layout.NemotronHLayoutError, match="MoE"):
        layout.nemotron_h_targets(config)


def test_the_moe_checkpoint_is_refused():
    with pytest.raises(layout.NemotronHLayoutError, match="MoE"):
        layout.nemotron_h_targets(_config(NANO30B))


@pytest.mark.parametrize("config", [{}, {"hybrid_override_pattern": ""}, {"layers_block_type": ["mamba", "ssm"]}])
def test_configs_without_known_layer_kinds_are_refused(config):
    with pytest.raises(layout.NemotronHLayoutError):
        layout.nemotron_h_targets(config)


# --- the layout against the native model and yeto's PEFT export ---------------------------------

@pytest.fixture(scope="module")
def nano_linears(tmp_path_factory):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    import torch
    from accelerate import init_empty_weights

    logging.getLogger("transformers").setLevel(logging.ERROR)
    config = _config(NANO4B)
    config.pop("auto_map", None)  # transformers' native NemotronH, as Miles' meta model
    path = tmp_path_factory.mktemp("nano4b")
    (path / "config.json").write_text(json.dumps(config))
    with init_empty_weights():
        model = transformers.AutoModelForCausalLM.from_config(transformers.AutoConfig.from_pretrained(path))
    names = {name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
    return path, names


def _selected(entries, names):
    return {name for name in names if any(fnmatch.fnmatchcase(name, f"{PREFIX}.{e}") for e in entries)}


def test_every_entry_selects_real_linears(nano_linears):
    _path, names = nano_linears
    attention, mlp = layout.nemotron_h_targets(_config(NANO4B))
    pattern = _config(NANO4B)["hybrid_override_pattern"]
    for entry in attention + mlp:
        assert _selected([entry], names), entry
    assert len(_selected(layout.ATTENTION[:1], names)) == pattern.count("*")
    assert len(_selected(layout.MAMBA, names)) == pattern.count("M")
    assert len(_selected(layout.DENSE_MLP[:1], names)) == pattern.count("-")


def test_layout_selects_exactly_what_the_peft_export_adapts(nano_linears):
    pytest.importorskip("peft")
    from yeto.rl.export import derive_peft_lora_specs

    path, names = nano_linears
    specs = derive_peft_lora_specs(str(path), None, rank=4, targets="all-linear", routed_experts=False)
    adapted = set()
    for spec in specs:
        if ".lora_A" in spec.name:
            module = spec.name.split(".lora_A")[0].removeprefix("base_model.model.")
            adapted.add(module)
    attention, mlp = layout.nemotron_h_targets(_config(NANO4B))
    assert adapted and _selected(attention + mlp, names) == adapted


# --- install ------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _Spec:
    build_groups: Callable
    layer_prefix: str = PREFIX


def _miles_table(**models):
    return types.SimpleNamespace(_HfLoraModelSpec=_Spec, _HF_LORA_MODELS=dict(models))


def test_install_adds_the_layout_once():
    miles = _miles_table(llama=_Spec(lambda c: ((), ())))
    layout.install_on_hf_lora_targets(miles)
    spec = miles._HF_LORA_MODELS["nemotron_h"]
    assert spec.build_groups is layout.nemotron_h_targets and spec.layer_prefix == PREFIX
    layout.install_on_hf_lora_targets(miles)
    assert miles._HF_LORA_MODELS["nemotron_h"] is spec
    assert set(miles._HF_LORA_MODELS) == {"llama", "nemotron_h"}


def test_install_keeps_a_layout_miles_defines():
    own = _Spec(lambda c: (("x",), ()))
    miles = _miles_table(nemotron_h=own)
    layout.install_on_hf_lora_targets(miles)
    assert miles._HF_LORA_MODELS["nemotron_h"] is own


FAKE_TABLE = textwrap.dedent("""
    import dataclasses
    from collections.abc import Callable

    @dataclasses.dataclass(frozen=True)
    class _HfLoraModelSpec:
        build_groups: Callable
        layer_prefix: str = "model.layers.*"

    _HF_LORA_MODELS = {}

    def has_hf_lora_targets(hf_config):
        return hf_config["model_type"] in _HF_LORA_MODELS
""")


@pytest.mark.parametrize("with_miles", [True, False])
def test_sitecustomize_arms_the_layout_only_where_miles_is_installed(tmp_path, with_miles):
    site = tmp_path / "site"
    if with_miles:
        pkg = site / "miles" / "utils" / "lora"
        pkg.mkdir(parents=True)
        for d in (site / "miles", site / "miles" / "utils", pkg):
            (d / "__init__.py").write_text("")
        (pkg / "hf_lora_targets.py").write_text(FAKE_TABLE)
    probe = textwrap.dedent(f"""
        from yeto.rl.adapters.miles.models.partial_experts import hooks
        print("armed", {layout.HF_LORA_TARGETS!r} in hooks.armed_module_names())
        if {with_miles}:
            import miles.utils.lora.hf_lora_targets as h
            print("has", h.has_hf_lora_targets({{"model_type": "nemotron_h"}}))
    """)
    env = {"PYTHONPATH": f"{REPO}:{site}", "PATH": "/usr/bin:/bin"}
    out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    if with_miles:
        assert out.stdout.split("\n")[:2] == ["armed True", "has True"]
    else:
        assert out.stdout.strip() == "armed False"
