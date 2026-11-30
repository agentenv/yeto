"""LoRA targets of Nemotron-H (Mamba-2 + attention + non-gated squared-ReLU MLP).

OCX phase G (Nemotron-3 Nano 4B on radixark/miles:v0.2.0, try6): Megatron-Bridge's
CanonicalLoRA refused ``linear_fc1``. Yeto's HF targets were right; Miles
(``lora/target_modules.py``) named the single-source non-gated fc1 ``linear_fc1``
instead of ``linear_fc1_up``. These tests use the checkpoint's config only (no
weights) on CPU:

* yeto's LoRA spec for every target preset covers each Nemotron-H layer kind, and
  every spec names an ``nn.Linear`` the model has;
* Miles v0.2.0's resolution (its functions, copied verbatim below) plus the yeto
  patch gives Bridge targets that CanonicalLoRA (a0c6d6e09 rules) accepts, and the
  adapters Bridge builds have exactly the shapes of yeto's PEFT spec;
* mutants of the patch and of the target rules are caught;
* the LoRA targets of the other models are unchanged (golden).
"""

from __future__ import annotations

import collections
import fnmatch
import json
import logging
import re
import subprocess
import sys
import tempfile
import textwrap
import types
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("accelerate")

from yeto import learner  # noqa: E402
from yeto.rl import export as rl_export  # noqa: E402
from yeto.rl.adapters.miles import lora_non_gated_fc1 as patch_mod  # noqa: E402
from yeto.rl.core import canonical_layout_hash  # noqa: E402
from yeto.rl.export import derive_peft_lora_specs  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
NANO4B = FIXTURES / "nemotron_h" / "nemotron3_nano_4b_dfaf35de_config.json"
NANO30B = FIXTURES / "nemotron_h" / "nemotron3_nano_30b_a3b_bf77c317_config.json"
REPO = Path(__file__).resolve().parents[1]
RANK = 8

# Nemotron-H pattern letter -> the HF linear leaves of that layer (mixer.<leaf>)
LAYER_LEAVES = {"M": {"in_proj", "out_proj"}, "*": {"q_proj", "k_proj", "v_proj", "o_proj"},
                "-": {"up_proj", "down_proj"}}
# what each preset adapts on a dense Nemotron-H; out_proj stays off (PEFT's Mamba rule)
EXPECTED = {
    "all-linear": {"M": {"in_proj"}, "*": {"q_proj", "k_proj", "v_proj", "o_proj"}, "-": {"up_proj", "down_proj"}},
    "auto": {"M": {"in_proj"}, "*": {"q_proj", "k_proj", "v_proj", "o_proj"}, "-": {"up_proj", "down_proj"}},
    "attention": {"M": set(), "*": {"q_proj", "k_proj", "v_proj", "o_proj"}, "-": set()},
}


def _native_dir(tmp_path: Path, source: Path = NANO4B) -> Path:
    """The checkpoint config without auto_map: transformers' native NemotronH (no remote code)."""
    config = json.loads(source.read_text())
    config.pop("auto_map", None)
    out = tmp_path / source.stem
    out.mkdir()
    (out / "config.json").write_text(json.dumps(config))
    return out


@pytest.fixture(scope="module")
def nano(tmp_path_factory):
    import torch
    from accelerate import init_empty_weights

    logging.getLogger("transformers").setLevel(logging.ERROR)
    path = _native_dir(tmp_path_factory.mktemp("nano4b"))
    config = transformers.AutoConfig.from_pretrained(path)
    with init_empty_weights():
        model = transformers.AutoModelForCausalLM.from_config(config)
    linear = {name: module for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
    return types.SimpleNamespace(path=path, config=config, model=model, linear=linear,
                                 pattern=json.loads(NANO4B.read_text())["hybrid_override_pattern"])


def _module(spec_name: str) -> str:
    return spec_name.removeprefix("base_model.model.").rsplit(".lora_", 1)[0]


def _problems(specs, nano, choice) -> list[str]:
    """Everything wrong with a Nemotron-H LoRA spec for ``choice`` (empty = right)."""
    problems = []
    by_module = collections.defaultdict(set)
    for spec in specs:
        module = _module(spec.name)
        side = spec.name.rsplit(".lora_", 1)[1].split(".", 1)[0]
        by_module[module].add(side)
        linear = nano.linear.get(module)
        if linear is None:
            problems.append(f"{module}: no nn.Linear of that name in the model")
            continue
        want = (RANK, linear.in_features) if side == "A" else (linear.out_features, RANK)
        if tuple(spec.shape) != want:
            problems.append(f"{spec.name}: shape {tuple(spec.shape)} != {want}")
    problems += [f"{m}: lora pair {sorted(s)}" for m, s in by_module.items() if s != {"A", "B"}]
    for layer, kind in enumerate(nano.pattern):
        got = {m.rsplit(".", 1)[-1] for m in by_module if m.startswith(f"model.layers.{layer}.mixer.")}
        if got != EXPECTED[choice][kind]:
            problems.append(f"layer {layer} ({kind}): {sorted(got)} != {sorted(EXPECTED[choice][kind])}")
    return problems


@pytest.mark.parametrize("choice", ["all-linear", "auto", "attention"])
@pytest.mark.parametrize("routed_experts", [False, True], ids=["peft", "miles-island"])
def test_spec_covers_every_layer_kind_with_real_modules(nano, choice, routed_experts):
    specs = derive_peft_lora_specs(str(nano.path), None, rank=RANK, targets=choice, routed_experts=routed_experts)
    assert _problems(specs, nano, choice) == []
    assert set(nano.pattern) == set(LAYER_LEAVES)  # Nano 4B: Mamba, attention, dense MLP; no MoE
    # every leaf the island hands Miles (--target-modules) exists in the model
    leaves = {m.rsplit(".", 1)[-1] for m in nano.linear}
    assert set(rl_export.adapter_targets(specs)) <= leaves


def test_island_and_peft_paths_agree_and_fc1_is_one_unsplit_linear(nano):
    island = derive_peft_lora_specs(str(nano.path), None, rank=RANK, targets="all-linear", routed_experts=True)
    peft = derive_peft_lora_specs(str(nano.path), None, rank=RANK, targets="all-linear", routed_experts=False)
    assert island == peft
    assert rl_export.adapter_targets(island) == [
        "down_proj", "in_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]
    up = {s.name: tuple(s.shape) for s in island if ".layers.1.mixer.up_proj." in s.name}
    # relu2 MLP: up_proj is the whole fc1 (intermediate 12544), not half of a gate/up pair
    assert up == {"base_model.model.model.layers.1.mixer.up_proj.lora_A.weight": (RANK, 3136),
                  "base_model.model.model.layers.1.mixer.up_proj.lora_B.weight": (12544, RANK)}


def test_attention_preset_is_peft_nemotron_h_default(nano):
    from peft.utils import constants

    resolved = rl_export.target_modules("attention", nano.config)
    default = {"q_proj", "k_proj", "v_proj", "o_proj"}
    peft_default = constants.TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING.get("nemotron_h")
    if peft_default is not None:  # PEFT >= 0.20 ships it
        assert set(peft_default) == default
    names = [m for m in nano.linear if re.fullmatch(resolved, m)]
    assert {m.rsplit(".", 1)[-1] for m in names} == default


def test_moe_detection_reads_the_hybrid_pattern(nano, tmp_path):
    assert nano.config.n_routed_experts == 8  # transformers' default on a dense checkpoint
    assert learner.is_moe_config(nano.config) is False
    assert rl_export.target_modules("auto", nano.config) == "all-linear"
    moe = transformers.AutoConfig.from_pretrained(_native_dir(tmp_path, NANO30B))
    assert learner.is_moe_config(moe) is True
    plain = types.SimpleNamespace(model_type="qwen3_moe", num_experts=4)
    assert learner.is_moe_config(plain) is True


# --- Miles v0.2.0 + Megatron-Bridge a0c6d6e09, copied for a CPU run ---------------------------

# radixark/miles v0.2.0 miles/backends/megatron_utils/lora/target_modules.py (verbatim excerpt;
# GDN_IN_PROJ_COMPONENTS_BY_MODULE from miles/utils/lora/hf_lora_targets.py)
MILES_V020 = '''
GDN_IN_PROJ_COMPONENTS_BY_MODULE = {
    "in_proj_qkv": ("in_proj_q", "in_proj_k", "in_proj_v"),
    "in_proj_z": ("in_proj_z",),
    "in_proj_b": ("in_proj_b",),
    "in_proj_a": ("in_proj_a",),
}

_CANONICAL_PROJECTIONS = {
    "q_proj": ("linear_q",),
    "k_proj": ("linear_k",),
    "v_proj": ("linear_v",),
    "gate_proj": ("linear_fc1_gate",),
    "up_proj": ("linear_fc1_up",),
    **GDN_IN_PROJ_COMPONENTS_BY_MODULE,
}


def _hf_leaf(checkpoint_parameter):
    return checkpoint_parameter.removesuffix(".weight").rsplit(".", 1)[-1]


def _splits_canonically(megatron_module, checkpoint_parameters):
    if ".experts." in megatron_module or len(checkpoint_parameters) < 2:
        return False
    leaf = megatron_module.rsplit(".", 1)[-1]
    return leaf in ("linear_qkv", "linear_fc1") or (
        leaf == "in_proj" and all(_hf_leaf(name) in GDN_IN_PROJ_COMPONENTS_BY_MODULE for name in checkpoint_parameters)
    )


def _canonical_adapter_modules(module, checkpoint_parameter):
    leaf = _hf_leaf(checkpoint_parameter)
    assert leaf in _CANONICAL_PROJECTIONS, f"CanonicalLoRA has no split adapter for {checkpoint_parameter!r}"
    return [f"{module.rsplit('.', 1)[0]}.{component}" for component in _CANONICAL_PROJECTIONS[leaf]]


def _resolve_adapter_targets(megatron_module, checkpoint_parameters, selected, *, canonical):
    if canonical and _splits_canonically(megatron_module, checkpoint_parameters):
        return list(
            dict.fromkeys(module for name in selected for module in _canonical_adapter_modules(megatron_module, name))
        )
    assert (
        selected == checkpoint_parameters
    ), f"LoRA on fused module {megatron_module!r} requires all HF targets with this adapter"
    if canonical and ".experts." in megatron_module and megatron_module.endswith(".linear_fc1"):
        return [f"{megatron_module}_gate", f"{megatron_module}_up"]
    return [megatron_module]
'''

# Bridge's Nemotron-H weight mappings (nemotron_h_bridge.py mapping_registry) for the linear layers
NEMOTRON_H_BRIDGE = {
    "decoder.layers.*.self_attention.linear_qkv.weight": ("q_proj", "k_proj", "v_proj"),
    "decoder.layers.*.self_attention.linear_proj.weight": ("o_proj",),
    "decoder.layers.*.mixer.in_proj.weight": ("in_proj",),
    "decoder.layers.*.mixer.out_proj.weight": ("out_proj",),
    "decoder.layers.*.mlp.linear_fc1.weight": ("up_proj",),
    "decoder.layers.*.mlp.linear_fc2.weight": ("down_proj",),
}
# Megatron sub-adapter -> the HF projection PEFT names for it (Bridge's peft export)
COMPONENT_HF = {"linear_q": "q_proj", "linear_k": "k_proj", "linear_v": "v_proj",
                "linear_fc1_up": "up_proj", "linear_fc1_gate": "gate_proj"}


def _miles_module(patched: bool) -> types.ModuleType:
    module = types.ModuleType(patch_mod.TARGET_MODULES)
    exec(compile(MILES_V020, "miles_v020_target_modules", "exec"), module.__dict__)
    if patched:
        patch_mod.install_on_target_modules(module)
    return module


def _miles_targets(miles, hf_targets, pattern) -> list[str]:
    """Miles' resolve_megatron_lora_targets on Nemotron-H's Bridge mappings (canonical_lora)."""
    targets: dict[str, None] = {}
    for megatron_param, leaves in NEMOTRON_H_BRIDGE.items():
        megatron_module = megatron_param.rsplit(".", 1)[0]
        selections = []
        for layer, kind in enumerate(pattern):
            if not set(leaves) <= LAYER_LEAVES[kind]:
                continue
            parameters = {f"backbone.layers.{layer}.mixer.{leaf}.weight" for leaf in leaves}
            selected = {p for p in parameters if any(fnmatch.fnmatchcase(miles._hf_leaf(p), t) for t in hf_targets)}
            selections.append((parameters, selected))
        if not any(selected for _, selected in selections):
            continue
        assert all(selected for _, selected in selections)
        for parameters, selected in selections:
            targets.update(dict.fromkeys(miles._resolve_adapter_targets(
                megatron_module, parameters, selected, canonical=True)))
    return list(targets)


def _bridge_canonical_adapters(targets, nano) -> dict[str, tuple[tuple[int, int], tuple[int, int]]]:
    """CanonicalLoRA (a0c6d6e09) on Nemotron-H: its target asserts, then the adapters
    ``transform`` builds, keyed by the HF module PEFT names for each, as (lora_A, lora_B) shapes."""
    mapping = collections.defaultdict(set)
    for target in targets:
        assert not target.endswith("linear_qkv"), "Canonical LoRA does not support target 'linear_qkv'"
        assert not target.endswith("linear_fc1"), (
            "Canonical LoRA does not support target 'linear_fc1'. Either use 'linear_fc1' with LoRA() or "
            "use ['linear_fc1_up', 'linear_fc1_gate'] with Canonical LoRA")
        component = target.rsplit(".", 1)[-1]
        canonical = target
        for suffix, fused in (("linear_q", "linear_qkv"), ("linear_k", "linear_qkv"), ("linear_v", "linear_qkv"),
                              ("linear_fc1_up", "linear_fc1"), ("linear_fc1_gate", "linear_fc1")):
            if target.endswith(suffix):
                canonical = target.removesuffix(suffix) + fused
                break
        mapping[canonical].add(component)
    cfg = nano.config
    hidden, heads, groups, head_dim = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    gated = False  # Nemotron-H's MLP: relu2, gated_linear_unit False
    adapters = {}
    for layer, kind in enumerate(nano.pattern):
        for megatron_param, leaves in NEMOTRON_H_BRIDGE.items():
            if not set(leaves) <= LAYER_LEAVES[kind]:
                continue
            concrete = megatron_param.rsplit(".", 1)[0].replace("*", str(layer))
            match = next((t for t in mapping if fnmatch.fnmatchcase(concrete, t)), None)
            if match is None:
                continue
            components, name = mapping[match], concrete.rsplit(".", 1)[-1]
            prefix = f"model.layers.{layer}.mixer."
            if name == "linear_qkv":
                out = {"linear_q": heads * head_dim, "linear_k": groups * head_dim, "linear_v": groups * head_dim}
                for component in components:
                    adapters[prefix + COMPONENT_HF[component]] = ((RANK, hidden), (out[component], RANK))
            elif name == "linear_fc1" and not gated:
                if "linear_fc1_up" in components:  # non-gated fc1: one adapter on the whole layer
                    adapters[prefix + "up_proj"] = ((RANK, hidden), (cfg.intermediate_size, RANK))
            else:
                linear = nano.linear[prefix + leaves[0]]
                adapters[prefix + leaves[0]] = ((RANK, linear.in_features), (linear.out_features, RANK))
    return adapters


def _peft_pairs(specs):
    pairs = collections.defaultdict(dict)
    for spec in specs:
        pairs[_module(spec.name)][spec.name.rsplit(".lora_", 1)[1][0]] = tuple(spec.shape)
    return {module: (sides["A"], sides["B"]) for module, sides in pairs.items()}


@pytest.mark.parametrize("choice", ["all-linear", "attention"])
def test_miles_targets_build_exactly_the_peft_spec_in_bridge(nano, choice):
    specs = derive_peft_lora_specs(str(nano.path), None, rank=RANK, targets=choice, routed_experts=True)
    hf_targets = rl_export.adapter_targets(specs)
    targets = _miles_targets(_miles_module(patched=True), hf_targets, nano.pattern)
    if choice == "all-linear":
        assert sorted(targets) == [
            "decoder.layers.*.mixer.in_proj", "decoder.layers.*.mlp.linear_fc1_up", "decoder.layers.*.mlp.linear_fc2",
            "decoder.layers.*.self_attention.linear_k", "decoder.layers.*.self_attention.linear_proj",
            "decoder.layers.*.self_attention.linear_q", "decoder.layers.*.self_attention.linear_v"]
    assert _bridge_canonical_adapters(targets, nano) == _peft_pairs(specs)


def test_unpatched_miles_reproduces_the_phase_g_refusal(nano):
    specs = derive_peft_lora_specs(str(nano.path), None, rank=RANK, targets="all-linear", routed_experts=True)
    targets = _miles_targets(_miles_module(patched=False), rl_export.adapter_targets(specs), nano.pattern)
    assert "decoder.layers.*.mlp.linear_fc1" in targets
    with pytest.raises(AssertionError, match="Canonical LoRA does not support target 'linear_fc1'"):
        _bridge_canonical_adapters(targets, nano)


# (megatron_module, checkpoint_parameters, selected, canonical), Miles' answer after the patch,
# and whether the patch changed it
P = "backbone.layers.1.mixer."
RESOLVE_CASES = [
    # patched: Nemotron-H dense relu2 fc1, and the MoE models' shared expert
    (("decoder.layers.*.mlp.linear_fc1", {P + "up_proj.weight"}, {P + "up_proj.weight"}, True),
     ["decoder.layers.*.mlp.linear_fc1_up"], True),
    (("decoder.layers.*.mlp.shared_experts.linear_fc1", {P + "shared_experts.up_proj.weight"},
      {P + "shared_experts.up_proj.weight"}, True), ["decoder.layers.*.mlp.shared_experts.linear_fc1_up"], True),
    # gated fc1 (Qwen3 / Llama): Miles splits it itself
    (("decoder.layers.*.mlp.linear_fc1", {"m.gate_proj.weight", "m.up_proj.weight"},
      {"m.gate_proj.weight", "m.up_proj.weight"}, True),
     ["decoder.layers.*.mlp.linear_fc1_gate", "decoder.layers.*.mlp.linear_fc1_up"], False),
    # one packed gate_up_proj (GLM-4 dense) keeps Miles' own answer
    (("decoder.layers.*.mlp.linear_fc1", {"m.gate_up_proj.weight"}, {"m.gate_up_proj.weight"}, True),
     ["decoder.layers.*.mlp.linear_fc1"], False),
    # routed-expert fc1 keeps Miles' expert rule
    (("decoder.layers.*.mlp.experts.linear_fc1", {"m.experts.0.up_proj.weight"},
      {"m.experts.0.up_proj.weight"}, True),
     ["decoder.layers.*.mlp.experts.linear_fc1_gate", "decoder.layers.*.mlp.experts.linear_fc1_up"], False),
    # plain LoRA takes the bare module
    (("decoder.layers.*.mlp.linear_fc1", {P + "up_proj.weight"}, {P + "up_proj.weight"}, False),
     ["decoder.layers.*.mlp.linear_fc1"], False),
    # other single-source modules
    (("decoder.layers.*.mixer.in_proj", {P + "in_proj.weight"}, {P + "in_proj.weight"}, True),
     ["decoder.layers.*.mixer.in_proj"], False),
    (("decoder.layers.*.mlp.linear_fc2", {P + "down_proj.weight"}, {P + "down_proj.weight"}, True),
     ["decoder.layers.*.mlp.linear_fc2"], False),
    (("decoder.layers.*.mlp.linear_fc1_up", {P + "up_proj.weight"}, {P + "up_proj.weight"}, True),
     ["decoder.layers.*.mlp.linear_fc1_up"], False),
]


@pytest.mark.parametrize("case,want,changed", RESOLVE_CASES)
def test_patch_changes_only_the_non_gated_fc1(case, want, changed):
    module, parameters, selected, canonical = case
    patched, original = _miles_module(patched=True), _miles_module(patched=False)
    # Miles walks the selected set: a split's order follows set iteration
    assert sorted(patched._resolve_adapter_targets(module, parameters, selected, canonical=canonical)) == want
    before = sorted(original._resolve_adapter_targets(module, parameters, selected, canonical=canonical))
    assert (before != want) is changed
    if changed:  # what Miles answered before is the target CanonicalLoRA refused (phase G)
        assert before == [module]


def test_patch_leaves_a_partial_fused_selection_to_miles():
    miles = _miles_module(patched=True)
    with pytest.raises(AssertionError, match="requires all HF targets"):
        miles._resolve_adapter_targets("decoder.layers.*.self_attention.linear_proj",
                                       {"a.o_proj.weight", "a.x.weight"}, {"a.o_proj.weight"}, canonical=False)


# predicate probes: (megatron_module, checkpoint_parameters, selected, canonical) -> non_gated_fc1
PREDICATE_PROBES = [(case, changed) for case, _, changed in RESOLVE_CASES] + [
    (("decoder.layers.*.mlp.linear_fc1", {P + "up_proj.weight"}, set(), True), False),
    (("decoder.layers.*.mlp.linear_fc1", {"a.up_proj.weight", "b.up_proj.weight"},
      {"a.up_proj.weight", "b.up_proj.weight"}, True), False),
]
PREDICATE_CONDITIONS = ("canonical", "fc1", "dense", "single", "selected", "up")


def _mutant(drop):
    def predicate(module, parameters, selected, *, canonical):
        checks = {
            "canonical": lambda: canonical,
            "fc1": lambda: module.endswith(".linear_fc1"),
            "dense": lambda: ".experts." not in module,
            "single": lambda: len(parameters) == 1,
            "selected": lambda: set(selected) == set(parameters),
            "up": lambda: all(patch_mod._hf_leaf(p) == "up_proj" for p in parameters),
        }
        return all(check() for name, check in checks.items() if name != drop)
    return predicate


def test_predicate_probes_hold():
    for case, want in PREDICATE_PROBES:
        module, parameters, selected, canonical = case
        assert patch_mod.non_gated_fc1(module, parameters, selected, canonical=canonical) is want, case
        assert _mutant(None)(module, parameters, selected, canonical=canonical) is want, case


@pytest.mark.parametrize("drop", PREDICATE_CONDITIONS)
def test_every_predicate_mutant_is_caught(drop):
    """Dropping any one condition of the patch predicate flips at least one probe."""
    mutant = _mutant(drop)
    flipped = [case for case, want in PREDICATE_PROBES
               if mutant(case[0], case[1], case[2], canonical=case[3]) is not want]
    assert flipped, f"mutant without {drop!r} survives"


def test_target_rule_mutants_are_caught(nano, monkeypatch):
    """Re-admitting Mamba out_proj, dropping in_proj, or the old MoE test breaks the spec checks."""
    def problems(choice="all-linear"):
        specs = derive_peft_lora_specs(str(nano.path), None, rank=RANK, targets=choice, routed_experts=True)
        return _problems(specs, nano, choice)

    assert problems() == []
    with monkeypatch.context() as m:
        m.setattr(rl_export, "_MAMBA_LORA_EXCLUDED", frozenset({"conv1d"}))
        assert any("out_proj" in p for p in problems())
    with monkeypatch.context() as m:
        m.setattr(rl_export, "_MAMBA_LORA_EXCLUDED", frozenset({"out_proj", "conv1d", "in_proj"}))
        assert any("in_proj" in p for p in problems())
    with monkeypatch.context() as m:
        m.setattr(rl_export, "_MAMBA_MODEL_TYPES", frozenset())
        assert any("out_proj" in p for p in problems())
        assert any("out_proj" in p for p in problems("attention"))
    with monkeypatch.context() as m:
        m.setattr(learner, "is_moe_config", lambda c: True)
        assert problems("auto") != []


def test_fc1_shape_mutant_is_caught(nano):
    """Bridge treating the relu2 fc1 as a gate/up pair would build half-width adapters."""
    specs = derive_peft_lora_specs(str(nano.path), None, rank=RANK, targets="all-linear", routed_experts=True)
    adapters = _bridge_canonical_adapters(
        _miles_targets(_miles_module(patched=True), rl_export.adapter_targets(specs), nano.pattern), nano)
    up = "model.layers.1.mixer.up_proj"
    halved = {**adapters, up: (adapters[up][0], (nano.config.intermediate_size // 2, RANK))}
    assert adapters == _peft_pairs(specs) != halved

def test_patch_installs_once_and_keeps_the_original():
    miles = _miles_module(patched=False)
    original = miles._resolve_adapter_targets
    patch_mod.install_on_target_modules(miles)
    first = miles._resolve_adapter_targets
    patch_mod.install_on_target_modules(miles)
    assert miles._resolve_adapter_targets is first
    assert first.__wrapped__ is original


@pytest.mark.parametrize("with_miles", [True, False])
def test_sitecustomize_arms_the_patch_only_where_miles_is_installed(tmp_path, with_miles):
    site = tmp_path / "site"
    if with_miles:
        pkg = site / "miles" / "backends" / "megatron_utils" / "lora"
        pkg.mkdir(parents=True)
        for d in (site / "miles", site / "miles" / "backends", site / "miles" / "backends" / "megatron_utils", pkg):
            (d / "__init__.py").write_text("")
        (pkg / "target_modules.py").write_text(MILES_V020)
    probe = textwrap.dedent(f"""
        import sys
        from yeto.rl.adapters.miles.models.partial_experts import hooks
        armed = hooks.armed_module_names()
        print("armed", {patch_mod.TARGET_MODULES!r} in armed)
        if {with_miles}:
            import miles.backends.megatron_utils.lora.target_modules as tm
            print("patched", hasattr(tm._resolve_adapter_targets, "__wrapped__"))
            print(tm._resolve_adapter_targets("decoder.layers.*.mlp.linear_fc1", {{"x.up_proj.weight"}},
                                              {{"x.up_proj.weight"}}, canonical=True))
    """)
    env = {"PYTHONPATH": f"{REPO}:{site}", "PATH": "/usr/bin:/bin"}
    out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    if with_miles:
        assert out.stdout.split("\n")[:3] == [
            "armed True", "patched True", "['decoder.layers.*.mlp.linear_fc1_up']"]
    else:
        assert out.stdout.strip() == "armed False"


# --- golden: the other models' LoRA targets ----------------------------------------------------

GOLDEN = json.loads((FIXTURES / "lora_targets_golden.json").read_text())


def _tiny_configs():
    out = {
        "qwen3": transformers.Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                          num_attention_heads=2, num_key_value_heads=1, head_dim=8),
        "llama": transformers.LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                          num_attention_heads=2, num_key_value_heads=1),
        "qwen3_moe": transformers.Qwen3MoeConfig(
            vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=8, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_experts=4, num_experts_per_tok=2),
        "deepseek_v3": transformers.DeepseekV3Config(
            vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=8, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, n_routed_experts=4, num_experts_per_tok=2,
            n_shared_experts=1, first_k_dense_replace=1, q_lora_rank=8, kv_lora_rank=8, qk_rope_head_dim=4,
            qk_nope_head_dim=4, v_head_dim=4, n_group=1, topk_group=1),
    }
    for config in out.values():
        config.architectures = [type(config).__name__.replace("Config", "ForCausalLM")]
    return out


def _golden_row(config, choice, routed):
    with tempfile.TemporaryDirectory() as path:
        config.save_pretrained(path)
        try:
            specs = derive_peft_lora_specs(path, None, rank=4, targets=choice, routed_experts=routed)
        except Exception as exc:  # recorded as such: the golden pins refusals too
            return {"error": type(exc).__name__}
    leaves = collections.Counter(_module(s.name).rsplit(".", 1)[-1] for s in specs if ".lora_A" in s.name)
    return {"n": len(specs), "leaves": dict(sorted(leaves.items())), "hash": canonical_layout_hash(specs)[:16]}


def test_other_models_lora_targets_match_the_golden():
    import peft

    if peft.__version__ != GOLDEN["_peft"] or transformers.__version__ != GOLDEN["_transformers"]:
        pytest.skip(f"golden recorded with peft {GOLDEN['_peft']} / transformers {GOLDEN['_transformers']}")
    rows = {}
    for name, config in _tiny_configs().items():
        for choice in ("auto", "attention", "all-linear"):
            rows[f"{name}/{choice}/target"] = rl_export.target_modules(choice, config)
            rows[f"{name}/{choice}/learner"] = learner.resolve_lora_targets(choice, config)
            for routed in (False, True):
                rows[f"{name}/{choice}/routed={routed}"] = _golden_row(config, choice, routed)
    from yeto.rl.adapters.miles.models import flash_next_provider
    from yeto.rl.adapters.miles.models.deepseek_v41 import ports_recipe as deepseek_v41
    from yeto.rl.engine import kimi_k31_lora

    rows["kimi_k31"] = {k: list(v) for k, v in sorted(kimi_k31_lora.TARGET_MODULES.items())}
    rows["deepseek_v41"] = {k: list(v) for k, v in sorted(deepseek_v41.TARGET_MODULES.items())}
    rows["flash_next"] = flash_next_provider.target_modules()
    assert rows == GOLDEN["rows"]
