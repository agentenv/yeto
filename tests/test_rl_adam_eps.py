"""``--rl-adam-eps``: explicit AdamW epsilon opt-in, recipe deduplication, validation, and
full-parameter long-context advisory (fp4-sr-and-cispo-recipes PR-1)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from yeto.config_errors import ConfigError
from yeto.rl.adapters.miles import config as mc
from yeto.rl.adapters.miles import island_entry
from yeto.rl.adapters.miles.models.deepseek_v4 import ports_recipe as dsv4_recipe
from yeto.rl.adapters.miles.models.kimi_k31 import ports_recipe as k31_recipe
from yeto.rl.engine import run_config as rc
from yeto.rl.engine.algorithm import AlgorithmSpec


def _flag_value(argv, flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


def _full_param_config(*, adam_eps=None, recipe_name=rc.RECIPE_GENERIC, seq_len=32768,
                       expert_selection=None, parameter_mode="full", expert_full_count=0):
    from test_rl_miles_adapter_config import make_config

    base = make_config(colocated=False, with_moe=recipe_name in (rc.RECIPE_KIMI_K31, rc.RECIPE_DEEPSEEK_V4_FLASH))
    if recipe_name == rc.RECIPE_KIMI_K31:
        geometry = dataclasses.replace(
            base.geometry,
            num_layers=4,
            moe=rc.MoeGeometry(896, 3072, 16, [0, 1, 1, 1], 3072),
        )
        parallel = dataclasses.replace(base.parallel, expert_parallel=8, actor_num_gpus_per_node=8,
                                       visible_gpus_per_node=8, data_parallel=1, dedicated_rollout_gpus=None)
    elif recipe_name == rc.RECIPE_DEEPSEEK_V4_FLASH:
        geometry = base.geometry
        parallel = dataclasses.replace(base.parallel, data_parallel=1)
    else:
        geometry = base.geometry
        parallel = dataclasses.replace(base.parallel, data_parallel=1)
    return dataclasses.replace(
        base,
        geometry=geometry,
        parallel=parallel,
        model_recipe=dataclasses.replace(
            base.model_recipe,
            name=recipe_name,
            expert_selection=expert_selection,
        ),
        trainable=dataclasses.replace(
            base.trainable,
            parameter_mode=parameter_mode,
            expert_full_count=expert_full_count,
        ),
        serving=dataclasses.replace(
            base.serving,
            offload_train=False if parameter_mode == "lora" and parallel.dedicated_rollout_gpus else base.serving.offload_train,
        ),
        batch=dataclasses.replace(base.batch, seq_len=seq_len),
        algorithm=dataclasses.replace(base.algorithm, adam_eps=adam_eps),
    )


# ------------------------------------------------------------------ validation


@pytest.mark.parametrize("bad", [0, 0.0, -1e-8, float("nan"), float("inf"), float("-inf"), True, False, "abc"])
def test_validate_adam_eps_rejects_invalid_values(bad):
    with pytest.raises(ConfigError):
        rc.validate_adam_eps(bad)


def test_validate_adam_eps_accepts_none_and_positive_floats():
    assert rc.validate_adam_eps(None) is None
    assert rc.validate_adam_eps(1e-7) == 1e-07
    assert rc.validate_adam_eps("1e-7") == 1e-07
    assert rc.validate_adam_eps(1e-8) == 1e-08


@pytest.mark.parametrize("bad", [0.0, -1e-7, float("nan"), float("inf")])
def test_translate_run_config_rejects_invalid_adam_eps(bad):
    cfg = _full_param_config(adam_eps=bad)
    with pytest.raises(mc.MilesConfigError, match="--rl-adam-eps"):
        mc.translate_run_config(cfg, AlgorithmSpec())


@pytest.mark.parametrize("extra", [("--adam-eps", "0"), ("--adam-eps=-1e-8",), ("--adam-eps", "nan"), ("--adam-eps",)])
def test_translate_run_config_rejects_invalid_extra_argv_adam_eps(extra):
    cfg = _full_param_config()
    with pytest.raises(mc.MilesConfigError, match="--adam-eps"):
        mc.translate_run_config(cfg, AlgorithmSpec(), extra_argv=extra)


# ------------------------------------------------------------------ argv & recipe deduplication


def test_unset_adam_eps_leaves_generic_and_k31_argv_unchanged():
    generic = mc.translate_run_config(_full_param_config(), AlgorithmSpec()).argv
    assert "--adam-eps" not in generic

    k31 = mc.translate_run_config(
        _full_param_config(recipe_name=rc.RECIPE_KIMI_K31, expert_selection="/run/sel.json"),
        AlgorithmSpec(),
        full_parameter_sync=False,
    ).argv
    assert k31.count("--adam-eps") == 1
    assert _flag_value(k31, "--adam-eps") == "1e-08"
    assert k31_recipe.ADAM_EPS == "1e-08"


def test_explicit_rl_adam_eps_emits_single_flag_for_full_param_generic_k31_and_dsv4():
    generic = mc.translate_run_config(_full_param_config(adam_eps=1e-7), AlgorithmSpec()).argv
    assert generic.count("--adam-eps") == 1
    assert _flag_value(generic, "--adam-eps") == "1e-07"

    k31 = mc.translate_run_config(
        _full_param_config(adam_eps=1e-7, recipe_name=rc.RECIPE_KIMI_K31, expert_selection="/run/sel.json"),
        AlgorithmSpec(),
        full_parameter_sync=False,
    ).argv
    assert k31.count("--adam-eps") == 1
    assert _flag_value(k31, "--adam-eps") == "1e-07"

    dsv4 = mc.translate_run_config(
        _full_param_config(
            adam_eps=1e-7,
            recipe_name=rc.RECIPE_DEEPSEEK_V4_FLASH,
            parameter_mode="lora",
            expert_full_count=4,
        ),
        AlgorithmSpec(),
    ).argv
    assert dsv4.count("--adam-eps") == 1
    assert _flag_value(dsv4, "--adam-eps") == "1e-07"


@pytest.mark.parametrize("extra", [("--adam-eps", "1e-7"), ("--adam-eps=1e-7",)])
def test_deepseek_v4_recipe_omits_default_adam_eps_when_overridden(extra):
    trainable = SimpleNamespace(expert_full=True, routed_expert_lora=False)
    default_argv = dsv4_recipe.recipe_argv(trainable)
    assert default_argv.count("--adam-eps") == 1 and _flag_value(default_argv, "--adam-eps") == "1e-08"
    overridden = dsv4_recipe.recipe_argv(trainable, extra_argv=extra)
    assert "--adam-eps" not in overridden


def test_conflicting_rl_adam_eps_and_extra_argv_is_refused_and_equal_deduplicates():
    cfg = _full_param_config(adam_eps=1e-7)
    with pytest.raises(mc.MilesConfigError, match="adam_eps conflict"):
        mc.translate_run_config(cfg, AlgorithmSpec(), extra_argv=("--adam-eps", "1e-6"))

    same = mc.translate_run_config(cfg, AlgorithmSpec(), extra_argv=("--adam-eps", "1e-7")).argv
    assert same.count("--adam-eps") == 1
    assert float(_flag_value(same, "--adam-eps")) == 1e-07


def test_validate_parsed_args_refuses_silently_rewritten_adam_eps():
    cfg = _full_param_config(adam_eps=1e-7)
    launch = mc.translate_run_config(cfg, AlgorithmSpec())
    fake_ns = SimpleNamespace(
        adam_eps=1e-08,
        use_distributed_optimizer=False,
        colocate=False,
        rollout_num_gpus=2,
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        rollout_num_gpus_per_engine=1,
        indep_dp=False,
    )
    with pytest.raises(mc.MilesConfigError, match="rewrote --adam-eps"):
        mc.validate_parsed_args(fake_ns, launch, num_cells=lambda _ns: 1)


# ------------------------------------------------------------------ launcher -> island forwarding & CLI


@pytest.mark.parametrize("cli, expected", [((), None), (("--rl-adam-eps", "1e-7"), 1e-07)])
def test_launcher_forwards_rl_adam_eps_only_when_explicit(monkeypatch, tmp_path, cli, expected):
    from rl_e2e_launch import island_run, learner_from_run

    run = island_run(cli, monkeypatch)
    assert ("--rl-adam-eps" in run) == (expected is not None)
    learner, _env = learner_from_run(run, tmp_path / "home")
    assert learner.rl_adam_eps == expected


@pytest.mark.parametrize("bad", ["0", "-1e-8", "nan", "inf"])
def test_prepare_rl_args_refuses_invalid_rl_adam_eps(bad):
    from test_rl_engine_selection import _cli
    from yeto.launcher import _prepare_rl_args

    args = _cli((f"--rl-adam-eps={bad}",))
    with pytest.raises(ValueError, match="--rl-adam-eps"):
        _prepare_rl_args(args)


def test_sft_mode_refuses_rl_adam_eps():
    from yeto.launcher import _prepare_rl_args

    with pytest.raises(ValueError, match="--training-mode rl"):
        _prepare_rl_args(SimpleNamespace(training_mode="sft", rl_adam_eps=1e-7))


def test_verl_backend_refuses_explicit_rl_adam_eps():
    from yeto.rl.adapters.verl import launch_flags

    refused = {option: off for _dest, off, option in launch_flags.IGNORED_ON_VERL_FULL_PARAMETER}
    assert refused["--rl-adam-eps"] is None
    assert "--rl-adam-eps" in launch_flags.NOT_MAPPED_REASONS


# ------------------------------------------------------------------ advisory


def test_full_param_long_context_advisory_matrix():
    # Triggers: full-parameter, non-K3.1, no expert_selection, Miles, seq_len >= 32768, adam_eps <= 1e-8
    adv_default = rc.full_param_adam_eps_advisory(
        parameter_mode="full", recipe_name=rc.RECIPE_GENERIC, max_seq_len=32768, adam_eps=None,
    )
    assert adv_default is not None and "--rl-adam-eps 1e-7" in adv_default

    adv_explicit_1e8 = rc.full_param_adam_eps_advisory(
        parameter_mode="full", recipe_name=rc.RECIPE_GLM5_NEXT, max_seq_len=65536, adam_eps=1e-8,
    )
    assert adv_explicit_1e8 is not None and "--rl-adam-eps 1e-7" in adv_explicit_1e8

    # Silent when adam_eps > 1e-8 (e.g. 1e-7)
    assert rc.full_param_adam_eps_advisory(
        parameter_mode="full", recipe_name=rc.RECIPE_GENERIC, max_seq_len=65536, adam_eps=1e-7,
    ) is None
    # Silent when context < 32768
    assert rc.full_param_adam_eps_advisory(
        parameter_mode="full", recipe_name=rc.RECIPE_GENERIC, max_seq_len=32767, adam_eps=None,
    ) is None
    # Silent for LoRA
    assert rc.full_param_adam_eps_advisory(
        parameter_mode="lora", recipe_name=rc.RECIPE_GENERIC, max_seq_len=65536, adam_eps=None,
    ) is None
    # Silent for K3.1 partial experts
    assert rc.full_param_adam_eps_advisory(
        parameter_mode="full", recipe_name=rc.RECIPE_KIMI_K31, max_seq_len=262144, adam_eps=1e-8,
    ) is None
    # Silent for generic partial-expert selection (also freezes embedding/lm_head)
    assert rc.full_param_adam_eps_advisory(
        parameter_mode="full", recipe_name=rc.RECIPE_GENERIC, max_seq_len=65536, adam_eps=None,
        expert_selection="/run/selection.json",
    ) is None
    # Silent for sampler-only islands and non-Miles backends
    assert rc.full_param_adam_eps_advisory(
        parameter_mode="full", recipe_name=rc.RECIPE_GENERIC, max_seq_len=65536, adam_eps=None,
        sample_role="sampler",
    ) is None
    assert rc.full_param_adam_eps_advisory(
        parameter_mode="full", recipe_name=rc.RECIPE_GENERIC, max_seq_len=65536, adam_eps=None,
        backend="verl",
    ) is None


def test_launcher_dry_run_emits_non_blocking_advisory_for_full_param_long_context(capsys, monkeypatch):
    from test_rl_engine_selection import _cli
    from yeto.launcher import _prepare_rl_args, dry_run_plan

    monkeypatch.setattr("yeto.modal_runner.modal_available", lambda: True)

    def _run_plan(extra):
        args = _cli(extra)
        args.source_sha256 = "a" * 64
        args.reward_sha256 = "b" * 64
        _prepare_rl_args(args)
        err = capsys.readouterr().err
        return dry_run_plan(args), err

    base_full = (
        "--tuning", "full",
        "--rl-single-island-no-sync",
        "--controller", "local",
        "--rl-placement", "fixed-partition",
        "--rl-rollout-gpus", "1",
        "--gpu", "modal:2xh100",
        "--seq-len", "32768",
        "--rollout-max-response-len", "32768",
    )
    plan, err = _run_plan(base_full)
    assert plan["dry_run"] is True
    assert "advisories" in plan and len(plan["advisories"]) == 1
    assert "--rl-adam-eps 1e-7" in plan["advisories"][0]
    assert f"[launcher] advisory: {plan['advisories'][0]}" in err

    # With explicit --rl-adam-eps 1e-7, advisory disappears and plan omits the key
    plan_1e7, err_1e7 = _run_plan((*base_full, "--rl-adam-eps", "1e-7"))
    assert "advisories" not in plan_1e7
    assert "--rl-adam-eps 1e-7" not in err_1e7

    # LoRA at 32768 never triggers advisory
    plan_lora, err_lora = _run_plan((
        "--tuning", "lora",
        "--rl-single-island-no-sync",
        "--controller", "local",
        "--gpu", "modal:2xh100",
        "--seq-len", "32768",
        "--rollout-max-response-len", "32768",
    ))
    assert "advisories" not in plan_lora
    assert "--rl-adam-eps 1e-7" not in err_lora


def test_island_startup_emits_advisory_only_when_effective_eps_at_or_below_1e8(capsys):
    cfg = _full_param_config(seq_len=32768)
    advisory = island_entry._emit_adam_eps_advisory(cfg, SimpleNamespace(adam_eps=1e-08))
    err = capsys.readouterr().err
    assert advisory is not None and f"[rl] advisory: {advisory}" in err

    # Extra argv or --rl-adam-eps setting 1e-7 silences it
    assert island_entry._emit_adam_eps_advisory(cfg, SimpleNamespace(adam_eps=1e-07)) is None
    assert capsys.readouterr().err == ""

    # K3.1 partial experts stays silent even at 262k and 1e-08
    k31_cfg = _full_param_config(recipe_name=rc.RECIPE_KIMI_K31, seq_len=262144, expert_selection="/run/sel.json")
    assert island_entry._emit_adam_eps_advisory(k31_cfg, SimpleNamespace(adam_eps=1e-08)) is None
    assert capsys.readouterr().err == ""
