"""Trainer and rollout defaults and explicit on-demand overrides."""

import json
from types import SimpleNamespace

import pytest

from yeto import cli
from yeto.gpu_spec import parse_gpu_spec
from yeto.launch import trainer_loop, trainer_provision
from yeto.launch.pool import daytona_provider, sky_provider, together_provider
from yeto.launch.rollout import offers, pools
from yeto.rl import up
from yeto.rl.engine.session_host import pool_preemption


@pytest.mark.parametrize("spot", [None, False, True])
def test_sky_resources_and_offer_list(tmp_path, spot):
    resources = {"infra": "aws", "accelerators": "H100:8"}
    if spot is not None:
        resources["use_spot"] = spot
    expected = spot is not False
    for cfg in ({"resources": resources}, {"offers": [{"resources": resources}]}):
        offer, = offers.offers_from_config(cfg)
        assert offer.resources["use_spot"] is expected
        assert offer.key.endswith("/spot" if expected else "/od")
        assert pool_preemption({"provider": {"kind": "sky", **cfg}}) == ("sky", expected)
    sky = sky_provider.SkyProvider("run", slots=[1], resources=resources, record=tmp_path / "cloud.json")
    assert sky.resources["use_spot"] is expected
    assert ("use_spot" in resources) == (spot is not None)


def test_candidates_keep_their_explicit_mix():
    choices = offers.offers_from_config({"candidates": {"gpus": ["H100"]}})
    assert not choices[0].resources["use_spot"]
    assert any(c.resources["use_spot"] for c in choices)


@pytest.mark.parametrize("options,spot", [({}, True), ({"spot": False}, False), ({"use_spot": False}, False),
                                          ({"evictable": False}, False)])
def test_provider_defaults_and_pool_overrides(tmp_path, monkeypatch, options, spot):
    monkeypatch.setenv("YETO_NC_STATE_DIR", str(tmp_path))
    for kind, module in [("daytona", daytona_provider), ("together", together_provider)]:
        provider = {"kind": kind, "image": "train"}
        if kind == "together":
            provider.update(cluster_id="test", command=["train"])
        entry = {"provider": provider, "shard_base": "gpu", "slots": [1], "target": 1, **options}
        cfg = pools.resolve({"samplers": [entry]}, tmp_path)[0].load()
        machine = module.registry_factory(cfg, "run", dict(cfg["provider"]))
        assert (machine.spot if kind == "daytona" else machine.evictable) is spot
        assert pool_preemption(cfg) == (kind, spot)


@pytest.mark.parametrize("options,expected", [({}, []), ({"evictable": True}, []),
                                               ({"evictable": False}, ["--on-demand"]),
                                               ({"gpu_pool": "on_demand"}, ["--on-demand"]),
                                               ({"use_spot": False}, ["--on-demand"]),
                                               ({"spot": False}, ["--on-demand"])])
def test_run_config_trainer(tmp_path, options, expected):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"run": "test", "store": "weka:///foo", "trainer": {"argv": [], **options},
                                "samplers": [{"name": "samplers"}]}))
    cfg = up.load_config(str(path))
    assert cfg["trainer"]["argv"] == expected
    run = SimpleNamespace(cfg=cfg, cluster_preflight_passed=False, trainer_restart=lambda: False,
                          continue_from_release=lambda argv: False)
    assert up.Run.trainer_argv(run) == expected


def test_launch_cli_and_programmatic_trainer():
    parser = cli.build_parser()
    launch = next(a for a in parser._actions if isinstance(a.choices, dict) and "launch" in a.choices).choices["launch"]
    assert launch.get_default("spot") is True
    assert launch._option_string_actions["--on-demand"].const is False
    spec, = parse_gpu_spec("together:2x8xB200")
    for args, expected in [(SimpleNamespace(), True), (SimpleNamespace(spot=False), False)]:
        args.rl_node_class = ["island0=trainer"]
        assert trainer_loop.node_specs(args)[0].spot is expected
        prov = trainer_provision.TrainerProvision(args, None, [spec], ["trainer"], no_sync=True)
        adapter = prov.source("trainer", spec)
        assert isinstance(adapter, trainer_provision.TogetherSource)
        attrs = adapter.ledger_attrs(prov, SimpleNamespace(spec=spec))
        assert attrs["use_spot"] is expected
        assert attrs["gpu_pool"] == ("preemptible" if expected else "on_demand")


@pytest.mark.parametrize("invalid", [
    {"evictable": False, "spot": True}, {"use_spot": True, "evictable": False},
    {"spot": False, "use_spot": True}, {"evictable": 1}, {"spot": "false"},
    {"use_spot": None}, {"spot": True, "use_spot": 1},
])
def test_invalid_aliases_rejected_consistently(invalid):
    section = {"kind": "daytona", "image": "train", **invalid}
    with pytest.raises(ValueError, match="spot|evictable"):
        daytona_provider.from_config({"provider": section, "slots": [0]}, "test")
    with pytest.raises(ValueError, match="spot|evictable"):
        together_provider.provider_options(invalid)
    for kind in ("daytona", "together", "sky"):
        with pytest.raises(ValueError, match="spot|evictable"):
            pool_preemption({"provider": {"kind": kind, "resources": {}, **invalid}})
    for doc in [{"offers": [{"resources": {}}]}, {"resources": {}}, {"candidates": {"gpus": ["H100"]}}]:
        with pytest.raises(ValueError, match="spot|evictable"):
            offers.offers_from_config({**doc, **invalid})
    with pytest.raises(ValueError, match="spot|evictable"):
        up._trainer_launch_argv({"argv": [], **invalid})


@pytest.mark.parametrize("alias", ["evictable", "use_spot", "spot"])
@pytest.mark.parametrize("branch", ["resources", "offers", "candidates"])
def test_sky_pool_opt_out_overrides_nested_spot(alias, branch):
    resources = {"infra": "nebius/eu-north1", "accelerators": "H100:8", "use_spot": True}
    base = {"resources": resources, "offers": [{"resources": resources}], "candidates": {"gpus": ["H100"]}}
    doc = {branch: base[branch], alias: False}
    selected = offers.offers_from_config(doc)
    assert selected and all(not o.resources["use_spot"] and o.key.endswith("/od") for o in selected)
    assert resources["use_spot"] is True
    assert pool_preemption({"provider": {"kind": "sky", **doc}}) == ("sky", False)


@pytest.mark.parametrize("alias", ["evictable", "use_spot"])
@pytest.mark.parametrize("kind", ["daytona", "sky", "together"])
@pytest.mark.parametrize("key", ["pool", "samplers"])
def test_pool_file_opt_out_replaces_inherited_alias(tmp_path, monkeypatch, alias, kind, key):
    monkeypatch.setenv("YETO_NC_STATE_DIR", str(tmp_path))
    base = {"kind": kind, "spot": True}
    if kind == "sky":
        base["resources"] = {"infra": "aws", "use_spot": True}
    else:
        base["image"] = "img"
    if kind == "together":
        base.update(cluster_id="id", gpu_pool="preemptible")
    path = tmp_path / "base.json"
    path.write_text(json.dumps({"shard_base": "s", "target": 1, "slots": [0], "provider": base}))
    entry = {"config": str(path), alias: False}
    ref, = pools.resolve({key: entry if key == "pool" else [entry]}, tmp_path)
    cfg = ref.load()
    assert pool_preemption(cfg) == (kind, False)
    if kind == "daytona":
        assert not daytona_provider.from_config(cfg, "test").spot
    if kind == "together":
        assert together_provider.registry_factory(cfg, "test", cfg["provider"]).gpu_pool == "on_demand"
    if kind == "sky":
        assert not sky_provider.from_config(cfg, "test").resources["use_spot"]
    assert json.loads(path.read_text())["provider"] == base


def test_candidate_opt_out_and_conflicting_spot_only():
    selected = offers.offers_from_config({"candidates": {"evictable": False}})
    assert selected and all(not c.resources["use_spot"] for c in selected)
    with pytest.raises(ValueError, match="spot_only"):
        offers.offers_from_config({"evictable": False, "candidates": {"spot_only": True}})
    with pytest.raises(ValueError, match="spot_only"):
        pool_preemption({"provider": {"kind": "sky", "evictable": False, "candidates": {"spot_only": True}}})
    with pytest.raises(ValueError, match="use_spot"):
        offers.offers_from_config({"resources": {"use_spot": 0}})


@pytest.mark.parametrize("options", [
    {"gpu_pool": "on_demand", "evictable": True}, {"gpu_pool": "preemptible", "evictable": False},
    {"gpu_pool": "preemptible", "argv": ["--on-demand"]}, {"evictable": True, "argv": ["--on-demand"]},
    {"spot": True, "argv": ["--on-demand"]},
])
def test_contradictory_trainer_options_rejected(options):
    with pytest.raises(ValueError, match="conflict"):
        up._trainer_launch_argv({"argv": [], **options})


def test_missing_spot_flag_matches_cli_for_volumes_and_sampler(monkeypatch):
    from yeto import launcher
    from yeto.cloud import droppable, nebius_reclaim
    from yeto.rl.engine import sample_roles

    monkeypatch.setattr(sample_roles, "island_env", lambda args: {"role": "sampler"})
    assert droppable.island_keeps_spot_volume(SimpleNamespace())
    assert launcher._spot_sampler_cloud_env(SimpleNamespace(), "nebius") == nebius_reclaim.spot_sampler_env()
    assert launcher._spot_sampler_cloud_env(SimpleNamespace(spot=False), "nebius") == {}
