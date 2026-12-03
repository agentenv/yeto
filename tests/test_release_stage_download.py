"""--rl-init-from-release by pipeline stage (``init_from_release --layers``).

A Kimi-K3.1 trainer node loads only the decoder layers of its pipeline stages, so a
restart downloads only the release files of those layers plus the shared files. The
stages follow ``ssh_weights.node_stages`` (the base weights' stage copy). Over an
object store a node fetches its part; the overlay it builds must load the same
tensors for its layers as an overlay of the whole download."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from yeto.launch import ssh_weights
from yeto.rl.engine import init_from_release as ifr
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.policy_release import PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore

SEL = "b" * 64
PARTIAL = {"expert_selection_sha256": SEL, "partial_experts": {"model": "kimi_k31", "num_trainable": 2}}
NUM_LAYERS = 8  # decoder layers 0..7; layer 8 is the MTP layer (the last stage's)
PP, CARDS, NODES = 4, 8, 16
TENSOR = "language_model.model.layers.{layer}.block_sparse_moe.experts.{e}.w1.weight"


def _object_store(root: Path) -> CheckpointStore:
    store = CheckpointStore(root)
    store.objects = DirectoryObjectStore(root)
    return store


def _base(tmp_path: Path) -> Path:
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": NUM_LAYERS}}))
    weight_map = {}
    for layer in range(NUM_LAYERS + 1):
        name = f"base-{layer:02d}.safetensors"
        tensors = {TENSOR.format(layer=layer, e=e): torch.zeros(4, 4) for e in range(3)}
        save_file(tensors, str(base / name))
        weight_map.update({t: name for t in tensors})
    save_file({"language_model.model.embed_tokens.weight": torch.zeros(2, 4)}, str(base / "base-embed.safetensors"))
    weight_map["language_model.model.embed_tokens.weight"] = "base-embed.safetensors"
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return base


def _release(root: Path) -> PolicyReleaseStore:
    """A partial-experts release: one file per layer (2 trained experts each)."""
    releases = PolicyReleaseStore(_object_store(root), keep=3, cache_dir=root.parent / "cache-part")

    def write(directory: Path) -> None:
        weight_map = {}
        for layer in range(1, NUM_LAYERS + 1):
            name = f"model-{layer:05d}.safetensors"
            tensors = {TENSOR.format(layer=layer, e=e): torch.full((4, 4), float(layer * 10 + e)) for e in (0, 1)}
            save_file(tensors, str(directory / name))
            weight_map.update({t: name for t in tensors})
        (directory / "config.json").write_text("{}")
        (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    releases.release(7, "h7", write, manifest=PARTIAL)
    return releases


def _addresses() -> list[str]:
    return [f"10.0.0.{i + 1}" for i in range(NODES)]


def _node(rank: int, **extra) -> ifr.LayerChoice:
    env = {"SKYPILOT_NODE_IPS": "\n".join(_addresses()), "SKYPILOT_NODE_RANK": str(rank), **extra}
    return ifr.LayerChoice("node", pipeline_parallel=PP, cards_per_node=CARDS, environ=env)


def test_a_stage_1_node_requests_only_its_layers_and_the_shared_files(tmp_path):
    base, releases = _base(tmp_path), _release(tmp_path / "store")
    release = releases.latest()
    stages = ssh_weights.node_stages(_addresses(), CARDS, PP)
    rank = stages.index((1,))
    choice = _node(rank)
    layers, count = choice.resolve(base)
    assert (layers, count) == (range(2, 4), NUM_LAYERS) and choice.describe() == "2:4 (stage 1)"
    assert ifr.stage_files(releases, release, (layers, count)) == {
        "model-00002.safetensors", "model-00003.safetensors", "config.json", "model.safetensors.index.json"}
    last = _node(stages.index((3,)))
    assert "model-00008.safetensors" in ifr.stage_files(releases, release, last.resolve(base))  # the MTP layer
    # every node of the island: each stage's files about once per node of that stage
    total = 0
    for r in range(NODES):
        names = ifr.stage_files(releases, release, _node(r).resolve(base))
        total += sum(release.files[n] for n in names if n.endswith(".safetensors"))
    weights = sum(size for name, size in release.files.items() if name.endswith(".safetensors"))
    assert total == weights * (NODES // PP)  # not weights x 16


def test_the_uneven_split_of_the_train_argv_is_used(tmp_path):
    base = _base(tmp_path)
    extra = {ssh_weights.TRAIN_EXTRA_ENV: "--decoder-first-pipeline-num-layers 1 --decoder-last-pipeline-num-layers 1"}
    stages = ssh_weights.node_stages(_addresses(), CARDS, PP)
    assert _node(stages.index((0,)), **extra).resolve(base)[0] == range(0, 1)
    assert _node(stages.index((1,)), **extra).resolve(base)[0] == range(1, 4)


def test_layer_choices_are_checked():
    assert ifr.LayerChoice("3:9").describe() == "3:9"
    for bad in ("3", "9:3", "a:b"):
        with pytest.raises(ifr.InitFromReleaseError, match="expected a:b"):
            ifr.LayerChoice(bad)
    with pytest.raises(ifr.InitFromReleaseError, match="--pipeline-parallel and --cards-per-node"):
        ifr.LayerChoice("node")
    with pytest.raises(ifr.InitFromReleaseError, match="SKYPILOT_NODE_IPS"):
        ifr.LayerChoice("node", pipeline_parallel=2, cards_per_node=8, environ={}).resolve(_base_dir_stub())


def _base_dir_stub() -> Path:
    import tempfile

    d = Path(tempfile.mkdtemp())
    (d / "config.json").write_text(json.dumps({"num_hidden_layers": 4}))
    return d


def _loaded(model: Path, names) -> dict[str, torch.Tensor]:
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    return {name: load_file(str(model / index[name]))[name] for name in names}


def test_a_stage_overlay_loads_what_the_whole_download_loads(tmp_path, capsys):
    base, releases = _base(tmp_path), _release(tmp_path / "store")
    stages = ssh_weights.node_stages(_addresses(), CARDS, PP)
    choice = _node(stages.index((1,)))
    part = ifr.prepare(releases, "latest", base, tmp_path / "part", expected_selection_sha256=SEL, layers=choice)
    assert "layers 2:4 (stage 1): 4 of 10 release files" in capsys.readouterr().out
    assert part["files"] == ["config.json", "model-00002.safetensors", "model-00003.safetensors",
                             "model.safetensors.index.json"]
    whole_store = PolicyReleaseStore(_object_store(tmp_path / "store"), cache_dir=tmp_path / "cache-whole")
    whole = ifr.prepare(whole_store, "latest", base, tmp_path / "whole", expected_selection_sha256=SEL)
    assert "files" not in whole
    downloaded = sorted(p.name for p in Path(part["model_dir"]).resolve().parent.glob("*"))
    assert downloaded  # the overlay directory exists
    stage_tensors = [TENSOR.format(layer=layer, e=e) for layer in (2, 3) for e in range(3)]
    stage_tensors.append("language_model.model.embed_tokens.weight")
    got, want = _loaded(Path(part["model_dir"]), stage_tensors), _loaded(Path(whole["model_dir"]), stage_tensors)
    for name in stage_tensors:
        assert torch.equal(got[name], want[name]), name
    assert float(got[TENSOR.format(layer=2, e=1)][0, 0]) == 21.0  # the release's, not the base's
    assert float(got[TENSOR.format(layer=2, e=2)][0, 0]) == 0.0  # frozen expert: the base's
    # only the stage's layer files were fetched from the store
    fetched = {p.name for p in (tmp_path / "cache-part").rglob("*.safetensors")}
    assert fetched == {"model-00002.safetensors", "model-00003.safetensors"}


def test_a_mount_store_and_a_full_release_ignore_the_layers(tmp_path):
    base = _base(tmp_path)
    releases = PolicyReleaseStore(CheckpointStore(tmp_path / "mount"), keep=3)
    releases.release(1, "h1", lambda d: (d / "config.json").write_text("{}"), manifest=PARTIAL)
    (tmp_path / "mount" / "policy-releases" / "r1-v1" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}))
    record = ifr.prepare(releases, "latest", base, tmp_path / "out", expected_selection_sha256=SEL,
                         layers=ifr.LayerChoice("2:4"))
    assert "files" not in record  # a mount holds every file: nothing to cut


# ---------------------------------------------------------------- the launcher
def _spec(nodes=6, gpus=8):
    return SimpleNamespace(num_nodes=nodes, gpus_per_node=gpus, total_gpus=nodes * gpus)


def _args(**fields):
    base = dict(rl_init_from_release=None, rl_round_cuts="off", tuning="full", rl_sample_role="trainer",
                model_revision=None, rl_expert_selection="/sel.json", rl_model_recipe="kimi_k31",
                pipeline_parallel=3, rl_placement="colocated")
    return SimpleNamespace(**{**base, **fields})


def test_the_launcher_cuts_a_multi_node_k31_restart_to_each_node_s_stages():
    from yeto.launch.rl_island_task import init_release_block

    block = init_release_block(_args(), "moonshotai/Kimi-K3.1-Pro", _spec())
    assert "--if-released" in block
    assert "--layers node --pipeline-parallel 3 --cards-per-node 8" in block
    for args, spec in ((_args(), _spec(nodes=1)), (_args(pipeline_parallel=1), _spec()),
                       (_args(rl_model_recipe="generic"), _spec()), (_args(), None)):
        assert "--layers" not in init_release_block(args, "m", spec)
    named = init_release_block(_args(rl_init_from_release="latest", rl_round_cuts="auto"), "m", _spec(16))
    assert "--release latest" in named and "--layers node --pipeline-parallel 3" in named


def test_a_synced_decoupled_island_restart_also_downloads_its_stages():
    """A synced (decoupled DiLoCo) K3.1 trainer island with --rl-round-cuts off restarts
    from the newest merged release the same way: each node lays its stages' release
    files over the base, then the syncer brings the fragments up to date."""
    from yeto.launch.rl_island_task import init_release_block, init_release_if_released

    args = _args(rl_single_island_no_sync=False, rl_fleet_role="island")
    assert init_release_if_released(args)
    block = init_release_block(args, "moonshotai/Kimi-K3.1-Pro", _spec(nodes=2))
    assert "--release latest" in block and "--if-released" in block
    assert "--layers node --pipeline-parallel 3 --cards-per-node 8" in block
