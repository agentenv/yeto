"""CPU checks for the DeepSeek-V4.1 trainer pin, packaged overlay and Miles argv."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from test_rl_deepseek_v41_recipe import SPEC, _translate, _value
from test_rl_miles_adapter_config import make_config, sub
from yeto.launch.credentials import registry_login_for
from yeto.launch.images import _miles_source_setup
from yeto.launch.rl_args import _prepare_rl_args
from yeto.launch.rl_backend import resolve_default_rl_image
from yeto.launch.rl_island_task import _image_miles_commit_flag
from yeto.rl.adapters.miles import config, entry, island_entry, launch_flags, pins, trainer_rebuild
from yeto.rl.adapters.miles.config import MilesConfigError, translate_run_config
from yeto.rl.adapters.miles.models.deepseek_v41 import overlays, ports_recipe
from yeto.rl.adapters.miles.policy_age import AGENTIC_GENERATE
from yeto.rl.adapters.miles.publish import MilesPublisher
from yeto.rl.engine.algorithm import AlgorithmSpec
from yeto.rl.model_registry import families

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "docker/miles-dsv41"
MILES = "693d7cb74c022d1805981407df33bc5cef7fc663"
SGLANG = "9ac3a64545c4061822c68b4c6fd29dd35c3f8c6a"
DIGEST = "sha256:faa43ca538e4bb2fcfb45c6d07498d8e3051dcd08eee03656f019028084f3877"
IMAGE = f"docker:docker.io/radixark/miles@{DIGEST}"


def test_dsv41_pin_and_lineage(monkeypatch):
    assert pins.MILES_DSV41_COMMIT == pins.MILES_DSV41_UPSTREAM_COMMIT == MILES
    assert pins.SGLANG_DSV41_COMMIT == SGLANG
    assert pins.MILES_DSV41_IMAGE == pins.MILES_DSV41_BASE_IMAGE == IMAGE
    lineage = pins.MILES_LINEAGES["dsv41"]
    assert pins.lineage_of(MILES) is lineage
    assert lineage.commits == (MILES,) and lineage.upstream_base == MILES
    assert lineage.features == pins.DSV41_FEATURES
    assert pins.pin_has("rollout_runtime_stats", MILES)
    assert {"run_plugin", "yeto_ext", "worker_dynamic_port_start", "dsv41_thd_dynamic_batch",
            "dsv41_indexer_compact_candidates", "dsv41_preserve_engram", "dsv41_offload_pool_drain",
            "dsv41_rollout_entropy", "dsv41_shared_outer_loras"} <= pins.DSV41_FEATURES.keys()
    for feature, first in pins.DSV41_FEATURES.items():
        assert first == MILES and pins.pin_has(feature, MILES)
        if feature.startswith("dsv41_"):
            assert not pins.pin_has(feature)
            assert not pins.pin_has(feature, pins.MILES_PORTS_V1_COMMIT)
    assert pins.image_miles_commit(IMAGE) == pins.miles_commit_for_image(IMAGE) == MILES
    monkeypatch.setenv("YETO_IMAGE_REGISTRY", "example.invalid/mirror")
    assert pins.default_rl_image(recipe="deepseek_v41", tuning="lora") == IMAGE


def test_other_image_defaults_are_unchanged():
    assert pins.CURRENT_LINEAGE == "k31"
    assert pins.default_rl_image() == pins.MILES_NEXT_IMAGE == pins.MILES_K31_IMAGE
    assert pins.default_rl_image(recipe="generic", tuning="full") == pins.MILES_NEXT_IMAGE
    assert pins.default_rl_image(recipe="kimi_k31", tuning="lora") == pins.MILES_K31_IMAGE
    assert pins.default_rl_image(recipe="kimi_k31", tuning="full") == pins.MILES_K31_NEXT9_IMAGE
    assert pins.default_rl_image(recipe="kimi_k31", tuning="full", mxfp4_rounding="sr") == pins.MILES_K31_SR_IMAGE


def test_image_to_island_handoff():
    args = SimpleNamespace(training_mode="rl", rl_backend="miles", rl_model_recipe="deepseek_v41", tuning="lora")
    resolve_default_rl_image(args)
    assert args.rl_image == IMAGE
    assert families.DEEPSEEK_V41_FLASH.recipes[0].trainer_image == f"{families.MILES_PINS}:MILES_DSV41_IMAGE"
    assert _image_miles_commit_flag(args).split() == ["--miles-commit", MILES]
    assert island_entry.miles_revision_pins(args) == pins.MILES_DSV41_PINS
    args.rl_image = "docker:yeto-miles-dsv41:local"
    assert _image_miles_commit_flag(args).split() == ["--miles-commit", MILES]
    args.miles_commit = MILES
    expected = island_entry.miles_revision_pins(args)
    assert expected.accepts_origin("https://github.com/radixark/miles.git")
    assert not expected.accepts_origin(pins.MILES_NEXT_REPOSITORY)
    miles_setup, sglang_setup = _miles_source_setup(MILES, trainer_only=True)
    assert MILES in miles_setup and SGLANG in sglang_setup
    assert pins.SGLANG_NEXT_COMMIT not in sglang_setup and pins.MILES_NEXT_REPOSITORY not in miles_setup
    assert shlex.split(launch_flags.dsv41_overlay_command()) == overlays.apply_command("~/miles")
    launch = SimpleNamespace(argv=["train.py"], miles_commit=MILES)
    assert entry.ports_runtime_fingerprint(launch) == entry.runtime_fingerprint(launch, MILES)


def test_preparation_uses_recipe_registry_before_image_resolution():
    args = SimpleNamespace(rl_model_recipe="deepseek_v41")
    login = {"SKYPILOT_DOCKER_USERNAME": "example", "SKYPILOT_DOCKER_PASSWORD": "test",
             "SKYPILOT_DOCKER_SERVER": "docker.io"}
    assert registry_login_for(args, login) == login
    assert registry_login_for(args, {**login, "SKYPILOT_DOCKER_SERVER": "ghcr.io"}) is None


def test_overlay_runs_from_island_sources_before_ray(monkeypatch):
    from test_rl_engine_selection import _cli, _island_task

    args = _cli(("--inner-lr", "1e-5", "--rl-model-recipe", "deepseek_v41",
                 "--rl-qkv-format", "thd", "--rl-max-tokens-per-gpu", "65536"))
    _prepare_rl_args(args)
    script = _island_task(args, monkeypatch).run
    command = "PYTHONPATH=$HOME/sky_workdir${PYTHONPATH:+:$PYTHONPATH} " + launch_flags.dsv41_overlay_command()
    assert script.index(command) < script.index("ray start")
    assert "--rl-qkv-format thd" in script and "--rl-max-tokens-per-gpu 65536" in script


def _dsv41_config(*, colocated=True):
    cfg = make_config(colocated=colocated, with_moe=True)
    cfg = sub(cfg, "model_recipe", name="deepseek_v41")
    return sub(cfg, "geometry", hidden_size=5120, num_attention_heads=64, vocab_size=129280,
               moe=replace(cfg.geometry.moe, num_experts=384, router_topk=6))


@pytest.mark.parametrize("commit", [None, MILES])
def test_deepseek_rejects_fork_flags_on_implicit_or_explicit_pin(commit):
    cfg = _dsv41_config()
    spec = AlgorithmSpec()
    assert translate_run_config(cfg, spec, miles_commit=commit).miles_commit == MILES
    with pytest.raises(MilesConfigError, match=f"--rl-elastic.*{MILES[:9]}"):
        translate_run_config(replace(cfg, use_miles_router=True), spec, miles_commit=commit)
    with pytest.raises(MilesConfigError, match=f"--no-host-sync-free.*{MILES[:9]}"):
        translate_run_config(replace(cfg, host_sync_free=False), spec, miles_commit=commit)
    partition = sub(_dsv41_config(colocated=False), "serving", offload_train=False)
    partition = sub(partition, "parallel", bundle_map={"trainer": (0, 1), "rollout": (2, 3), "standby": ()})
    with pytest.raises(MilesConfigError, match=f"--yeto-placement-map.*{MILES[:9]}"):
        translate_run_config(partition, spec, miles_commit=commit)
    agentic = sub(cfg, "agent", custom_generate_function_path=AGENTIC_GENERATE,
                  custom_agent_function_path="yeto.rl.adapters.miles.harbor_agent.run")
    with pytest.raises(MilesConfigError, match=f"--agentic-suspend-between-turns.*{MILES[:9]}"):
        translate_run_config(agentic, AlgorithmSpec.from_json_file(SPEC), max_policy_age=1, miles_commit=commit)


@pytest.mark.parametrize("extra", [
    ("--router", "miles"), ("--router=miles",), ("--use-miles-router",),
    ("--no-host-sync-free",), ("--agentic-suspend-between-turns",), ("--agentic-suspend-max-rounds=2",),
])
def test_extra_argv_cannot_bypass_image_pin_checks(extra):
    with pytest.raises(MilesConfigError, match=MILES[:9]):
        translate_run_config(_dsv41_config(), AlgorithmSpec(), extra_argv=extra)


def test_generic_recipe_uses_image_trainer_api_and_pin(monkeypatch):
    args = SimpleNamespace(rl_model_recipe="generic", rl_image=IMAGE, rl_backend="miles")
    flag, commit = _image_miles_commit_flag(args).split()
    assert (flag, commit) == ("--miles-commit", MILES)
    launch = translate_run_config(make_config(), AlgorithmSpec(), miles_commit=commit)
    assert launch.miles_commit == MILES
    assert entry.ports_runtime_fingerprint(launch) == entry.runtime_fingerprint(launch, MILES)
    with pytest.raises(MilesConfigError, match="--no-host-sync-free"):
        translate_run_config(make_config(host_sync_free=False), AlgorithmSpec(), miles_commit=commit)

    # Deliberately provide only the functions shipped in the upstream image.
    api = ModuleType("miles.ray.placement_group")
    monkeypatch.setitem(sys.modules, api.__name__, api)
    calls = Mock()
    calls.attach_mock(AsyncMock(return_value=("actor", None)), "init")
    calls.attach_mock(AsyncMock(), "ready")
    calls.attach_mock(AsyncMock(), "attach")
    api.init_training_models = calls.init
    api.attach_trainers_to_rollout = calls.attach
    executor = SimpleNamespace(wait_teachers_ready=calls.ready)
    assert asyncio.run(entry._init_training_models(launch, "orch", executor, {})) == ("actor", None)
    assert calls.mock_calls == [call.init("orch", handles={}), call.ready(), call.attach("orch", executor, "actor")]


@pytest.mark.parametrize("commit", [pins.MILES_PORTS_V1_COMMIT, pins.MILES_K31_NEXT9_COMMIT])
def test_fork_images_keep_legacy_api_and_fingerprint(monkeypatch, commit):
    cfg, spec = make_config(), AlgorithmSpec()
    launch = translate_run_config(cfg, spec, miles_commit=commit)
    assert launch.miles_commit is None
    assert entry.ports_runtime_fingerprint(launch) == entry.ports_runtime_fingerprint(translate_run_config(cfg, spec))
    api = ModuleType("miles.ray.placement_group")
    api.create_training_models = AsyncMock(return_value=("actor", None))
    monkeypatch.setitem(sys.modules, api.__name__, api)
    assert asyncio.run(entry._init_training_models(launch, "orch", "executor", {})) == ("actor", None)
    api.create_training_models.assert_awaited_once_with("orch", "executor", handles={})


def test_parsed_image_pin_controls_publish_and_rebuild(monkeypatch):
    launch = translate_run_config(make_config(), AlgorithmSpec(), miles_commit=MILES)
    arguments = ModuleType("miles.utils.arguments")
    arguments.parse_args = lambda **kw: SimpleNamespace()
    monkeypatch.setitem(sys.modules, arguments.__name__, arguments)
    monkeypatch.setattr(config, "validate_parsed_args", lambda *_: None)
    args = config.parse_miles_args(launch)
    assert args.miles_commit == MILES and "miles_commit" not in args.wire()
    publisher = MilesPublisher(args=args, actor_model=None, rollout_executor=None, inference_controller=None)
    assert not publisher._uses_member_publish_api()
    assert any(MILES[:9] in problem for problem in trainer_rebuild.rebuild_preconditions(args))
    ray = ModuleType("miles.ray")
    ray.placement_group = ModuleType("miles.ray.placement_group")
    monkeypatch.setitem(sys.modules, ray.__name__, ray)
    assert trainer_rebuild.rebuild_module(args) is ray.placement_group


def test_build_lock_and_patch_bundle():
    lock = json.loads((BUILD / "versions.lock.json").read_text())
    assert lock["base_image"]["name"] == "docker.io/radixark/miles:dev-202612251116"
    assert lock["base_image"]["index_digest"] == pins.MILES_DSV41_IMAGE.split("@")[1]
    assert lock["commits"] == {"miles": pins.MILES_DSV41_COMMIT, "sglang": pins.SGLANG_DSV41_COMMIT}
    assert lock["overlay_tree"] == overlays.DSV41_OVERLAY_TREE
    assert lock["overlay_sha256"] == {p.filename: p.sha256 for p in overlays.DSV41_OVERLAY_PATCHES}
    dockerfile = (BUILD / "Dockerfile").read_text()
    assert dockerfile.startswith("# syntax=docker/dockerfile:1\n")
    assert "python3 -B -m yeto.rl.adapters.miles.models.deepseek_v41.overlays /root/miles" in dockerfile
    subprocess.run([str(BUILD / "build.sh"), "--check"], cwd=ROOT, check=True)
    overlays.verify_patch_bundle()
    paths = overlays.patch_paths()
    assert len(paths) == 8 and paths == tuple(sorted(paths[0].parent.glob("*.patch")))
    assert [path.name[:2] for path in paths] == ["02", "03", "04", "05", "06", "07", "08", "09"]
    hunks = set()
    for patch, path in zip(overlays.DSV41_OVERLAY_PATCHES, paths, strict=True):
        assert patch.base_commit == MILES and patch.description
        assert hashlib.sha256(path.read_bytes()).hexdigest() == patch.sha256
        # Git checks hunk ranges and line counts independently of the bundle manifest.
        assert subprocess.check_output(["git", "apply", "--numstat", str(path)], cwd=ROOT)
        text = path.read_text()
        assert not re.search(r"/(?:root|home|mnt)/|https?://|(?:api[_-]?key|password|secret)\s*=|"
                             r"\b(?:sk-|ghp_|hf_)[\w-]{24,}|\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b",
                             text, re.I)
        for section in text.split("diff --git ")[1:]:
            header, *bodies = re.split(r"^@@ .+? @@.*\n", section, flags=re.M)
            assert re.search(r"^--- (?:a/(.+)|/dev/null)\n\+\+\+ b/(?(1)\1|.+)\n$", header, re.M) and bodies
            for body in bodies:
                assert body.strip() and body not in hunks
                hunks.add(body)
    assert sum(p.read_text().count("or self.args.use_rollout_entropy") for p in paths) == 1
    assert "use_rollout_entropy" in paths[2].read_text()
    assert "max_allocated_GB" in paths[5].read_text() and "max_reserved_GB" in paths[5].read_text()


def _offload_hunks(path):
    patch = overlays.patch_paths()[5].read_text()
    section = patch.split(f"+++ b/{path}\n", 1)[1].split("diff --git ", 1)[0]
    return ["\n".join(line[1:] for line in hunk.splitlines() if line.startswith("+"))
            for hunk in re.split(r"^@@ .+? @@.*\n", section, flags=re.M)[1:]]


def test_actor_only_drains_an_already_loaded_plugin(monkeypatch):
    hunks = _offload_hunks("miles/backends/megatron_utils/actor.py")
    source = next(h for h in hunks if "def _finish_actor_train" in h)
    module = ports_recipe.SPEC[0]
    assert f'sys.modules.get("{module}")' in source
    assert "from miles_plugins" not in source and "import miles_plugins" not in source
    calls = Mock()
    namespace = {"clear_memory": calls.clear, "os": os, "sys": sys}
    exec(source, namespace)
    drain = namespace["_drain_dsv41_host_offload_and_clear_memory"]
    monkeypatch.delitem(sys.modules, module, raising=False)
    drain()
    assert module not in sys.modules
    plugin = ModuleType(module)
    monkeypatch.setitem(sys.modules, module, plugin)
    plugin.drain_cpu_offload_pool = False
    drain()
    plugin.drain_cpu_offload_pool = calls.drain
    drain()
    clear = call.clear(clear_host_memory=True)
    assert calls.mock_calls == [clear, clear, call.drain(), clear]

    monkeypatch.delenv("MILES_DSV41_CPU_OFFLOAD_DRAIN_EVERY_STEP", raising=False)
    plugin.quiesce_cpu_offload_pool = calls.quiesce
    namespace["_finish_actor_train"]()
    monkeypatch.setenv("MILES_DSV41_CPU_OFFLOAD_DRAIN_EVERY_STEP", "1")
    namespace["_finish_actor_train"]()
    assert calls.mock_calls[-3:] == [call.quiesce(), call.drain(), clear]


def test_offload_pool_reuses_slabs_and_rejects_stale_returns(monkeypatch):
    # Exercise the packaged pool without allocating GPU or pinned memory.
    torch = SimpleNamespace(empty=Mock(return_value=object()), uint8=object(),
                            cuda=SimpleNamespace(is_initialized=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch)
    namespace = {"__name__": "cpu_offload"}
    monkeypatch.delenv("MILES_DSV41_CPU_OFFLOAD_MAX_POOL_GB", raising=False)
    source, = _offload_hunks("miles_plugins/models/deepseek_v4_1/cpu_offload.py")
    exec(source, namespace)
    namespace["_allocate_pinned"] = lambda size: object()
    pool = namespace["_DSV41_CPU_OFFLOAD_POOL"]
    assert pool._max_bytes == 48 * 1024**3
    pool._max_bytes = 1024
    buf, size, pooled, gen = pool.acquire(1000, True)
    assert pooled and size == 1024
    assert pool.acquire(512, True)[1:3] == (512, False)
    event = Mock()
    event.query.return_value = False
    pool.release(buf, size, event, gen)
    assert pool.acquire(999, True)[0] is buf
    event.synchronize.assert_called_once_with()
    assert namespace["drain_cpu_offload_pool"]() == size
    pool.release(buf, size, event, gen)
    assert event.synchronize.call_count == 2
    assert pool.acquire(999, True)[0] is not buf


def test_checkpoint_hooks_preserve_trigger_and_wrapper(monkeypatch):
    hunks = _offload_hunks("miles_plugins/models/deepseek_v4_1/deepseek_v4_1.py")
    block = SimpleNamespace(_checkpointed_forward=lambda self, value: value, _v41_has_engram=False)
    hooks = Mock(return_value=nullcontext())
    torch = SimpleNamespace(autograd=SimpleNamespace(graph=SimpleNamespace(saved_tensors_hooks=hooks)))
    namespace = dict(TransformerBlock=block, torch=torch, functools=functools, os=os,
                     atexit=Mock(), nullcontext=nullcontext)
    exec(next(h for h in hunks if "def _checkpoint_offload_hooks" in h), namespace)
    exec(next(h for h in hunks if "def drain_cpu_offload_pool" in h), namespace)
    wrapper = next(h for h in hunks if "def _checkpointed_forward_with_cpu_offload" in h)
    exec("def install():\n" + wrapper[wrapper.index("    if getattr(TransformerBlock"):], namespace)
    namespace["install"]()
    assert block._checkpointed_forward._dsv41_cpu_offload_wrapped
    monkeypatch.delenv("MILES_DSV41_CPU_OFFLOAD_CHECKPOINTS", raising=False)
    assert block._checkpointed_forward(block, 7) == 7
    hooks.assert_not_called()
    monkeypatch.setenv("MILES_DSV41_CPU_OFFLOAD_CHECKPOINTS", "1")
    monkeypatch.delenv("MILES_DSV41_CPU_OFFLOAD_TRIGGER_GB", raising=False)
    assert block._checkpointed_forward(block, 9) == 9
    hooks.assert_called_once()
    assert all(callable(fn) for fn in hooks.call_args.args)
    monkeypatch.setenv("MILES_DSV41_CPU_OFFLOAD_TRIGGER_GB", "76.1")
    with pytest.raises(ValueError, match="cannot exceed 76.0"):
        block._checkpointed_forward(block, 9)


def test_apply_overlay_on_detached_upstream(tmp_path):
    source = Path(os.environ.get("MILES_DSV41_SOURCE", ROOT.parent / "miles-dsv41"))
    if not source.is_dir():
        pytest.skip("set MILES_DSV41_SOURCE to a local Miles checkout with the pinned upstream commit")
    # Borrow the local object database and use the same origin as the trainer image.
    repo, checkout = tmp_path / "source", tmp_path / "miles"
    subprocess.run(["git", "clone", "--shared", "--no-checkout", "--origin", "source", source, repo], check=True)
    subprocess.run(["git", "-C", repo, "remote", "add", "origin", pins.MILES_DSV41_REPOSITORY], check=True)
    subprocess.run(["git", "-C", repo, "worktree", "add", "--detach", checkout, MILES], check=True)
    try:
        overlays.verify_overlay_tree(checkout, apply=True)
        overlays.verify_overlay_tree(checkout)
        changed = subprocess.check_output(["git", "-C", checkout, "diff", "--cached", "--name-only"], text=True)
        for name in changed.splitlines():
            if name.endswith(".py"):
                compile((checkout / name).read_bytes(), name, "exec")
    finally:
        subprocess.run(["git", "-C", repo, "worktree", "remove", "--force", checkout], check=True)


def test_overlay_verifier_rejects_corruption_and_duplicate_hunks(tmp_path, monkeypatch):
    patch = overlays.DSV41_OVERLAY_PATCHES[2]
    copy = tmp_path / patch.filename
    monkeypatch.setattr(overlays, "_PATCH_DIR", tmp_path)
    monkeypatch.setattr(overlays, "DSV41_OVERLAY_PATCHES", (patch,))
    with pytest.raises(ValueError, match="Missing"):
        overlays.verify_patch_bundle()
    copy.write_text("corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        overlays.verify_patch_bundle()
    invalid = b"diff --git a/file b/file\n--- a/file\n+++ b/file\n"
    copy.write_bytes(invalid)
    monkeypatch.setattr(overlays, "DSV41_OVERLAY_PATCHES", (patch._replace(sha256=hashlib.sha256(invalid).hexdigest()),))
    with pytest.raises(ValueError, match="unified diff"):
        overlays.verify_patch_bundle()
    source = ROOT / "yeto/rl/adapters/miles/overlays/dsv41" / patch.filename
    copy.write_bytes(source.read_bytes())
    other = tmp_path / "duplicate.patch"
    other.write_text(source.read_text().replace("@@ -895,7 +895,9", "@@ -851,7 +851,9"))
    duplicate = patch._replace(filename=other.name, sha256=hashlib.sha256(other.read_bytes()).hexdigest())
    monkeypatch.setattr(overlays, "DSV41_OVERLAY_PATCHES", (patch, duplicate))
    with pytest.raises(ValueError, match="duplicate hunk"):
        overlays.verify_patch_bundle()


@pytest.mark.parametrize(("extra", "layout"), [
    ((), "bshd"),
    (("--qkv-format", "thd"), "thd"),
    (("--rl-max-tokens-per-gpu", "65536"), "thd"),
    (("--rl-max-tokens-per-gpu", "65536", "--rl-qkv-format", "thd"), "thd"),
])
def test_island_layout_and_entropy(tmp_path, extra, layout):
    argv, _ = _translate(tmp_path, "--miles-commit", MILES, *extra)
    flags = [token for token in argv if token.startswith("--")]
    assert len(flags) == len(set(flags))
    assert _value(argv, "--qkv-format") == layout
    assert "--use-rollout-entropy" in flags and "--observe-training-entropy" in flags
    if "--rl-max-tokens-per-gpu" in extra:
        assert "--use-dynamic-batch-size" in flags and _value(argv, "--max-tokens-per-gpu") == "65536"
    else:
        assert "--use-dynamic-batch-size" not in flags and "--max-tokens-per-gpu" not in flags


def test_262k_context_with_four_way_context_parallelism(tmp_path):
    argv, _ = _translate(tmp_path, "--tensor-parallel", "2", "--context-parallel", "4",
                         "--seq-len", "262144", "--rl-max-tokens-per-gpu", "65536")
    assert _value(argv, "--seq-length") == "262144"
    assert _value(argv, "--context-parallel-size") == "4"
    assert argv.count("--allgather-cp") == 1
    assert _value(argv, "--max-tokens-per-gpu") == "65536"
    assert _value(argv, "--qkv-format") == "thd"
    assert argv.count("--use-dynamic-batch-size") == argv.count("--use-rollout-entropy") == 1


@pytest.mark.parametrize(("extra", "error"), [
    (("--qkv-format", "bshd"), "bshd"),
    (("--enable-indexer-replay",), "indexer replay"),
])
def test_island_rejects_incompatible_packing(tmp_path, extra, error):
    with pytest.raises(MilesConfigError, match=error):
        _translate(tmp_path, "--rl-max-tokens-per-gpu", "65536", *extra)


def test_recipe_api_and_base_argv():
    recipe = ports_recipe.recipe_argv
    assert _value(recipe(qkv_format="thd"), "--qkv-format") == "thd"
    assert "--use-rollout-entropy" not in recipe(observe_entropy=False)
    assert "--observe-training-entropy" not in recipe(observe_entropy=False)
    base = ["train.py", "--use-rollout-entropy", "--observe-training-entropy", "--use-dynamic-batch-size"]
    argv = ports_recipe.apply_recipe(base, recipe())
    assert _value(argv, "--qkv-format") == "thd"
    assert argv.count("--use-rollout-entropy") == argv.count("--observe-training-entropy") == 1
    with pytest.raises(ports_recipe.DeepseekV41RecipeError, match="bshd"):
        recipe(qkv_format="bshd", use_dynamic_batch_size=True)
    with pytest.raises(ports_recipe.DeepseekV41RecipeError, match="bshd"):
        ports_recipe.apply_recipe(base, recipe(qkv_format="bshd"))
    with pytest.raises(ports_recipe.DeepseekV41RecipeError, match="bshd"):
        ports_recipe.apply_recipe([*base, "--qkv-format=bshd"], recipe())
    with pytest.raises(ports_recipe.DeepseekV41RecipeError, match="indexer replay"):
        recipe(use_dynamic_batch_size=True, enable_indexer_replay=True)
    with pytest.raises(ports_recipe.DeepseekV41RecipeError, match="micro-batch-size 1"):
        ports_recipe.apply_recipe(["train.py", "--micro-batch-size", "2"],
                                  recipe(qkv_format="thd", enable_indexer_replay=True))
    for replay in ("--enable-indexer-replay", "--use-indexer-replay", "--use-rollout-indexer-replay"):
        with pytest.raises(ports_recipe.DeepseekV41RecipeError, match="indexer replay"):
            ports_recipe.apply_recipe([*base, replay], recipe())


@pytest.mark.parametrize(("args", "error"), [
    (("--qkv-format=thd", "--micro-batch-size=2", "--enable-indexer-replay"), "micro-batch-size 1"),
    (("--recompute-granularity=selective",), "full recompute"),
    (("--qkv-format=thd", "--qkv-format", "thd"), "single --qkv-format"),
    (("--qkv-format=unsupported",), "bshd or thd"),
])
def test_recipe_checks_equals_form(args, error):
    with pytest.raises(ports_recipe.DeepseekV41RecipeError, match=error):
        ports_recipe.apply_recipe(["train.py", *args], ports_recipe.recipe_argv())


@pytest.mark.parametrize("recipe_replay", [True, False])
def test_recipe_merges_replay_alias_and_normalizes_equals_form(recipe_replay):
    base = ["train.py", "--enable-indexer-replay", "--micro-batch-size=1", "--qkv-format=thd",
            "--use-indexer-replay", "--recompute-granularity=full", "--recompute-method=block"]
    argv = ports_recipe.apply_recipe(base, ports_recipe.recipe_argv(enable_indexer_replay=recipe_replay))
    assert "--enable-indexer-replay" not in argv and argv.count("--use-indexer-replay") == 1
    for flag, expected in (("--qkv-format", "thd"), ("--micro-batch-size", "1"),
                           ("--recompute-granularity", "full"), ("--recompute-method", "uniform")):
        assert _value(argv, flag) == expected
        assert sum(t.split("=", 1)[0] == flag for t in argv) == 1


def test_rollout_indexer_replay_rejects_allgather_cp_from_either_source():
    base = ["train.py", "--use-rollout-indexer-replay"]
    assert "--use-rollout-indexer-replay" in ports_recipe.apply_recipe(base, ports_recipe.recipe_argv())
    for cp, extra in ((2, []), (1, ["--allgather-cp"])):
        with pytest.raises(ports_recipe.DeepseekV41RecipeError, match="--use-rollout-indexer-replay.*--allgather-cp"):
            ports_recipe.apply_recipe([*base, *extra], ports_recipe.recipe_argv(context_parallel=cp))
    argv = ports_recipe.apply_recipe(["train.py", "--use-indexer-replay"], ports_recipe.recipe_argv(context_parallel=2))
    assert "--use-indexer-replay" in argv and "--allgather-cp" in argv


@pytest.mark.parametrize(("extra", "error"), [
    (("--rl-qkv-format=thd",), "--rl-model-recipe deepseek_v41"),
    (("--rl-enable-indexer-replay",), "--rl-model-recipe deepseek_v41"),
    (("--rl-model-recipe", "deepseek_v41", "--rl-max-tokens-per-gpu", "65536", "--rl-qkv-format=bshd"),
     "--rl-max-tokens-per-gpu.*--rl-qkv-format bshd"),
    (("--rl-model-recipe", "deepseek_v41", "--rl-max-tokens-per-gpu", "65536", "--rl-enable-indexer-replay"),
     "--rl-max-tokens-per-gpu.*--rl-enable-indexer-replay"),
    (("--rl-model-recipe", "deepseek_v41", "--no-rl-host-sync-free"), f"--no-rl-host-sync-free.*{MILES[:9]}"),
    (("--rl-image", IMAGE, "--no-rl-host-sync-free"), f"--no-rl-host-sync-free.*{MILES[:9]}"),
    (("--rl-image", IMAGE, "--rl-elastic"), f"--rl-elastic.*{MILES[:9]}"),
    (("--rl-image", IMAGE, "--rl-max-policy-age", "1", "--custom-generate-function-path", AGENTIC_GENERATE,
      "--custom-agent-function-path", "yeto.rl.adapters.miles.harbor_agent.run"),
     f"--agentic-suspend-between-turns.*{MILES[:9]}"),
])
def test_launcher_rejects_incompatible_flags_before_provisioning(extra, error):
    from test_rl_engine_selection import _cli

    with pytest.raises(ValueError, match=error):
        _prepare_rl_args(_cli(("--inner-lr", "1e-5", *extra)))


@pytest.mark.parametrize("extra", [("--rl-qkv-format", "thd"), ("--rl-enable-indexer-replay",)])
def test_verl_refuses_deepseek_layout_and_replay(extra):
    from test_verl_full_parameter_launch import _verl_args
    from yeto.rl.adapters.verl import launch_flags as verl_flags
    from yeto.rl.adapters.verl.train_options import refuse_unmapped_argv

    args = _verl_args("--inner-lr", "1e-5", *extra)
    assert any(extra[0] in problem for problem in verl_flags.full_parameter_problems(args))
    with pytest.raises(ValueError, match=f"--rl-backend verl.*{extra[0]}"):
        _prepare_rl_args(args)
    with pytest.raises(ValueError, match=extra[0]):
        refuse_unmapped_argv(extra, full=True)


def test_plugin_dispatch_and_statistics_channel():
    import textwrap

    offload, surface = [p.read_text() for p in overlays.patch_paths()[5:7]]
    assert "run_plugin" not in offload and "yeto_ext" not in offload

    def additions(target):
        section = surface.split(f"+++ b/miles/{target}.py\n")[1].split("diff --git ", 1)[0]
        return "\n".join(line[1:] for line in section.splitlines() if line.startswith("+"))

    assert "class ClusterConfig(YetoExtensionConfig)" in additions("utils/args/configs/cluster")
    assert "worker_dynamic_port_start: A[int | None, Arg()] = None" in surface
    assert "yeto_ext: SerializableConfigDict = Field(default_factory=dict)" in additions("utils/args/configs/yeto_extension")
    namespace = {}
    exec(additions("rollout/rollout_runtime_stats"), namespace)
    for kind in ("over_sampling", "suspend"):
        namespace["publish"](kind, {"kind": kind})
    for kind in ("suspend", "over_sampling"):
        assert namespace["take"](kind) == {"kind": kind}
        assert namespace["take"](kind) is None
    actor = additions("ray/train_actor")
    imports, body = actor.split("    def run_plugin", 1)
    exec(imports + "\ndef run_plugin" + textwrap.dedent(body), namespace)
    assert namespace["run_plugin"]([1, 2], "builtins.sorted", {"reverse": True}) == [2, 1]
    namespace["_first_exception"] = lambda results: next((r for r in results if isinstance(r, Exception)), None)
    exec(textwrap.dedent(additions("ray/train/group")), namespace)
    execute = AsyncMock(return_value=([1, 2], [[0, 1], [2, 3]]))
    controller = SimpleNamespace(_execute_all_alive_and_catch=execute)
    assert asyncio.run(namespace["run_plugin"](controller, "hooks.save")) == [0, 1, 2, 3]
    execute.assert_awaited_once_with("run_plugin", fn_path="hooks.save", kwargs={})
    execute.return_value = ([1, 2], [[0], RuntimeError("rank failed")])
    with pytest.raises(RuntimeError, match="rank failed"):
        asyncio.run(namespace["run_plugin"](controller, "hooks.save"))


@pytest.mark.parametrize("resume", [True, False])
def test_native_adapter_translation_and_production_defaults(tmp_path, resume):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_parametrization.json").write_text('{"lora_rank": 16, "lora_alpha": 32}')
    (adapter / "adapter_state").mkdir()
    (adapter / "adapter_state" / ".metadata").touch()
    argv, base = _translate(tmp_path, "--rl-initial-lora-path", f"weka://{adapter}",
                            "--rl-allow-cross-node-tp", "--tensor-parallel", "2", "--context-parallel", "8",
                            "--pipeline-parallel", "1", "--expert-parallel", "16",
                            "--lora-targets", "all-linear", "--seq-len", "262144",
                            *(["--rl-resume-lora-optimizer"] if resume else []))
    assert _value(argv, "--lora-adapter-path") == str(adapter)
    assert _value(argv, "--lora-rank") == "16" and "--lora-alpha" not in argv
    assert _value(argv, "--hf-checkpoint") == base
    for flag in ("--no-load-optim", "--no-load-rng", "--finetune"):
        assert argv.count(flag) == int(not resume)
    for flag in ("--train-gc-freeze", "--manual-gc", "--no-skip-actor-forward-only",
                 "--experts-shared-outer-loras", "--allgather-cp"):
        assert argv.count(flag) == 1
    assert _value(argv, "--data-pad-size-multiplier") == "128"
    assert _value(argv, "--log-probs-backend") == "fused_lm_head"
    assert _value(argv, "--context-parallel-size") == "8"
    assert _value(argv, "--expert-model-parallel-size") == "16"


def test_native_lora_launch_handoff_and_validation(tmp_path, monkeypatch):
    from test_rl_engine_selection import _cli, _island_task

    from yeto.rl.adapters.miles.run_config_rules import initial_lora_path

    path = tmp_path / "initial adapter"
    args = _cli(("--inner-lr", "1e-5", "--rl-model-recipe", "deepseek_v41", "--rl-single-island-no-sync",
                 "--rl-initial-lora-path", str(path), "--gpu", "aws:1xa100@us-east-1"))
    with pytest.raises(MilesConfigError, match="checkpoint directory"):
        _prepare_rl_args(args)
    path.mkdir()
    with pytest.raises(MilesConfigError, match="checkpoint directory"):
        initial_lora_path(args)
    for marker in ("adapter_config.json", ".metadata", "adapter_model.safetensors", "adapter_parametrization.json"):
        (path / marker).touch()
        with pytest.raises(MilesConfigError, match="checkpoint directory"):
            initial_lora_path(args)
        (path / marker).unlink()
    (path / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 48}')
    (path / "adapter_model.safetensors").touch()
    _prepare_rl_args(args)
    script = _island_task(args, monkeypatch).run
    assert f"--rl-initial-lora-path {shlex.quote(str(path))}" in script
    assert "--lora-alpha" not in script
    args.rl_single_island_no_sync = False
    with pytest.raises(MilesConfigError, match="single-island"):
        initial_lora_path(args)
    args.rl_single_island_no_sync = True
    args.tuning = "full"
    with pytest.raises(MilesConfigError, match="LoRA"):
        initial_lora_path(args)


def test_training_environment_and_release_metadata(tmp_path, monkeypatch):
    raw = ("--data-pad-size-multiplier 256 --log-probs-backend fused_lm_head --manual-gc "
           "--train-memory-margin-bytes 1024 --train-gc-freeze --no-skip-actor-forward-only")
    assert config.train_extra_argv("deepseek_v41", raw + " --lora-adapter-path /adapter")[-1] == "/adapter"
    monkeypatch.setenv(config.TRAIN_EXTRA_ENV, raw)
    argv, _ = _translate(tmp_path, "--rl-enable-indexer-replay")
    assert argv.count("--data-pad-size-multiplier") == argv.count("--manual-gc") == 1
    assert _value(argv, "--data-pad-size-multiplier") == "256"
    assert "--use-indexer-replay" in argv and "--use-rollout-indexer-replay" not in argv
    for targets, routed in (("all-linear", True), ("attention", False)):
        args = SimpleNamespace(rl_model_recipe="deepseek_v41", parameter_mode="lora", lora_r=32,
                               lora_targets=targets, rl_release_tag=["test=ok"])
        manifest = island_entry.release_manifest(args, None)
        assert manifest["tags"] == {"test": "ok"}
        lora = manifest["lora"]
        assert lora["rank"] == lora["alpha"] == 32 and lora["targets"] == targets
        assert lora["routed_experts"] is lora["experts_shared_outer"] is routed


@pytest.mark.parametrize("alpha", [None, 32, 48])
def test_explicit_alpha_reaches_the_island_and_sampler_export(tmp_path, monkeypatch, alpha):
    from test_rl_engine_selection import _cli, _island_task

    path = tmp_path / "sampler"
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": alpha or 48}))
    (path / "adapter_model.safetensors").touch()
    flags = ("--rl-initial-lora-path", str(path))
    if alpha is not None:
        flags += ("--lora-alpha", str(alpha))
    args = _cli(("--inner-lr", "1e-5", "--rl-model-recipe", "deepseek_v41", "--rl-single-island-no-sync",
                 "--gpu", "aws:1xa100@us-east-1", *flags))
    _prepare_rl_args(args)
    script = _island_task(args, monkeypatch).run
    argv, _ = _translate(tmp_path, *flags)
    assert _value(argv, "--lora-adapter-path") == str(path)
    if alpha is None:
        assert "--lora-alpha" not in script and "--lora-alpha" not in argv
    else:
        assert f"--lora-alpha {alpha}" in script
        assert argv.count("--lora-alpha") == 1 and _value(argv, "--lora-alpha") == str(alpha)


def test_manifest_uses_resolved_miles_alpha():
    args = SimpleNamespace(rl_model_recipe="deepseek_v41", parameter_mode="lora", lora_r=16,
                           lora_targets="attention", lora_alpha=None)
    manifest = island_entry.release_manifest(args, None, lora_alpha=32.5)
    assert manifest["lora"]["rank"] == 16 and manifest["lora"]["alpha"] == 32.5
    args.lora_alpha = 32
    assert island_entry.release_manifest(args, None)["lora"]["alpha"] == 32


def test_native_checkpoint_parent_and_state_have_actionable_errors(tmp_path):
    from yeto.rl.adapters.miles.run_config_rules import initial_lora_path

    root = tmp_path / "iter_0001000"
    adapter = root / "adapter"
    state = adapter / "adapter_state"
    state.mkdir(parents=True)
    (state / ".metadata").touch()
    (adapter / "adapter_parametrization.json").write_text('{"lora_alpha": 32}')
    args = SimpleNamespace(rl_single_island_no_sync=True, rl_initial_lora_path=adapter)
    assert initial_lora_path(args) == str(adapter)
    for invalid in (root, state):
        args.rl_initial_lora_path = invalid
        with pytest.raises(MilesConfigError, match=f"Pass {re.escape(str(adapter))}"):
            initial_lora_path(args)


@pytest.mark.parametrize("second", [("--lora-adapter-path", "/b"), ("--lora-adapter-path=/b",)])
def test_adapter_path_duplicates_include_equals_and_environment(monkeypatch, second):
    cfg = _dsv41_config()
    args = ("--lora-adapter-path=/a",)
    launch = translate_run_config(cfg, AlgorithmSpec(), extra_argv=args, resume_lora_optimizer=True)
    assert "--lora-alpha" not in launch.argv and "--no-load-optim" not in launch.argv
    with pytest.raises(MilesConfigError, match="multiple --lora-adapter-path"):
        translate_run_config(cfg, AlgorithmSpec(), extra_argv=(*args, *second))
    monkeypatch.setenv(config.TRAIN_EXTRA_ENV, " ".join(second))
    with pytest.raises(MilesConfigError, match="multiple --lora-adapter-path"):
        translate_run_config(cfg, AlgorithmSpec(), extra_argv=args)


@pytest.mark.parametrize("tp", [1, 2])
def test_context_parallel_recipe_and_final_argv_are_consistent(tmp_path, tp):
    recipe = ports_recipe.recipe_argv(tensor_parallel=tp, context_parallel=4)
    merged = ports_recipe.apply_recipe(
        ["train.py", "--model-name=wrong", "--dsv4-impl", "megatron", "--rollout-external",
         "--sequence-parallel", "--allgather-cp"], recipe)
    argv, _ = _translate(tmp_path, "--tensor-parallel", str(tp), "--context-parallel", "4")
    for flags in (recipe, merged, argv):
        assert flags.count("--sequence-parallel") == flags.count("--allgather-cp") == 1
        assert flags.count("--model-name") == 1 and _value(flags, "--model-name") == "deepseekv41"
        assert flags.count("--dsv4-impl") == 1 and _value(flags, "--dsv4-impl") == "miles"
        assert "--rollout-external" not in flags
