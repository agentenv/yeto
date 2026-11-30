"""``yeto image adopt`` step 5 and the command (own-cluster-fleet-stability 7.3, 7.5):
the trainer smoke (a cut model, one round, a cut and a resume) and the sampler smoke
(the node runtime's container start of yeto.node.smoke: start, generate, reload,
generate) on CPU fakes; the catalog is written only after a passing smoke; the dry
run prints the smoke's commands; the documented commands run in a dry run."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.test_cluster_preflight import FakeCluster, b300
from tests.test_image_adopt import PINNED, TAGGED, FakeNodes, probe_out, registry
from yeto.cli import build_parser
from yeto.launch import image_adopt as ia
from yeto.launch import image_smoke as sm
from yeto.launch import model_check
from yeto.launch import site_images as si
from yeto.node import smoke as node_smoke
from yeto.rl.adapters.sampler_engines.fake import FakeEngine
from yeto.rl.engine.object_store import DirectoryObjectStore

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_CONFIGS = ROOT / "tests" / "data" / "model_registry"
QWEN = json.loads((REGISTRY_CONFIGS / "qwen3_30b_a3b.json").read_text())
K31 = json.loads((REGISTRY_CONFIGS / "kimi_k31.json").read_text())
# Qwen/Qwen2.5-0.5B-Instruct's config.json (the own-cluster rehearsal's smoke model)
QWEN25_05B = {"architectures": ["Qwen2ForCausalLM"], "hidden_act": "silu", "hidden_size": 896,
              "intermediate_size": 4864, "max_position_embeddings": 32768, "model_type": "qwen2",
              "num_attention_heads": 14, "num_hidden_layers": 24, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
              "rope_theta": 1000000.0, "tie_word_embeddings": True, "torch_dtype": "bfloat16", "vocab_size": 151936}
FAKE_SPEC = {"sampler_id": "adopt", "engine": {"factory": "yeto.rl.adapters.sampler_engines.from_spec:build",
                                               "adapter": "fake", "kwargs": {}}}
REV = "f" * 40
PY = "/usr/bin/python3"
RELEASE = "/models/r1"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("YETO_IMAGE_MANIFEST_CHECK", raising=False)
    monkeypatch.delenv(si.PATH_ENV, raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)


def node(i=0, **kw):
    return b300(i, **{"scratch": "/mnt/nvme/yeto", "image": None, **kw})


# -- the node side of the sampler smoke ----------------------------------------------


class ReloadFails(FakeEngine):
    def load(self, release_dir, version):
        raise RuntimeError("update_weights_from_disk answered 500")


def test_the_node_smoke_starts_generates_reloads_and_generates(capsys):
    engine = FakeEngine()
    record = node_smoke.run_smoke(engine, release=None)
    assert record["ok"] and record["step"] is None and record["reload_mode"] == "in_place"
    assert set(record["seconds"]) == set(node_smoke.STEPS)
    assert engine.loads == [(None, 0), (None, 1)] and engine.stopped
    lines = [json.loads(line.split(" ", 1)[1]) for line in capsys.readouterr().out.splitlines()]
    assert [r["step"] for r in lines] == list(node_smoke.STEPS) and all(r["ok"] for r in lines)


def test_a_failed_reload_names_the_step_and_stops_the_engine():
    engine = ReloadFails()
    record = node_smoke.run_smoke(engine, release="/models/r1", out=open(os.devnull, "w"))
    assert (record["ok"], record["step"]) == (False, "reload")
    assert "update_weights_from_disk answered 500" in record["error"] and engine.stopped


def test_the_node_smoke_entry_reads_the_spec(tmp_path, capsys):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    assert node_smoke.main(["--spec", str(spec)]) == 0
    assert node_smoke.parse_result(capsys.readouterr().out)["ok"] is True
    spec.write_text(json.dumps({"engine": {"factory": "yeto.rl.adapters.sampler_engines.from_spec:build",
                                           "adapter": "nope"}}))
    assert node_smoke.main(["--spec", str(spec)]) == 1
    result = node_smoke.parse_result(capsys.readouterr().out)
    assert result["step"] == "start" and "unknown sampler engine 'nope'" in result["error"]


# -- the sampler smoke through the adoption -------------------------------------------


class SmokeNodes(FakeNodes):
    """The fake cluster, plus the sampler smoke: the upload is accepted, the engine
    step runs ``python -m yeto.node.smoke`` here on the spec it uploaded."""

    def __init__(self, nodes, tmp_path, *, pythonpath=(), **kw):
        super().__init__(nodes, probe=probe_out(packages={"vllm": "0.19.0", "torch": "2.9.1"}), **kw)
        self.tmp_path = tmp_path
        self.pythonpath = pythonpath

    def run(self, node, script, *, timeout=300.0):
        if script.startswith(("docker rm -f", "rm -rf", "du -sh")):
            self.scripts.append((node.name, "cleanup-" + script.split()[0]))
            return self.done(0, "")
        if "YETO_TREE_EOF" in script:
            self.scripts.append((node.name, "upload"))
            spec = re.search(r"<<'YETO_SPEC_EOF'\n(.*)\nYETO_SPEC_EOF", script, re.S).group(1)
            (self.tmp_path / "uploaded-spec.json").write_text(spec)
            return self.done(0, "")
        if "yeto.node.smoke" in script:
            self.scripts.append((node.name, "engine"))
            argv = shlex.split(script)
            assert PINNED in argv and "--rm" in argv and "--gpus" in argv
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), *map(str, self.pythonpath)])}
            done = subprocess.run([sys.executable, "-m", "yeto.node.smoke", "--spec",
                                   str(self.tmp_path / "uploaded-spec.json")], capture_output=True, text=True,
                                  env=env, timeout=120)
            return self.done(done.returncode, done.stdout + done.stderr)
        return super().run(node, script, timeout=timeout)


def _adopt(nodes, tmp_path, plan, ops, role, **kw):
    opener, _ = registry({"k99": 200})
    req = ia.AdoptRequest(ref=TAGGED, model="org/new-model", role=role, nodes=tuple(nodes),
                          catalog=str(tmp_path / "site-images.yaml"), engine=plan.data.get("engine"), **kw)
    store = tmp_path / "store"

    def smoke(adopter, ref, facts, engine):
        return sm.run_plan(plan, ops=adopter.ops, ref=ref, python=facts.python_path,
                           log=getattr(ops, "logs", []).append, run=getattr(ops, "launch", subprocess.run), clock=lambda: 0.0,
                           objects_for=lambda uri: DirectoryObjectStore(store), environ={})

    return ia.Adopter(req, ops=ops, smoke=smoke, urlopen=opener, login=None, log=lambda m: None,
                      clock=lambda: FakeCluster.NOW)


def test_a_sampler_image_whose_smoke_passes_is_recorded(tmp_path):
    nodes = [node(0), node(1)]
    plan = sm.sampler_plan(nodes[0], spec=FAKE_SPEC, run_id="adopt-t", release=RELEASE, code=("t000", b"tar"))
    ops = SmokeNodes(nodes, tmp_path)
    report = _adopt(nodes, tmp_path, plan, ops, "sampler").run()
    assert report.ok and report.steps[-1].detail.startswith("engine started, generated, reloaded")
    (rec,) = si.load(tmp_path / "site-images.yaml")
    assert (rec.role, rec.engine, rec.ref, rec.card_archs) == ("sampler", "vllm", si.parse_record(
        rec.to_doc()).ref, ("sm103",))
    assert rec.evidence["smoke"]["reload_mode"] == "in_place"
    assert set(rec.evidence["smoke"]["engine_steps"]) == set(node_smoke.STEPS)
    assert ops.kinds()[-2:] == ["cleanup-docker", "cleanup-rm"]  # the container, then the run's directory


def test_a_sampler_whose_reload_fails_is_not_recorded(tmp_path):
    (tmp_path / "adopt_fail_engine.py").write_text(
        "from tests.test_image_smoke import ReloadFails\n"
        "def build(section):\n    return ReloadFails()\n")
    spec = {"sampler_id": "adopt", "engine": {"factory": "adopt_fail_engine:build"}}
    nodes = [node(0)]
    plan = sm.sampler_plan(nodes[0], spec=spec, run_id="adopt-t", release=RELEASE, code=("t000", b"tar"))
    ops = SmokeNodes(nodes, tmp_path, pythonpath=[tmp_path])
    with pytest.raises(ia.AdoptError) as error:
        _adopt(nodes, tmp_path, plan, ops, "sampler").run()
    assert error.value.step == "smoke"
    assert ops.kinds()[-2:] == ["cleanup-docker", "cleanup-rm"]  # removed although the smoke failed
    assert error.value.reason.startswith("engine: reload failed: RuntimeError: update_weights_from_disk answered 500")
    assert not (tmp_path / "site-images.yaml").exists()


def test_the_sampler_smoke_starts_like_the_node_runtime():
    from yeto.launch.node_inventory import profile_of
    from yeto.node import launch as node_launch

    n = node(0)
    plan = sm.sampler_plan(n, spec=FAKE_SPEC, run_id="adopt-t", release=RELEASE, code=("t000", b"tar"))
    engine = shlex.split(plan.steps[1].render({sm.REF: PINNED, sm.PYTHON: PY}).script)
    runtime = node_launch.container_argv(profile_of(n), name="yeto-adopt-adopt-t", image=PINNED,
                                         env={"PYTHONPATH": "/work/image-adopt/yeto/t000", "PYTHONUNBUFFERED": "1",
                                              **profile_of(n).family_env()},
                                         python=PY, spec_path="/work/image-adopt/adopt-t/spec.json")
    assert engine[:-1] == runtime[:-1]  # the same flags, mounts and environment
    assert engine[-1].endswith(f"exec {PY} -m yeto.node.smoke --spec /work/image-adopt/adopt-t/spec.json "
                               f"--release {RELEASE}")
    assert runtime[-1].endswith(f"-m {node_launch.SAMPLER_MODULE} --spec /work/image-adopt/adopt-t/spec.json")
    with pytest.raises(sm.SmokeError, match="needs a container runtime"):
        sm.sampler_plan(node(0, runtime="rootfs"), spec=FAKE_SPEC, run_id="x", release=RELEASE, code=("t", b""))
    with pytest.raises(sm.SmokeError, match="pass --release"):  # no release, no base_dir: nothing to reload
        sm.sampler_plan(n, spec=FAKE_SPEC, run_id="x", code=("t", b""))
    based = {**FAKE_SPEC, "engine": {**FAKE_SPEC["engine"], "server": {"base_dir": "/models/base"}}}
    assert sm.sampler_plan(n, spec=based, run_id="x", code=("t", b"")).steps


# -- the trainer smoke ----------------------------------------------------------------


def test_the_cut_is_the_most_layers_that_fit_one_node():
    layout = sm.smoke_layout(QWEN, node(0), engine=None)
    assert layout["engine"] == "miles" and layout["layers"] == 16 and layout["plan"]["world"] <= 8
    assert sm.smoke_layout(QWEN, node(0), engine=None, layers=4)["layers"] == 4
    small = node(0, card="L4", hbm_gib=24.0, cards_per_node=1)
    assert sm.smoke_layout(QWEN, small, engine="miles")["layers"] < 16
    with pytest.raises(sm.SmokeError, match="the model has 48 layers"):
        sm.smoke_layout(QWEN, node(0), engine=None, layers=99)


def _trainer_plan(tmp_path, **kw):
    target = kw.pop("node", node(0))
    args = {"model": "Qwen/Qwen3-30B-A3B", "config": QWEN, "engine": None, "store": "s3://bucket/smoke",
            "run_id": "adopt-t", "workdir": tmp_path / "work", "python": "py", **kw}
    return sm.trainer_plan(target, **args)


def test_the_trainer_plan_cuts_trains_and_resumes_on_one_node(tmp_path):
    plan = _trainer_plan(tmp_path)
    assert [s.name for s in plan.steps] == ["prune", "train", "resume"]
    prune, train, resume = plan.steps
    script = prune.render({sm.REF: PINNED, sm.PYTHON: PY}, {}).script
    assert "--layers 16" in script and "hf://Qwen/Qwen3-30B-A3B" in script
    assert "base64 -d" in script and sm.REVISION_MARK in script
    assert f"--cache-dir {sm.HUB_IN_CONTAINER}/.dl-Qwen3-30B-A3B-16layer" in script  # not the docker root
    assert f"rm -rf {sm.HUB_IN_CONTAINER}/.dl-Qwen3-30B-A3B-16layer" in script
    assert f"the shards it reads need {round(sm.cut_gib(QWEN, 16) * 2.2 + 1, 1)} GiB" in script
    argv = list(train.argv)
    assert argv[:4] == ["py", "-m", "yeto.cli", "launch"]
    for flag, value in (("--rl-backend", "miles"), ("--gpu", "ssh:1x8xB300"), ("--rl-image", f"docker:{sm.REF}"),
                        ("--model", "yeto-local/Qwen3-30B-A3B-16layer"), ("--model-revision", sm.REVISION),
                        ("--model-store", f"local://{sm.HUB_IN_CONTAINER}"),
                        ("--rl-checkpoint-store", "s3://bucket/smoke/adopt-t"), ("--rl-stop-after-rounds", "1")):
        assert argv[argv.index(flag) + 1] == value
    assert argv.count("--model") == 1
    for flag in ("--rl-single-island-no-sync", "--rl-allow-local-data"):
        assert flag in argv
    assert sm.TRUST in argv and plan.data["trust_remote_code"] is True  # qwen3-moe: no auto_map, but Miles needs it
    assert argv[argv.index("--controller") + 1] == "local"
    assert argv[argv.index("--reward-function") + 1] == sm.REWARD
    prompts = Path(argv[argv.index("--data") + 1])
    assert [json.loads(line)["label"] for line in plan.files[str(prompts)].splitlines()] == ["4", "8"]
    assert list(resume.argv)[-2:] == ["--rl-stop-after-rounds", "2"]
    assert (train.check, resume.check, resume.expect) == ("round_cut", "resume", None)
    synth = json.loads(next(a for a in argv if a.startswith(sm.SYNTH_ENV + "=")).split("=", 1)[1])
    assert synth["layers"] == 16 and synth["experts"] == 128 and synth["router_topk"] == 8
    text = plan.files[argv[argv.index("--rl-node-inventory") + 1]]
    (entry,) = yaml.safe_load(text)["nodes"]
    assert entry["mounts"]["/mnt/nvme/yeto/image-adopt/hub"] == sm.HUB_IN_CONTAINER and "image" not in entry
    assert entry["mounts"]["/mnt/nvme/models"] == "/data/models"  # the node's own mounts stay
    assert entry["roles"] == ["trainer"] and entry["scratch"] == "/mnt/nvme/yeto"
    assert plan.data["layers"] == 16 and plan.data["engine"] == "miles"
    assert any("16 of 48 layers" in n for n in plan.notes)
    assert any("tuning lora (the registry's; --smoke-arg=--tuning=... overrides it)" in n for n in plan.notes)
    assert plan.data["notes"] == list(plan.notes) and plan.data["tuning"] == "lora"


def test_the_resume_launches_its_own_run_on_the_trains_store(tmp_path):
    """A second launch of the train's run reattaches to its finished incarnation (rank 0
    exit 0, ssh_resident) and replays it; the resume is its own run on the same store, and
    the cleanup stops and removes both runs."""
    plan = _trainer_plan(tmp_path)
    _prune, train, resume = (list(s.argv or ()) for s in plan.steps)

    def value(argv, flag):
        return argv[argv.index(flag) + 1]

    run = plan.data["run"]
    assert value(train, "--cluster-prefix") == run and value(resume, "--cluster-prefix") == sm.resume_run(run) != run
    assert value(train, "--rl-checkpoint-store") == value(resume, "--rl-checkpoint-store") == plan.data["store"]
    assert "@RUN@" not in train + resume
    # apart from the run name and the round count the two launches are the same
    strip = lambda argv: [a for a in argv if a not in (run, sm.resume_run(run))][:-1]  # noqa: E731
    assert strip(train) == strip(resume)
    downs = [list(s.argv)[-3:] for s in plan.cleanup if s.argv]
    assert downs == [["down", run, "--missing-ok"], ["down", sm.resume_run(run), "--missing-ok"]]
    rm = next(s.script for s in plan.cleanup if s.name == "artifacts")
    nodes = [d for kind, d in plan.artifacts if kind == "node"]
    for r in (run, sm.resume_run(run)):
        assert any(d.endswith("/" + r) or r in d for d in nodes) and r in rm


def test_a_node_path_takes_the_checkpoint_from_the_node(tmp_path):
    def script(**kw):
        return _trainer_plan(tmp_path, **kw).steps[0].render({sm.REF: PINNED, sm.PYTHON: PY}, {}).script

    local = script(model_path="/mnt/models/qwen3", model_revision="abc")
    assert "/mnt/models/qwen3:/mnt/models/qwen3:ro" in local and "hf://" not in local
    assert "--revision" not in local and "--cache-dir" not in local
    assert "--revision abc --cache-dir" in script(model_revision="abc")
    assert "--revision" not in script()


@pytest.mark.parametrize("kw, message", [
    ({"node": node(0, scratch=None)}, "has no scratch"),
    ({"store": None}, "pass --smoke-store"),
    ({"node": node(0, runtime="rootfs")}, "runs rootfs"),
    ({"engine": "verl"}, "no trainer smoke for backend verl"),
])
def test_the_trainer_plan_refuses_what_it_cannot_run(tmp_path, kw, message):
    with pytest.raises(sm.SmokeError, match=message):
        _trainer_plan(tmp_path, **kw)


def test_a_registry_placeholder_needs_a_smoke_arg(tmp_path):
    with pytest.raises(sm.SmokeError, match=r"need \['<expert_selection.json>'\]"):
        _trainer_plan(tmp_path, model="moonshotai/Kimi-K3.1-Pro", config=K31)
    plan = _trainer_plan(tmp_path, model="moonshotai/Kimi-K3.1-Pro", config=K31,
                         extra_args=("--rl-expert-selection=/sel.json",))
    argv = list(plan.steps[1].argv)
    assert "--rl-expert-selection=/sel.json" in argv and "--rl-expert-selection" not in argv
    assert "<expert_selection.json>" not in argv


def event(name, **fields):
    record = {"event": name, "island_id": 0, "time_unix": 1.0, **fields}
    return "[cluster] YETO_RL_EVENT " + json.dumps(record, sort_keys=True, separators=(",", ":"))


CUT = "r000001-abc"


class Launches:
    """The launcher's subprocess for the train and resume steps (the train writes its
    cut's manifest into the store ``store``), and the cleanup's ``yeto down``."""

    def __init__(self, store=None, *, resume_out=None, train_out=None, rc=0, manifest=True, timeout=False):
        self.calls, self.downs, self.store, self.rc = [], [], store, rc
        self.resume_out = event("rl_resume", cut_id=CUT) if resume_out is None else resume_out
        self.train_out = event("rl_round_cut", ok=True, cut_id=CUT) if train_out is None else train_out
        self.manifest, self.timeout = manifest, timeout

    def __call__(self, argv, **kw):
        if "down" in argv:
            self.downs.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        self.calls.append(argv)
        if self.timeout:
            raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        resume = argv[-1] == "2"
        if not resume and self.manifest and self.store is not None:
            cut = Path(self.store) / "island-0" / "round-cuts" / CUT
            cut.mkdir(parents=True, exist_ok=True)
            (cut / "manifest.json").write_text("{}")
        return subprocess.CompletedProcess(argv, self.rc, stdout=self.resume_out if resume else self.train_out,
                                           stderr="")


class TrainerNodes(FakeNodes):
    def __init__(self, nodes, launches, **kw):
        super().__init__(nodes, **kw)
        self.launch = launches
        self.logs = []

    def run(self, node, script, *, timeout=300.0):
        if script.startswith(("docker ps -aq", "rm -rf", "du -sh")):
            self.scripts.append((node.name, "cleanup-" + script.split()[0]))
            return self.done(0, "4.0G\t/mnt/nvme/yeto/image-adopt/hub/models--x\n" if script.startswith("du") else "")
        if "YETO_PRUNE_EOF" in script:
            self.scripts.append((node.name, "prune"))
            assert PINNED in script and "/usr/bin/python3 /tmp/yeto-prune_layers.py" in script
            return self.done(0, f"{sm.REVISION_MARK} {REV}\n")
        return super().run(node, script, timeout=timeout)


def test_a_trainer_image_whose_smoke_passes_is_recorded(tmp_path):
    nodes = [node(0), node(1)]
    plan = _trainer_plan(tmp_path)
    launches = Launches(tmp_path / "store")
    ops = TrainerNodes(nodes, launches)
    report = _adopt(nodes, tmp_path, plan, ops, "trainer").run()
    assert report.ok
    train, resume = launches.calls
    assert train[train.index("--model-revision") + 1] == REV and resume[resume.index("--rl-image") + 1] == \
        f"docker:{PINNED}"
    assert train[train.index("--rl-node-inventory") + 1] in plan.files  # written for the run, deleted after
    (rec,) = si.load(tmp_path / "site-images.yaml")
    assert (rec.role, rec.engine, rec.model) == ("trainer", "miles", "org/new-model")
    assert rec.evidence["smoke"]["layers"] == 16 and rec.evidence["smoke"]["revision"] == REV
    assert set(rec.evidence["smoke"]["steps"]) == {"prune", "train", "resume"}
    assert rec.evidence["smoke"]["cut_id"] == CUT and rec.evidence["smoke"]["tuning"] == "lora"
    assert rec.evidence["notes"] == plan.data["notes"]
    # the cleanup: the run stopped, the containers and the cut removed, the store and launcher files deleted
    assert launches.downs and launches.downs[0][-3:] == ["down", "adopt-t", "--missing-ok"]
    assert ops.kinds()[-2:] == ["cleanup-docker", "cleanup-rm"]
    assert not list((tmp_path / "store").rglob("manifest.json")) and not (tmp_path / "work").exists()


@pytest.mark.parametrize("kw, message", [
    ({"resume_out": "rl_resume: resumed from cut round 1"}, "resume: no rl_resume / rl_round_cut_restored event"),
    ({"resume_out": event("rl_round_cut_restored", cut_id="r000009-old")},
     r"resume: it resumed from \['r000009-old'\], not the cut r000001-abc"),
    ({"train_out": "round 1 cut"}, "train: no rl_round_cut event with a cut_id"),
    ({"train_out": event("rl_round_cut", ok=False, error="disk")}, "train: no rl_round_cut event"),
    ({"train_out": event("rl_round_cut", ok=False, cut_id=CUT, error="disk")}, "train: no rl_round_cut event"),
    ({"manifest": False}, "train: the store has no round-cuts/r000001-abc/manifest.json"),
    ({"rc": 1}, "train: rc 1"),
    ({"timeout": True}, "train: TimeoutExpired"),
])
def test_a_trainer_smoke_that_does_not_resume_or_train_is_not_recorded_and_cleans_up(tmp_path, kw, message):
    nodes = [node(0)]
    launches = Launches(tmp_path / "store", **kw)
    ops = TrainerNodes(nodes, launches)
    with pytest.raises(ia.AdoptError, match=message):
        _adopt(nodes, tmp_path, _trainer_plan(tmp_path), ops, "trainer").run()
    assert not (tmp_path / "site-images.yaml").exists()
    assert launches.downs and ops.kinds()[-2:] == ["cleanup-docker", "cleanup-rm"]
    assert not list((tmp_path / "store").rglob("*.json")) and not (tmp_path / "work").exists()


def test_kept_smoke_artifacts_are_named_with_their_size(tmp_path):
    nodes = [node(0)]
    launches = Launches(tmp_path / "store")
    ops = TrainerNodes(nodes, launches)
    _adopt(nodes, tmp_path, _trainer_plan(tmp_path, keep=True), ops, "trainer").run()
    assert ops.kinds()[-2:] == ["cleanup-docker", "cleanup-du"] and launches.downs
    assert list((tmp_path / "store").rglob("manifest.json")) and (tmp_path / "work").is_dir()
    assert "[image adopt] kept on b300-0: 4.0G\t/mnt/nvme/yeto/image-adopt/hub/models--x" in ops.logs
    assert any(m.startswith("[image adopt] kept in the store: s3://bucket/smoke/adopt-t (1 object(s))")
               for m in ops.logs)
    assert any(m.startswith(f"[image adopt] kept on the launcher: {tmp_path / 'work'} (") for m in ops.logs)


def test_a_prune_short_of_room_names_the_room_it_needs(tmp_path):
    class Full(TrainerNodes):
        def run(self, node, script, *, timeout=300.0):
            if "YETO_PRUNE_EOF" in script:
                return self.done(7, f"{sm.SPACE_MARK} /mnt/nvme/yeto/image-adopt/hub has 3 GiB free; the cut (5.8 GiB) "
                                    "and the shards it reads need 13.8 GiB\n")
            return super().run(node, script, timeout=timeout)
    nodes = [node(0)]
    with pytest.raises(ia.AdoptError, match=r"step smoke failed: prune: /mnt/nvme/yeto/image-adopt/hub has 3 GiB "
                                            r"free; the cut \(5.8 GiB\) and the shards it reads need 13.8 GiB"):
        _adopt(nodes, tmp_path, _trainer_plan(tmp_path), Full(nodes, Launches(tmp_path / "store")), "trainer").run()


def test_a_prune_without_a_revision_stops_the_smoke(tmp_path):
    class NoRev(TrainerNodes):
        def run(self, node, script, *, timeout=300.0):
            if "YETO_PRUNE_EOF" in script:
                return self.done(0, "cut done\n")
            return super().run(node, script, timeout=timeout)
    nodes = [node(0)]
    with pytest.raises(ia.AdoptError, match="prune: the output has no 'YETO_SMOKE_REVISION'"):
        _adopt(nodes, tmp_path, _trainer_plan(tmp_path), NoRev(nodes, Launches(tmp_path / "store")), "trainer").run()


DOCKER_SHIM = r"""#!/usr/bin/env python3
import os, subprocess, sys
args = sys.argv[1:]
assert args[:2] == ["run", "--rm"], args
mounts, i = [], 2
while args[i] != "--entrypoint":
    if args[i] == "-v":
        host, inside = args[i + 1].split(":")[:2]
        mounts.append((inside, host))
        i += 2
    else:
        i += 1
inner = args[args.index("-c") + 1]
for inside, host in sorted(mounts, key=lambda m: -len(m[0])):
    inner = inner.replace(inside, host)
sys.exit(subprocess.run(["bash", "-c", inner]).returncode)
"""


def _safetensors(path: Path, names):
    import struct

    header = {n: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]} for i, n in enumerate(names)}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * (4 * len(names)))


def test_the_prune_script_on_the_node_writes_a_hub_snapshot(tmp_path):
    """The prune step's node script, with ``docker`` a shim that runs the container's
    bash here (the container paths mapped to their host directories)."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({**QWEN, "num_hidden_layers": 48}))
    _safetensors(src / "model.safetensors", ["model.embed_tokens.weight", *[f"model.layers.{i}.w" for i in range(6)],
                                             "lm_head.weight"])
    shim = tmp_path / "bin" / "docker"
    shim.parent.mkdir()
    shim.write_text(DOCKER_SHIM)
    shim.chmod(0o755)
    n = node(0, scratch=str(tmp_path / "scratch"))
    plan = _trainer_plan(tmp_path, node=n, model_path=str(src), layers=4)
    prune = plan.steps[0].render({sm.REF: PINNED, sm.PYTHON: sys.executable}, {})
    done = subprocess.run(["bash", "-c", prune.script], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PATH": f"{shim.parent}{os.pathsep}{os.environ['PATH']}"})
    assert done.returncode == 0, done.stdout + done.stderr
    rev = re.search(rf"{sm.REVISION_MARK} ([0-9a-f]{{40}})", done.stdout).group(1)
    store = tmp_path / "scratch" / "image-adopt" / "hub"  # --model-store local:// of the launch
    hub = store / "hub" / "models--yeto-local--Qwen3-30B-A3B-4layer"
    snapshot = hub / "snapshots" / rev
    assert (hub / "refs" / "main").read_text() == rev
    # the completed marker storage.model_store_env needs before it serves the snapshot
    assert (store / "yeto-complete" / f"yeto-local--Qwen3-30B-A3B-4layer@{rev}.json").is_file()
    from yeto.launch.storage import model_store_env

    served = model_store_env("yeto-local/Qwen3-30B-A3B-4layer", rev, mount=str(store))
    assert str(snapshot) in served and f"yeto-local--Qwen3-30B-A3B-4layer@{rev}.json" in served
    assert json.loads((snapshot / "config.json").read_text())["num_hidden_layers"] == 4
    import hashlib

    assert hashlib.sha1((snapshot / "config.json").read_bytes()).hexdigest() == rev
    kept = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    assert sorted(kept) == sorted(["model.embed_tokens.weight", "lm_head.weight",
                                   *[f"model.layers.{i}.w" for i in range(4)]])
    assert not list((tmp_path / "scratch" / "image-adopt" / "hub").glob(".cut-*"))  # the temporary cut moved


def test_a_scratch_without_room_for_the_cut_stops_the_prune(tmp_path, monkeypatch):
    shim = tmp_path / "bin" / "docker"
    shim.parent.mkdir()
    shim.write_text("#!/bin/sh\necho docker ran; exit 0\n")
    shim.chmod(0o755)
    monkeypatch.setattr(sm, "cut_gib", lambda config, layers: 1e9)
    plan = _trainer_plan(tmp_path, node=node(0, scratch=str(tmp_path / "scratch")), layers=4)
    prune = plan.steps[0].render({sm.REF: PINNED, sm.PYTHON: PY}, {})
    done = subprocess.run(["bash", "-c", prune.script], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PATH": f"{shim.parent}{os.pathsep}{os.environ['PATH']}"})
    assert done.returncode == 7 and "docker ran" not in done.stdout
    assert f"{sm.SPACE_MARK} {tmp_path / 'scratch' / 'image-adopt' / 'hub'} has" in done.stdout
    assert "the cut (1000000000.0 GiB) and the shards it reads need" in done.stdout


# -- yeto image adopt -------------------------------------------------------------------


def _inventory(tmp_path, **node_kw):
    entry = {"name": "b300-0", "host": "ops@b300-0", "device_family": "cuda", "cpu_arch": "x86_64",
             "card": "B300", "cards_per_node": 8, "hbm_gib": 288, "host_memory_gib": 2048, "runtime": "docker",
             "docker_args": ["--gpus", "all"], "scratch": "/mnt/nvme/yeto", **node_kw}
    path = tmp_path / "cluster.yaml"
    path.write_text(yaml.safe_dump({"nodes": [entry]}))
    return path


def _cli(*argv):
    return build_parser().parse_args(["image", "adopt", *map(str, argv)])


def test_the_dry_run_prints_every_step_and_the_smoke_commands_and_writes_nothing(tmp_path, capsys):
    inv = _inventory(tmp_path)
    args = _cli(TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory", inv,
                "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s", "--dry-run")
    assert ia.main(args, ops=SimpleNamespace(run=None)) == 0
    out = capsys.readouterr().out
    for want in ("1. manifest:", "2. probe on b300-0: docker run --rm", "3. fit:", "4. pull:",
                 "smoke (trainer) on node b300-0", "1. prune [node]", "2. train [launcher]", "3. resume [launcher]",
                 "--rl-stop-after-rounds 1", "finally: stop [launcher]", "finally: artifacts [node]: rm -rf",
                 f"then: a verified-smoke record in {tmp_path / 'home'}"):
        assert want in out
    assert not (tmp_path / "home" / ".yeto").exists()  # no catalog, no smoke inventory
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    args = _cli(TAGGED, "--model", "org/m", "--role", "sampler", "--inventory", inv, "--sampler-spec", spec,
                "--release", RELEASE, "--dry-run")
    assert ia.main(args) == 0
    out = capsys.readouterr().out
    assert "1. upload [node]" in out and "-m yeto.node.smoke --spec" in out


@pytest.mark.parametrize("extra, message", [
    (["--role", "sampler"], "pass --sampler-spec"),
    (["--role", "trainer", "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json"], "pass --smoke-store"),
    (["--role", "trainer", "--node", "b300-9", "--smoke-store", "s3://b/s"], "--node b300-9 is not a trainer node"),
])
def test_a_bad_request_is_refused_before_anything(tmp_path, capsys, extra, message):
    args = _cli(TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--inventory", _inventory(tmp_path), "--dry-run", *extra)
    assert ia.main(args) == 2
    assert message in capsys.readouterr().err


def test_a_failed_step_exits_1_and_says_the_catalog_is_unchanged(tmp_path, capsys, monkeypatch):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    monkeypatch.setattr(ia, "registry_login", lambda ref: None)
    monkeypatch.setattr(ia.image_manifest, "_OPENER", SimpleNamespace(open=registry({})[0]))
    args = _cli(TAGGED, "--model", "org/m", "--role", "sampler", "--inventory", _inventory(tmp_path),
                "--sampler-spec", spec, "--release", RELEASE)
    assert ia.main(args, ops=FakeNodes([node(0)])) == 1
    err = capsys.readouterr().err
    assert "step manifest failed: the registry has no manifest" in err and "is unchanged" in err


def test_the_documented_commands_run_in_a_dry_run(tmp_path, capsys):
    doc = (ROOT / "docs" / "OWN_CLUSTERS.md").read_text()
    section = doc.split("## Onboarding a model image", 1)[1].split("\n## ", 1)[0]
    commands = [" ".join(c.replace("\\\n", " ").split()) for c in re.findall(r"```\n(yeto image adopt.*?)```", section,
                                                                            re.S)[0].strip().split("\n\n")]
    assert len(commands) == 2
    inv = _inventory(tmp_path)
    spec = tmp_path / "sampler-spec.json"
    spec.write_text(json.dumps({**FAKE_SPEC, "engine": {**FAKE_SPEC["engine"], "server": {"base_dir": "/models/b"}}}))
    for command in commands:
        argv = shlex.split(command)[1:]
        argv = [str(inv) if a == "cluster.yaml" else str(spec) if a == "sampler-spec.json" else
                str(REGISTRY_CONFIGS / "qwen3_30b_a3b.json") if a == "config.json" else a for a in argv]
        args = build_parser().parse_args(argv)
        assert args.dry_run and ia.main(args) == 0, capsys.readouterr().err


class StaysAtZero(FakeEngine):
    def load(self, release_dir, version):
        return super().load(release_dir, 0)


class Silent(FakeEngine):
    def generate(self, prompts, sampling):
        import dataclasses

        return [[dataclasses.replace(c, text="") for c in group] for group in super().generate(prompts, sampling)]


def test_a_reload_that_serves_the_old_version_or_an_empty_answer_fails():
    devnull = open(os.devnull, "w")
    record = node_smoke.run_smoke(StaysAtZero(), release=None, out=devnull)
    assert (record["ok"], record["step"]) == (False, "reload") and "serves version 0" in record["error"]
    record = node_smoke.run_smoke(Silent(), release=None, out=devnull)
    assert (record["ok"], record["step"]) == (False, "generate") and "empty completion" in record["error"]


def test_the_node_smoke_entry_exits_1_on_a_failed_step(tmp_path, monkeypatch, capsys):
    (tmp_path / "adopt_fail_engine2.py").write_text(
        "from tests.test_image_smoke import ReloadFails\n"
        "def build(section):\n    return ReloadFails()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"engine": {"factory": "adopt_fail_engine2:build"}}))
    assert node_smoke.main(["--spec", str(spec)]) == 1
    assert node_smoke.parse_result(capsys.readouterr().out)["step"] == "reload"


def test_the_sampler_smoke_reloads_the_release_given():
    plan = sm.sampler_plan(node(0), spec=FAKE_SPEC, run_id="adopt-t", release="/models/r1", code=("t000", b"tar"))
    assert shlex.split(plan.steps[1].render({sm.REF: PINNED, sm.PYTHON: PY}).script)[-1].endswith(
        "-m yeto.node.smoke --spec /work/image-adopt/adopt-t/spec.json --release /models/r1")


# -- review fixes: a launch the real parser takes, no injection, the secret, busy, engine --------------


@pytest.mark.parametrize("step", ["train", "resume"])
def test_the_trainer_smoke_launch_passes_the_real_launch_checks_in_a_dry_run(tmp_path, capsys, monkeypatch, step):
    """The rendered ``yeto launch`` of the smoke through the real parser and the
    launch's checks (``--dry-run``: no order, no node): a flag the launch comes to
    need fails here first."""
    from yeto import cli

    monkeypatch.setattr(cli, "DEFAULT_INNER_LR", cli._DefaultLR(3e-4))  # the production default (conftest unmarks it)
    monkeypatch.delenv(model_check.MODE_ENV, raising=False)  # conftest turns the model preflight off for every test

    class RepositoryNotFoundError(Exception):
        pass

    def no_hub(*_args, **_kw):  # the cut exists only on the node: the Hub does not know yeto-local/...
        raise RepositoryNotFoundError("404 yeto-local/Qwen3-30B-A3B-16layer")

    monkeypatch.setattr(model_check, "hub_files", no_hub)
    # an ssh: node mounts no bucket: the launch ships the launcher's store credential to it
    monkeypatch.setenv("YETO_RL_STORE_S3_ACCESS_KEY_ID", "test-key-id")
    monkeypatch.setenv("YETO_RL_STORE_S3_SECRET_ACCESS_KEY", "test-secret")
    plan = _trainer_plan(tmp_path)
    for path, text in plan.files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text)
    rendered = next(s for s in plan.steps if s.name == step).render({sm.REF: PINNED, sm.PYTHON: PY,
                                                                     sm.REVISION: REV}, {})
    argv = list(rendered.argv)
    assert argv[1:3] == ["-m", "yeto.cli"]
    try:
        rc = cli.main([*argv[3:], "--dry-run"])
    except SystemExit as exit_:
        rc = exit_.code
    out = capsys.readouterr()
    assert rc == 0, out.err[-2000:]


@pytest.mark.parametrize("ref", ["reg.example/a/b:t;touch /tmp/x", "reg.example/a/b:$(id)", "reg.example/a/b c:t",
                                 "reg.example/a/b:t`id`"])
def test_a_reference_outside_the_docker_grammar_is_refused_before_the_registry(ref):
    seen = []
    with pytest.raises(ia.AdoptError, match="is not a docker reference"):
        ia.pin(ref, urlopen=lambda req, timeout=None: seen.append(req))
    assert seen == []


def test_rendered_values_are_one_shell_word_each():
    step = sm.SmokeStep("x", "node", node_argv=("docker", "run", sm.REF, "-c", f"{sm.PYTHON_SH} -V"))
    bad_ref, bad_py = "a;touch /tmp/pwn", "/usr/bin/python3; touch /tmp/pwn"
    argv = shlex.split(step.render({sm.REF: bad_ref, sm.PYTHON: bad_py}, {}).script)
    assert argv[:3] == ["docker", "run", bad_ref]
    assert shlex.split(argv[4]) == [bad_py, "-V"]  # the interpreter is one word inside the inner shell too
    plan = sm.sampler_plan(node(0), spec=FAKE_SPEC, run_id="adopt-t", release=RELEASE, code=("t000", b"tar"))
    engine = shlex.split(plan.steps[1].render({sm.REF: bad_ref, sm.PYTHON: bad_py}, {}).script)
    assert bad_ref in engine and shlex.split(engine[-1].split("; ", 1)[1])[:2] == ["exec", bad_py]


@pytest.mark.parametrize("python", ["/usr/bin/python3; touch /tmp/pwn", "python3", "/opt/py $(id)/bin/python"])
def test_an_image_interpreter_that_is_not_a_plain_path_is_refused(tmp_path, python):
    nodes = [node(0)]
    ops = TrainerNodes(nodes, Launches(tmp_path / "store"))
    result = sm.run_plan(_trainer_plan(tmp_path), ops=ops, ref=PINNED, python=python, run=ops.launch,
                         log=lambda m: None, objects_for=lambda uri: None, environ={})
    assert not result.ok and "is not a plain absolute path" in result.detail
    assert ops.scripts == [] and ops.launch.calls == []  # nothing ran


def test_the_hub_token_goes_to_the_node_from_the_launcher_and_is_never_printed(tmp_path):
    plan = _trainer_plan(tmp_path)
    prune = plan.steps[0]
    rendered = prune.render({sm.REF: PINNED, sm.PYTHON: PY}, {"HF_TOKEN": "tok-123", "OTHER": "x"})
    assert rendered.script.startswith("export HF_TOKEN=tok-123\n") and "OTHER" not in rendered.script
    assert "-e HF_TOKEN -e HF_ENDPOINT" in rendered.script  # docker reads the value from the exported variable
    assert "tok-123" not in rendered.text() and "tok-123" not in "\n".join(plan.lines())
    assert not prune.render({sm.REF: PINNED, sm.PYTHON: PY}, {}).script.startswith("export")


class TurnsBusy(TrainerNodes):
    """Idle for the probe, busy by the smoke."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.checks = 0

    def run(self, node, script, *, timeout=300.0):
        if ia.BUSY_MARK in script:
            self.checks += 1
            self.busy = f"{ia.BUSY_MARK} tool cuda\n" + (
                f"{ia.BUSY_MARK} apps 77, python, 1000 MiB\n" if self.checks > 1 else "")
        return super().run(node, script, timeout=timeout)


def test_a_node_that_turned_busy_before_the_smoke_is_refused(tmp_path):
    nodes = [node(0)]
    launches = Launches(tmp_path / "store")
    with pytest.raises(ia.AdoptError, match="step smoke failed: node b300-0 is in use: process 77 python"):
        _adopt(nodes, tmp_path, _trainer_plan(tmp_path), TurnsBusy(nodes, launches), "trainer").run()
    assert launches.calls == [] and not (tmp_path / "site-images.yaml").exists()


def test_the_sampler_record_takes_the_spec_engine_and_a_contradicting_engine_is_refused(tmp_path):
    from tests.test_image_adopt import passing_smoke, request

    facts = ia.parse_probe(probe_out(packages={"sglang": "0.5.0", "torch": "2.9.1"}))
    req = request([node(0)], tmp_path, role="sampler", spec_engine="sglang")
    assert ia.default_engine(req, facts) == "sglang"
    problems, _, _ = ia.fit_problems(dataclasses_replace(req, engine="vllm"), PINNED, facts, "vllm")
    assert any("--engine vllm but the sampler spec runs sglang" in p for p in problems)
    nodes = [node(0)]
    ops = FakeNodes(nodes, probe=probe_out(packages={"vllm": "0.19", "sglang": "0.5.0"}))
    opener, _ = registry({"k99": 200})
    ia.Adopter(req, ops=ops, smoke=passing_smoke(), urlopen=opener, login=None, log=lambda m: None,
               clock=lambda: FakeCluster.NOW).run()
    (rec,) = si.load(tmp_path / "site-images.yaml")
    assert rec.engine == "sglang"  # the spec's, although the image also has vllm


def dataclasses_replace(obj, **kw):
    import dataclasses

    return dataclasses.replace(obj, **kw)


def test_the_cli_passes_the_spec_engine_the_arch_busy_and_keep_flags(tmp_path, monkeypatch):
    seen = {}

    class Captured:
        def __init__(self, request, **kw):
            seen["request"] = request
            seen["smoke"] = kw["smoke"]
            self.report = ia.AdoptReport(request)

        def run(self):
            raise ia.AdoptError("manifest", "stopped by the test")

    monkeypatch.setattr(ia, "Adopter", Captured)
    real_plan = sm.trainer_plan

    def recording_plan(*a, **kw):
        seen["keep"] = kw["keep"]
        return real_plan(*a, **kw)

    monkeypatch.setattr(sm, "trainer_plan", recording_plan)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({**FAKE_SPEC, "engine": {**FAKE_SPEC["engine"], "adapter": "sglang-server"}}))
    args = _cli(TAGGED, "--model", "org/m", "--role", "sampler", "--inventory", _inventory(tmp_path),
                "--sampler-spec", spec, "--release", RELEASE, "--strict-arch", "--allow-busy",
                "--keep-smoke-artifacts")
    assert ia.main(args) == 1
    req = seen["request"]
    assert (req.spec_engine, req.strict_arch, req.allow_busy) == ("sglang", True, True)
    args = _cli(TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory", _inventory(tmp_path),
                "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s",
                "--keep-smoke-artifacts")
    assert ia.main(args) == 1
    assert seen["request"].engine == "miles"  # the registry's backend, the one the smoke runs
    assert seen["keep"] is True


def test_a_tuning_override_and_a_dropped_mtp_are_in_the_notes(tmp_path):
    plan = _trainer_plan(tmp_path, extra_args=("--tuning=full",))
    argv = list(plan.steps[1].argv)
    assert "--tuning=full" in argv and "--tuning" not in argv and plan.data["tuning"] == "full"
    assert any("tuning full (--smoke-arg;" in n for n in plan.notes)
    with pytest.raises(sm.SmokeError, match="--tuning half: the recipe"):
        _trainer_plan(tmp_path, extra_args=("--tuning", "half"))
    mtp = _trainer_plan(tmp_path, config={**QWEN, "num_nextn_predict_layers": 1})
    assert any("drops the model's 1 MTP layer(s)" in n for n in mtp.notes)
    assert not any("MTP" in n for n in plan.notes)
    lr = _trainer_plan(tmp_path, extra_args=("--inner-lr=3e-6",))
    assert "--inner-lr=3e-6" in lr.steps[1].argv and "1e-6" not in lr.steps[1].argv


STUB_PYTHON = r"""#!/bin/bash
# the image's interpreter on the prune: records what reached it, writes the cut's config.json
out={record}
{{ printf '%s\0' "$@"; printf 'HF_TOKEN=%s\0' "${{HF_TOKEN-}}"; printf 'HF_ENDPOINT=%s\0' "${{HF_ENDPOINT-}}"; }} > "$out"
mkdir -p "$3" && printf '{{}}' > "$3/config.json"
"""


def test_shell_words_in_the_model_revision_and_hub_env_reach_the_node_verbatim_and_run_nothing(tmp_path):
    """The rendered prune script in a real bash (``docker`` a shim running the container's
    bash here, the image's interpreter a stub recording its argv and environment): a
    ``$()``, backticks or quotes in ``--model``, ``--model-revision``, ``HF_TOKEN`` or
    ``HF_ENDPOINT`` arrive as the same bytes and run nothing."""
    pwn = tmp_path / "pwn"

    def payload(tag):
        return f"x'\"$(touch {pwn}-{tag}-a)`touch {pwn}-{tag}-b`;touch {pwn}-{tag}-c;\"'y"

    model, revision = "org/m" + payload("model"), payload("rev")
    env = {"HF_TOKEN": payload("token"), "HF_ENDPOINT": "https://hub.example/" + payload("endpoint")}
    shim = tmp_path / "bin" / "docker"
    shim.parent.mkdir()
    shim.write_text(DOCKER_SHIM)
    shim.chmod(0o755)
    record = tmp_path / "record"
    stub = tmp_path / "stub-python"
    stub.write_text(STUB_PYTHON.format(record=shlex.quote(str(record))))
    stub.chmod(0o755)
    n = node(0, scratch=str(tmp_path / "scratch"))
    plan = _trainer_plan(tmp_path, node=n, model=model, model_revision=revision, layers=4)
    prune = plan.steps[0].render({sm.REF: PINNED, sm.PYTHON: str(stub)}, env)
    assert env["HF_TOKEN"] not in prune.text()
    done = subprocess.run(["bash", "-c", prune.script], capture_output=True, text=True, timeout=60,
                          env={"PATH": f"{shim.parent}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp_path)},
                          cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("pwn")) == []
    seen = record.read_text().split("\0")[:-1]
    argv, got = seen[:-2], dict(item.split("=", 1) for item in seen[-2:])
    assert argv[1] == f"hf://{model}" and argv[argv.index("--revision") + 1] == revision
    assert got == env
    assert re.search(rf"{sm.REVISION_MARK} [0-9a-f]{{40}}", done.stdout)


def test_a_sampler_reload_that_falls_back_to_a_restart_fails_and_names_the_reload_mode(capsys):
    from yeto.rl.engine.sampler_engine import RELOAD_IN_PLACE, RELOAD_RESTART

    assert node_smoke.IN_PLACE == RELOAD_IN_PLACE
    engine = FakeEngine(in_place=False)
    record = node_smoke.run_smoke(engine, release=None)
    assert (record["ok"], record["step"], record["reload_mode"]) == (False, "reload", RELOAD_RESTART)
    assert f"reload_mode {RELOAD_RESTART}" in record["error"] and engine.stopped
    lines = [json.loads(line.split(" ", 1)[1]) for line in capsys.readouterr().out.splitlines()]
    assert lines[-1]["step"] == "reload" and not lines[-1]["ok"] and lines[-1]["reload_mode"] == RELOAD_RESTART
    assert "generate_after_reload" not in record["seconds"]


def _with(config, **over):
    return {**json.loads(json.dumps(config)), **over}


@pytest.mark.parametrize("config, family, model, why", [
    (QWEN, "qwen3-moe", False, "has no auto_map"),
    (_with(QWEN, auto_map={"AutoModelForCausalLM": "modeling_x.X"}), "qwen3-moe", True, "auto_map names remote code"),
    (_with(QWEN, text_config={"auto_map": {"AutoConfig": "c.C"}}), "qwen3-moe", True, "auto_map names remote code"),
    (QWEN, "generic-moe", True, "does not know this model"),
    (QWEN, None, True, "does not know this model"),
])
def test_the_smoke_trusts_remote_code_as_the_model_needs(config, family, model, why):
    on, notes = sm.remote_code(config, family)  # every RL launch refuses to start without it: a global rule
    assert on is True and why in notes[0] and ("launch passes it anyway" in notes[0]) is (not model)
    assert notes[0].startswith(f"the model: {sm.TRUST} {'on' if model else 'off'}")


def test_the_smoke_arg_decides_the_remote_code_and_the_launch_refuses_it_off(tmp_path):
    assert sm.remote_code(QWEN, "qwen3-moe", [sm.TRUST]) == (True, [
        f"the model: {sm.TRUST} on (--smoke-arg={sm.TRUST})"])
    with pytest.raises(sm.SmokeError, match=r"--smoke-arg=--no-trust-remote-code: the launch refuses"):
        sm.remote_code(_with(QWEN, auto_map={"A": "b.C"}), "generic-moe", [sm.TRUST, sm.NO_TRUST])  # the last wins
    assert sm.remote_code(QWEN, "qwen3-moe", [sm.NO_TRUST, sm.TRUST])[0] is True
    with pytest.raises(sm.SmokeError, match="launch refuses to start without --trust-remote-code"):
        _trainer_plan(tmp_path, extra_args=[sm.NO_TRUST])
    plan = _trainer_plan(tmp_path, config=_with(QWEN, architectures=["SomethingNewForCausalLM"],
                                                model_type="something_new"))
    argv = list(plan.steps[1].argv)
    assert argv.count(sm.TRUST) == 1 and sm.NO_TRUST not in argv
    assert any("does not know this model" in n for n in plan.data["notes"])
    plan = _trainer_plan(tmp_path, extra_args=[sm.TRUST])
    assert list(plan.steps[1].argv).count(sm.TRUST) == 1


def test_the_remote_code_note_reaches_the_evidence(tmp_path):
    nodes = [node(0)]
    assert _adopt(nodes, tmp_path, _trainer_plan(tmp_path), TrainerNodes(nodes, Launches(tmp_path / "store")),
                  "trainer").run().ok
    (rec,) = si.load(tmp_path / "site-images.yaml")
    assert any(n.startswith(f"the model: {sm.TRUST} off") and "launch passes it anyway" in n
               for n in rec.evidence["notes"])


# -- the CLI reads node profiles: an inventory's container (podman), the pool's sudo --------------


def _podman_inventory(tmp_path, *, runtime="docker", n=2):
    entries = [{"name": f"b300-{i}", "host": f"ops@b300-{i}", "device_family": "cuda", "cpu_arch": "x86_64",
                "card": "B300", "cards_per_node": 8, "hbm_gib": 288, "host_memory_gib": 2048, "runtime": runtime,
                "container": "podman", "scratch": "/mnt/nvme/yeto"} for i in range(n)]
    path = tmp_path / "cluster.yaml"
    path.write_text(yaml.safe_dump({"nodes": entries}))
    return path


@pytest.mark.parametrize("runtime", ["docker", "rootfs"])
@pytest.mark.parametrize("sudo", [False, True])
def test_the_cli_probes_and_pulls_a_podman_inventory_with_podman(tmp_path, monkeypatch, runtime, sudo):
    """``container: podman`` in the inventory file reaches every step (``load_profiles``),
    also on a ``runtime: rootfs`` node (an ssh sampler pool starts its containers
    whatever the trainer runtime says); ``container.sudo`` of the pool config runs the
    engine through ``sudo -n``."""
    import warnings

    from tests.test_image_adopt import _graphroot
    from yeto.launch import image_manifest as im
    from yeto.launch.node_inventory import load_profiles

    monkeypatch.setenv(im.CHECK_ENV, "off")  # a digest: pinned without a registry
    inv = _podman_inventory(tmp_path, runtime=runtime)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    pool = tmp_path / "pool.yaml"
    _pool_config(pool, inv, sudo=sudo)
    nodes = list(load_profiles(inv))

    class Raw(FakeNodes):
        def run(self, node, script, *, timeout=300.0):
            self.raw = [*getattr(self, "raw", []), (node.name, script)]
            return super().run(node, script, timeout=timeout)

    ops = Raw(nodes, **{n.name: _graphroot() for n in nodes})
    ops.NOW = __import__("time").time()  # main() reads the head clock
    ops.probe = probe_out(packages={"torch": "2.9.1+cu130", "vllm": "0.11.0"})  # a sampler image
    smoked = []
    monkeypatch.setattr(sm, "run_plan", lambda plan, **kw: smoked.append(plan) or sm.StepResult(
        "smoke", True, "engine started, generated, reloaded, generated", 1.0, {"reload_mode": "in_place"}))
    args = _cli(PINNED, "--model", "org/m", "--role", "sampler", "--inventory", inv, "--sampler-spec", spec,
                "--release", RELEASE, "--pool-config", pool)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "ignored here": the profile keys are read
        assert ia.main(args, ops=ops) == 0
    ce = "sudo -n podman" if sudo else "podman"
    probes = [s for _, s in ops.raw if ia.FACT in s]
    assert probes and all(s.startswith(f"{ce} run --rm ") for s in probes)
    assert sorted(n for n, s in ops.raw if s.startswith(f"{ce} pull -q ")) == ["b300-0", "b300-1"]
    assert not any(s.startswith(("docker pull", "docker run")) for _, s in ops.raw)
    assert all(f"{ce} info --format '{{{{.Store.GraphRoot}}}}'" in s for _, s in ops.raw if "@@yeto-section" in s)
    engine_step = smoked[0].steps[1].render({sm.REF: PINNED, sm.PYTHON: PY}).script
    assert shlex.split(engine_step)[:3] == (["sudo", "-n", "podman"] if sudo else ["podman", "run", "--rm"])
    assert smoked[0].cleanup[0].script.startswith(f"{ce} rm -f ")
    (rec,) = si.load(tmp_path / "home" / ".yeto" / "site-images.yaml")
    assert rec.evidence["pulled"] == ["b300-0", "b300-1"]


def test_the_dry_run_names_each_node_s_engine_and_the_sudo(tmp_path, capsys):
    inv = _podman_inventory(tmp_path, n=1)
    doc = yaml.safe_load(inv.read_text())
    doc["nodes"].append({**doc["nodes"][0], "name": "b300-1", "host": "ops@b300-1", "container": "docker"})
    rootfs = {**doc["nodes"][0], "name": "b300-2", "host": "ops@b300-2", "runtime": "rootfs"}
    rootfs.pop("container")
    doc["nodes"].append(rootfs)  # no container engine: named, not pulled
    inv.write_text(yaml.safe_dump(doc))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    base = (TAGGED, "--model", "org/m", "--role", "sampler", "--inventory", inv, "--sampler-spec", spec,
            "--release", RELEASE, "--dry-run")
    assert ia.main(_cli(*base)) == 0
    out = capsys.readouterr().out
    assert f"2. probe on b300-0: podman run --rm" in out
    assert f"then docker pull {sm.REF} on ['b300-1']; podman pull {sm.REF} on ['b300-0'] in parallel; not pulled " \
        "(no container engine): b300-2" in out
    assert ia.main(_cli(*base, "--container-sudo")) == 0
    out = capsys.readouterr().out
    assert "2. probe on b300-0: sudo -n podman run --rm" in out
    assert f"sudo -n docker pull {sm.REF} on ['b300-1']; sudo -n podman pull {sm.REF} on ['b300-0']" in out


@pytest.mark.parametrize("runtime, container, sudo", [("docker", "podman", False), ("rootfs", "podman", False),
                                                      ("docker", "docker", True)])
def test_a_trainer_smoke_off_the_docker_island_path_is_refused_with_why(tmp_path, capsys, runtime, container, sudo):
    inv = _podman_inventory(tmp_path, runtime=runtime, n=1)
    doc = yaml.safe_load(inv.read_text())
    doc["nodes"][0]["container"] = container
    inv.write_text(yaml.safe_dump(doc))
    args = _cli(TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory", inv,
                "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s", "--dry-run",
                *(["--container-sudo"] if sudo else []))
    assert ia.main(args) == 2
    err = capsys.readouterr().err
    if sudo:
        assert "--container-sudo / a pool config's container.sudo is for sampler pool nodes" in err
    else:
        assert (f"trainer nodes ['b300-0 ({runtime}, container {container})']: an ssh: trainer island starts "
                "docker containers only") in err


def test_every_trainer_node_is_held_to_the_docker_island_not_only_the_smoke_node(tmp_path, capsys):
    inv = _podman_inventory(tmp_path, n=3)
    doc = yaml.safe_load(inv.read_text())
    doc["nodes"][0]["container"] = doc["nodes"][2]["container"] = "docker"  # the smoke node and a spare: docker
    doc["nodes"][2]["roles"] = ["trainer-spare"]
    inv.write_text(yaml.safe_dump(doc))
    args = _cli(TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory", inv,
                "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s", "--dry-run")
    assert ia.main(args) == 2
    assert "trainer nodes ['b300-1 (docker, container podman)']" in capsys.readouterr().err
    doc["nodes"][1]["container"] = "docker"
    inv.write_text(yaml.safe_dump(doc))
    assert ia.main(args) == 0


def _pool_config(path, inventory, **container):
    """A pool config the ssh sampler pool takes (``parse_config``), over ``inventory``."""
    extra = container.pop("provider", {})
    provider = {"kind": "ssh", "inventory": str(inventory), "workdir": "/srv/yeto/run1", "runtime": "container",
                "container": {"engine": "podman", "image": "auto", "mounts": {"/models": "/models"}, **container},
                **extra}
    path.write_text(yaml.safe_dump({"provider": provider}))
    return path


def test_the_pool_config_decides_the_sudo_and_the_flag_must_agree(tmp_path):
    inv = _podman_inventory(tmp_path)
    profiles = list(__import__("yeto.launch.node_inventory", fromlist=["x"]).load_profiles(inv))
    ns = argparse.Namespace
    assert ia.container_sudo(ns(container_sudo=False)) is False and ia.container_sudo(ns(container_sudo=True))
    on = ia.pool_view(str(_pool_config(tmp_path / "on.yaml", inv, sudo=True)), profiles)
    off = ia.pool_view(str(_pool_config(tmp_path / "off.yaml", inv)), profiles)
    assert ia.container_sudo(ns(container_sudo=False), on) is True
    assert ia.container_sudo(ns(container_sudo=True), on) is True
    assert ia.container_sudo(ns(container_sudo=False), off) is False
    with pytest.raises(ValueError, match="--container-sudo contradicts --pool-config .*container.sudo is off"):
        ia.container_sudo(ns(container_sudo=True), off)


@pytest.mark.parametrize("text, message", [
    ("provider: [a, b]\n", "provider is not a mapping"),
    ("- a\n", "not a pool config"),
    ("provider: {container: podman}\n", "provider.container is not a mapping"),
    ("provider: {kind: ssh\n", "cannot be read (ParserError"),
])
def test_a_pool_config_that_is_not_one_is_refused_without_a_traceback(tmp_path, capsys, text, message):
    inv = _podman_inventory(tmp_path)
    pool = tmp_path / "pool.yaml"
    pool.write_text(text)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    args = _cli(TAGGED, "--model", "org/m", "--role", "sampler", "--inventory", inv, "--sampler-spec", spec,
                "--release", RELEASE, "--pool-config", pool, "--dry-run")
    assert ia.main(args) == 2
    err = capsys.readouterr().err
    assert message in err and "Traceback" not in err


def test_a_venv_pool_a_trainer_and_a_contradicting_flag_exit_2(tmp_path, capsys):
    inv = _podman_inventory(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    venv = tmp_path / "venv.yaml"
    venv.write_text(yaml.safe_dump({"provider": {"kind": "ssh", "inventory": str(inv), "workdir": "/srv/yeto/run1",
                                                 "runtime": "venv", "venv": {"python": "/opt/venv/bin/python"}}}))
    base = (TAGGED, "--model", "org/m", "--inventory", inv, "--dry-run")
    assert ia.main(_cli(*base, "--role", "sampler", "--sampler-spec", spec, "--release", RELEASE,
                        "--pool-config", venv)) == 2
    assert "a runtime: venv pool runs its samplers from a venv on the host, not from an image" in \
        capsys.readouterr().err
    pool = _pool_config(tmp_path / "pool.yaml", inv)
    assert ia.main(_cli(*base, "--role", "trainer", "--pool-config", pool)) == 2
    assert "--pool-config is an ssh sampler pool's config: it is for --role sampler" in capsys.readouterr().err
    assert ia.main(_cli(*base, "--role", "sampler", "--sampler-spec", spec, "--release", RELEASE,
                        "--pool-config", pool, "--container-sudo")) == 2
    assert "--container-sudo contradicts --pool-config" in capsys.readouterr().err


def test_the_pool_s_engine_and_nodes_win_over_the_inventory(tmp_path, capsys):
    """An inventory that names no container (docker by default) and a pool config whose
    engine is podman: the pool starts podman containers, so the adoption is podman
    throughout; only the pool's ``nodes:`` take part, and one not in the inventory is an
    error."""
    inv = _podman_inventory(tmp_path, n=3)
    doc = yaml.safe_load(inv.read_text())
    for entry in doc["nodes"]:
        entry.pop("container")
    inv.write_text(yaml.safe_dump(doc))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    base = (TAGGED, "--model", "org/m", "--role", "sampler", "--inventory", inv, "--sampler-spec", spec,
            "--release", RELEASE, "--dry-run")
    assert ia.main(_cli(*base)) == 0  # no pool config: the inventory's docker, as before
    assert "docker pull" in capsys.readouterr().out
    pool = _pool_config(tmp_path / "pool.yaml", inv, provider={"nodes": ["b300-0", "b300-2"]})
    assert ia.main(_cli(*base, "--pool-config", pool)) == 0
    out = capsys.readouterr().out
    assert "on 2 node(s) ['b300-0', 'b300-2']" in out and "b300-1" not in out
    assert "2. probe on b300-0: podman run --rm" in out
    assert f"then podman pull {sm.REF} on ['b300-0', 'b300-2'] in parallel" in out and "docker" not in out
    assert "container.pull is never" not in out
    bad = _pool_config(tmp_path / "bad.yaml", inv, provider={"nodes": ["b300-0", "b300-9"]})
    assert ia.main(_cli(*base, "--pool-config", bad)) == 2
    err = capsys.readouterr().err  # the pool's own refusal, named as the pool config's
    assert err.startswith(f"yeto image adopt: --pool-config {bad}: ")
    assert "nodes ['b300-9'] are not in the inventory" in err


def test_a_pool_that_never_pulls_still_gets_the_image_pulled_by_the_adoption(tmp_path, capsys):
    inv = _podman_inventory(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    pool = _pool_config(tmp_path / "pool.yaml", inv, pull="never")
    assert ia.main(_cli(TAGGED, "--model", "org/m", "--role", "sampler", "--inventory", inv, "--sampler-spec", spec,
                        "--release", RELEASE, "--pool-config", pool, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert f"podman pull {sm.REF} on ['b300-0', 'b300-1'] in parallel; the pool's container.pull is never (it " \
        "starts only images already on its nodes): this pull is what puts the image there" in out


def _launch_value(argv, flag):
    return sm._flag_value(list(argv), flag)


def test_the_smoke_trains_with_the_attention_backend_the_fit_checks(tmp_path):
    auto = _trainer_plan(tmp_path)
    assert sm.ATTENTION not in auto.steps[1].argv  # auto: the recipe decides, as before
    plan = _trainer_plan(tmp_path, attention_backend="unfused")
    for step in plan.steps[1:]:  # train and resume
        assert _launch_value(step.argv, sm.ATTENTION) == "unfused" and list(step.argv).count(sm.ATTENTION) == 1
    same = _trainer_plan(tmp_path, attention_backend="unfused", extra_args=(f"{sm.ATTENTION}=unfused",))
    assert list(same.steps[1].argv).count(f"{sm.ATTENTION}=unfused") == 1 and sm.ATTENTION not in same.steps[1].argv
    with pytest.raises(sm.SmokeError, match="--attention-backend flash but --smoke-arg "
                                            "--rl-training-attention-backend unfused"):
        _trainer_plan(tmp_path, attention_backend="flash", extra_args=(sm.ATTENTION, "unfused"))


@pytest.mark.parametrize("asked, smoke_arg, want", [
    ("auto", None, "auto"), ("unfused", None, "unfused"), ("auto", "flash", "flash"), ("flash", "flash", "flash"),
])
def test_the_attention_backend_comes_from_the_flag_or_the_smoke_arg(asked, smoke_arg, want):
    extra = (f"{sm.ATTENTION}={smoke_arg}",) if smoke_arg else ()
    assert sm.smoke_attention(asked, extra) == want


def test_the_cli_holds_the_fit_to_the_smoke_s_attention_backend(tmp_path, capsys, monkeypatch):
    seen = {}

    class Captured:
        def __init__(self, request, **kw):
            seen["request"] = request
            self.report = ia.AdoptReport(request)

        def run(self):
            raise ia.AdoptError("manifest", "stopped by the test")

    base = (TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory",
            _inventory(tmp_path, card="A10G", hbm_gib=24, cards_per_node=1),
            "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s")
    assert ia.main(_cli(*base, "--attention-backend", "unfused", "--dry-run"), ops=SimpleNamespace(run=None)) == 0
    out = capsys.readouterr().out
    assert "3. fit: " in out and "; trainer attention unfused (--attention-backend)\n" in out
    assert f"{sm.ATTENTION} unfused" in out
    monkeypatch.setattr(ia, "Adopter", Captured)
    assert ia.main(_cli(*base, f"--smoke-arg={sm.ATTENTION}=flash")) == 1
    assert seen["request"].attention_backend == "flash"  # what the fit refuses on the A10G node
    assert ia.flash_trainer_problem(seen["request"].probe_node, seen["request"].attention_backend)
    capsys.readouterr()
    assert ia.main(_cli(*base, "--attention-backend", "flash", f"--smoke-arg={sm.ATTENTION}=unfused",
                        "--dry-run")) == 2
    assert "the fit would check another backend than the smoke trains with" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _cli(*base, "--attention-backend", "flashy")



DSV4 = REGISTRY_CONFIGS / "configs" / "deepseek_v4_flash.json"


class _CaptureAdopter:
    seen: dict = {}

    def __init__(self, request, **kw):
        _CaptureAdopter.seen["request"] = request
        self.report = ia.AdoptReport(request)

    def run(self):
        raise ia.AdoptError("manifest", "stopped by the test")


@pytest.mark.parametrize("card, refused", [("A100-80GB", True), ("L40S", True), ("H100", False), ("B300", False)])
def test_a_recipe_that_trains_with_flash_is_held_to_the_flash_floor_under_auto(tmp_path, capsys, monkeypatch, card,
                                                                                refused):
    """deepseek-v4-flash trains with flash whatever --attention-backend auto says: the fit
    checks the backend the smoke's launch resolves, so an A100 / L40S is refused before
    any cut or training, an H100 / B300 passes."""
    from tests.test_image_adopt import A10G_FACTS

    inv = _inventory(tmp_path, card=card, hbm_gib=80 if card != "B300" else 288)
    base = (TAGGED, "--model", "deepseek-ai/DeepSeek-V4-Flash", "--role", "trainer", "--inventory", inv,
            "--model-config", DSV4, "--smoke-store", "s3://b/s")
    assert ia.main(_cli(*base, "--dry-run"), ops=SimpleNamespace(run=None)) == 0
    out = capsys.readouterr().out
    assert "--rl-model-recipe deepseek-v4-flash" in out and sm.ATTENTION not in out  # the launch is unchanged
    assert "; trainer attention flash (the deepseek-v4-flash recipe), held to sm90+ cards\n" in out
    monkeypatch.setattr(ia, "Adopter", _CaptureAdopter)
    assert ia.main(_cli(*base)) == 1
    req = _CaptureAdopter.seen["request"]
    assert (req.attention_backend, req.attention_source, req.flash_only) == ("flash", "the deepseek-v4-flash recipe",
                                                                             True)
    problems, _, _ = ia.fit_problems(req, PINNED, ia.parse_probe(A10G_FACTS), "miles")
    flash = [p for p in problems if "flash attention" in p]
    if refused:
        assert flash == [f"node b300-0: the trainer's flash attention (the deepseek-v4-flash recipe) needs sm90+ "
                         f"cards; on {card} ({ia.node_card_arch(req.probe_node)}) its backward pass fails "
                         "(\"Unsupported compute capability\"): the recipe trains with flash only (its kernels have "
                         "no unfused or fused path): adopt the image on sm90+ cards"]
    else:
        assert flash == []


def test_a_flash_only_recipe_refuses_another_backend_and_the_generic_recipe_is_not_held(tmp_path, capsys, monkeypatch):
    inv = _inventory(tmp_path, card="A100-80GB", hbm_gib=80)
    dsv4 = (TAGGED, "--model", "deepseek-ai/DeepSeek-V4-Flash", "--role", "trainer", "--inventory", inv,
            "--model-config", DSV4, "--smoke-store", "s3://b/s", "--dry-run")
    assert ia.main(_cli(*dsv4, "--attention-backend", "unfused")) == 2
    assert "--attention-backend unfused: the smoke's recipe trains with flash attention only" in capsys.readouterr().err
    assert ia.main(_cli(*dsv4, f"--smoke-arg={sm.ATTENTION}=fused")) == 2
    assert f"--smoke-arg {sm.ATTENTION} fused: the smoke's recipe" in capsys.readouterr().err
    monkeypatch.setattr(ia, "Adopter", _CaptureAdopter)
    qwen = (TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory",
            _inventory(tmp_path, card="A10G", hbm_gib=24, cards_per_node=1),
            "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s")
    assert ia.main(_cli(*qwen)) == 1
    req = _CaptureAdopter.seen["request"]
    # auto on an A10G: the generic recipe's fused attention has no backend there, the smoke trains unfused
    assert (req.attention_backend, req.flash_only) == ("unfused", False)
    assert req.attention_source == "auto: A10G (sm86) is below sm90, where the generic recipe's fused attention " \
        "is not verified"
    assert "NOTE: trainer attention unfused (auto: A10G (sm86)" in capsys.readouterr().err
    assert ia.flash_trainer_problem(req.probe_node, req.attention_backend) is None
    assert ia.main(_cli(*qwen, f"--smoke-arg={sm.ATTENTION}=flash")) == 1
    req = _CaptureAdopter.seen["request"]
    assert (req.attention_backend, req.attention_source) == ("flash", f"--smoke-arg {sm.ATTENTION}")
    assert "pass --attention-backend unfused" in ia.flash_trainer_problem(req.probe_node, "flash")


def test_an_unparsable_smoke_launch_keeps_the_asked_backend(tmp_path):
    plan = _trainer_plan(tmp_path, attention_backend="unfused")
    argv = ("py", "-m", "yeto.cli", "launch", "--no-such")
    broken = SimpleNamespace(steps=[SimpleNamespace(name="train", argv=argv)])
    assert ia.smoke_training_attention(broken, "unfused", from_flag=True) == ("unfused", "--attention-backend", False)
    assert ia.smoke_training_attention(broken, "auto", from_flag=False) == ("auto", "the smoke's launch", False)
    assert ia.smoke_training_attention(plan, "unfused", from_flag=True) == ("unfused", "--attention-backend", False)


def test_a_flash_next_model_under_the_generic_recipe_name_is_still_flash_only(tmp_path):
    """The engine picks the Qwen3.8-Flash-Next recipe by fingerprint (the model id), not
    by --rl-model-recipe, and refuses any backend but flash: the adoption holds it so too."""
    plan = _trainer_plan(tmp_path)
    argv = list(next(s for s in plan.steps if s.name == "train").argv)
    argv[argv.index("--model") + 1] = "Qwen/Qwen3.8-Flash-Next"
    flash_next = SimpleNamespace(steps=[SimpleNamespace(name="train", argv=tuple(argv))])
    assert ia.smoke_training_attention(flash_next, "auto", from_flag=False)[2] is True
    assert ia.smoke_training_attention(plan, "auto", from_flag=False)[2] is False


def _pool_with_inventory(tmp_path, inventory, name="pool.yaml", **provider):
    return _pool_config(tmp_path / name, inventory, provider=provider)


def test_the_pool_s_inventory_and_catalog_win_and_the_command_line_must_agree(tmp_path, capsys):
    inv = _podman_inventory(tmp_path)
    doc = yaml.safe_load(inv.read_text())
    doc["site_images"] = "pool-site-images.yaml"
    inv.write_text(yaml.safe_dump(doc))
    pool_catalog = tmp_path / "pool-site-images.yaml"
    other = tmp_path / "other"
    other.mkdir()
    copy = other / "cluster.yaml"
    copy.write_text(inv.read_text())  # the same nodes, another file
    link = tmp_path / "link.yaml"
    link.symlink_to(inv)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    pool = _pool_config(tmp_path / "pool.yaml", inv)
    base = (TAGGED, "--model", "org/m", "--role", "sampler", "--sampler-spec", spec, "--release", RELEASE,
            "--pool-config", pool, "--dry-run")
    # no --inventory: the pool's; the catalog is its inventory's site_images:
    assert ia.main(_cli(*base)) == 0
    out = capsys.readouterr().out
    assert f"then: a verified-smoke record in {pool_catalog}" in out and "['b300-0', 'b300-1']" in out
    # the same file under another name (a symlink) agrees
    assert ia.main(_cli(*base, "--inventory", link, "--catalog", pool_catalog)) == 0
    capsys.readouterr()
    # another inventory file
    assert ia.main(_cli(*base, "--inventory", copy)) == 2
    err = capsys.readouterr().err
    assert f"--inventory {copy} is not the inventory of --pool-config {pool} (provider.inventory {inv})" in err
    assert "Traceback" not in err
    # another catalog
    elsewhere = tmp_path / "elsewhere.yaml"
    assert ia.main(_cli(*base, "--catalog", elsewhere)) == 2
    err = capsys.readouterr().err
    assert f"--catalog {elsewhere} is not the site image catalog of --pool-config {pool} ({pool_catalog}," in err
    # neither an inventory nor a pool that names one
    assert ia.main(_cli(TAGGED, "--model", "org/m", "--role", "sampler", "--sampler-spec", spec, "--release",
                        RELEASE, "--dry-run")) == 2
    assert "--inventory is required (or a --pool-config whose provider.inventory names one)" in capsys.readouterr().err


def test_a_pool_without_an_inventory_of_its_own_is_refused_as_the_pool_refuses_it(tmp_path, capsys):
    inv = _podman_inventory(tmp_path)
    pool = _pool_config(tmp_path / "pool.yaml", inv)
    doc = yaml.safe_load(pool.read_text())
    doc["provider"].pop("inventory")
    pool.write_text(yaml.safe_dump(doc))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    args = (TAGGED, "--model", "org/m", "--role", "sampler", "--sampler-spec", spec, "--release", RELEASE,
            "--pool-config", pool, "--inventory", inv, "--dry-run")
    assert ia.main(_cli(*args)) == 2
    err = capsys.readouterr().err
    assert f"yeto image adopt: --pool-config {pool}: provider.inventory is required" in err and "Traceback" not in err
    assert ia.pool_inventory(str(pool)) is None


@pytest.mark.parametrize("text, message", [
    ("[1, 2]", "not a sampler spec (a JSON object), got list"),
    ('"x"', "not a sampler spec (a JSON object), got str"),
    ("null", "not a sampler spec (a JSON object), got NoneType"),
    ('{"engine": 5}', "engine is not an object (got int)"),
    ('{"engine": {"server": [1]}}', "engine.server is not an object (got list)"),
    ('{"engine": {"adapter": "vllm-server"}, "rollout_fields": "x"}', "rollout_fields is not an object (got str)"),
])
def test_a_sampler_spec_that_is_not_one_exits_2_without_a_traceback(tmp_path, capsys, text, message):
    spec = tmp_path / "spec.json"
    spec.write_text(text)
    args = _cli(TAGGED, "--model", "org/m", "--role", "sampler", "--inventory", _inventory(tmp_path),
                "--sampler-spec", spec, "--release", RELEASE, "--dry-run")
    assert ia.main(args) == 2
    err = capsys.readouterr().err
    assert f"yeto image adopt: --sampler-spec {spec}: {message}" in err and "Traceback" not in err


@pytest.mark.parametrize("asked, extra, message", [
    ("flashy", (), "--attention-backend 'flashy' is not an attention backend"),
    ("auto", (f"{sm.ATTENTION}=sdpa",), f"--smoke-arg {sm.ATTENTION} 'sdpa' is not an attention backend"),
    ("auto", ("--rl-training-attention=flash",), "--smoke-arg --rl-training-attention: an abbreviation of "
                                                  f"{sm.ATTENTION}; yeto launch takes long options by their full name "
                                                  f"only: write {sm.ATTENTION}"),
    ("auto", ("--rl-training-attention-b", "flash"), "--smoke-arg --rl-training-attention-b: an abbreviation"),
])
def test_the_smoke_s_attention_backend_is_a_known_value_by_its_full_flag(asked, extra, message):
    with pytest.raises(sm.SmokeError, match=re.escape(message)):
        sm.smoke_attention(asked, extra)


def test_an_abbreviated_attention_flag_exits_2_and_other_flags_pass(tmp_path, capsys):
    base = (TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory", _inventory(tmp_path),
            "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s", "--dry-run")
    assert ia.main(_cli(*base, "--smoke-arg=--rl-training-attention=unfused")) == 2
    assert "an abbreviation of --rl-training-attention-backend" in capsys.readouterr().err
    # not abbreviations of the flag: other options start with them too (argparse called them ambiguous)
    assert sm.smoke_attention("auto", ("--tuning=full", "--rl", "--", "--rl-train", "--rl-tr")) == "auto"
    assert sm._abbreviates("--rl-traini", sm.ATTENTION) and not sm._abbreviates(sm.ATTENTION, sm.ATTENTION)
    assert sm.smoke_attention("auto", (f"{sm.ATTENTION}=unfused",)) == "unfused"


def test_a_sampler_without_a_pool_config_notes_where_its_engine_comes_from(tmp_path, capsys):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    base = (TAGGED, "--model", "org/m", "--role", "sampler", "--sampler-spec", spec, "--release", RELEASE,
            "--dry-run")
    note = "yeto image adopt: NOTE: engine from inventory ({}); pass --pool-config to adopt with the pool's " \
        "container engine"
    assert ia.main(_cli(*base, "--inventory", _inventory(tmp_path))) == 0
    assert note.format("docker") in capsys.readouterr().err
    inv = _podman_inventory(tmp_path)
    assert ia.main(_cli(*base, "--inventory", inv)) == 0
    assert note.format("podman") in capsys.readouterr().err
    assert ia.main(_cli(*base, "--inventory", inv, "--pool-config", _pool_config(tmp_path / "pool.yaml", inv))) == 0
    assert "NOTE: engine from inventory" not in capsys.readouterr().err
    assert ia.main(_cli(TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory",
                        _inventory(tmp_path), "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json",
                        "--smoke-store", "s3://b/s", "--dry-run"), ops=SimpleNamespace(run=None)) == 0
    assert "NOTE: engine from inventory" not in capsys.readouterr().err


# --- the sampler smoke in the pool's own container (--pool-config) ---------------------------


def _npu_pool(tmp_path, **container):
    from tests.test_ssh_sampler_pool import npu_node, provider_section
    from yeto.launch import ssh_sampler_pool as sp

    node = npu_node()
    section = provider_section(container={"engine": "podman", "image": "img", "security_opt": ["seccomp=unconfined"],
                                          "shm_size": "32g", "args": ["--ulimit", "memlock=-1"], **container},
                               env={"YETO_POOL_KNOB": "s3cr3t-value"})
    conf = sp.parse_config({"provider": section}, inventory=[node])
    return conf, sp.pool_profile(conf.nodes[0], conf)


def _release_on_host(argv, release):
    """The host file the smoke container reads for ``release`` (an in-container path)
    through the argv's ``-v HOST:INSIDE`` mounts, else None."""
    best = None
    for i, a in enumerate(argv[:-1]):
        if a == "-v":
            host, inside = argv[i + 1].split(":")[:2]
            if (release == inside or release.startswith(inside.rstrip("/") + "/")) and (
                    best is None or len(inside) > len(best[1])):
                best = (host, inside)
    return None if best is None else Path(best[0] + release[len(best[1]):])


def test_the_pool_s_container_runs_the_sampler_smoke_and_reads_a_release_under_its_mount(tmp_path):
    models = tmp_path / "pool-models"
    (models / "r1").mkdir(parents=True)
    (models / "r1" / "config.json").write_text("{}")
    conf, node = _npu_pool(tmp_path, mounts={str(models): "/mnt/pool-models"}, python="/usr/local/py311/bin/python3")
    plan = sm.sampler_plan(node, spec=FAKE_SPEC, run_id="adopt-s", release="/mnt/pool-models/r1",
                           code=("c" * 12, b"tar"), pool=conf)
    upload, engine = plan.steps
    argv = list(engine.node_argv)
    assert argv[:4] == ["podman", "run", "--rm", "--name"] and "-d" not in argv  # foreground, removed after
    assert argv[argv.index("--shm-size") + 1] == "32g" and "--security-opt" in argv
    assert argv[argv.index("--security-opt") + 1] == "seccomp=unconfined"  # the Ascend podman need
    assert "--device" in argv and "/dev/davinci0" in argv and "/dev/davinci1" not in argv  # devices [0] only
    assert "/usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro" in argv  # the driver mounts the pool passes
    assert f"{models}:/mnt/pool-models" in argv and "/srv/yeto/run0:/srv/yeto/run0" in argv
    assert "/srv/yeto/shared:/srv/yeto/shared" in argv  # the inventory's mounts, as the pool mounts them
    assert argv[argv.index("--ulimit") + 1] == "memlock=-1"  # container.args
    assert "ASCEND_RT_VISIBLE_DEVICES=0" in argv and "YETO_POOL_KNOB=s3cr3t-value" in argv
    assert argv[-3] == sm.REF and argv[-4] == "bash"
    spec_in = "/srv/yeto/run0/image-adopt/adopt-s/spec.json"
    assert argv[-1].endswith(f"exec /usr/local/py311/bin/python3 -m yeto.node.smoke --spec {spec_in} "
                             "--release /mnt/pool-models/r1")  # the pool's container.python
    assert argv[-1].startswith("export PYTHONPATH=/srv/yeto/run0/image-adopt/yeto/cccccccccccc")
    assert "/srv/yeto/run0/image-adopt/yeto/cccccccccccc" in upload.script and spec_in in upload.script
    # the release the container reads is the file on the node under the pool's model mount
    assert (_release_on_host(argv, "/mnt/pool-models/r1") / "config.json").read_text() == "{}"
    assert "s3cr3t-value" not in engine.text() and "YETO_POOL_KNOB=<set>" in engine.text()
    (container_rm, artifacts) = plan.cleanup
    assert container_rm.script.startswith("podman rm -f yeto-adopt-adopt-s")
    assert artifacts.script == "rm -rf /srv/yeto/run0/image-adopt/adopt-s"


def test_a_release_outside_the_pool_s_mounts_is_refused_and_sudo_follows_the_pool(tmp_path):
    conf, node = _npu_pool(tmp_path, mounts={"/data/models": "/mnt/pool-models"}, sudo=True)
    with pytest.raises(sm.SmokeError, match=r"the reload loads /models/r1, which is under none of the pool's "
                                            r"container mounts"):
        sm.sampler_plan(node, spec=FAKE_SPEC, run_id="r", release="/models/r1", code=("c" * 12, b""), pool=conf)
    with pytest.raises(sm.SmokeError, match="the reload loads /mnt/pool-models2/r1, which is under none"):
        sm.sampler_plan(node, spec=FAKE_SPEC, run_id="r", release="/mnt/pool-models2/r1", code=("c" * 12, b""),
                        pool=conf)  # a sibling directory is not under the mount
    plan = sm.sampler_plan(node, spec=FAKE_SPEC, run_id="r", release="/mnt/pool-models/r1", code=("c" * 12, b""),
                           pool=conf)
    assert list(plan.steps[1].node_argv)[:5] == ["sudo", "-n", "podman", "run", "--rm"]
    assert plan.cleanup[0].script.startswith("sudo -n podman rm -f yeto-adopt-r")
    based = {**FAKE_SPEC, "engine": {**FAKE_SPEC["engine"], "server": {"base_dir": "/srv/yeto/run0/base"}}}
    plan = sm.sampler_plan(node, spec=based, run_id="r", code=("c" * 12, b""), pool=conf)  # under the workdir
    assert "--release" not in plan.steps[1].node_argv[-1]


def test_without_a_pool_config_the_sampler_smoke_starts_as_the_node_runtime_does(tmp_path):
    from yeto.node import launch as node_launch
    from yeto.node.profile import CONTAINER_WORK

    target = node(0)
    plan = sm.sampler_plan(target, spec=FAKE_SPEC, run_id="adopt-s", release="/models/r1", code=("c" * 12, b""))
    spec_in = f"{CONTAINER_WORK}/image-adopt/adopt-s/spec.json"
    profile = sm.profile_of(target)
    want = node_launch.container_argv(
        profile, name="yeto-adopt-adopt-s", image=sm.REF, python=sm.PYTHON_SH, spec_path=spec_in, sudo=False,
        env={"PYTHONPATH": f"{CONTAINER_WORK}/image-adopt/yeto/{'c' * 12}", "PYTHONUNBUFFERED": "1",
             **profile.family_env()},
        module="yeto.node.smoke", module_args=["--spec", spec_in, "--release", "/models/r1"])
    assert list(plan.steps[1].node_argv) == list(want) and plan.steps[1].show == ""


def test_the_cli_runs_the_sampler_smoke_in_the_pool_s_container(tmp_path, capsys):
    inv = _podman_inventory(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    pool = _pool_config(tmp_path / "pool.yaml", inv, mounts={"/data/models": "/mnt/pool-models"},
                        security_opt=["label=disable"])
    base = (TAGGED, "--model", "org/m", "--role", "sampler", "--sampler-spec", spec, "--pool-config", pool,
            "--dry-run")
    assert ia.main(_cli(*base, "--release", "/mnt/pool-models/r1")) == 0
    out = capsys.readouterr().out
    assert "podman run --rm --name yeto-adopt-" in out and "--security-opt label=disable" in out
    assert "-v /data/models:/mnt/pool-models" in out and "--release /mnt/pool-models/r1" in out
    assert ia.main(_cli(*base, "--release", "/models/r1")) == 2
    assert "the reload loads /models/r1, which is under none of the pool's container mounts" in \
        capsys.readouterr().err


def test_a_failed_step_is_printed_with_one_prefix(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ia, "Adopter", _CaptureAdopter)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(FAKE_SPEC))
    assert ia.main(_cli(TAGGED, "--model", "org/m", "--role", "sampler", "--inventory", _inventory(tmp_path),
                        "--sampler-spec", spec, "--release", RELEASE)) == 1
    err = [line for line in capsys.readouterr().err.splitlines() if "failed" in line]
    assert len(err) == 1 and err[0].startswith("yeto image adopt: step manifest failed: stopped by the test; the "
                                               "site image catalog ")
    assert err[0].count("image adopt:") == 1
    assert str(ia.AdoptError("fit", "why")) == "step fit failed: why"


# -- the trainer smoke's batch: the replay trains at least one step (rehearsal C4) ----


def _launch_args(argv):
    """The smoke's ``yeto launch`` argv through the real parser (its defaults included)."""
    from yeto import cli

    return cli.build_parser().parse_args(list(argv)[3:])


def _replay(plan, step):
    argv = list(next(s for s in plan.steps if s.name == step).render(
        {sm.REF: PINNED, sm.PYTHON: PY, sm.REVISION: REV}, {}).argv)
    synth = json.loads(next(a for a in argv if a.startswith(sm.SYNTH_ENV + "=")).split("=", 1)[1])
    return _launch_args(argv), synth


@pytest.mark.parametrize("cards,extra,dp", [(8, (), 8), (1, (), 1), (8, ("--tensor-parallel", "2"), 4),
                                            (4, ("--rollout-batch-size", "3", "--n-samples-per-prompt", "4"), 4),
                                            (8, ("--rl-optimizer-steps=2",), 8)])
@pytest.mark.parametrize("step", ["train", "resume"])
def test_the_trainer_smoke_replay_trains_at_least_one_step(tmp_path, cards, extra, dp, step):
    """Miles trains ``len(samples) // global_batch_size`` steps of a replayed rollout:
    the launch's defaults (32 x 4 = 128) on 2 synthetic samples trained none
    (``UnboundLocalError: train_step_outcome``)."""
    plan = _trainer_plan(tmp_path, node=node(0, cards_per_node=cards), extra_args=list(extra))
    args, synth = _replay(plan, step)
    steps = int(getattr(args, "rl_optimizer_steps", 1) or 1)
    rollout = args.rollout_batch_size * args.n_samples_per_prompt
    global_batch = rollout // steps
    micro = 1  # the Miles config's --micro-batch-size (no --use-dynamic-batch-size in the smoke)
    assert rollout % steps == 0
    assert synth["samples"] == rollout  # the rollout holds exactly the batch the trainer asks for
    assert 1 <= global_batch <= synth["samples"]
    assert synth["samples"] // global_batch == steps >= 1
    assert global_batch % (micro * dp) == 0
    assert len(synth["lengths"]) >= 2  # round 1 replays rollout 0, the resumed round 2 rollout 1
    assert plan.data["batch"] == {"samples": rollout, "global_batch": global_batch, "steps": steps, "dp": dp}
    assert any(f"global batch {global_batch}" in n for n in plan.notes)


def test_the_smoke_batch_shrinks_to_the_data_parallel_ranks():
    assert sm.smoke_batch([], 1) == {"add": ["--rollout-batch-size", "1", "--n-samples-per-prompt", "2"],
                                     "samples": 2, "global_batch": 2, "steps": 1, "dp": 1, "group": 2}
    assert sm.smoke_batch([], 8)["add"] == ["--rollout-batch-size", "8", "--n-samples-per-prompt", "2"]
    given = sm.smoke_batch(["--rollout-batch-size=2", "--n-samples-per-prompt", "8"], 4)
    assert given["add"] == [] and given["samples"] == 16 and given["global_batch"] == 16 and given["group"] == 8
    assert sm.smoke_batch(["--n-samples-per-prompt", "4"], 2)["add"] == ["--rollout-batch-size", "2"]
    assert sm.smoke_dp(["--tensor-parallel", "2", "--context-parallel=2"], 8) == 2
    assert sm.smoke_dp(["--tensor-parallel", "16"], 8) == 1


@pytest.mark.parametrize("flags,dp,why", [
    (["--rollout-batch-size", "3", "--n-samples-per-prompt", "2"], 4, "data-parallel"),
    (["--rollout-batch-size", "1", "--n-samples-per-prompt", "2", "--rl-optimizer-steps", "4"], 1, "optimizer"),
    (["--rollout-batch-size", "0"], 1, "positive"),
    (["--n-samples-per-prompt", "x"], 1, "integer"),
])
def test_a_smoke_batch_the_ranks_do_not_divide_is_refused(flags, dp, why):
    with pytest.raises(sm.SmokeError, match=why):
        sm.smoke_batch(flags, dp)


@pytest.mark.parametrize("cards", [1, 4])
def test_a_small_node_smoke_launch_passes_the_real_launch_checks_in_a_dry_run(tmp_path, capsys, monkeypatch, cards):
    """The batch the smoke picks for a 1- and a 4-card node is one the launch's own
    checks (rl_args: rollout batch x group divisible by DP) take."""
    from yeto import cli

    monkeypatch.setattr(cli, "DEFAULT_INNER_LR", cli._DefaultLR(3e-4))
    monkeypatch.delenv(model_check.MODE_ENV, raising=False)

    def no_hub(*_args, **_kw):
        raise FileNotFoundError("404")

    monkeypatch.setattr(model_check, "hub_files", no_hub)
    monkeypatch.setenv("YETO_RL_STORE_S3_ACCESS_KEY_ID", "test-key-id")
    monkeypatch.setenv("YETO_RL_STORE_S3_SECRET_ACCESS_KEY", "test-secret")
    plan = _trainer_plan(tmp_path, node=node(0, cards_per_node=cards))
    for path, text in plan.files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text)
    argv = list(plan.steps[1].render({sm.REF: PINNED, sm.PYTHON: PY, sm.REVISION: REV}, {}).argv)
    try:
        rc = cli.main([*argv[3:], "--dry-run"])
    except SystemExit as exit_:
        rc = exit_.code
    assert rc == 0, capsys.readouterr().err[-2000:]


# -- a stopped adopt cleans up what the smoke started (phase C rehearsal) ---------------


class FullNodes(TrainerNodes):
    """:class:`TrainerNodes` that keeps the cleanup scripts verbatim."""

    def run(self, node, script, *, timeout=300.0):
        if script.startswith(("docker ps -aq", "rm -rf", "du -sh")):
            self.full = getattr(self, "full", []) + [script]
        return super().run(node, script, timeout=timeout)


class SignalledLaunches(Launches):
    """The train step is stopped by ``signum`` (the operator's SIGTERM / a closed terminal);
    ``again``: the cleanup's ``yeto down`` gets a second one."""

    def __init__(self, store, signum, *, again=False):
        super().__init__(store)
        self.signum, self.again = signum, again

    def __call__(self, argv, **kw):
        if "down" in argv:
            if self.again:
                os.kill(os.getpid(), self.signum)
            return super().__call__(argv, **kw)
        os.kill(os.getpid(), self.signum)
        raise AssertionError("the signal did not stop the step")


@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_a_stop_signal_mid_smoke_runs_the_whole_cleanup(tmp_path, name):
    import signal

    signum = getattr(signal, name)
    before = signal.getsignal(signum)
    nodes = [node(0)]
    launches = SignalledLaunches(tmp_path / "store", signum)
    ops = FullNodes(nodes, launches)
    logs = []
    with pytest.raises(ia.Interrupted) as stop:
        with ia.stopped_by_signal(logs.append):
            _adopt(nodes, tmp_path, _trainer_plan(tmp_path), ops, "trainer").run()
    assert stop.value.signum == signum
    assert signal.getsignal(signum) == before  # the handler is put back
    assert launches.downs and ops.kinds()[-2:] == ["cleanup-docker", "cleanup-rm"]
    assert not (tmp_path / "work").exists() and not (tmp_path / "site-images.yaml").exists()
    assert f"[image adopt] {name}: stopping; removing what the smoke started first" in logs


def test_a_second_signal_during_the_cleanup_does_not_cut_it_short(tmp_path):
    import signal

    nodes = [node(0)]
    launches = SignalledLaunches(tmp_path / "store", signal.SIGTERM, again=True)
    ops = FullNodes(nodes, launches)
    logs = []
    with pytest.raises(ia.Interrupted):
        with ia.stopped_by_signal(logs.append):
            _adopt(nodes, tmp_path, _trainer_plan(tmp_path), ops, "trainer").run()
    assert ops.kinds()[-2:] == ["cleanup-docker", "cleanup-rm"] and not (tmp_path / "work").exists()
    assert any(m.startswith("[image adopt] SIGTERM again: still cleaning up") for m in logs)


def test_the_cli_exits_128_plus_the_signal_and_leaves_the_catalog(tmp_path, monkeypatch, capsys):
    import signal

    class Stopped:
        def __init__(self, request, **kw):
            self.report = ia.AdoptReport(request)
            self.log = lambda m: None

        def run(self):
            os.kill(os.getpid(), signal.SIGTERM)
            raise AssertionError("not stopped")

    monkeypatch.setattr(ia, "Adopter", Stopped)
    before = signal.getsignal(signal.SIGTERM)
    args = _cli(TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory", _inventory(tmp_path),
                "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s")
    assert ia.main(args) == 128 + signal.SIGTERM
    assert "yeto image adopt: stopped by SIGTERM; the site image catalog" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGTERM) == before
    assert not list(tmp_path.rglob("site-images.yaml"))


def test_the_prune_container_is_one_the_cleanup_removes(tmp_path):
    plan = _trainer_plan(tmp_path)
    prune = plan.steps[0].render({sm.REF: PINNED, sm.PYTHON: PY}, {})
    argv = shlex.split(prune.script.split("YETO_PRUNE_EOF\n", 2)[-1])
    name = argv[argv.index("--name") + 1]
    assert name == "yeto-adopt-t-prune"
    (containers,) = [s for s in plan.cleanup if s.name == "containers"]
    pattern = re.search(r"--filter name=(\S+)", containers.script).group(1)
    assert re.search(shlex.split(pattern)[0], name)


def test_the_cleanup_removes_the_launch_s_node_dirs_too(tmp_path):
    plan = _trainer_plan(tmp_path)
    (gone,) = [s.script for s in plan.cleanup if s.name == "artifacts"]
    dirs = "/mnt/nvme/yeto/image-adopt/hub/hub/models--yeto-local--Qwen3-30B-A3B-16layer"
    marker = "/mnt/nvme/yeto/image-adopt/hub/yeto-complete/yeto-local--Qwen3-30B-A3B-16layer@*.json"
    for want in (dirs, marker, "/mnt/nvme/yeto/adopt-t", '"$HOME"/.yeto/trainer-islands/adopt-t'):
        assert want in gone
    head, sudo = gone.split(" 2>/dev/null || ")
    assert head.startswith("rm -rf ") and sudo == "sudo -n " + head  # root-owned files of a docker trainer
    kept = _trainer_plan(tmp_path, keep=True)
    (du,) = [s.script for s in kept.cleanup if s.name == "keep"]
    assert "/mnt/nvme/yeto/adopt-t" in du and '"$HOME"/.yeto/trainer-islands/adopt-t' in du


def test_auto_attention_stays_the_recipe_s_on_sm90_cards_and_an_explicit_fused_is_kept(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ia, "Adopter", _CaptureAdopter)
    h100 = (TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory",
            _inventory(tmp_path, card="H100", hbm_gib=80, cards_per_node=8),
            "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s")
    assert ia.main(_cli(*h100)) == 1
    assert _CaptureAdopter.seen["request"].attention_backend == "fused"
    assert "NOTE: trainer attention unfused" not in capsys.readouterr().err
    a10g = (TAGGED, "--model", "Qwen/Qwen3-30B-A3B", "--role", "trainer", "--inventory",
            _inventory(tmp_path, card="A10G", hbm_gib=24, cards_per_node=1),
            "--model-config", REGISTRY_CONFIGS / "qwen3_30b_a3b.json", "--smoke-store", "s3://b/s")
    assert ia.main(_cli(*a10g, "--attention-backend", "fused")) == 1  # asked: kept (the fit refuses it)
    req = _CaptureAdopter.seen["request"]
    assert (req.attention_backend, req.attention_source) == ("fused", "--attention-backend")
    assert ia.fused_trainer_problem(req.probe_node, req.attention_backend)[1] is True
    assert ia.main(_cli(*a10g, "--dry-run"), ops=SimpleNamespace(run=None)) == 0
    assert f"{sm.ATTENTION} unfused" in capsys.readouterr().out  # the smoke's launch trains unfused


def test_the_smoke_estimates_its_host_memory_and_refuses_a_host_it_would_oom(tmp_path):
    """Calibrated on the rehearsal (phase D): full-parameter Qwen2.5-0.5B 16 layers on a
    16 GiB g5.xlarge was OOM-killed, the LoRA cut trained."""
    need, why, refused = sm.smoke_host_memory(6.4, node(0, card="A10G", hbm_gib=24.0, cards_per_node=1,
                                                         host_memory_gib=16.0))
    assert (need, refused) == (14.4, True) and "OOM-kill" in why and "--tuning=lora" in why
    need, why, refused = sm.smoke_host_memory(0.7, node(0, card="A10G", hbm_gib=24.0, cards_per_node=1,
                                                         host_memory_gib=16.0))
    assert (need, why, refused) == (8.7, None, False)
    need, why, refused = sm.smoke_host_memory(1.8, node(0, card="A10G", hbm_gib=24.0, cards_per_node=1,
                                                         host_memory_gib=14.0))
    assert (need, refused) == (9.8, False) and why.startswith("WARN: ") and "little headroom" in why
    assert sm.smoke_host_memory(6.4, node(0, cards_per_node=8, host_memory_gib=0.0))[1:] == (None, False)
    assert sm.smoke_host_memory(10.0, node(0, cards_per_node=8, host_memory_gib=2048.0))[0] == 88.0
    small = node(0, card="A10G", hbm_gib=24.0, cards_per_node=1, host_memory_gib=16.0)
    with pytest.raises(sm.SmokeError, match="would OOM-kill the trainer"):
        _trainer_plan(tmp_path, node=small, model="Qwen/Qwen2.5-0.5B-Instruct", config=QWEN25_05B,
                      extra_args=("--tuning=full",))
    plan = _trainer_plan(tmp_path, node=small, model="Qwen/Qwen2.5-0.5B-Instruct", config=QWEN25_05B)
    assert plan.data["host_gib"] < 11.2


def test_the_smoke_refuses_host_memory_inside_the_oom_margin():
    """Calibrated on the rehearsal (phase G): LoRA 8-layer DeepSeek-R1-Distill-Llama-8B
    (5.2 GiB per card, estimated 13.2 of 14.0 usable GiB) was OOM-killed on a 16 GiB
    g5.xlarge, the 4-layer cut (3.6 GiB per card, 11.6 GiB) trained."""
    g5 = node(0, card="A10G", hbm_gib=24.0, cards_per_node=1, host_memory_gib=16.0)
    need, why, refused = sm.smoke_host_memory(5.2, g5)
    assert (need, refused) == (13.2, True) and "OOM-kill" in why and "refused above 12.6 GiB" in why
    need, why, refused = sm.smoke_host_memory(3.6, g5)
    assert (need, refused) == (11.6, False) and why.startswith("WARN: ")
    assert sm.smoke_host_memory(4.6, g5)[2] is False  # 12.6: on the line, still a warning
    assert sm.smoke_host_memory(4.7, g5)[2] is True


def test_the_smoke_launch_is_not_relaunched_after_a_failure(tmp_path):
    """A failed smoke launch is final: yeto launch's --no-island-relaunch (recover timeout 0)."""
    from yeto.launch.modal_islands import effective_recover_timeout
    from yeto.rl.up_consistency import trainer_args

    plan = _trainer_plan(tmp_path)
    for name in ("train", "resume"):
        argv = [str(a) for a in next(s for s in plan.steps if s.name == name).argv]
        assert argv.count(sm.NO_RELAUNCH) == 1
        args = trainer_args(argv[argv.index("launch") + 1:])
        assert args is not None and args.no_island_relaunch is True and effective_recover_timeout(args) == 0


def test_a_failed_config_fetch_names_model_config_and_the_socks_proxy(tmp_path, monkeypatch, capsys):
    from yeto.rl.model_registry import cli as registry_cli

    def socks(model, filename, revision):
        raise FileNotFoundError(f"cannot fetch {filename} of {model!r}: ImportError: Using SOCKS proxy, but the "
                                "'socksio' package is not installed.")

    monkeypatch.setattr(registry_cli, "_fetch", socks)
    args = SimpleNamespace(model_config=None, model="Qwen/Qwen2.5-0.5B-Instruct", model_revision=None, dry_run=False)
    with pytest.raises(FileNotFoundError) as raised:
        ia._model_config(args)
    text = str(raised.value)
    assert text.startswith("cannot fetch config.json of 'Qwen/Qwen2.5-0.5B-Instruct': ImportError: Using SOCKS")
    assert "pass --model-config <path to the model's config.json>" in text and "SOCKS proxy (all_proxy" in text
    monkeypatch.setattr(registry_cli, "_fetch", lambda *a: (_ for _ in ()).throw(FileNotFoundError("cannot fetch: 401")))
    with pytest.raises(FileNotFoundError) as raised:
        ia._model_config(args)
    assert "--model-config" in str(raised.value) and "SOCKS" not in str(raised.value)
    # end to end: yeto image adopt prints it and exits 2
    monkeypatch.setattr(registry_cli, "_fetch", socks)
    base = (TAGGED, "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--role", "trainer", "--inventory",
            _inventory(tmp_path, card="A10G", hbm_gib=24, cards_per_node=1), "--smoke-store", "s3://b/s")
    assert ia.main(_cli(*base)) == 2
    assert "--model-config" in capsys.readouterr().err


def test_yeto_image_adopt_prints_the_host_memory_warning(tmp_path, capsys, monkeypatch):
    config = tmp_path / "q25.json"
    config.write_text(json.dumps(QWEN25_05B))
    monkeypatch.setattr(ia, "Adopter", _CaptureAdopter)
    base = (TAGGED, "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--role", "trainer", "--inventory",
            _inventory(tmp_path, card="A10G", hbm_gib=24, cards_per_node=1, host_memory_gib=12),
            "--model-config", config, "--smoke-store", "s3://b/s")
    assert ia.main(_cli(*base)) == 1  # stopped by the capturing adopter, after the plan
    err = capsys.readouterr().err
    assert "yeto image adopt: WARN: the smoke's colocated trainer offloads its state to host memory" in err
    assert ia.main(_cli(*base, "--smoke-arg=--tuning=full")) == 2
    assert "would OOM-kill the trainer" in capsys.readouterr().err


def test_smoke_layout_keeps_an_attention_layer_of_a_hybrid_model():
    """Nemotron-3 Nano 4B: the first attention layer is layer 12; the node's prune step
    refuses a shorter cut, so the plan refuses it before any node is touched (OCX G)."""
    pattern = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"
    assert sm.hybrid_attention_floor({"hybrid_override_pattern": pattern}) == 13
    assert sm.hybrid_attention_floor({"layers_block_type": ["mamba", "mlp", "attention"]}) == 3
    assert sm.hybrid_attention_floor(QWEN) == 1
    assert sm.hybrid_attention_floor({"hybrid_override_pattern": "MM-"}) == 1


def test_smoke_layout_refuses_a_hybrid_cut_without_attention():
    nano = json.loads((ROOT / "tests" / "data" / "prune_layers" / "nemotron_h_nano_4b.json").read_text())
    floor = sm.hybrid_attention_floor(nano)
    assert floor > 1
    with pytest.raises(sm.SmokeError, match=f"keep at least --smoke-layers {floor}"):
        sm.smoke_layout(nano, node(0), engine="miles", layers=floor - 1, tuning="lora")
    try:
        layout = sm.smoke_layout(nano, node(0), engine="miles", tuning="lora")
    except sm.SmokeError as error:  # no cut fits: the search never went below the floor
        assert "at most" in str(error)
    else:
        assert layout["layers"] >= floor
