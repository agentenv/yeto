"""``yeto image adopt``'s trainer smoke end to end on CPU, through the island's real
path, with only the trainer engine (Megatron forward/backward and its ranks) replaced.

Real: the smoke plan (``image_smoke.trainer_plan``: its synthetic-rollout spec, replay
path, batch and ``--rl-stop-after-rounds``), the learner's switches
(``island_entry.parse_args`` / ``apply_ports_infra_switches``: the resume store,
stop, elastic metadata), the Miles config test hook (``_apply_test_debug_rollout``:
``num_rollout`` bound to the dumps), the replay dispatch (``island_entry._run_ports``
-> ``_run_test_debug_rollout_replay`` -> ``entry.run_ports_island``), the synthetic
dumps (``synth_rollout.write_synth_dumps``), ``build_sync`` (``LocalOnlySync``),
``compose_island`` with ``MilesPlacement.from_parsed_args`` (E1), ``MilesRolloutPool``
with the rollout-metadata hooks run in the executor and taken from the metadata sink
(E2), ``MilesTrainerGroup`` / ``MilesPublisher`` / ``MilesPolicyState``, the resume
wiring (``ResumeController``, ``RoundCutCheckpoint``, ``BatchLedger`` over a
``CheckpointStore`` directory), ``IslandDriver``, the event echo, and the smoke's own
verdicts (``check_round_cut`` / ``check_resume``).

Stand-ins: the trainer engine (``_Trainer``: CPU LoRA rank fakes of ``rl_cut_fakes``;
the cut plugins themselves are yeto's real ``cut_plugin`` functions run on them), the
Miles pieces that are not importable on CPU (a rollout executor reproducing upstream's
replay ``get`` at the pin: the dump is read through the module global
``rollout_executor.load_debug_rollout_data`` and no generate function runs; Miles'
``Sample`` dump format; a controller with no engines, as ``--debug-train-only``
builds), Ray (connect / node checks no-ops; the metadata sink is the directory sink
instead of the sink actor: same records, same take()).
"""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from rl_cut_fakes import make_rank
from test_image_smoke import _trainer_plan
from test_rl_engine_selection import _learner_argv

from yeto.launch import image_smoke as sm
from yeto.rl.adapters.miles import config as miles_config
from yeto.rl.adapters.miles import entry
from yeto.rl.adapters.miles import eval_wiring
from yeto.rl.adapters.miles import island_entry as learner
from yeto.rl.adapters.miles import rollout as miles_rollout
from yeto.rl.adapters.miles import rollout_meta_hook as hook
from yeto.rl.adapters.miles import state as miles_state
from yeto.rl.adapters.miles import synth_rollout
from yeto.rl.adapters.miles.placement import PlacementRequest
from yeto.rl.adapters.miles.proc_state import reset_proc_state
from yeto.rl.core import CanonicalTensorSpec
from yeto.rl.engine.algorithm import AlgorithmSpec
from yeto.rl.event_echo import ECHO_ENV

LORA = {"base_model.model.layer.lora_A.weight": "lora_A", "base_model.model.layer.lora_B.weight": "lora_B"}
SPECS = (CanonicalTensorSpec("base_model.model.layer.lora_A.weight", (2, 6), "float32", 12),
         CanonicalTensorSpec("base_model.model.layer.lora_B.weight", (6, 2), "float32", 12))


# --------------------------------------------------------------------------- Miles stand-ins
class _Status(enum.Enum):
    COMPLETED = "completed"
    TRUNCATED = "truncated"
    ABORTED = "aborted"


@dataclasses.dataclass
class _Sample:
    """miles.utils.types.Sample: the fields the dump carries (Sample.to_dict / from_dict)."""

    group_index: int | None = None
    index: int | None = None
    prompt: str = ""
    tokens: list = dataclasses.field(default_factory=list)
    response_length: int = 0
    reward: float | None = None
    loss_mask: list | None = None
    rollout_log_probs: list | None = None
    rollout_topk_token_ids: object = None
    rollout_topk_log_probs: object = None
    rollout_routed_experts: object = None
    status: _Status = _Status.COMPLETED
    metadata: dict = dataclasses.field(default_factory=dict)
    weight_versions: list = dataclasses.field(default_factory=list)
    rollout_id: int | None = None

    Status = _Status

    def to_dict(self):
        out = dataclasses.asdict(self)
        out["status"] = self.status.value
        return out

    @classmethod
    def from_dict(cls, data):
        return cls(**{**data, "status": _Status(data["status"])})

    def get_reward_value(self, args):
        return self.reward


def _load_debug_rollout_data(args, rollout_id):
    """Upstream ``debug_data.load_debug_rollout_data`` (no subsample)."""
    data = torch.load(args.load_debug_rollout_data.format(rollout_id=rollout_id), weights_only=False)
    return [_Sample.from_dict(s) for s in data["samples"]], data["metadata"]


class _DataSource:
    """Miles' RolloutDataSource cursor (the replay never draws from it)."""

    def __init__(self):
        self.sample_offset = self.epoch_id = self.sample_group_index = self.sample_index = 0
        self.buffer = []

    def get_buffer_length(self):
        return len(self.buffer)


class _ReplayExecutor:
    """Upstream ``RolloutExecutor`` under ``--load-debug-rollout-data`` at the pin:
    ``generate_rollout`` is None; ``get`` reads the dump through the module global
    ``rollout_executor.load_debug_rollout_data`` and converts it (``sample_indices``)."""

    def __init__(self, args):
        self.args, self.data_source = args, _DataSource()
        self.generate_rollout = None
        self.reads = []

    async def get(self, rollout_id, trainer_model_id=None):
        module = sys.modules["miles.ray.rollout.rollout_executor"]
        data, _metadata = module.load_debug_rollout_data(self.args, rollout_id=rollout_id)
        self.reads.append(rollout_id)
        return SimpleNamespace(sample_indices=[s.index for s in data], data_ref=[list(data)],
                               rollout_id=rollout_id)

    async def release(self, rollout_id):
        pass


class _Controller:
    """The inference controller of a ``--debug-train-only`` island: no engine."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        async def call(*args, **kwargs):
            self.calls.append(name)
            return None

        return call


# --------------------------------------------------------------------------- trainer engine double
class _Trainer:
    """The trainer engine: one CPU LoRA rank (``rl_cut_fakes``) behind Miles'
    TrainGroup surface. yeto's cut plugins run for real on the rank; the state
    plugins (Megatron export) are answered from its LoRA tensors."""

    def __init__(self, seed=0):
        self.rank = make_rank(seed)
        self.trained = []
        self.global_batch = None  # the island's (Miles args), bound at create_training_models

    def bind(self, miles_args):
        """Megatron built from the island's args: global batch, constant lr schedule."""
        self.global_batch = int(miles_args.global_batch_size)
        self.rank.args.global_batch_size = self.global_batch
        scheduler, lr = self.rank.opt_param_scheduler, float(miles_args.lr)
        scheduler.lr0 = lr
        scheduler._apply = lambda: [g.update(lr=lr) for g in scheduler.optimizer.param_groups]
        scheduler._apply()

    def tensors(self):
        module = self.rank.model[0]
        return {name: getattr(module, attr).detach().clone() for name, attr in LORA.items()}

    async def run_plugin(self, fn_path, kwargs=None):
        import importlib

        from yeto.rl.adapters.miles import state_plugin

        kwargs = kwargs or {}
        if fn_path.startswith("yeto.rl.adapters.miles.cut_plugin."):
            module, name = fn_path.rsplit(".", 1)
            return [getattr(importlib.import_module(module), name)(self.rank, **kwargs)]
        if fn_path == state_plugin.EXPORT_STATE:
            return [{"policy_version": kwargs["policy_version"], "tensors": self.tensors()}]
        if fn_path == state_plugin.EXPORT_DIGEST:
            from yeto.rl.engine.policy_digest import digest_canonical_tensors, layout_hash_of

            tensors = self.tensors()
            digest = digest_canonical_tensors(
                tensors, base_model_revision=kwargs["base_model_revision"],
                lora_config_hash=kwargs["lora_config_hash"],
                layout_hash=layout_hash_of([(n, tuple(t.shape)) for n, t in tensors.items()]))
            return [{"policy_version": kwargs["policy_version"], "digest": digest.to_wire(),
                     "weights": state_plugin.current_weights_version()}]
        if fn_path == state_plugin.WEIGHTS_VERSION:
            return [state_plugin.current_weights_version()]
        if fn_path == state_plugin.GRAD_NORM:
            return [1.0]
        if fn_path == state_plugin.APPLIED_LRS:
            return [[g["lr"] for g in self.rank.optimizer.param_groups]]
        if fn_path == state_plugin.STEP_LOSSES:
            return [[]]
        raise AssertionError(f"the trainer double has no plugin {fn_path}")

    async def train(self, rollout_id, pack, **kwargs):
        (samples,) = pack.data_ref
        assert pack.rollout_id == rollout_id and samples
        g = torch.Generator().manual_seed(rollout_id)
        rank = self.rank
        rank.optimizer.zero_grad()
        rank.model[0](torch.randn(len(samples), 6, generator=g)).pow(2).mean().backward()
        rank.optimizer.step()
        rank.opt_param_scheduler.step(self.global_batch)  # Megatron counts samples
        self.trained.append(rollout_id)
        return [SimpleNamespace(outcome=SimpleNamespace(name="NORMAL"))]

    async def onload(self, *a, **kw):
        pass

    async def offload(self, *a, **kw):
        pass

    async def clear_memory(self, *a, **kw):
        pass

    async def dispose(self):
        pass


# --------------------------------------------------------------------------- the launch
class _Objects:
    def __init__(self, root: Path):
        self.root = root

    def list(self, prefix=""):
        return [str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()]


def _plan_values(tmp_path):
    plan = _trainer_plan(tmp_path, extra_args=("--tuning", "lora"))
    argv = list(next(s for s in plan.steps if s.name == "train").argv)
    env = dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "--island-env")

    def flag(name):
        return argv[argv.index(name) + 1]

    return SimpleNamespace(env=env, batch=plan.data["batch"], rollout_batch=int(flag("--rollout-batch-size")),
                           n_samples=int(flag("--n-samples-per-prompt")),
                           train_stop=int(flag("--rl-stop-after-rounds")),
                           resume_stop=int(next(s for s in plan.steps if s.name == "resume").argv[
                               list(next(s for s in plan.steps if s.name == "resume").argv).index(
                                   "--rl-stop-after-rounds") + 1]))


def _install_miles(monkeypatch, made):
    async def create_rollout_components(args, *, capability, trainer_handles):
        made["executor"] = _ReplayExecutor(made["miles_args"])
        made["controller"] = _Controller()
        return made["controller"], made["executor"], None

    async def create_training_models(args, executor, *, handles):
        made["trainer"].bind(made["miles_args"])
        return made["trainer"], None

    class _StartupInfo:
        def __init__(self, args):
            self.args = args

        @classmethod
        def create(cls, all_args):
            return cls(all_args)

    class Disposer:
        def add(self, *items):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    modules = {
        "miles.ray.placement_group": dict(create_rollout_components=create_rollout_components,
                                          create_trainer_handles=lambda *a, **kw: {"actor": "H"},
                                          create_training_models=create_training_models),
        "miles.ray.rollout.eval_dispatch": dict(EvalDispatcher=lambda *a: SimpleNamespace(drain=lambda: None)),
        "miles.ray.rollout.rollout_executor": dict(load_debug_rollout_data=_load_debug_rollout_data),
        "miles.ray.specs.train": dict(compute_trainer_configs=lambda args: ["actor"]),
        "miles.utils.async_utils": dict(Disposer=Disposer),
        "miles.utils.orchestration_utils": dict(init_orchestration_script=lambda info, *, disposer: "CAP",
                                                ArgvOrchestratorStartupInfo=_StartupInfo),
        "miles.utils.types": dict(Sample=_Sample),
        # the object store refs of a rollout / train output (none on CPU)
        "miles.utils.data": dict(remove_rollout_data_refs=lambda args, pack: made["released"].append(pack.rollout_id),
                                 remove_train_output_refs=lambda outputs: None),
        # the placeholder-logprob mask of the metadata hook reads the stop ids (Qwen2.5's)
        "miles.utils.processing_utils": dict(load_tokenizer=lambda path, trust_remote_code=True: SimpleNamespace(
            eos_token_id=151645, pad_token_id=151643, unk_token_id=None, convert_tokens_to_ids=lambda name: None)),
    }
    for name in ("miles", "miles.ray", "miles.ray.rollout", "miles.ray.specs", "miles.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(is_initialized=lambda: True))


@pytest.fixture
def smoke(tmp_path, monkeypatch):
    values = _plan_values(tmp_path)
    template = str(tmp_path / "dumps" / "{rollout_id}.pt")
    for key, value in values.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(sm.REPLAY_ENV, template)  # the plan's path, under tmp_path
    monkeypatch.delenv(learner.REPLAY_LOOP_ENV, raising=False)
    monkeypatch.setenv(ECHO_ENV, "1")  # the island echoes its tape to the launch output
    monkeypatch.setenv(hook.META_SINK_ENV, f"dir:{tmp_path / 'sink'}")
    monkeypatch.setattr(miles_config, "_preprocess_runtime_attrs", lambda ns, launch: ns, raising=False)
    # Ray: none on CPU (the island's Ray, its nodes, the sink actor)
    monkeypatch.setattr(miles_state, "require_run_plugin", lambda: None)
    monkeypatch.setattr(entry, "publish_member_cell", lambda *a, **kw: None)
    monkeypatch.setattr(eval_wiring, "eval_guard_preflight", lambda *a, **kw: None)
    for name in ("connect_island_ray", "prewarm_remote_code", "check_island_init_releases"):
        monkeypatch.setattr(entry, name, lambda *a, **kw: None)
    monkeypatch.setattr(entry, "trainer_actor_import_done_unix", lambda: 1.0)
    monkeypatch.setattr(synth_rollout, "write_synth_dumps_on_every_node",
                        lambda spec, path: len(synth_rollout.write_synth_dumps(spec, path)) and 1)
    monkeypatch.setattr(miles_rollout, "RayMetadataSink",
                        lambda: miles_rollout.DirMetadataSource(tmp_path / "sink"))

    def preflight_stage(miles_args, launch, algorithm, *, yeto_policy_sync, harness_preflight=None):
        profile = entry.execution_profile_for(miles_args, launch, algorithm, yeto_policy_sync=False,
                                              expected_sha256=algorithm.sha256())
        return "miles@smoke", entry.miles_capabilities("sha256:" + "0" * 64), profile, None

    monkeypatch.setattr(entry, "preflight_stage", preflight_stage)
    return SimpleNamespace(values=values, template=template, tmp=tmp_path, store=tmp_path / "store")


def _launch(smoke, monkeypatch, capsys, name, *, stop_after, trainer=None):
    """One ``yeto launch`` of the smoke island (train: stop after round 1, resume: 2)."""
    reset_proc_state()
    values = smoke.values
    argv = _learner_argv((
        "--rl-single-island-no-sync", "--rl-resume-store", str(smoke.store),
        "--rl-resume-state-dir", str(smoke.tmp / f"state-{name}"), "--rl-cut-every", "1",
        "--rl-stop-after-rounds", str(stop_after)))
    del argv[argv.index("--syncer"):argv.index("--syncer") + 2]  # a no-sync island has none
    args = learner.parse_args(argv)
    learner._check_ports_infra_switches(args)
    args.event_tape = str(smoke.tmp / f"{name}.jsonl")
    miles_args = SimpleNamespace(
        num_rollout=64, rollout_batch_size=values.rollout_batch, n_samples_per_prompt=values.n_samples,
        global_batch_size=values.batch["global_batch"], num_steps_per_rollout=values.batch["steps"],
        actor_num_nodes=1, actor_num_gpus_per_node=1, rollout_num_gpus=1, rollout_num_gpus_per_engine=1,
        colocate=True, offload_train=True, offload_rollout=False, seed=1, lr=1e-6, lr_decay_style="constant",
        lr_warmup_iters=0, bf16=True, use_distributed_optimizer=False, eval_interval=None,
        load=None, ref_load=None, hf_checkpoint="/hub/model", start_rollout_id=0,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=1,
    )
    miles_config._apply_test_debug_rollout(miles_args)  # Miles' parse_args hook: num_rollout bound
    miles_args.debug_train_only = True  # Miles' own validation with --load-debug-rollout-data
    made = {"miles_args": miles_args, "trainer": trainer or _Trainer(), "released": []}
    _install_miles(monkeypatch, made)
    launch = SimpleNamespace(placement=PlacementRequest("colocated", 1, 1, 1))
    capsys.readouterr()
    error = None
    try:
        learner._run_ports(args, miles_args, launch, AlgorithmSpec(), specs=SPECS,
                           canonical_targets=("attention",), yeto_policy_sync=False)
    except Exception as exc:  # noqa: BLE001 - the launch's failure is the smoke's output
        error = exc
    return SimpleNamespace(out=capsys.readouterr().out, error=error, made=made)


def test_the_trainer_smoke_trains_cuts_and_resumes_through_the_real_island_path(smoke, monkeypatch, capsys):
    values = smoke.values
    assert (values.train_stop, values.resume_stop) == (1, 2)
    train = _launch(smoke, monkeypatch, capsys, "train", stop_after=values.train_stop)
    assert train.error is None, f"{type(train.error).__name__}: {train.error}\n{train.out[-3000:]}"
    cut_id, why = sm.check_round_cut(train.out, _Objects(smoke.store))
    assert cut_id is not None, why + "\n" + train.out[-6000:]
    assert train.made["executor"].reads == [0] and train.made["trainer"].trained == [0]
    trained = train.made["trainer"].tensors()

    resume = _launch(smoke, monkeypatch, capsys, "resume", stop_after=values.resume_stop,
                     trainer=_Trainer(seed=9))  # a fresh trainer: other weights until the cut is read
    assert resume.error is None, f"{type(resume.error).__name__}: {resume.error}\n{resume.out[-3000:]}"
    assert sm.check_resume(resume.out, cut_id) == ""
    # the resumed island read rollout 1 (the last dump written) and trained from the cut:
    # bitwise what one uninterrupted trainer reaches after rollouts 0 and 1
    assert resume.made["executor"].reads == [1] and resume.made["trainer"].trained == [1]
    reference = _Trainer()
    reference.bind(train.made["miles_args"])
    for rollout_id in (0, 1):
        asyncio.run(reference.train(rollout_id, SimpleNamespace(rollout_id=rollout_id,
                                                                data_ref=[[None] * values.batch["samples"]])))
    resumed = resume.made["trainer"].tensors()
    assert all(torch.equal(resumed[k], v) for k, v in reference.tensors().items())
    assert not all(torch.equal(trained[k], v) for k, v in resumed.items())
    # the round metadata is the generate path's record of the replayed groups
    (local,) = [e for e in sm.events(train.out) if e.get("event") == "rl_local_round"]
    assert (local["completed_groups"], local["completed_trajectories"]) == (values.rollout_batch,
                                                                           values.batch["samples"])
    assert train.made["released"] == [0] and resume.made["released"] == [1]


# --------------------------------------------------------------------------- the replay's metadata, unit level
def _replay_samples(token=None):
    from test_rl_miles_adapter_rollout import Call, Sample, Span

    return [Sample(index=10 + i, group_index=5 + i // 2, rollout_id=None, reward=float(i % 2),
                   weight_versions=[Call([Span(token)])] if token else [])
            for i in range(4)]


def test_the_replay_writes_the_generate_paths_record_byte_for_byte(tmp_path, monkeypatch):
    """The same samples: generated (stamped by the engine, Miles' two hooks) and
    replayed from a dump (no stamp, report_replayed_rollout) give the same bytes."""
    from yeto.rl.adapters.miles.rollout import policy_token

    token = policy_token(3, "c" * 64)
    sink = tmp_path / "sink"
    monkeypatch.setenv(hook.META_SINK_ENV, f"dir:{sink}")
    monkeypatch.setenv(hook.ELASTIC_METADATA_ENV, "1")
    hook.put_policy_token(token)
    hook.put_rollout_round(3)
    records = []
    for replay in (False, True):
        reset_proc_state()
        args, source = SimpleNamespace(), _DataSource()
        if replay:
            hook.report_replayed_rollout(args, _replay_samples(), source)
        else:
            groups = hook.replay_groups(_replay_samples(token))
            hook.record_trained_groups(args, groups)
            hook.extract_rollout_metadata(args, groups, source)
        records.append((sink / "rollout-3.json").read_bytes())
        (sink / "rollout-3.json").unlink()
    assert records[0] == records[1]
    payload = __import__("json").loads(records[1])
    assert [g["group_id"] for g in payload["groups"]] == ["g5", "g6"]
    assert {g["policy_token"] for g in payload["groups"]} == {token}
    assert payload["trained_sample_indices"] == [10, 11, 12, 13] and "data_cursor" in payload


def test_a_replay_stamps_the_rounds_publication_over_a_recorded_version():
    samples = _replay_samples("yeto:7:" + "d" * 64)  # a recorded dump: another run's version
    assert hook.stamp_replay_policy(samples, None) == 0 and samples[0].weight_versions
    assert hook.stamp_replay_policy(samples, "yeto:1:" + "e" * 64) == 4
    assert all(s.weight_versions == [] and s.metadata["weight_version"] == "yeto:1:" + "e" * 64 for s in samples)


def test_the_replay_hook_wraps_the_executors_loader_once(monkeypatch):
    calls = []
    module = types.ModuleType("miles.ray.rollout.rollout_executor")
    module.load_debug_rollout_data = lambda args, rollout_id: (calls.append(rollout_id) or ["s"], {"m": 1})
    for name in ("miles", "miles.ray", "miles.ray.rollout"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "miles.ray.rollout.rollout_executor", module)
    reported = []
    monkeypatch.setattr(hook, "report_replayed_rollout", lambda args, data, source: reported.append((data, source)))
    executor = SimpleNamespace(data_source="SOURCE")
    assert hook.install_replay_metadata(executor) and hook.install_replay_metadata(executor)
    assert module.load_debug_rollout_data("ARGS", rollout_id=4) == (["s"], {"m": 1})
    assert calls == [4] and reported == [(["s"], "SOURCE")]  # wrapped once: reported once


def test_the_rollout_pool_installs_the_replay_hook_only_for_a_replay(monkeypatch):
    installed = []
    monkeypatch.setattr(hook, "install_replay_metadata", lambda executor: installed.append(executor) or True)

    def pool(**args):
        p = miles_rollout.MilesRolloutPool.__new__(miles_rollout.MilesRolloutPool)
        p._replay_metadata_pending = bool(args.get("debug_train_only") and args.get("load_debug_rollout_data"))
        p._executor = SimpleNamespace(data_source=_DataSource())
        return p

    replay = pool(debug_train_only=True, load_debug_rollout_data="/d/{rollout_id}.pt")
    replay._install_replay_metadata()
    replay._install_replay_metadata()
    assert len(installed) == 1
    for live in (pool(debug_train_only=True), pool(load_debug_rollout_data="/d/{rollout_id}.pt"), pool()):
        live._install_replay_metadata()
    assert len(installed) == 1


def test_synthetic_sample_ids_count_on_over_the_rollouts():
    spec = synth_rollout.SynthSpec(lengths=(2048, 2048), samples=4, group=2)
    assert [synth_rollout.sample_ids(spec, r, i) for r in (0, 1) for i in (0, 3)] == [
        {"index": 0, "group_index": 0}, {"index": 3, "group_index": 1},
        {"index": 4, "group_index": 2}, {"index": 7, "group_index": 3}]
    whole = synth_rollout.SynthSpec(lengths=(2048,), samples=4)  # no group: the whole rollout
    assert synth_rollout.sample_ids(whole, 1, 3) == {"index": 7, "group_index": 1}
    for bad in (0, 3):
        with pytest.raises(ValueError, match="group"):
            synth_rollout.SynthSpec(lengths=(2048,), samples=4, group=bad)


def test_the_pinned_executor_reads_replays_through_the_module_global():
    """The hook wraps ``rollout_executor.load_debug_rollout_data``: the pinned Miles
    executor must call it through that module global (Miles image venv only)."""
    import inspect

    upstream = pytest.importorskip("miles.ray.rollout.rollout_executor")
    assert callable(upstream.load_debug_rollout_data)
    source = inspect.getsource(upstream.RolloutExecutor._get_rollout_data)
    assert "load_debug_rollout_data(self.args" in source


# --------------------------------------------------------------------------- SGLang on a trainer-only island
def _run_install_step(tmp_path, *, probe_ok):
    """Run the trainer-only SGLang install step under bash with a python3 that records
    its argv and passes (or fails) the import probe."""
    import subprocess

    from yeto.launch.images import _trainer_only_sglang_install

    bin_dir, log = tmp_path / "bin", tmp_path / "python3.log"
    bin_dir.mkdir()
    (bin_dir / "python3").write_text(
        "#!/bin/bash\n"
        f'echo "PYTHONPATH=$PYTHONPATH $*" >> {log}\n'
        f'case "$1" in -c) exit {0 if probe_ok else 1};; esac\nexit 0\n')
    (bin_dir / "python3").chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)}
    done = subprocess.run(["bash", "-e", "-c", _trainer_only_sglang_install()], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return log.read_text().splitlines(), done.stdout + done.stderr


def test_a_trainer_only_island_skips_the_sglang_build_when_the_trainer_imports_it(tmp_path):
    from yeto.launch.images import TRAINER_ONLY_SGLANG_IMPORTS

    calls, out = _run_install_step(tmp_path, probe_ok=True)
    (probe,) = calls  # the import probe only: no pip install
    assert probe.startswith(f"PYTHONPATH={tmp_path}/sglang/python:{tmp_path}/miles ")
    assert all(module in probe for module in TRAINER_ONLY_SGLANG_IMPORTS)
    assert "editable install (a source build) is skipped" in out


def test_a_trainer_only_island_still_builds_sglang_when_the_import_fails(tmp_path):
    calls, out = _run_install_step(tmp_path, probe_ok=False)
    assert len(calls) == 2 and calls[1].endswith(f"-m pip install -q --no-deps -e {tmp_path}/sglang/python")
    assert "does not import from the checkout" in out


def test_only_a_replay_launch_gets_the_trainer_only_sglang_step(monkeypatch):
    """The island task of a launch with the smoke's replay env (image adopt's trainer
    smoke) probes before building; every other launch's setup is unchanged."""
    from test_rl_engine_selection import _cli, _island_task

    from yeto.launch import images
    from yeto.launcher import _prepare_rl_args

    def setup(*extra):
        args = _cli(extra)
        _prepare_rl_args(args)
        return _island_task(args, monkeypatch).setup

    plain = setup()
    replay = setup("--island-env", f"{images.TEST_REPLAY_ENV}=/tmp/r/{{rollout_id}}.pt")
    assert images.TEST_REPLAY_ENV == miles_config.TEST_DEBUG_ROLLOUT_ENV
    miles_setup, sglang_setup = images._miles_source_setup()
    assert sglang_setup in plain and "yeto-sglang-probe" not in plain
    assert images._trainer_only_sglang_install() in replay
    assert plain.replace(sglang_setup, images._miles_source_setup(trainer_only=True)[1]) == replay
    assert images._miles_source_setup(trainer_only=True)[0] == miles_setup


# --------------------------------------------------------------------------- SGLang on an external-sampler trainer
ADOPTED = "docker:radixark/miles@sha256:" + "c" * 64


def test_yeto_built_images_are_told_apart():
    from yeto.launch.images import yeto_built_image
    from yeto.rl import default_rl_image

    assert yeto_built_image(None) and yeto_built_image("")
    assert yeto_built_image(default_rl_image())
    assert yeto_built_image("docker:ghcr.io/agentenv/yeto-miles-k31@sha256:" + "3" * 64)
    assert yeto_built_image("registry.example/mirror/yeto-miles-k31:tag")
    assert not yeto_built_image(ADOPTED) and not yeto_built_image("docker:miles:latest")


def test_the_external_sampler_trainer_rule():
    from types import SimpleNamespace

    from yeto.launch.images import external_sampler_trainer

    def args(**kw):
        return SimpleNamespace(**{**dict(training_mode="rl", gpu="ssh:1x1xa10g", tuning="full",
                                         rl_sample_role="trainer", rl_placement="colocated",
                                         rollout_num_gpus=0, rl_image=ADOPTED), **kw})

    assert external_sampler_trainer(args(), 1)
    assert external_sampler_trainer(args(tuning="lora"), 8)  # the LoRA trainer-only form
    assert not external_sampler_trainer(args(tuning="lora"), 1)  # colocated: its engine needs the build
    assert not external_sampler_trainer(args(rl_sample_role="both"), 1)
    assert not external_sampler_trainer(args(rl_sample_role="sampler"), 1)
    # the customer K3.1 trainer: trainer-only, but on a yeto-built image: steps unchanged
    assert not external_sampler_trainer(args(rl_image="docker:ghcr.io/agentenv/yeto-miles-k31@sha256:" + "3" * 64), 48)
    assert not external_sampler_trainer(args(rl_image=None), 1)


def test_an_external_sampler_trainer_gets_the_probe_and_every_other_island_keeps_its_steps(monkeypatch):
    """The island task of a trainer-only buffer trainer on an adopted (non-yeto) image
    probes before building, as the replay does; the same launch on the pinned default
    image, and a colocated sampler+trainer island, keep main's steps byte for byte."""
    from test_rl_engine_selection import _cli, _island_task

    from yeto.launch import images
    from yeto.launcher import _prepare_rl_args

    def setup(*extra, image=None, role="trainer"):
        args = _cli(extra)
        _prepare_rl_args(args)
        args.rl_sample_role, args.tuning = role, "full"
        args.rl_image = image
        return _island_task(args, monkeypatch).setup

    _, sglang_setup = images._miles_source_setup()
    probe = images._miles_source_setup(trainer_only=True)[1]
    pinned = setup()
    adopted = setup(image=ADOPTED)
    both = setup(image=ADOPTED, role="both")
    assert sglang_setup in pinned and "yeto-sglang-probe" not in pinned
    assert sglang_setup in both and "yeto-sglang-probe" not in both
    assert probe in adopted and adopted == pinned.replace(sglang_setup, probe)


def test_the_island_role_lookup_never_breaks_a_launch(monkeypatch):
    """rl_island_task._island_role_args: a yeto-built image is not looked at (its steps
    never change); on another image, a role layout that does not resolve for this island
    count (a held trainer launched alone) keeps the launch's args instead of raising."""
    from types import SimpleNamespace

    from yeto.launch import rl_island_task
    from yeto.rl.engine import sample_roles

    calls = []

    def refused(args, island, num):
        calls.append((island, num))
        raise ValueError("--rl-island-sample-role '1:trainer': --gpu has 1 island(s)")

    monkeypatch.setattr(sample_roles, "island_args", refused)
    pinned, adopted = SimpleNamespace(rl_image=None), SimpleNamespace(rl_image=ADOPTED)
    assert rl_island_task._island_role_args(pinned, 0, 1) is pinned and calls == []
    assert rl_island_task._island_role_args(adopted, 0, 1) is adopted and calls == [(0, 1)]
