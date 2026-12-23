"""Sampler and trainer islands over the sample buffer on Miles.

* :func:`run_sampler_island`: the sampler island's entry. Miles runs with
  ``--debug-rollout-only`` (rollout components only: no trainer model, no
  trainer GPU); the rollout function writes every group to the buffer
  (``BufferWriterRolloutFn``); :class:`~yeto.rl.engine.sampler_loop.SamplerLoop`
  runs the rounds and loads each policy release with :class:`EngineReleaseLoader`.
* :func:`wire_policy_releases`: on a trainer island (and on a convertible node
  while it trains), every successful publish
  is also released into the store (:class:`ReleasingPublisher`): a full-parameter
  trainer exports an HF checkpoint (``actor.export_hf``), a LoRA trainer only its
  adapter (:mod:`.release_plugin`), into the release directory. Synced trainers
  (several islands and a syncer): only learner 0 releases, with the merged
  version (:mod:`yeto.rl.engine.merged_release`).

  Staged full releases (the default on a trainer island; off with
  ``--rl-release-inline``): the trainer exports into a local staging directory
  (every rank writes a share of the files, ``release_plugin.write_full_checkpoint``)
  and goes on training while a background thread uploads it to the store
  (``PolicyReleaseStore.release_staged``). On several nodes each node's first rank
  writes a share on its own disk and each node uploads it (a Ray task pinned to the
  node); the record follows once the driver checked every object
  (:mod:`yeto.rl.engine.release_nodes`, :func:`staged_export_by_all_ranks`;
  ``YETO_RL_RELEASE_EXPORT=miles``: rank 0 writes and node 0 uploads, as before).
  Each writing node may keep its files of the last published release as its baseline
  (:mod:`yeto.rl.engine.release_baseline`: promoted once the release is published,
  discarded when it fails); the MXFP4 flips of each release against it go into
  ``rl_policy_released`` (:mod:`yeto.rl.engine.release_flips`), or, when the measurement
  is still running at the release, into ``rl_policy_flips`` once the background
  releaser's settlement of the copies ended it (after ``LATEST``). With a delta chain
  each node uploads the delta of its files against that baseline (a file without a
  good copy goes whole; ``--rl-release-no-node-delta``: one writer, as before), and
  ``rl_policy_released`` counts the files sent as deltas and whole
  (``delta_files``, ``node_uploads``). A relaunched trainer continues its delta chain
  from the store's ``LATEST`` over the baselines the earlier process left
  (:func:`start_delta_chain`, ``rl_policy_release_delta_base``), so its first release
  is a delta too and the every-N-th full release keeps its count. The next release
  waits for that upload, so releases stay in order and at most one is in flight; the driver
  waits for the last one before the run ends (``drain_releases``). The release
  records the trainer's buffer read position after the weights are uploaded, so
  it includes the rounds the trainer finished taking meanwhile: a sampler at its
  backlog cap starts its next round with this release instead of the next one.
  That position is the driver's cache of where the reader stood after its last
  finished round (``MilesRolloutPool.buffer_read_positions``), never a call into
  the rollout executor: a take holds the executor's event loop while it waits for
  groups, and the samplers it waits for can be held at their backlog cap until this
  release is written (no release, no groups, no end of the take).

  The base policy: the samplers' engines start with the base weights (version
  0), so a non-synced full-parameter trainer releases nothing for version 0 while
  the store holds no release (``rl_policy_release_skipped``, reason
  ``base_policy``). Synced trainers release it (a restarted trainer restores its
  published versions from the store's releases); a synced trainer that loaded the
  base checkpoint marks that first v0 release ``origin.base_checkpoint`` with the
  checkpoint's fingerprint, so samplers that started from the same checkpoint
  adopt it without a load or a drain.

  Relaunch of a single trainer (no lane, no syncer; as the verl buffer trainer,
  ``merged_release.ResumedReleases``): the version account continues above the
  highest release vK the store holds -- also when the round cut it resumes from
  is behind vK (``LocalOnlySync.start``, ``rl_round_cut_behind_releases``). Its
  first publication is vK and releases nothing (``resumed_base_version``); the
  first trained round releases vK+1. A version number never names two sets of
  weights and ``LATEST`` never goes back to an older version. A trainer that loaded
  vK (``--rl-init-from-release``) checks the weights of that first publication
  against vK's policy hash before it trains (:class:`LoadedReleaseCheck`).

Engine weight load (the order of the publisher, ``publish.MilesPublisher``):
under the controller's update lock, every engine loads the release, then the
plain policy version is stamped and read back on every engine; any failure
aborts the lock. The rollout executor then takes the version as its current one.

* full: ``update_weights_from_disk`` of the checkpoint (with the weight version);
* LoRA: the adapter is hot-swapped under the one name every rollout request
  selects (``miles_lora``): ``unload_lora_adapter`` (after the first load) then
  ``load_lora_adapter`` from the release directory. The base weights stay. After
  the lock, one warm-up generate per engine puts the adapter into the LoRA pool,
  and the engines' ``lora:*`` weight checksums are read back
  (:attr:`EngineReleaseLoader.last_checksum`); they must equal the trainer's
  (``PolicyRelease.engine_checksum``) when the release carries it.

LoRA staging: the adapter is copied to local disk before the update
lock. With ``fused_stage`` (``--rl-sampler-fused-stage``, default off) the copy
also computes the release digest, so the release is read from the store once
instead of twice (the follower's check, then the copy); a digest mismatch fails
the load before any engine sees the files, as the follower's check does.
``last_timings`` holds the seconds of each load phase.

This module imports Miles only inside :func:`run_sampler_island`.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import os
import shutil
import socket
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from yeto.rl.engine.policy_release import (
    DEFAULT_KEEP,
    BASE_CHECKPOINT_KEY,
    BASE_FINGERPRINT_KEY,
    FULL,
    LORA,
    BackgroundReleaser,
    DeltaChain,
    PhaseTimer,
    PolicyFollower,
    PolicyRelease,
    PolicyReleaseStore,
    check_release_digest,
    copy_with_digest,
    delta_base_blocker,
    node_encoding,
    release_file_digests,
    ReleaseNotLoaded,
)
from yeto.rl.engine.merged_release import (
    MergedReleaseGuard,
    is_publisher,
    release_version,
    resumed_releases,
)
from yeto.rl.engine.policy_versions import engine_weight_version
from yeto.rl.engine.release_baseline import CURRENT, BaselineStamp, ReleaseBaselines, stamp_of
from yeto.rl.engine.release_delta import DeltaMirror, default_mirror, delta_files
from yeto.rl.engine.release_flips import FLIPS_EVENT
from yeto.rl.engine.sample_roles import CONVERTIBLE, NO_NODE_DELTA_REASON, SAMPLER, TRAINER
from yeto.rl.quant.schemes import BF16, FP8_FFN_CHANNEL, release_dir_for
from yeto.rl.quant.scope import QuantScopeError
from yeto.rl.quant.tiers import TIER_TRAINER_FP8, check_release_scope, describe, release_scheme

from .buffer_rollout import (
    SampleBufferRolloutError,
    executor_read_cursor,
    executor_read_shards,
    executor_trained_before,
    executor_set_gate_version,
    open_buffer,
)
from .publish import (
    _engine_id,
    _maybe_await,
    _stamp_engine_version,
    default_lora_warmup,
    lora_adapter_name,
    lora_mode,
    read_engine_checksums,
    weight_view_digest,
)
from .release_plugin import WRITE_LORA_ADAPTER, full_checkpoint_writer
from .remote_code_prewarm import prewarm_remote_code

# Miles post-processes each round for the trainer's data-parallel layout
# (``RolloutExecutor.set_train_parallel_config``), which a trainer actor sets;
# a sampler island has none. The buffer trainer is DP=1 without context
# parallelism, virtual pipeline or an independent-DP schedule. Upstream reads
# this as a pydantic ``miles.utils.dp_schedule.TrainParallelConfig``
# (``postprocess_rollout_data`` reads attributes); the dict mirrors its six
# required fields and :func:`sampler_train_parallel_config` builds the model.
SAMPLER_TRAIN_PARALLEL_CONFIG = {
    "dp_size": 1,
    "cp_size": 1,
    "vpp_size": None,
    "microbatch_group_size_per_vp_stage": None,
    "independent_dp": False,
    "supports_precomputed_schedule": False,
}


def sampler_train_parallel_config() -> Any:
    """The upstream ``TrainParallelConfig`` of a sampler island (DP=1)."""
    from miles.utils.dp_schedule import TrainParallelConfig

    return TrainParallelConfig(**SAMPLER_TRAIN_PARALLEL_CONFIG)
BASE_POLICY_VERSION = 0  # the engines start with the base weights: policy version 0
STAGING_ENV = "YETO_RL_RELEASE_STAGING"  # local directory of staged releases (default: system temp)
# "miles": a staged release is written by Miles' export_hf (rank 0 writes) instead of
# every rank (release_plugin.write_full_checkpoint); a fallback that needs no code change
STAGED_EXPORT_ENV = "YETO_RL_RELEASE_EXPORT"
ADAPTER_REQUEST_TIMEOUT_S = 600.0
# A fixed greedy request each LoRA load answers (rl_sampler_policy_loaded.probe):
# its token log-probabilities show that the served adapter changed with the version.
PROBE_PROMPT = "Question: Natalia sold 48 clips in April and half as many in May. How many clips did she sell in total?\nAnswer:"
PROBE_TOKENS = 16


def _buffer_config(miles_args: Any, role: str) -> Any:
    config = getattr(miles_args, "yeto_rl_sample_buffer", None)
    return config if config is not None and config.role == role else None


def fleet_binding(config: Any, store: Any) -> dict[str, Any]:
    """The ``rl_sampler_start`` fields that bind a sampler to the trainer it follows
    (``--rl-sampler-feeds-learner``): ``island``, that trainer's learner id, and
    ``store``, the store URI when the island's store has one (an object store), as an
    external pool's sampler names them (``engine_sampler``). {} for any other sampler:
    its record is unchanged."""
    learner = getattr(config, "feeds_learner", None)
    if learner is None:
        return {}
    uri = getattr(store, "uri", None)
    return {"island": int(learner), **({"store": str(uri)} if uri else {})}


def release_store(config: Any, environ: Any = None, *, scheme: str = BF16,
                  mirror: DeltaMirror | None = None) -> PolicyReleaseStore:
    from yeto.rl.engine.resume import store_for

    return PolicyReleaseStore(store_for(config.store, environ=environ),
                              keep=int(getattr(config, "release_keep", DEFAULT_KEEP) or DEFAULT_KEEP),
                              release_dir=release_dir_for(scheme),
                              cached_latest=not config.release_legacy, mirror=mirror)


def _quant_tier(miles_args: Any) -> int:
    return int(getattr(miles_args, "yeto_rollout_quant_tier", 0) or 0)


def prepare_quantized_base(miles_args: Any, work_dir: Path) -> Path:
    """FP8 rollout (tier 2), sampler side: the engines start on the FP8 conversion of the BF16
    base (``miles_args.hf_checkpoint``), so later FP8 releases load into FP8 parameters
    of the same layout. The conversion is checked against the scope rule. Returns the
    converted directory, which replaces ``miles_args.hf_checkpoint``."""
    from yeto.rl.quant.awq import AwqSmoothing
    from yeto.rl.quant.requant import requantize_checkpoint, save_scoped_template

    base = Path(miles_args.hf_checkpoint)
    template, out = work_dir / "fp8-template", work_dir / "fp8-base"
    save_scoped_template(base, template, FP8_FFN_CHANNEL)
    stats = requantize_checkpoint(base, template, out, AwqSmoothing.none())
    check_release_scope(out)
    print(f"[rl] {describe(TIER_TRAINER_FP8)}: base {base} -> {out} {stats}", flush=True)
    from .island_args import override_native

    override_native(miles_args, hf_checkpoint=str(out))  # a native Miles field: before the slice
    return out


def scope_checked(load: Callable[[PolicyRelease, Path], None]) -> Callable[[PolicyRelease, Path], None]:
    """A ``PolicyFollower`` load hook that refuses an FP8 release outside the scope rule
    before the engines are touched (the tier-2 post-load check, step one)."""
    def hook(release: PolicyRelease, directory: Path) -> None:
        try:
            check_release_scope(Path(directory))
        except QuantScopeError as error:
            raise ReleaseNotLoaded(f"r{release.seq}-v{release.version}: {error}",
                                   reason="release_refused:quant_scope") from error
        load(release, directory)

    return hook


# ---------------------------------------------------------------------- sampler side
async def _post_engine(engine: Any, endpoint: str, payload: dict[str, Any],
                       timeout_s: float = ADAPTER_REQUEST_TIMEOUT_S) -> dict[str, Any]:
    """POST to one SGLang server directly (as ``publish.default_lora_warmup``):
    the fork's API client exposes no path-based adapter load."""
    import httpx

    url = f"{str(engine.server_url).rstrip('/')}/{endpoint}"
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        response = await client.post(url, json=payload,
                                     headers=getattr(engine, "_headers", None) or {})
    body = response.json() if response.content else {}
    if response.status_code != 200 or not (isinstance(body, dict) and body.get("success", True)):
        message = body.get("error_message") if isinstance(body, dict) else body
        raise SampleBufferRolloutError(f"{url}: HTTP {response.status_code}: {message}")
    return body


async def probe_generate(engine: Any, adapter: str, timeout_s: float = 120.0) -> dict[str, Any]:
    """One greedy :data:`PROBE_PROMPT` request under ``adapter``, sent to the engine
    directly: the output text digest and the sum of its token log-probabilities."""
    body = await _post_engine(engine, "generate", {
        "text": PROBE_PROMPT, "lora_path": adapter, "return_logprob": True,
        "sampling_params": {"max_new_tokens": PROBE_TOKENS, "temperature": 0.0}}, timeout_s)
    body = body[0] if isinstance(body, list) else body
    logprobs = [float(t[0]) for t in body.get("meta_info", {}).get("output_token_logprobs") or []
                if t and t[0] is not None]
    text = str(body.get("text", ""))
    return {"text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            "text": text[:120], "logprob_sum": round(sum(logprobs), 6), "tokens": len(logprobs)}


class EngineReleaseLoader:
    """Loads a release into every rollout engine (``PolicyFollower`` load hook).

    ``run`` drives a coroutine on the island's event loop (``LoopRunner.run``).
    ``lora``: the engines serve a LoRA adapter (the module docstring); a release
    must then carry ``weights == "lora"``. ``adapter_loaded``: the engines already
    serve the adapter (a convertible node: its trainer pushed it at boot), so the
    first load unloads it first. ``warmup`` and ``flatten`` replace the warm-up
    generate and the checksum flattening (tests). ``fused_stage``: the LoRA staging
    copy checks the release digest (module doc; ``verifies_files``)."""

    def __init__(self, controller: Any, executor: Any, run: Callable[[Any], Any], *,
                 lora: bool = False, post: Callable[..., Any] = _post_engine,
                 warmup: Callable[[Any, str, float], Any] = default_lora_warmup,
                 flatten: Callable[[Any], list[dict[str, Any]]] | None = None,
                 probe: Callable[[Any, str], Any] | None = probe_generate,
                 warmup_timeout_s: float = 120.0, staging_root: str | None = None,
                 adapter_loaded: bool = False, fused_stage: bool = False,
                 timer: Callable[[], float] = time.perf_counter) -> None:
        self.controller = controller
        self.executor = executor
        self.run = run
        self.lora = bool(lora)
        self.post = post
        self.warmup = warmup
        self.flatten = flatten
        self.probe = probe
        self.last_probe: dict[str, Any] | None = None  # LoRA: the first engine's probe answer
        self.warmup_timeout_s = float(warmup_timeout_s)
        self.adapter = lora_adapter_name() if self.lora else None
        # the engines hold an adapter under ``self.adapter`` (an earlier release, or the
        # adapter a colocated trainer pushed: a convertible node)
        self._adapter_loaded = bool(adapter_loaded) and self.lora
        self.staging_root = staging_root  # local copies of loaded adapters (None: system temp)
        self._staged: Path | None = None  # the local copy the engines serve
        self.last_checksum: str | None = None  # LoRA: the engines' lora:* read-back digest
        self.fused_stage = bool(fused_stage) and self.lora
        self.timer = timer
        self._timing: PhaseTimer | None = None  # the load in progress
        self.last_timings: dict[str, float] = {}  # seconds per phase of the last load

    @property
    def weights(self) -> str:
        return LORA if self.lora else FULL

    @property
    def verifies_files(self) -> bool:
        """True: this loader checks the release digest (``PolicyFollower`` skips its check)."""
        return self.fused_stage

    @contextmanager
    def _phase(self, name: str) -> Iterator[None]:
        if self._timing is None:
            yield
            return
        with self._timing.phase(name):
            yield

    def __call__(self, release: PolicyRelease, directory: Path) -> None:
        if release.weights != self.weights:
            raise SampleBufferRolloutError(
                f"release r{release.seq}-v{release.version} holds {release.weights} weights; "
                f"this sampler serves {self.weights}")
        self._timing = PhaseTimer(self.timer)
        try:
            self._call(release, directory)
        finally:
            self.last_timings = self._timing.as_dict()
            self._timing = None

    def _call(self, release: PolicyRelease, directory: Path) -> None:
        if not self.lora:
            self.run(self._load(str(directory), int(release.version)))
            return
        staged = self._stage(release, directory)
        try:
            engines = self.run(self._load(str(staged), int(release.version)))
        except BaseException:
            if self._staged != staged:  # no engine took this copy
                shutil.rmtree(staged, ignore_errors=True)
            raise
        self.last_checksum = self.run(self._read_back_adapter(engines))
        if release.engine_checksum is not None and self.last_checksum != release.engine_checksum:
            raise SampleBufferRolloutError(
                f"release r{release.seq}-v{release.version}: the engines serve LoRA checksum "
                f"{self.last_checksum}, the trainer published {release.engine_checksum}")

    def _stage(self, release: PolicyRelease, directory: Path) -> Path:
        """A local copy of the adapter (SGLang keeps the adapter files open: open
        files on a Modal Volume make every later reload fail, T-LSMP g). With
        ``fused_stage`` the copy also checks the release digest."""
        staged = Path(tempfile.mkdtemp(prefix=f"v{int(release.version)}-", dir=self.staging_root))
        try:
            with self._phase("stage_s"):
                if self.fused_stage:
                    check_release_digest(release, copy_with_digest(Path(directory), staged))
                else:
                    shutil.copytree(directory, staged, dirs_exist_ok=True)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        return staged

    def stamp(self, version: int) -> None:
        """Stamp ``version`` on the engines without loading weights (the base policy)."""
        self.run(self._load(None, int(version)))

    async def _load_weights(self, engines: list[Any], path: str, version: int) -> None:
        if not self.lora:
            stamp = engine_weight_version(version)
            await asyncio.gather(*(e.update_weights_from_disk(model_path=path, weight_version=stamp)
                                   for e in engines))
            return
        # ``path`` is the local copy (``_stage``); the previous copy is removed once its
        # adapter is unloaded. On a failure before the load the caller removes ``path``.
        if self._adapter_loaded:
            await asyncio.gather(*(self.post(e, "unload_lora_adapter", {"lora_name": self.adapter})
                                   for e in engines))
            self._adapter_loaded = False
            self._drop_staged()
        await asyncio.gather(*(self.post(e, "load_lora_adapter",
                                         {"lora_name": self.adapter, "lora_path": path})
                               for e in engines))
        self._adapter_loaded = True
        self._staged = Path(path)

    def _drop_staged(self) -> None:
        if self._staged is not None:
            shutil.rmtree(self._staged, ignore_errors=True)
            self._staged = None

    async def _read_back_adapter(self, engines: list[Any]) -> str | None:
        """Warm the adapter into every engine's LoRA pool, then read the checksums."""
        with self._phase("warmup_s"):
            await asyncio.gather(*(self.warmup(e, self.adapter, self.warmup_timeout_s) for e in engines))
        with self._phase("checksum_s"):
            bodies = await read_engine_checksums(self.controller, self.flatten)
        if self.probe is not None:
            with self._phase("probe_s"):
                self.last_probe = dict(await self.probe(engines[0], self.adapter))
        return weight_view_digest(bodies, lora=True)

    async def _load(self, path: str | None, version: int) -> list[Any]:
        """Load and stamp under the update lock; returns the engines."""
        with self._phase("lock_s"):
            info = await self.controller.start_update_weights()
        ok = False
        try:
            engines = list(info.rollout_engines)
            if not engines:
                raise SampleBufferRolloutError("no rollout engines to load the policy into")
            if path is not None:
                with self._phase("engine_load_s"):
                    await self._load_weights(engines, path, version)
            ids = [_engine_id(e, i) for i, e in enumerate(engines)]
            with self._phase("stamp_s"):
                failed, cause = await _stamp_engine_version(engines, ids, version)
            if failed:
                raise SampleBufferRolloutError(
                    f"{len(failed)}/{len(engines)} rollout engines did not take policy "
                    f"v{version} ({cause.value}): {sorted(failed)}")
            ok = True
        finally:
            with self._phase("unlock_s"):
                if ok:
                    await self.controller.end_update_weights(
                        snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
                        failed_cell_ids=())
                else:
                    await self.controller.abort_update_weights()
        await _maybe_await(self.executor.set_weight_version(int(version)))
        return engines


LEAVE_HOLD_S = 300.0  # after a reclaim LEAVE: wait this long for the cloud to stop the container


def store_written_slots(entries: Any, sampler_id: str) -> list[list[Any]]:
    """``[slot, plan]`` of every group ``sampler_id`` has in the buffer from a store
    ledger (its round record names the slot's attempt): what a restarted sampler
    settles before it claims (``StoreDispensedPrompts.recover``)."""
    out = []
    for entry in entries:
        record = getattr(entry, "sampler_round", None) or {}
        if (record.get("sampler") == sampler_id and record.get("dispense_position") is not None
                and record.get("dispense_attempt") is not None):
            out.append([int(record["dispense_position"]), record.get("dispense_plan")])
    return out


def end_leave(releases: Any) -> tuple[Any, dict[str, Any]]:
    """(LeaveReason, detail) of a sampler whose loop ended normally: FINISHED,
    or the store's fence reason when the syncer retired this member (a spot
    store's ``stop_reason``), so a fenced sampler does not leave FINISHED."""
    from yeto.rl.pool_client import LeaveReason

    fence = getattr(releases, "stop_reason", lambda: None)()
    return (LeaveReason.FINISHED, {}) if fence is None else (fence[0], dict(fence[1]))


def run_sampler_island(miles_args: Any, *, environ: Any = None,
                       sleep: Callable[[float], None] = time.sleep) -> int:
    """Run the sampler island to its data end; returns the rounds generated.

    A replacement incarnation continues after the newest round its
    island has in the buffer (``sampler_resume``), loads the newest policy
    release before its first round, and writes ``rl_sampler_join`` / a member
    record. On the reclaim marker (Modal SIGINT/SIGTERM, written by the Modal
    runner) it starts no new round, writes no more groups, writes
    ``rl_sampler_leave`` with reason PREEMPTED and waits for the cloud to stop
    the container (at most :data:`LEAVE_HOLD_S`)."""
    from miles.ray.placement_group import create_rollout_components
    from miles.utils.async_utils import Disposer
    from miles.utils.orchestration_utils import ArgvOrchestratorStartupInfo, init_orchestration_script

    from yeto.rl.pool_client import LeaveReason
    from yeto.rl.engine.events import append_tape_event
    from yeto.rl.engine.resume import store_for
    from yeto.rl.engine.sampler_loop import SamplerLoop
    from yeto.rl.engine.task_dispense import DispenseEnded
    from yeto.rl.engine.sampler_resume import (
        RECLAIM_MARKER_ENV,
        TRAINERS_ENDED_EVENT,
        ReclaimWatcher,
        SamplerMembership,
        acknowledge_reclaim,
        clear_reclaim_files,
        install_marker_signals,
        new_incarnation,
        reclaim_requested,
        resume_point,
        stop_when_trainers_ended,
    )

    from . import LoopRunner
    from .buffer_rollout import INCARNATION_ENV, SAMPLER_ID_ENV
    from .entry import connect_island_ray
    from .rollout import RayMetadataSink, _release

    config = _buffer_config(miles_args, SAMPLER)
    if config is None:
        raise SampleBufferRolloutError("run_sampler_island needs --rl-sample-role sampler")
    if not getattr(miles_args, "debug_rollout_only", False):
        raise SampleBufferRolloutError("a sampler island runs Miles with --debug-rollout-only")
    env = os.environ if environ is None else environ

    def emit(event: str, **fields: Any) -> None:
        append_tape_event(miles_args, {"event": event, **fields})

    # one incarnation id for this process and its rollout workers (forwarded to Ray)
    sampler_id = env.get(SAMPLER_ID_ENV)
    if not sampler_id:
        raise SampleBufferRolloutError(f"{SAMPLER_ID_ENV} is not set")
    incarnation = env[INCARNATION_ENV] = new_incarnation()
    clear_reclaim_files(env)  # a restarted machine keeps its /tmp
    if env.get(RECLAIM_MARKER_ENV):  # set by the launcher on a pair's sampler island
        install_marker_signals(env)
    buffer = open_buffer(env, sampler=True)
    resume = resume_point(buffer.entries(), sampler_id)
    store = store_for(config.store, environ=environ)
    membership = SamplerMembership(store, sampler_id, incarnation, resume, emit)
    # a full-parameter synced group's sampler: no fixed rounds, until its trainers ended
    until = int(config.until_trainers_end or 0)
    trainers_ended = stop_when_trainers_ended(store, until)
    progress = {"rollout_id": None, "rounds": 0}  # the round in flight, rounds done here

    if _quant_tier(miles_args) == TIER_TRAINER_FP8:
        if lora_mode(miles_args):
            raise SampleBufferRolloutError("rollout quant tier 2 needs full-parameter releases")
        prepare_quantized_base(miles_args, Path(env.get("YETO_RL_WORK_DIR") or Path.home() / "yeto-rl"))
    connect_island_ray(miles_args=miles_args)
    # Fill the remote-code module cache on every node before any engine starts
    prewarm_remote_code(miles_args, emit=lambda event: append_tape_event(miles_args, event))
    # The rollout process's metadata hook pushes each round's group records to this
    # named actor (on a trainer island the driver creates it and consumes them).
    metadata = RayMetadataSink()
    runner = LoopRunner()
    disposer = Disposer()
    from .island_args import miles_config

    startup_info = ArgvOrchestratorStartupInfo.create(miles_config(miles_args))  # the config behind the facade
    orch = startup_info.args

    async def init() -> tuple[Any, Any]:
        await disposer.__aenter__()
        capability = init_orchestration_script(startup_info, disposer=disposer)
        # --debug-rollout-only builds no trainer: upstream uses trainer_handles only
        # to wait for every trainer to go idle when a hot restart takes the
        # inference controller over; an empty dict is "no trainer to wait for"
        # (create_trainer_handles(orch, trainer_configs=[], ...) returns the same {}).
        controller, executor, _ = await create_rollout_components(
            orch, capability=capability, trainer_handles={})
        disposer.add(controller, executor)
        # Miles post-processes each round for the trainer's data-parallel layout, which a
        # trainer actor sets; a sampler has none. The buffer trainer is DP=1.
        await executor.set_train_parallel_config(sampler_train_parallel_config())
        return controller, executor

    async def generate(rollout_id: int) -> None:
        progress["rollout_id"] = rollout_id
        await controller.prepare_rollout(rollout_id)
        _release(await executor.get(rollout_id))  # the rollout function wrote the groups
        metadata.discard()  # the groups are in the buffer; nobody here reads the records
        progress["rounds"] += 1
        progress["rollout_id"] = None

    def generate_round(rollout_id: int) -> None:
        try:
            runner.run(generate(rollout_id))
        except DispenseEnded as error:
            # every slot of the store ledger settled: its plan goes into the shard's end
            # record (sampler_loop); a rollout given up short of the end writes a plain one
            if dispense.get("store") and not getattr(error, "dispense", None):
                try:
                    detail = _in_executor(executor, runner.run, "ended_detail")
                except Exception:  # noqa: BLE001 - a plain end record then
                    detail = None
                if detail:
                    error.dispense = detail  # type: ignore[attr-defined]
            raise

    def leave(reason: LeaveReason, **detail: Any) -> None:
        membership.leave(reason.name, rounds=progress["rounds"],
                         policy_version=None if follower is None else follower.version,
                         in_flight_rollout_id=progress["rollout_id"], **detail)

    error: BaseException | None = None
    follower = None
    reclaimed = lambda: reclaim_requested(env)  # noqa: E731

    def leave_reclaimed() -> None:
        leave(LeaveReason.PREEMPTED)
        acknowledge_reclaim(env)  # a host hook (Nebius) lets the VM stop once the LEAVE is stored

    watcher = ReclaimWatcher(reclaimed, leave_reclaimed).start()
    dispense = {"installed": False}

    def close_dispense() -> None:
        """Give the rows this sampler holds back to the dispenser now
        (a reclaimed sampler, a finished one), not at the end of its lease."""
        if not dispense["installed"]:
            return
        dispense["installed"] = False
        try:
            emit("rl_dispense_close", **(_in_executor(executor, runner.run, "close_source") or {}))
        except Exception as close_error:  # noqa: BLE001 - the lease returns them anyway
            emit("rl_dispense_close", error=f"{type(close_error).__name__}: {close_error}")

    try:
        controller, executor = runner.run(init())
        if getattr(miles_args, "yeto_rl_data_dispense", None):
            # Before the first round, the data source claims its rows
            from yeto.protocol import island_hmac_key_from_env

            install = dict(miles_args.yeto_rl_data_dispense)
            if install.get("backend") == "store":  # the slots its buffer already holds settle first
                install["recover"] = store_written_slots(buffer.entries(), sampler_id)
            installed = _in_executor(executor, runner.run, "install", install, island_hmac_key_from_env())
            dispense["installed"] = True
            dispense["store"] = install.get("backend") == "store"
            emit("rl_dispense_install", sampler=sampler_id,
                 dispense_island_id=int(install["learner_id"]), **dict(installed or {}))
        lora = lora_mode(miles_args)
        loader = EngineReleaseLoader(controller, executor, runner.run, lora=lora,
                                     fused_stage=bool(config.fused_stage))
        if not lora:  # LoRA: no adapter is served before the first release (require_release)
            loader.stamp(BASE_POLICY_VERSION)  # until the first release is loaded
        scheme = release_scheme(_quant_tier(miles_args))
        # With YETO_SPOT_SYNCER the releases come from the syncer (a
        # receive-only subscriber), not the store; the follower and loader are the same.
        from yeto.rl.spot_rollout.release_store import spot_release_store

        releases = spot_release_store(
            env, buffer=buffer, base_model=str(miles_args.hf_checkpoint),
            work_dir=Path(env.get("YETO_RL_WORK_DIR") or Path.home() / "yeto-rl"),
            sampler_id=sampler_id, emit=emit)
        spot_finished = (lambda: False) if releases is None else releases.finished
        spot = releases is not None
        if spot and hasattr(buffer, "cut_of"):
            # Every relay item names the cut that generated it
            buffer.cut_of = releases.cut_identity
        if releases is None:
            releases = release_store(config, environ, scheme=scheme, mirror=default_mirror(environ, store=str(config.store)))
        follower = PolicyFollower(releases,
                                  loader if scheme == BF16 else scope_checked(loader),
                                  version=BASE_POLICY_VERSION, scheme=scheme)
        loop = SamplerLoop(
            follower=follower, buffer=buffer, emit=emit,
            generate=generate_round,
            num_rollouts=None if until else int(miles_args.num_rollout),
            max_backlog_groups=int(config.max_backlog_groups),
            min_round_s=config.min_round_s, require_release=lora,
            should_stop=lambda: reclaimed() or trainers_ended() or spot_finished(),
            loaded_fields=lambda: {"served_checksum": loader.last_checksum,
                                   "probe": loader.last_probe,
                                   "load_timings": loader.last_timings,
                                   "fused_stage": loader.fused_stage})
        latest = follower.releases.latest()
        membership.join(latest_release=None if latest is None else
                        {"seq": latest.seq, "policy_version": latest.version})
        emit("rl_sampler_start", **{
            "store": config.store, "num_rollouts": loop.num_rollouts, "until_trainers_end": until,
            "max_backlog_groups": int(config.max_backlog_groups), "weights": loader.weights,
            "start_rollout_id": resume.next_rollout_id, **fleet_binding(config, store)})
        if buffer.data_ended:  # an earlier incarnation finished and marked the data end
            rounds = 0
        else:
            rounds = loop.run(start=resume.next_rollout_id)
        close_dispense()
        if reclaimed():
            leave_reclaimed()  # the LEAVE is a no-op when the watcher already left
            _hold_until_stopped(sleep, LEAVE_HOLD_S)
        else:
            if trainers_ended():
                emit(TRAINERS_ENDED_EVENT, trainers=until, rounds=rounds)
            reason, detail = end_leave(releases)
            leave(reason, **detail)
        return rounds
    except BaseException as exc:
        error = exc
        close_dispense()
        try:
            leave(LeaveReason.PREEMPTED if reclaimed() else LeaveReason.INFRA_FAILED,
                  error=f"{type(exc).__name__}: {exc}"[:300])
        except Exception:  # noqa: BLE001 - the original error is the one to report
            pass
        raise
    finally:
        watcher.stop()
        try:
            runner.run(disposer.__aexit__(None if error is None else type(error), error,
                                          None if error is None else error.__traceback__))
        finally:
            runner.close()


def _in_executor(executor: Any, run: Callable[[Any], Any], name: str, *fn_args: Any) -> Any:
    """Run ``adapters.miles.task_dispense.<name>(executor, ...)`` inside the rollout
    executor's process (``__ray_call__``), as ``MilesRolloutPool`` does for a
    training island."""
    from . import task_dispense
    from .rollout import _awaited, _executor_target

    fn = getattr(task_dispense, name)
    kind, target = _executor_target(executor)
    if kind == "ray":
        return run(_awaited(target.__ray_call__.remote(fn, *fn_args)))
    if kind == "local":
        return fn(executor, *fn_args)
    raise SampleBufferRolloutError(f"task dispenser: cannot reach the rollout executor "
                                   f"{type(executor).__name__}")


def _hold_until_stopped(sleep: Callable[[float], None], hold_s: float) -> None:
    """After a reclaim LEAVE the process stays up until the cloud stops the
    container: an early clean exit could end the cloud's input as finished
    instead of letting the cloud run the island again."""
    print(f"[sampler-island] reclaimed: waiting up to {hold_s:g} s for the container to stop",
          flush=True)
    sleep(float(hold_s))


# ---------------------------------------------------------------------- trainer side
def mark_trainer_end(miles_args: Any, *, learner_id: int, environ: Any = None) -> bool:
    """A trainer that reads the sample buffer ended its run normally: write its end
    record into its store, so the samplers that run until their trainers end stop
    (``sample_roles`` module doc). True when written; any other island writes
    nothing. A failed write is printed, not raised: the run itself is done."""
    config = _buffer_config(miles_args, TRAINER)
    if config is None:
        return False
    from yeto.rl.engine.resume import store_for
    from yeto.rl.engine.sampler_resume import write_trainer_end

    try:
        write_trainer_end(store_for(config.store, environ=environ),
                          str(int(learner_id)))
    except Exception as error:  # noqa: BLE001 - the samplers then stop at their own limits
        print(f"[sampler-island] trainer end record not written: {type(error).__name__}: {error}",
              flush=True)
        return False
    return True


class ReleasingPublisher:
    """A publisher that also releases each published policy for the samplers.

    ``export(version, directory)`` writes the weights in the ``weights`` format;
    ``read_position()`` is the trainer's buffer read position (None before its
    reader exists). The release records the wrapped publisher's engine weight
    checksums of this publish (``last_engine_checksums``; LoRA: the ``lora:*``
    keys) when every engine reported the same one. Every other attribute is the
    wrapped publisher's.

    ``staging``: stage each release in a new directory under it and upload it on
    ``releaser`` (module doc, staged full releases); None: write it into the
    store on the caller's thread. ``skip_base``: release nothing for the base
    policy while the store holds no release (module doc)."""

    def __init__(self, inner: Any, releases: PolicyReleaseStore,
                 export: Callable[[int, Path], None],
                 read_position: Callable[[], int | None], emit: Callable[..., None],
                 *, weights: str = FULL,
                 read_shards: Callable[[], dict[str, int] | None] | None = None,
                 version_of: Callable[[Any], int] | None = None,
                 guard: MergedReleaseGuard | None = None,
                 origin: Callable[[Any], dict[str, Any]] | None = None,
                 staging: Path | None = None, releaser: BackgroundReleaser | None = None,
                 skip_base: bool = False,
                 read_position_from_thread: Callable[[], int | None] | None = None,
                 read_shards_from_thread: Callable[[], dict[str, int] | None] | None = None,
                 delta: DeltaChain | None = None,
                 resumed_base: int | None = None,
                 timer: Callable[[], float] = time.perf_counter,
                 manifest: Mapping[str, Any] | None = None,
                 release_every: int = 1, skip_busy: bool = False,
                 read_trained: Callable[[int], int | None] | None = None,
                 read_positions: Callable[[], tuple[int, dict[str, int] | None] | None] | None = None,
                 base_fingerprint: str | None = None,
                 uploader: Callable[[Path], Callable[..., Any] | None] | None = None,
                 baselines: ReleaseBaselines | None = None,
                 loaded_release: Callable[[Any], None] | None = None,
                 direct_stream: Any = None,
                 archive_queue: Any = None,
                 ) -> None:
        """``read_positions()``: ``(read position, per shard)`` in one read, callable
        from any thread without the rollout executor (module doc, staged full releases;
        None: nothing read yet). When given, every release records it instead of
        ``read_position`` / ``read_shards`` and their ``_from_thread`` variants.
        ``read_trained(version)``: the buffer position the policy ``version`` is
        trained up to (``BatchReader.trained_before``), read on the caller's thread
        at the publication and recorded as the release's ``buffer_trained``.
        ``manifest``: every release record's ``manifest`` (``PolicyRelease``:
        the partial-experts selection of a Kimi-K3.1 run). ``delta``: staged releases go out as bf16 deltas along this chain
        (``policy_release`` module doc, delta releases). ``read_shards``: the
        trainer's read position per sampler shard (None
        without merged shards), released with every policy for the samplers'
        backlog caps. Synced trainers (:mod:`yeto.rl.engine.merged_release`):
        ``version_of(state)`` is the merged version to release (default: the
        policy version), ``guard`` keeps the release versions increasing and
        ``origin(state)`` is the release record's ``origin``.
        ``read_position_from_thread`` / ``read_shards_from_thread``: the same reads,
        callable from the upload thread (default: ``read_position`` / ``read_shards``).
        ``resumed_base``: a relaunched single trainer's vK (module doc, relaunch):
        versions up to it are the store's already and are not released again.
        ``base_fingerprint``: this trainer's v0 is the base checkpoint the samplers
        start on, and this is that checkpoint's ``checkpoint_fingerprint`` (a synced
        trainer that loaded it: no release, no warm start, full weights). Its first
        release, when it is v0, says so in ``origin`` (``base_checkpoint`` True and
        the fingerprint), and a sampler that started from a checkpoint of the same
        fingerprint adopts it without a load (``PolicyFollower.same_weights``). A
        single trainer releases nothing for v0 (``skip_base``).
        ``uploader(staged)``: called on the caller's thread after each staged export;
        a callable it returns uploads that release by node
        (``PolicyReleaseStore.release_staged(uploader=...)``), None: one put.
        ``baselines``: the node baselines of staged releases (default: on the staging
        directory, kept with a delta chain or for an MXFP4 release); each staged release
        is settled through it once ``rl_policy_released`` is out and carries its flips, or
        reports them in ``rl_policy_flips`` after the settlement when the measurement was
        still running (``release_baseline``).
        ``loaded_release(state)``: called with the first published state, before it reaches
        the engines or the store (a trainer that loaded a release checks its weights
        against it, :class:`LoadedReleaseCheck`); it raises to stop the trainer."""
        if (staging is None) != (releaser is None):
            raise ValueError("staging and releaser go together")
        if int(release_every) < 1:
            raise ValueError("release_every must be >= 1")
        if skip_busy and releaser is None:
            raise ValueError("skip_busy needs staged releases (a background releaser)")
        # Fewer releases (module doc, release cadence): every release_every-th version,
        # and (skip_busy) none while the previous upload is still in flight. A version
        # not released waits in _pending; drain_releases releases the last one.
        self.release_every = int(release_every)
        self.skip_busy = bool(skip_busy)
        self._pending: tuple[Any, float] | None = None
        if delta is not None and staging is None:
            raise ValueError("delta releases need staged releases")
        self.delta = delta
        self.read_position_from_thread = read_position_from_thread or read_position
        self.read_shards_from_thread = read_shards_from_thread or read_shards
        self.version_of = version_of or (lambda state: int(state.policy_version))
        self.guard = guard
        self.origin = origin
        self.inner = inner
        self.releases = releases
        self.export = export
        self.read_position = read_position
        self.read_shards = read_shards
        self.read_trained = read_trained
        self.read_positions = read_positions
        self.emit = emit
        self.weights = weights
        self.staging = None if staging is None else Path(staging)
        self.releaser = releaser
        self.skip_base = bool(skip_base)
        self.base_fingerprint = base_fingerprint or None
        self.resumed_base = None if resumed_base is None else int(resumed_base)
        self.timer = timer
        self.manifest = None if manifest is None else dict(manifest)
        self.uploader = uploader
        if baselines is None and self.staging is not None:
            baselines = ReleaseBaselines(self.staging, delta=delta is not None)
        self.baselines = baselines
        self.loaded_release = loaded_release
        self.direct_stream = direct_stream
        self.archive_queue = archive_queue

    def _engine_checksum(self) -> str | None:
        checksums = getattr(self.inner, "last_engine_checksums", None)
        if not isinstance(checksums, dict):
            return None
        return weight_view_digest(list(checksums.values()), lora=self.weights == LORA)

    def publish(self, state: Any, **kwargs: Any) -> Any:
        if self.loaded_release is not None:  # the first publication: the weights the trainer loaded
            check, self.loaded_release = self.loaded_release, None
            check(state)
        if self.releaser is not None and not self.releaser.busy:
            # A staged upload that already failed stops the trainer here, at every
            # publish: a cadence skip (release_every) never waits for the releaser,
            # so the error would stay hidden while the samplers stay on an old release.
            self.releaser.wait()
        started = self.timer()
        result = self.inner.publish(state, **kwargs)
        publish_s = round(self.timer() - started, 3)  # the trainer's own engines
        version = int(self.version_of(state))
        reason = self._cadence_skip(version)
        if reason is not None:
            self._pending = (state, publish_s)
            self.emit("rl_policy_release_skipped", policy_version=version,
                      local_version=int(state.policy_version), latest_version=None, reason=reason,
                      release_every=self.release_every)
            return result
        self._pending = None
        self._release(state, publish_s)
        return result

    def _cadence_skip(self, version: int) -> str | None:
        """Why ``version`` is not released now (None: release it)."""
        if self.release_every > 1 and version % self.release_every != 0:
            return "release_every"
        if self.skip_busy and self.releaser is not None and self.releaser.busy:
            return "upload_in_flight"  # latest wins: the trainer never waits for an upload
        return None

    def _release(self, state: Any, publish_s: float) -> None:
        # an upload in flight ends first: the store is read below, and releases stay in order
        waited_s = 0.0 if self.releaser is None else round(self.releaser.wait(), 3)
        version = int(self.version_of(state))
        if self.guard is not None:
            latest = self.releases.latest()
            if self.guard.check(version, None if latest is None else latest.version) == "stale":
                self.emit("rl_policy_release_skipped", policy_version=version,
                          local_version=int(state.policy_version),
                          latest_version=None if latest is None else latest.version,
                          reason="not_newer_than_latest")
                return
        if self.resumed_base is not None and version <= self.resumed_base:
            # the store holds vK already and nothing newer is trained yet: releasing it
            # would give vK a second set of weights (module doc, relaunch)
            self.emit("rl_policy_release_skipped", policy_version=version,
                      local_version=int(state.policy_version), latest_version=self.resumed_base,
                      reason="resumed_base_version")
            return
        if self.skip_base and version == BASE_POLICY_VERSION and self.releases.latest() is None:
            self.emit("rl_policy_release_skipped", policy_version=version,
                      local_version=int(state.policy_version), latest_version=None,
                      reason="base_policy")
            return
        origin = None if self.origin is None else self.origin(state)
        if (self.base_fingerprint is not None and version == BASE_POLICY_VERSION
                and int(state.policy_version) == 0 and self.releases.latest() is None):
            origin = {**(origin or {}), BASE_CHECKPOINT_KEY: True, BASE_FINGERPRINT_KEY: self.base_fingerprint}
        fields = {"weights": self.weights, "engine_checksum": self._engine_checksum(),
                  "origin": origin,
                  "manifest": self.manifest,
                  # read now, on this thread: a staged upload ends rounds later
                  "buffer_trained": None if self.read_trained is None else self.read_trained(version)}
        policy_hash = state.policy_tensor_hash()
        event = {"policy_version": version, "local_version": int(state.policy_version),
                 "publish_s": publish_s}
        if self.staging is None:
            position, shards = self._positions(self.read_position, self.read_shards)
            release = self.releases.release(version, policy_hash,
                                            lambda directory: self.export(version, directory),
                                            buffer_selected=position, buffer_shards=shards, **fields)
            self._emit_released(release, event, self.releases.last_timings)
            return
        planned: tuple[int, str] | None = None
        if self.direct_stream is not None:
            planned = self.releases.plan_next_release(version, policy_hash)
            if planned is None:
                return
        staged = self._stage(version)
        base = None if self.delta is None else self.delta.base()
        baseline = self.baselines.stamp  # the release this one's flips are counted against
        stream_session: Any = None
        if self.direct_stream is not None:
            assert planned is not None
            prepare = getattr(self.direct_stream, "prepare", None)
            if callable(prepare):
                encode_hint = node_encoding(base) if (self.weights == FULL and (base is not None or self.delta is not None)) else None
                stream_session = prepare(
                    seq=planned[0],
                    version=version,
                    path=planned[1],
                    policy_hash=policy_hash,
                    staged=staged,
                    encode=encode_hint,
                    baseline=self.baselines.expected(),
                )
            else:
                stream_session = self.direct_stream
        export_started = self.timer()
        try:
            self.export(version, staged)
            by_node = None if self.uploader is None else self.uploader(staged)
        except BaseException:
            if stream_session is not None:
                abort = getattr(stream_session, "abort", None)
                if callable(abort):
                    try:
                        abort(reason="export_failed")
                    except Exception:  # noqa: BLE001 - never mask the export error
                        pass
            self.baselines.finish(staged, None, None)  # nothing published: every pending copy goes
            raise
        stage = {"wait_previous_s": waited_s, "stage_export_s": round(self.timer() - export_started, 3)}
        is_by_node_export = by_node is not None or staged in getattr(self.baselines, "_nodes", ())

        def positions() -> tuple[int | None, dict[str, int] | None]:
            return self._positions(self.read_position_from_thread, self.read_shards_from_thread)

        def upload() -> None:
            measuring = self.baselines.measure_flips(staged)  # the census now, the flips beside the upload
            release = None
            try:
                # The full releases of a delta chain carry each file's sha256
                extra_release_kwargs: dict[str, Any] = {}
                if stream_session is not None:
                    queue = self.archive_queue if self.archive_queue is not None else getattr(stream_session, "archive_queue", None)
                    default_mode = str(getattr(getattr(queue, "mode", None), "value", "off")) if queue is not None else "off"
                    archive_mode = str(getattr(stream_session, "archive_mode", default_mode) or default_mode)
                    extra_release_kwargs["direct_stream"] = stream_session
                    extra_release_kwargs["archive_mode"] = archive_mode
                    if queue is not None:
                        extra_release_kwargs["archive_queue"] = queue
                    if by_node is not None and archive_mode == "sync":
                        extra_release_kwargs["uploader"] = by_node
                elif by_node is not None:
                    extra_release_kwargs["uploader"] = by_node
                release = self.releases.release_staged(version, policy_hash, staged,
                                                       position=positions, delta_base=base,
                                                       digest_full=self.delta is not None,
                                                       **extra_release_kwargs,
                                                       **fields)
                if release is not None:
                    flips = measuring.collect()  # never waits: a measurement still running is pending
                    delta = release.delta
                    nodes = getattr(self.releases, "last_node_upload", None) if (by_node is not None or stream_session is not None) else None
                    direct_meta = getattr(self.releases, "last_direct_stream", None) if stream_session is not None else None
                    self._emit_released(release, {**event, "staged": True,
                                                  "visible_at": self.releases.last_visible_at,
                                                  "delta_base_seq": None if delta is None else delta["base_seq"],
                                                  "delta_ratio": None if delta is None else delta["ratio"],
                                                  "delta_files": None if delta is None else delta_files(delta["files"]),
                                                  **({"node_uploads": nodes} if nodes else {}),
                                                  **(dict(direct_meta) if isinstance(direct_meta, Mapping) else {}),
                                                  **self.baselines.flip_fields(flips, baseline)},
                                        {**stage, **self.releases.last_timings})
            except BaseException:
                if stream_session is not None:
                    abort = getattr(stream_session, "abort", None)
                    if callable(abort):
                        try:
                            abort(reason="release_failed")
                        except Exception:  # noqa: BLE001 - never mask the release error
                            pass
                raise
            finally:
                # after LATEST: a pending measurement ends first (waited for, bounded; stopped when
                # nothing was published), then the copies become the baselines or go (release_baseline)
                kept = self.baselines.finish(staged, release, measuring.census, measuring)
                if self.delta is not None and kept is not None:
                    self.delta.advance(release, kept)  # a single writer's delta base is its baseline
                elif self.delta is not None and is_by_node_export and release is not None:
                    # each node's delta base is its own baseline: a node that holds no copy
                    # of this release sends its files whole (release_nodes)
                    self.delta.advance(release, self.baselines.root / CURRENT)
            if release is not None and measuring.final is not None:
                self._emit_flips(release, self.baselines.flip_fields(measuring.final, baseline),
                                 measuring.waited_s)

        self.releaser.submit(upload, label=f"v{version}")
        return

    def _positions(self, read_position: Callable[[], int | None],
                   read_shards: Callable[[], dict[str, int] | None] | None
                   ) -> tuple[int | None, dict[str, int] | None]:
        """The trainer's buffer read position (and per shard) for a release record."""
        if self.read_positions is not None:
            position, shards = self.read_positions() or (None, None)
        else:
            position = read_position()
            shards = read_shards() if read_shards is not None and position is not None else None
        if position is None:  # nothing read yet in this process: keep the last known positions
            latest = self.releases.latest()
            position = None if latest is None else latest.buffer_selected
            shards = None if latest is None else latest.buffer_shards
        return position, shards

    def _stage(self, version: int) -> Path:
        """A new, empty staging directory for ``version`` (earlier ones of it removed)."""
        self.staging.mkdir(parents=True, exist_ok=True)
        for old in self.staging.glob(f"v{int(version)}-*"):
            shutil.rmtree(old, ignore_errors=True)
        return Path(tempfile.mkdtemp(prefix=f"v{int(version)}-", dir=self.staging))

    def _emit_released(self, release: PolicyRelease | None, event: dict[str, Any],
                       timings: dict[str, float]) -> None:
        if release is None:
            return
        self.emit("rl_policy_released", seq=release.seq, origin=release.origin,
                  policy_hash=release.policy_hash, buffer_selected=release.buffer_selected,
                  buffer_trained=release.buffer_trained,
                  weights=release.weights, sha256=release.sha256,
                  engine_checksum=release.engine_checksum, released_at=release.released_at,
                  release_timings=timings, latest_source=self.releases.last_latest_source,
                  release_bytes=sum((release.files or {}).values()),
                  # directories of stopped uploads this release pruned (policy_release module doc)
                  orphans_removed=list(getattr(self.releases, "last_orphans_removed", None) or []),
                  **event)

    def _emit_flips(self, release: PolicyRelease, fields: dict[str, Any], waited_s: float | None) -> None:
        """The flips of ``release`` whose measurement was still running at its release
        (``rl_policy_released`` said pending): the same fields, by seq. ``flips_wait_s``: how
        long the settlement of its copies waited for it."""
        if fields:
            self.emit(FLIPS_EVENT, seq=release.seq, path=release.path, policy_version=release.version,
                      flips_wait_s=waited_s, **fields)

    def drain_releases(self) -> None:
        """Release the last version a cadence skipped (the trained policy always
        reaches the store at the end of a run), then wait for the staged release in
        flight (the driver calls it before the run ends); raises its error."""
        if self._pending is not None:
            state, publish_s = self._pending
            self._pending = None
            self._release(state, publish_s)
        if self.releaser is not None:
            self.releaser.drain()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class GateVersionPublisher:
    """A synced trainer's publisher (:mod:`yeto.rl.engine.merged_release`): after
    each publish, the island's buffer reader gates ``max_policy_age`` on the merged
    version (``set_gate_version(version)``). Every other attribute is the wrapped
    publisher's."""

    def __init__(self, inner: Any, set_gate_version: Callable[..., Any],
                 version_of: Callable[[Any], int], *, with_state: bool = False) -> None:
        self.inner = inner
        self.set_gate_version = set_gate_version
        self.version_of = version_of
        self.with_state = with_state  # set_gate_version(version, state)
        self.gate_version: int | None = None  # the last gate set (the driver's policy-age basis)

    def publish(self, state: Any, **kwargs: Any) -> Any:
        result = self.inner.publish(state, **kwargs)
        self.gate_version = int(self.version_of(state))
        if self.with_state:
            self.set_gate_version(self.gate_version, state)
        else:
            self.set_gate_version(self.gate_version)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


TRAINER_PROBE_ENV = "YETO_RL_TRAINER_PROBE_S"  # seconds between trainer rank probes; 0: off
DEFAULT_TRAINER_PROBE_S = 30.0


def trainer_probe_s(environ: Any = None) -> float | None:
    """Seconds between the driver's liveness probes of the train ranks while a trainer
    island waits for its batch (``IslandDriver.trainer_probe_s``): :data:`TRAINER_PROBE_ENV`,
    default :data:`DEFAULT_TRAINER_PROBE_S`; None when it is 0 (no probe)."""
    env = os.environ if environ is None else environ
    raw = (env.get(TRAINER_PROBE_ENV) or "").strip()
    value = DEFAULT_TRAINER_PROBE_S if not raw else float(raw)
    if value < 0:
        raise ValueError(f"{TRAINER_PROBE_ENV}={raw!r}: expected seconds >= 0")
    return value or None


DIRECT_STREAM_WIRED_EVENT = "rl_policy_direct_stream_wired"
DIRECT_STREAM_PLUGIN_UNAVAILABLE_EVENT = "rl_policy_direct_stream_plugin_unavailable"
DIRECT_STREAM_RANK_ENV_UNEXPORTED_EVENT = "rl_policy_direct_stream_rank_env_unexported"
EXPORT_RANK_DIRECT_STREAM_ENV = "yeto.rl.adapters.miles.sampler_island.export_rank_direct_stream_env"
DEFAULT_DIRECT_STREAM_PARALLEL_STREAMS = 4
MAX_DIRECT_STREAM_PARALLEL_STREAMS = 16
DEFAULT_DIRECT_STREAM_LATE_JOINER_GRACE_S = 15.0


def export_rank_direct_stream_env(_actor: Any, *, env: Mapping[str, str]) -> dict[str, str]:
    """Trainer-rank plugin applying direct-stream fabric env vars inside each rank actor."""
    applied: dict[str, str] = {}
    for key, value in env.items():
        if value is not None:
            k, v = str(key), str(value)
            os.environ[k] = v
            applied[k] = v
    return applied


def _import_fabric_delta_hooks() -> Any:
    """Import ``yeto_miles_plugins.fabric_delta_hooks``, checking the in-repo plugin tree if uninstalled."""
    try:
        return importlib.import_module("yeto_miles_plugins.fabric_delta_hooks")
    except ModuleNotFoundError:
        plugin_pkg_root = Path(__file__).resolve().parents[4] / "packages" / "yeto-miles-plugins"
        if (plugin_pkg_root / "yeto_miles_plugins" / "fabric_delta_hooks.py").is_file():
            root_str = str(plugin_pkg_root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return importlib.import_module("yeto_miles_plugins.fabric_delta_hooks")
        raise


def _is_yeto_fabric_hook_path(hook_path: str) -> bool:
    clean = hook_path.strip()
    if not clean:
        return False
    return "fabric_delta_hooks" in clean or clean.startswith("yeto_miles_plugins.")


def _parse_zone_seeds_env(raw: str) -> dict[str, tuple[str, ...]]:
    text = raw.strip()
    if not text:
        return {}
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError(f"zone seeds JSON must be an object, got {type(parsed).__name__}")
        out: dict[str, tuple[str, ...]] = {}
        for zone, peers in parsed.items():
            if isinstance(peers, str):
                items = tuple(p.strip() for p in peers.split(",") if p.strip())
            elif isinstance(peers, Sequence):
                items = tuple(str(p).strip() for p in peers if str(p).strip())
            else:
                items = ()
            if items:
                out[str(zone)] = items
        return out
    peers = tuple(p.strip() for p in text.split(",") if p.strip())
    return {"default": peers} if peers else {}


def _optional_trainer_fabric_client(environ: Mapping[str, str]) -> Any:
    bridge_unix = str(environ.get("YETO_FABRIC_BRIDGE_UNIX") or "").strip() or None
    bridge_tcp_raw = str(environ.get("YETO_FABRIC_BRIDGE_TCP") or "").strip() or None
    admin_url = str(environ.get("YETO_FABRIC_ADMIN_URL") or "").strip() or None
    if not bridge_unix and not bridge_tcp_raw:
        return None
    from yeto.fabric_client import FabricClient  # noqa: PLC0415

    tcp_addr: tuple[str, int] | None = None
    if bridge_tcp_raw:
        host, _, port_s = bridge_tcp_raw.rpartition(":")
        if not host or not port_s.isdigit():
            raise SampleBufferRolloutError(
                f"invalid YETO_FABRIC_BRIDGE_TCP {bridge_tcp_raw!r}: expected host:port"
            )
        tcp_addr = (host.strip("[]"), int(port_s))
    return FabricClient(
        bridge_unix_path=bridge_unix,
        bridge_tcp_addr=tcp_addr,
        admin_url=admin_url,
    )


class FabricDirectStreamPublisher:
    """Trainer-side direct weight streaming publisher over ``yeto-fabric``.

    Wires :class:`~yeto.rl.engine.weight_stream_fabric.FabricWeightStreamTransport`,
    :class:`~yeto.rl.engine.weight_stream.DirectStreamSender`, and
    :class:`~yeto.rl.engine.weight_archive.AsyncArchiveQueue` for both upstream
    Miles ``--custom-update-weight-post-write-path`` hook mode and legacy
    staged / ``by-node`` release modes.
    """

    def __init__(
        self,
        *,
        transport: Any,
        sender: Any,
        archive_queue: Any,
        releases: PolicyReleaseStore,
        run_id: str,
        sender_node_id: str,
        archive_mode: str = "async",
        chunk_bytes: int = 8 * 1024 * 1024,
        hash_alg: str = "sha256",
        fanout: int = 2,
        parallel_streams: int = DEFAULT_DIRECT_STREAM_PARALLEL_STREAMS,
        late_joiner_grace_s: float = DEFAULT_DIRECT_STREAM_LATE_JOINER_GRACE_S,
        upstream_hook_mode: bool = False,
        by_node: bool = False,
        seed_targets: Mapping[str, Sequence[str]] | Callable[[], Mapping[str, Sequence[str]]] | None = None,
        shares_provider: Callable[[], Any] | None = None,
        environ: Mapping[str, str] | None = None,
        stream_timeout_s: float = 30.0,
    ) -> None:
        self.transport = transport
        self.sender = sender
        self.archive_queue = archive_queue
        self.releases = releases
        self.run_id = str(run_id)
        self.sender_node_id = str(sender_node_id)
        self.archive_mode = str(archive_mode)
        self.chunk_bytes = int(chunk_bytes)
        self.hash_alg = str(hash_alg)
        self.fanout = int(fanout)
        self.parallel_streams = int(parallel_streams)
        self.late_joiner_grace_s = float(late_joiner_grace_s)
        self.upstream_hook_mode = bool(upstream_hook_mode)
        self.by_node = bool(by_node)
        self.mode = "upstream_hook" if self.upstream_hook_mode else ("by_node" if self.by_node else "staged")
        self._seed_targets = seed_targets
        self._shares_provider = shares_provider
        self._environ = dict(environ or {})
        self.stream_timeout_s = float(stream_timeout_s)
        self.upstream_hook_env: dict[str, str] = {}
        self._upstream_pushed: dict[tuple[int, str], dict[str, Any]] = {}
        self._post_write_runtime: Any = None
        self._fabric_delta_hooks_mod: Any = None

    def record_upstream_push(
        self,
        seq: int,
        path: str,
        files: Mapping[str, int],
        *,
        wan_bytes: int = 0,
        fanout_bytes: int = 0,
        ready_nodes: int = 0,
        fallback_reason: str | None = None,
    ) -> None:
        """Record files already streamed by upstream Miles post-write hooks."""
        self._upstream_pushed[(int(seq), str(path))] = {
            "files": {str(k): int(v) for k, v in files.items()},
            "wan_bytes": int(wan_bytes),
            "fanout_bytes": int(fanout_bytes),
            "ready_nodes": int(ready_nodes),
            "fallback_reason": fallback_reason,
        }

    def resolve_zone_seeds(self) -> dict[str, tuple[str, ...]]:
        """Discover target Seed engine IDs per ``pool_zone``."""
        if callable(self._seed_targets):
            raw = self._seed_targets()
            return {str(z): tuple(str(s) for s in seeds if s) for z, seeds in raw.items() if seeds}
        if isinstance(self._seed_targets, Mapping):
            return {
                str(z): tuple(str(s) for s in seeds if s)
                for z, seeds in self._seed_targets.items()
                if seeds
            }
        env_raw = (
            self._environ.get("YETO_FABRIC_ZONE_SEEDS_JSON")
            or self._environ.get("YETO_DIRECT_STREAM_SEEDS")
            or ""
        )
        if env_raw.strip():
            return _parse_zone_seeds_env(env_raw)
        try:
            from yeto.rl.engine.engine_registry import EngineRecord, UP, read_records  # noqa: PLC0415
            from yeto.rl.engine.weight_fanout import build_pool_topology_from_records  # noqa: PLC0415

            records: list[EngineRecord] = []
            for _key, doc in read_records(self.releases.store):
                if not isinstance(doc, Mapping):
                    continue
                try:
                    rec = EngineRecord.parse(doc)
                except Exception:  # noqa: BLE001
                    continue
                if rec.state == UP:
                    records.append(rec)
            if records:
                topo = build_pool_topology_from_records(records, fanout=self.fanout)
                return {z: zt.seeds for z, zt in topo.zones.items() if zt.seeds}
        except Exception:  # noqa: BLE001 - discovery failure degrades cleanly to fallback
            pass
        return {}

    def prepare(
        self,
        *,
        seq: int,
        version: int,
        path: str,
        policy_hash: str,
        staged: Path,
        encode: Mapping[str, Any] | None = None,
        baseline: Mapping[str, Any] | None = None,
    ) -> "_FabricDirectReleaseSession":
        from yeto.rl.engine.weight_stream import ReleaseKey  # noqa: PLC0415

        _ = (staged, encode, baseline)
        rk = ReleaseKey(seq=int(seq), version=int(version), path=str(path), policy_hash=str(policy_hash))
        return _FabricDirectReleaseSession(self, rk)

    def close(self) -> None:
        if self._fabric_delta_hooks_mod is not None and self._post_write_runtime is not None:
            try:
                if self._fabric_delta_hooks_mod.get_post_write_runtime() is self._post_write_runtime:
                    self._fabric_delta_hooks_mod.configure_post_write_runtime(None)
            except Exception:  # noqa: BLE001
                pass
            self._post_write_runtime = None
        close_t = getattr(self.transport, "close", None)
        if callable(close_t):
            close_t()


class _FabricDirectReleaseSession:
    """Per-release session driving direct push, manifest commit, and archive telemetry."""

    def __init__(self, parent: FabricDirectStreamPublisher, release_key: Any) -> None:
        self._parent = parent
        self.release_key = release_key
        self.archive_mode = parent.archive_mode
        self.archive_queue = parent.archive_queue
        self._pushers: list[Any] = []
        self._active_zone_seeds: dict[str, str] = {}
        self._wan_bytes: int = 0
        self._fanout_bytes: int = 0
        self._direct_ready_nodes: int = 0
        self._zones_total: int = 0
        self._zones_succeeded: int = 0
        self._fallback_reason: str | None = None

    def push(
        self,
        seq: int,
        path: str,
        staged: Path,
        *,
        encode: Mapping[str, Any] | None,
        delta_base: Any,
        digest_full: bool,
    ) -> Any:
        from yeto.rl.engine.policy_release import RECORD, NodeUpload  # noqa: PLC0415
        from yeto.rl.engine.weight_stream import (  # noqa: PLC0415
            AuthenticationError,
            NodeStreamPusher,
            SendFileSpec,
            WeightStreamError,
            service_route,
        )

        _ = (delta_base, digest_full)
        upstream_key = (int(seq), str(path))
        if self._parent.upstream_hook_mode:
            # In upstream hook mode, Miles's per-rank --custom-update-weight-post-write-path
            # hook already streamed rank shards over WAN; never double-push staged weight files.
            # Only collect file sizes and bind active zone Seeds for metadata-only RELEASE_MANIFEST.
            if upstream_key in self._parent._upstream_pushed:
                rec = self._parent._upstream_pushed.pop(upstream_key)
                self._wan_bytes = int(rec["wan_bytes"])
                self._fanout_bytes = int(rec["fanout_bytes"])
                self._direct_ready_nodes = int(rec["ready_nodes"])
                self._fallback_reason = rec.get("fallback_reason")
                file_sizes = dict(rec["files"])
            else:
                file_sizes = {}
                for p in sorted(Path(staged).rglob("*")):
                    if p.is_file() and p.relative_to(staged) != Path(RECORD):
                        rel = p.relative_to(staged).as_posix()
                        if not rel.startswith("."):
                            file_sizes[rel] = p.stat().st_size
                if self._parent.by_node and self._parent._shares_provider is not None:
                    for share in self._parent._shares_provider() or ():
                        for rel, size in (getattr(share, "files", None) or {}).items():
                            file_sizes.setdefault(str(rel), int(size))
            zone_seeds = self._parent.resolve_zone_seeds()
            self._zones_total = len(zone_seeds)
            for zone, seeds in sorted(zone_seeds.items()):
                if seeds:
                    self._active_zone_seeds[zone] = seeds[0]
                    self._zones_succeeded += 1
            if not self._active_zone_seeds and self._direct_ready_nodes == 0:
                self._fallback_reason = self._fallback_reason or "channel_down"
            return NodeUpload(files=file_sizes)

        staged_files: list[tuple[str, Path]] = []
        file_sizes: dict[str, int] = {}
        for p in sorted(Path(staged).rglob("*")):
            if p.is_file() and p.relative_to(staged) != Path(RECORD):
                rel = p.relative_to(staged).as_posix()
                if not rel.startswith("."):
                    staged_files.append((rel, p))
                    file_sizes[rel] = p.stat().st_size

        if self._parent.by_node and self._parent._shares_provider is not None:
            shares = self._parent._shares_provider() or ()
            for share in shares:
                for rel, size in (getattr(share, "files", None) or {}).items():
                    file_sizes.setdefault(str(rel), int(size))

        zone_seeds = self._parent.resolve_zone_seeds()
        self._zones_total = len(zone_seeds)
        if not zone_seeds:
            self._fallback_reason = "channel_down"
            return NodeUpload(files=file_sizes)

        entries: dict[str, Any] | None = None
        sizes_out: dict[str, int] = dict(file_sizes)
        nodes_meta: dict[str, Any] = {}

        for zone, seeds in sorted(zone_seeds.items()):
            zone_ok = False
            for seed_id in seeds:
                route = service_route(self._parent.run_id, seed_id)
                try:
                    if encode is not None:
                        pusher_kw: dict[str, Any] = {
                            "peer_id": seed_id,
                            "service": route,
                            "run_id": self._parent.run_id,
                            "release_key": self.release_key,
                            "staged_dir": staged,
                            "sender_node_id": self._parent.sender_node_id,
                            "sender_role": "trainer",
                            "total_senders": 1,
                            "chunk_bytes": self._parent.chunk_bytes,
                            "hash_alg": self._parent.hash_alg,
                            "encode": encode,
                            "timeout_s": self._parent.stream_timeout_s,
                        }
                        if "max_parallel_streams" in inspect.signature(NodeStreamPusher.__init__).parameters:
                            pusher_kw["max_parallel_streams"] = self._parent.parallel_streams
                        pusher = NodeStreamPusher(self._parent.transport, **pusher_kw)
                        self._pushers.append(pusher)
                        for rel, fpath in staged_files:
                            pusher.submit_file(rel, fpath)
                        report = pusher.finish(raise_on_error=True)
                        self._wan_bytes += int(report.stats.bytes_sent)
                        sizes_out = dict(report.sizes)
                        if report.entries is not None:
                            entries = dict(report.entries)
                        nodes_meta[f"{self._parent.sender_node_id}->{seed_id}"] = {
                            "files": len(report.sizes),
                            "upload_s": round(report.push_s, 3),
                            "bytes": sum(report.sizes.values()),
                            **({"encode_s": round(report.encode_s, 3), "reasons": dict(report.reasons)}
                               if report.entries is not None else {}),
                        }
                    else:
                        specs = [SendFileSpec(file_name=rel, local_path=fpath) for rel, fpath in staged_files]
                        push_kw: dict[str, Any] = {
                            "peer_id": seed_id,
                            "service": route,
                            "run_id": self._parent.run_id,
                            "release_key": self.release_key,
                            "files": specs,
                            "manifest_record": None,
                            "total_senders": 1,
                            "timeout_s": self._parent.stream_timeout_s,
                        }
                        if "max_parallel_streams" in inspect.signature(self._parent.sender.push_release).parameters:
                            push_kw["max_parallel_streams"] = self._parent.parallel_streams
                        stats = self._parent.sender.push_release(**push_kw)
                        self._wan_bytes += int(stats.bytes_sent)
                        nodes_meta[f"{self._parent.sender_node_id}->{seed_id}"] = {
                            "files": len(specs),
                            "bytes": int(stats.bytes_sent),
                            "chunks_sent": int(stats.chunks_sent),
                        }
                    self._active_zone_seeds[zone] = seed_id
                    self._zones_succeeded += 1
                    zone_ok = True
                    break
                except AuthenticationError:
                    raise
                except (OSError, EOFError, WeightStreamError):
                    continue
            if not zone_ok:
                self._fallback_reason = "channel_down"

        return NodeUpload(files=sizes_out, entries=entries, nodes=nodes_meta or None)

    def commit_manifest(self, record: PolicyRelease) -> dict[str, Any]:
        from yeto.rl.engine.weight_stream import (  # noqa: PLC0415
            AuthenticationError,
            WeightStreamError,
            service_route,
        )

        record_dict = asdict(record)
        for _zone, seed_id in sorted(self._active_zone_seeds.items()):
            route = service_route(self._parent.run_id, seed_id)
            try:
                self._parent.sender.push_release(
                    peer_id=seed_id,
                    service=route,
                    run_id=self._parent.run_id,
                    release_key=self.release_key,
                    files=(),
                    manifest_record=record_dict,
                    total_senders=1,
                    timeout_s=self._parent.stream_timeout_s,
                )
                self._direct_ready_nodes += 1
            except AuthenticationError:
                raise
            except (OSError, EOFError, WeightStreamError):
                self._fallback_reason = self._fallback_reason or "channel_down"

        hit_rate = (
            round(self._direct_ready_nodes / self._zones_total, 4)
            if self._zones_total > 0
            else 0.0
        )
        if self.archive_queue is not None:
            rec_fn = getattr(self.archive_queue, "record_transfer_telemetry", None)
            if callable(rec_fn):
                rec_fn(
                    seq=int(record.seq),
                    version=int(record.version),
                    direct_hit_rate=hit_rate,
                    wan_bytes=self._wan_bytes,
                    fanout_bytes=self._fanout_bytes,
                    fallback_reason=self._fallback_reason,
                )
        return {
            "delivery_mode": "direct_stream",
            "direct_stream_mode": self._parent.mode,
            "direct_stream_bytes": self._wan_bytes,
            "wan_bytes": self._wan_bytes,
            "p2p_bytes": self._fanout_bytes,
            "fanout_bytes": self._fanout_bytes,
            "direct_ready_nodes": self._direct_ready_nodes,
            "direct_hit_rate": hit_rate,
            "fallback_reason": self._fallback_reason,
            "parallel_streams": self._parent.parallel_streams,
            "late_joiner_grace_s": self._parent.late_joiner_grace_s,
            "archive_mode": self.archive_mode,
        }

    def abort(self, *, reason: str = "aborted") -> None:
        for pusher in self._pushers:
            try:
                pusher.abort(reason=reason)
            except Exception:  # noqa: BLE001
                pass


def build_direct_stream_wiring(
    config: Any,
    *,
    miles_args: Any,
    releases: PolicyReleaseStore,
    emit: Callable[..., None],
    staging: Path | None,
    chain: DeltaChain | None,
    by_node: bool,
    environ: Mapping[str, str],
    direct_stream: Any = None,
    archive_queue: Any = None,
    transport: Any = None,
    fabric_client: Any = None,
    seed_targets: Mapping[str, Sequence[str]] | Callable[[], Mapping[str, Sequence[str]]] | None = None,
    shares_provider: Callable[[], Any] | None = None,
    actor_model: Any = None,
    runner: Any = None,
) -> tuple[Any, Any]:
    """Instantiate production ``FabricWeightStreamTransport`` + ``DirectStreamSender`` +
    ``AsyncArchiveQueue`` when ``--rl-release-direct-stream`` is opted in.

    Default-off path returns ``(direct_stream, archive_queue)`` untouched with zero
    extra imports or side effects.
    """
    enabled = bool(getattr(config, "release_direct_stream", False))
    if not enabled:
        return direct_stream, archive_queue

    from yeto.rl.engine.weight_archive import AsyncArchiveQueue  # noqa: PLC0415
    from yeto.rl.engine.weight_stream import DirectStreamSender, PeerIdentity  # noqa: PLC0415
    from yeto.rl.engine.weight_stream_fabric import FabricWeightStreamTransport  # noqa: PLC0415

    archive_mode = str(getattr(config, "release_store_archive", "async") or "async")
    archive_max_pending = max(1, int(getattr(config, "release_archive_max_pending", 2) or 2))
    chunk_mib = int(getattr(config, "release_stream_chunk_mib", 8) or 8)
    chunk_bytes = chunk_mib * (1 << 20)
    hash_alg = str(getattr(config, "release_stream_hash", "sha256") or "sha256")
    fanout = int(getattr(config, "release_stream_fanout", 2) or 2)

    raw_parallel = getattr(miles_args, "rl_direct_stream_parallel_streams", None)
    if raw_parallel is None:
        raw_parallel = (
            environ.get("YETO_FABRIC_MAX_PARALLEL_STREAMS")
            or environ.get("YETO_DIRECT_STREAM_PARALLEL_STREAMS")
            or DEFAULT_DIRECT_STREAM_PARALLEL_STREAMS
        )
    if isinstance(raw_parallel, bool):
        raise ValueError(
            f"--rl-direct-stream-parallel-streams must be an integer in "
            f"1..{MAX_DIRECT_STREAM_PARALLEL_STREAMS}, got {raw_parallel!r}"
        )
    if isinstance(raw_parallel, str):
        try:
            parallel_streams = int(raw_parallel.strip())
        except ValueError as exc:
            raise ValueError(
                f"--rl-direct-stream-parallel-streams must be an integer in "
                f"1..{MAX_DIRECT_STREAM_PARALLEL_STREAMS}, got {raw_parallel!r}"
            ) from exc
    elif isinstance(raw_parallel, int):
        parallel_streams = raw_parallel
    else:
        raise ValueError(
            f"--rl-direct-stream-parallel-streams must be an integer in "
            f"1..{MAX_DIRECT_STREAM_PARALLEL_STREAMS}, got {raw_parallel!r}"
        )
    if not 1 <= parallel_streams <= MAX_DIRECT_STREAM_PARALLEL_STREAMS:
        raise ValueError(
            f"--rl-direct-stream-parallel-streams must be in "
            f"1..{MAX_DIRECT_STREAM_PARALLEL_STREAMS}, got {parallel_streams!r}"
        )

    raw_grace = getattr(miles_args, "rl_direct_stream_late_joiner_grace_s", None)
    if raw_grace is None:
        env_grace = (
            environ.get("YETO_FABRIC_LATE_JOINER_GRACE_S")
            or environ.get("YETO_DIRECT_STREAM_LATE_JOINER_GRACE_S")
        )
        raw_grace = DEFAULT_DIRECT_STREAM_LATE_JOINER_GRACE_S if env_grace is None else env_grace
    if isinstance(raw_grace, bool):
        raise ValueError(
            f"--rl-direct-stream-late-joiner-grace-s must be a finite number >= 0, got {raw_grace!r}"
        )
    try:
        late_joiner_grace_s = float(raw_grace)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"--rl-direct-stream-late-joiner-grace-s must be a finite number >= 0, got {raw_grace!r}"
        ) from exc
    if not math.isfinite(late_joiner_grace_s) or late_joiner_grace_s < 0.0:
        raise ValueError(
            f"--rl-direct-stream-late-joiner-grace-s must be >= 0 and finite, got {raw_grace!r}"
        )

    upstream_hook_mode = bool(
        getattr(miles_args, "custom_update_weight_post_write_path", None)
        or str(environ.get("YETO_DIRECT_STREAM_MODE") or "").strip().lower() == "upstream_hook"
    )
    run_id = (
        str(environ.get("YETO_FABRIC_RUN_ID") or environ.get("YETO_RUN_ID") or "").strip()
        or str(getattr(miles_args, "yeto_run_id", "") or "").strip()
        or f"run-{os.getpid()}"
    )
    sender_node_id = (
        str(environ.get("YETO_NODE_ID") or environ.get("YETO_FABRIC_NODE_ID") or "").strip()
        or socket.gethostname()
        or "trainer-0"
    )
    cluster_id = str(environ.get("YETO_CLUSTER_ID") or "trainer").strip() or "trainer"

    if archive_queue is None:
        snap_root = None if staging is None else (Path(staging) / ".archive-snapshots")
        raw_mbps = environ.get("YETO_ARCHIVE_MAX_MBPS")
        max_mbps = float(raw_mbps) if raw_mbps else None
        raw_min_free = environ.get("YETO_ARCHIVE_MIN_FREE_BYTES")
        min_free_bytes = int(raw_min_free) if raw_min_free else 0
        raw_max_disk = environ.get("YETO_ARCHIVE_MAX_DISK_BYTES")
        max_disk_bytes = int(raw_max_disk) if raw_max_disk else None

        def _on_archive_event(ev: dict[str, Any]) -> None:
            emit(ev["event"], **{k: v for k, v in ev.items() if k != "event"})

        archive_queue = AsyncArchiveQueue(
            releases,
            mode=archive_mode,
            snapshot_root=snap_root,
            max_pending=archive_max_pending,
            max_mbps=max_mbps,
            min_free_bytes=min_free_bytes,
            max_disk_bytes=max_disk_bytes,
            delta_chain=chain,
            on_event=_on_archive_event,
        )

    if direct_stream is None:
        if transport is None:
            client = fabric_client if fabric_client is not None else _optional_trainer_fabric_client(environ)
            local_ident = PeerIdentity(
                cluster_id=cluster_id,
                node_id=sender_node_id,
                run_id=run_id,
                role="trainer",
            )
            transport_kw: dict[str, Any] = {
                "run_id": run_id,
                "local_identity": local_ident,
                "client": client,
                "cluster_id": cluster_id,
            }
            if "max_parallel_streams" in inspect.signature(FabricWeightStreamTransport.__init__).parameters:
                transport_kw["max_parallel_streams"] = parallel_streams
            transport = FabricWeightStreamTransport(**transport_kw)

        sender_kw: dict[str, Any] = {
            "sender_node_id": sender_node_id,
            "sender_role": "trainer",
            "chunk_bytes": chunk_bytes,
            "hash_alg": hash_alg,
        }
        if "max_parallel_streams" in inspect.signature(DirectStreamSender.__init__).parameters:
            sender_kw["max_parallel_streams"] = parallel_streams
        sender = DirectStreamSender(transport, **sender_kw)

        direct_stream = FabricDirectStreamPublisher(
            transport=transport,
            sender=sender,
            archive_queue=archive_queue,
            releases=releases,
            run_id=run_id,
            sender_node_id=sender_node_id,
            archive_mode=archive_mode,
            chunk_bytes=chunk_bytes,
            hash_alg=hash_alg,
            fanout=fanout,
            parallel_streams=parallel_streams,
            late_joiner_grace_s=late_joiner_grace_s,
            upstream_hook_mode=upstream_hook_mode,
            by_node=by_node,
            seed_targets=seed_targets,
            shares_provider=shares_provider,
            environ=environ,
        )

        if upstream_hook_mode:
            hook_env: dict[str, str] = {
                "YETO_FABRIC_RUN_ID": run_id,
                "YETO_FABRIC_MAX_PARALLEL_STREAMS": str(parallel_streams),
                "YETO_FABRIC_LATE_JOINER_GRACE_S": str(late_joiner_grace_s),
                "YETO_FABRIC_HASH_ALG": hash_alg,
                "YETO_FABRIC_CHUNK_BYTES": str(chunk_bytes),
                "YETO_CLUSTER_ID": cluster_id,
            }
            resolved_seeds = direct_stream.resolve_zone_seeds()
            if resolved_seeds:
                hook_env["YETO_FABRIC_ZONE_SEEDS_JSON"] = json.dumps(
                    {z: list(s) for z, s in sorted(resolved_seeds.items())},
                    sort_keys=True,
                )
            for passthrough_key in (
                "YETO_FABRIC_BRIDGE_UNIX",
                "YETO_FABRIC_BRIDGE_TCP",
                "YETO_FABRIC_ADMIN_URL",
                "YETO_FABRIC_NODE_ID",
            ):
                val = str(environ.get(passthrough_key) or "").strip()
                if val:
                    hook_env[passthrough_key] = val

            direct_stream.upstream_hook_env = dict(hook_env)
            if isinstance(environ, MutableMapping):
                for k, v in hook_env.items():
                    environ.setdefault(k, v)
                if "YETO_FABRIC_ZONE_SEEDS_JSON" in hook_env:
                    environ["YETO_FABRIC_ZONE_SEEDS_JSON"] = hook_env["YETO_FABRIC_ZONE_SEEDS_JSON"]

            hook_cfg = {
                "run_id": run_id,
                "zone_seeds": {z: list(s) for z, s in sorted(resolved_seeds.items())},
                "max_parallel_streams": parallel_streams,
                "late_joiner_grace_s": late_joiner_grace_s,
                "hash_alg": hash_alg,
                "chunk_bytes": chunk_bytes,
                "bridge_unix_path": hook_env.get("YETO_FABRIC_BRIDGE_UNIX"),
                "bridge_tcp_addr": hook_env.get("YETO_FABRIC_BRIDGE_TCP"),
                "admin_url": hook_env.get("YETO_FABRIC_ADMIN_URL"),
            }
            try:
                existing_cfg = getattr(miles_args, "custom_update_weight_post_write_config", None)
                merged_cfg = {**(dict(existing_cfg) if isinstance(existing_cfg, Mapping) else {}), **hook_cfg}
                setattr(miles_args, "custom_update_weight_post_write_config", merged_cfg)
                setattr(miles_args, "yeto_rl_direct_stream_hook_env", dict(hook_env))
            except (AttributeError, TypeError):
                pass

            run_plugin = getattr(actor_model, "run_plugin", None)
            runner_run = getattr(runner, "run", None) if runner is not None else None
            if callable(run_plugin) and callable(runner_run):
                runner_run(run_plugin(EXPORT_RANK_DIRECT_STREAM_ENV, {"env": dict(hook_env)}))
            else:
                reason = (
                    "actor_model_missing"
                    if actor_model is None
                    else ("run_plugin_missing" if not callable(run_plugin) else "runner_missing")
                )
                emit(
                    DIRECT_STREAM_RANK_ENV_UNEXPORTED_EVENT,
                    reason=reason,
                    env_keys=sorted(hook_env),
                    hint=(
                        "set YETO_FABRIC_* env vars directly on trainer rank nodes "
                        "when actor_model.run_plugin is unavailable"
                    ),
                )

            hook_path = str(getattr(miles_args, "custom_update_weight_post_write_path", "") or "").strip()
            try:
                fabric_delta_hooks = _import_fabric_delta_hooks()
                runtime_obj = fabric_delta_hooks.FabricPostWriteRuntime(
                    run_id=run_id,
                    zone_seeds=direct_stream.resolve_zone_seeds,
                    sender=sender,
                    transport=transport,
                    archive_queue=archive_queue,
                    sender_node_id=sender_node_id,
                    chunk_bytes=chunk_bytes,
                    hash_alg=hash_alg,
                    max_parallel_streams=parallel_streams,
                    on_event=lambda ev: emit(ev["event"], **{k: v for k, v in ev.items() if k != "event"}),
                )
                fabric_delta_hooks.configure_post_write_runtime(runtime_obj)
                direct_stream._post_write_runtime = runtime_obj
                direct_stream._fabric_delta_hooks_mod = fabric_delta_hooks
            except Exception as exc:  # noqa: BLE001 - fail loud for yeto hook, warn for custom hook
                if _is_yeto_fabric_hook_path(hook_path):
                    direct_stream.close()
                    if archive_queue is not None and hasattr(archive_queue, "close"):
                        archive_queue.close(drain=False, timeout_s=2.0)
                    raise SampleBufferRolloutError(
                        f"failed to configure upstream direct-stream hook {hook_path!r}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                emit(
                    DIRECT_STREAM_PLUGIN_UNAVAILABLE_EVENT,
                    hook_path=hook_path or None,
                    error=f"{type(exc).__name__}: {exc}"[:600],
                )

    emit(
        DIRECT_STREAM_WIRED_EVENT,
        mode=getattr(direct_stream, "mode", "custom"),
        archive_mode=archive_mode,
        archive_max_pending=archive_max_pending,
        chunk_mib=chunk_mib,
        hash_alg=hash_alg,
        fanout=fanout,
        parallel_streams=parallel_streams,
        late_joiner_grace_s=late_joiner_grace_s,
        upstream_hook_mode=upstream_hook_mode,
        by_node=by_node,
    )
    return direct_stream, archive_queue


def wire_policy_releases(driver: Any, *, miles_args: Any, actor_model: Any, runner: Any,
                         environ: Any = None, direct_stream: Any = None,
                         archive_queue: Any = None) -> ReleasingPublisher | None:
    """A trainer island (``--rl-sample-role trainer``) releases every publish; so does
    the trainer of a convertible node (the other nodes follow the releases).

    Synced trainers (a buffer lane on ``miles_args.yeto_rl_sample_lane``): every
    island gates on the merged version; only the publisher (learner id 0) releases,
    with the merged version (:mod:`yeto.rl.engine.merged_release`). On its own lane
    (its samplers follow it) a trainer is the publisher of its sub-store and
    releases and gates with its local version."""
    config = _buffer_config(miles_args, TRAINER) or _buffer_config(miles_args, CONVERTIBLE)
    if config is None:
        return None
    in_executor = getattr(driver.rollout, "_in_executor", None)
    if not callable(in_executor):
        raise SampleBufferRolloutError(f"rollout pool {type(driver.rollout).__name__} cannot "
                                       "run code in the rollout executor")
    if getattr(driver, "xhw_guard", None) is not None:  # YETO_RL_XHW_GUARD: actions -> the reader
        from .buffer_rollout import executor_set_xhw_actions

        driver.xhw_actions_sink = lambda actions: in_executor(executor_set_xhw_actions, dict(actions))
    lane = getattr(miles_args, "yeto_rl_sample_lane", None)
    env = os.environ if environ is None else environ
    if config.role == TRAINER:
        # its train ranks idle while a round waits for sampler groups: the driver probes
        # them, so a rank that dies then ends the island now (relaunched), not at the next
        # train call after the sample wait limit
        driver.trainer_probe_s = trainer_probe_s(env)
    from yeto.rl.spot_rollout.relay_buffer import RELAY_ADDR_ENV

    if env.get(RELAY_ADDR_ENV) and config.role == TRAINER:
        # The samplers subscribe to the syncer and send groups through the
        # relay; the trainer releases nothing and gates on the merged version (the
        # version the subscribers stamp on their samples), also on its own lane.
        # The driver names the groups' policies as external merged cuts
        # (yeto.rl.engine.external_policy) and counts their age in merged versions.
        from yeto.rl.engine.external_policy import ExternalMergedCuts
        from yeto.rl.engine.merged_release import merged_version as merged_policy_version

        from .buffer_rollout import executor_set_relay_gate_version

        driver.external_policy = ExternalMergedCuts()
        driver.publisher = GateVersionPublisher(
            driver.publisher, lambda v: in_executor(executor_set_relay_gate_version, int(v)),
            lambda state: merged_policy_version(driver, state))
        driver.emit("rl_policy_release_role", learner_id=None if lane is None else lane.index,
                    num_learners=None if lane is None else lane.count, publisher=False,
                    own_lane=None if lane is None else lane.is_own, relay=env.get(RELAY_ADDR_ENV))
        return None
    synced: dict[str, Any] = {}
    if lane is not None:
        def version_of(state: Any) -> int:
            return release_version(driver, state, lane)

        def origin(state: Any) -> dict[str, Any]:
            record = {"kind": "local" if lane.is_own else "merged", "learner_id": lane.index,
                      "num_learners": lane.count, "local_version": int(state.policy_version)}
            # a decoupled trainer (bridges.DecoupledSync): the fragment cut this local
            # version holds, and its merged version, for the evidence
            fragments = getattr(driver, "fragment_versions", None)
            if fragments is not None:
                record["fragment_versions"] = [int(v) for v in fragments]
                record["merged_version"] = getattr(driver, "outer_version", None)
            return record

        def on_gap(previous: int, version: int) -> None:
            driver.emit("rl_policy_release_gap", previous_version=previous, policy_version=version)

        # The lane cursor log resumes a relaunched synced trainer, not
        # the data source; and it accepts groups made with the versions the
        # store's releases name (a publisher of an earlier process released them).
        driver.data_position_owner = "buffer_lane"
        releases = release_store(config, environ)
        driver.published_policy_history = lambda: [
            (r.version, r.policy_hash) for r in releases.records() if r.derived_from is None]
        if lane.is_own:
            driver.publisher = GateVersionPublisher(
                driver.publisher, lambda v: in_executor(executor_set_gate_version, int(v)), version_of)
        else:
            # The groups were generated by merged releases, not by this island's local
            # publications (whose versions advance every round): name them as external
            # merged cuts and count their age in merged versions, as relay mode does.
            from yeto.rl.engine.external_policy import ExternalMergedCuts

            from .buffer_rollout import executor_set_merged_releases

            driver.external_policy = ExternalMergedCuts()
            known: dict[int, str] = {}

            def set_merged_gate(version: int, state: Any = None) -> Any:
                # merged v0 is the initial weights, this island's own v0: a sampler
                # serves it from the base checkpoint before the publisher's first
                # release exists (a slow publisher start). The driver records its
                # publication only after this wrapper returns, so take the state's hash.
                base = driver.published_policies.hash_of(0)
                if base is None and state is not None and int(state.policy_version) == 0:
                    base = state.policy_tensor_hash()
                if base is not None:
                    known.setdefault(0, str(base))
                for record in releases.records():  # the kept releases; seen ones stay known
                    if record.derived_from is None and record.policy_hash:
                        known[int(record.version)] = str(record.policy_hash)
                return in_executor(executor_set_merged_releases, dict(known), int(version),
                                   str(config.store), release_dir_for(BF16))

            driver.publisher = GateVersionPublisher(driver.publisher, set_merged_gate, version_of,
                                                    with_state=True)
        # the published-policy window and the driver's over-age split follow the
        # reader's gate (own lane: the local version; merged lane: the merged one)
        gate_publisher = driver.publisher
        driver.policy_age_basis = lambda: gate_publisher.gate_version
        publisher_island = is_publisher(lane.index, lane.count)
        driver.emit("rl_policy_release_role", learner_id=lane.index, num_learners=lane.count,
                    publisher=publisher_island, own_lane=lane.is_own)
        if not publisher_island:
            return None
        synced = {"version_of": version_of, "guard": MergedReleaseGuard(on_gap), "origin": origin}
    else:
        if config.role == TRAINER:
            # A buffer trainer draws no prompts: its data position is the buffer's (the
            # cut's watermark, or the newest release's read position), so a relaunch
            # above v0 without a recorded data cursor has none to restore.
            driver.data_cursor_optional = "sample_buffer"
        synced = _resume_single_trainer(driver, release_store(config, environ),
                                        init_release=getattr(miles_args, "yeto_rl_init_release", None),
                                        round_cuts_off=getattr(miles_args, "yeto_rl_round_cuts", None) == "off",
                                        trainer_digest=trainer_policy_digest(miles_args),
                                        hash_check=getattr(miles_args, "yeto_rl_init_from_release_hash_check", None))

    lora = lora_mode(miles_args)
    # module doc: a trainer island stages its full releases unless --rl-release-inline
    staged = config.role == TRAINER and not lora and not config.release_inline
    delta_every = int(getattr(config, "release_delta_full_every", 0) or 0)
    publisher_releases = release_store(config, environ)
    nodes = int(getattr(miles_args, "actor_num_nodes", 1) or 1)
    blocker = release_by_node_blocker(miles_args, env, publisher_releases.store, delta_every=delta_every,
                                      node_delta=bool(getattr(config, "release_node_delta", True))) \
        if staged and nodes > 1 else None
    all_ranks_write = staged_export_by_all_ranks(miles_args, env, staged=staged,
                                                 node_uploads=staged and nodes > 1 and blocker is None)
    by_node = all_ranks_write and nodes > 1
    if staged and nodes > 1:
        driver.emit("rl_policy_release_writers", nodes=nodes, by_node=by_node, reason=blocker)

    staging = baselines = chain = None
    if staged:
        staging = Path(env.get(STAGING_ENV) or Path(tempfile.gettempdir()) / "yeto-release-staging")
        # each writing node's files of the last published release (release_baseline): kept
        # with a delta chain, or to count an MXFP4 release's flips unless the run turned it off
        baselines = ReleaseBaselines(staging, delta=bool(delta_every),
                                     measure=bool(getattr(config, "release_flip_baseline", True)))
        # an earlier process's pending copies go; its baselines of LATEST stay
        latest, kept = start_baselines(baselines, publisher_releases)
        if delta_every:  # a relaunch continues the chain from those baselines
            chain = start_delta_chain(delta_every, publisher_releases, baselines, latest, kept,
                                      by_node=by_node, emit=driver.emit)
    # local disk: every rank writes a share of the files (one node), each node's first
    # rank a share on its own disk (several nodes, release_nodes), else rank 0 all of them
    write_full = full_checkpoint_writer(actor_model, runner, all_ranks=all_ranks_write,
                                        base_dir=_local_dir(getattr(miles_args, "hf_checkpoint", None)),
                                        by_node=by_node, baseline=None if baselines is None else baselines.expected)
    exported: dict[str, Any] = {}  # the last by-node export's shares, for its upload

    def export(version: int, directory: Path) -> None:
        if lora:
            runner.run(actor_model.run_plugin(WRITE_LORA_ADAPTER, {"path": str(directory)}))
            return
        results = write_full(version, directory)
        if by_node:
            from yeto.rl.engine.release_nodes import node_shares, settle_node_shares

            shares = exported["shares"] = node_shares(results or ())
            baselines.note_nodes(directory, results or (), lambda stamp, keep, wait_s=0.0: settle_node_shares(
                shares, directory, stamp, keep, ray_settle_shares, wait_s=wait_s))

    def node_uploader(staged_dir: Path) -> Callable[..., Any]:
        # a node keeps its copy after its upload when the head keeps this release's copies,
        # and measures its flips beside the upload (release_baseline)
        return node_share_uploader(exported.pop("shares"), staged_dir, publisher_releases.store,
                                   str(config.store), remove=not baselines.keeps_export(staged_dir),
                                   measure=baselines.node_measure(staged_dir),
                                   on_results=lambda results: baselines.note_upload(staged_dir, results))

    # the upload thread may not drive the driver's event loop (it may be running)
    from_thread = getattr(driver.rollout, "_in_executor_from_thread", None) or in_executor
    # module doc (staged full releases): the reader's position as of its last finished
    # round, kept by the driver; no release reads it from the rollout executor
    cached_positions = getattr(driver.rollout, "buffer_read_positions", None)
    direct_stream, archive_queue = build_direct_stream_wiring(
        config,
        miles_args=miles_args,
        releases=publisher_releases,
        emit=driver.emit,
        staging=staging,
        chain=chain,
        by_node=by_node,
        environ=env,
        direct_stream=direct_stream,
        archive_queue=archive_queue,
        shares_provider=(lambda: exported.get("shares")) if by_node else None,
        actor_model=actor_model,
        runner=runner,
    )
    if direct_stream is not None:
        driver.direct_stream_publisher = direct_stream
    if archive_queue is not None:
        driver.archive_queue = archive_queue
    publisher = ReleasingPublisher(driver.publisher, publisher_releases, export,
                                   read_position=lambda: in_executor(executor_read_cursor),
                                   read_shards=lambda: in_executor(executor_read_shards),
                                   read_trained=lambda version: in_executor(executor_trained_before, int(version)),
                                   emit=driver.emit, weights=LORA if lora else FULL,
                                   staging=staging,
                                   releaser=None if staging is None else BackgroundReleaser(),
                                   skip_base=not lora and lane is None,
                                   read_position_from_thread=lambda: from_thread(executor_read_cursor),
                                   read_shards_from_thread=lambda: from_thread(executor_read_shards),
                                   delta=chain,
                                   manifest=getattr(miles_args, "yeto_rl_release_manifest", None),
                                   release_every=int(getattr(config, "release_every", 1) or 1),
                                   skip_busy=bool(staged and getattr(config, "release_skip_busy", False)),
                                   read_positions=cached_positions if callable(cached_positions) else None,
                                   # a synced lane releases v0 (module doc): mark it as the
                                   # base checkpoint when this process loaded that checkpoint
                                   base_fingerprint=base_checkpoint_fingerprint(miles_args, lora=lora, lane=lane),
                                   uploader=node_uploader if by_node else None,
                                   baselines=baselines,
                                   direct_stream=direct_stream,
                                   archive_queue=archive_queue,
                                   **synced)
    driver.publisher = publisher
    if _quant_tier(miles_args) == TIER_TRAINER_FP8:
        start_trainer_releaser(miles_args, config, environ)
    return publisher


def start_baselines(baselines: ReleaseBaselines, releases: PolicyReleaseStore
                    ) -> tuple[PolicyRelease | None, BaselineStamp | None]:
    """Process start of the node baselines (``ReleaseBaselines.start``) against the
    store's ``LATEST``; a store that cannot be read keeps no baseline. Returns
    ``(LATEST, the baseline kept on this node)`` (``(None, None)`` when the store
    cannot be read)."""
    try:
        latest = releases.latest()
    except Exception as error:  # noqa: BLE001 - no baseline is a full comparison later, never a failure
        print(f"[sampler-island] LATEST not read for the node baselines: {type(error).__name__}: {error}",
              flush=True)
        latest = None
    return latest, baselines.start(latest)


NO_BASELINE_OF_LATEST = "no_baseline_of_latest"  # one writer: this node keeps no copy of LATEST
DELTA_BASE_EVENT = "rl_policy_release_delta_base"


def start_delta_chain(full_every: int, releases: PolicyReleaseStore, baselines: ReleaseBaselines,
                      latest: PolicyRelease | None, kept: BaselineStamp | None, *, by_node: bool,
                      emit: Callable[..., None]) -> DeltaChain:
    """The delta chain of a staged trainer (``--rl-release-delta-full-every``), continued
    from the store's ``LATEST`` (:func:`start_baselines`) on a relaunch, so the first
    release is a delta against the node baselines the earlier process left
    (``release_baseline``) and the every-``full_every``-th full release keeps its count
    (``PolicyReleaseStore.delta_depth``). One writer: only when this node kept its copy
    of ``LATEST`` (``kept``), whose files are checked against ``LATEST``'s digests as they
    are encoded. By node: each node checks its own copy (``release_nodes.encode_share``:
    the stamp, then each file's sha256) and sends a file whole without a good one, so a
    node that kept none sends everything whole. Not continued (the first release is
    full): no ``LATEST``, a record without each file's sha256 (an earlier yeto), or no
    copy here (one writer). Emits :data:`DELTA_BASE_EVENT` either way (``kept_here``:
    this node kept its copy of ``LATEST``; ``next_full``: the chain is at its bound, the
    first release is full all the same)."""
    chain = DeltaChain(full_every)
    reason = delta_base_blocker(latest)
    if reason is None and not by_node and kept != stamp_of(latest):
        reason = NO_BASELINE_OF_LATEST
    fields: dict[str, Any] = {"full_every": chain.full_every, "by_node": bool(by_node),
                              "kept_here": kept is not None}
    if latest is not None:
        fields.update(base_seq=int(latest.seq), base_version=int(latest.version), base_path=str(latest.path))
    if reason is not None:
        emit(DELTA_BASE_EVENT, adopted=False, reason=reason, **fields)
        return chain
    chain.adopt(latest, baselines.root / CURRENT, since_full=releases.delta_depth(latest, limit=chain.full_every),
                digests=None if by_node else release_file_digests(latest))
    emit(DELTA_BASE_EVENT, adopted=True, reason=None, since_full=chain.since_full,
         next_full=chain.base() is None, **fields)
    return chain


def staged_export_by_all_ranks(miles_args: Any, env: Mapping[str, str], *, staged: bool,
                               node_uploads: bool = False) -> bool:
    """Whether the ranks share the writes of a staged release
    (``release_plugin.write_full_checkpoint``) instead of rank 0 writing all of it.
    One node: every rank writes a share. Several nodes (an SSH or Modal island of
    6 x 8 cards): the staging directory is on each node's local disk, so each node's
    first rank writes a share there and each node uploads its own share
    (``release_nodes``), when ``node_uploads`` (:func:`release_by_node_blocker` found
    nothing against it); else rank 0 writes them all on its node (``export_hf``), as
    ``hf_exports_for`` does for round exports. :data:`STAGED_EXPORT_ENV` ``miles``:
    rank 0 writes, on any number of nodes (the fallback)."""
    if not staged or env.get(STAGED_EXPORT_ENV, "") == "miles":
        return False
    one_node = int(getattr(miles_args, "actor_num_nodes", 1) or 1) == 1
    return one_node or bool(node_uploads)


def release_by_node_blocker(miles_args: Any, env: Mapping[str, str], store: Any, *,
                            delta_every: int, node_delta: bool = True) -> str | None:
    """Why a trainer on several nodes cannot write and upload its staged releases by
    node (None: it can): :data:`STAGED_EXPORT_ENV` ``miles``, a model the bridge
    exports (``--megatron-to-hf-mode`` other than raw), a delta chain with
    ``--rl-release-no-node-delta`` (``node_delta`` False: the driver encodes the
    whole release on its disk; by default each node encodes its own files,
    ``release_nodes``), or a store without an object API (each node uploads by
    object key)."""
    if env.get(STAGED_EXPORT_ENV, "") == "miles":
        return f"{STAGED_EXPORT_ENV}=miles"
    if getattr(miles_args, "megatron_to_hf_mode", None) != "raw":
        return "--megatron-to-hf-mode is not raw"
    if int(delta_every or 0) and not node_delta:
        return NO_NODE_DELTA_REASON
    if getattr(store, "objects", None) is None:
        return "the store has no object API (each node uploads by object key)"
    return None


def node_share_uploader(shares: Any, staged: Path, store: Any, store_path: str,
                        run_on_node: Callable[..., list[Any]] | None = None, *,
                        remove: bool = True, measure: dict[str, Any] | None = None,
                        on_results: Callable[[list[Any]], None] | None = None) -> Callable[..., Any]:
    """``PolicyReleaseStore.release_staged(uploader=...)`` of a by-node export: every
    node uploads its share of ``staged`` (a Ray task pinned to it,
    :func:`ray_upload_shares`), then the driver checks the objects
    (``release_nodes.publish_node_shares``). ``remove``: each node drops its copy after
    its upload; else it keeps it for the head to settle (``release_baseline``).
    ``measure``: each node measures its flips beside its upload
    (``release_nodes.upload_node_share``); ``on_results``: sees the nodes' results. A
    release of a delta chain calls it with ``encode`` (``policy_release.node_encoding``):
    each node encodes its files before it uploads them."""
    from yeto.rl.engine.release_nodes import publish_node_shares

    run = run_on_node or ray_upload_shares

    def upload(prefix: str, encode: dict[str, Any] | None = None) -> Any:
        extra = {} if encode is None else {"encode": encode}
        return publish_node_shares(shares, prefix, store.objects,
                                   lambda items: run(items, str(staged), prefix, store_path, remove=remove,
                                                     measure=measure, **extra),
                                   on_results=on_results, encoded=encode is not None)

    return upload


def ray_upload_shares(shares: Any, staged: str, prefix: str, store_path: str, *,
                      remove: bool = True, measure: dict[str, Any] | None = None,
                      encode: dict[str, Any] | None = None) -> list[Any]:
    """Each share's ``release_nodes.upload_node_share`` on its own node (a Ray task
    pinned there, ``NodeAffinitySchedulingStrategy``); the node opens the island's
    store itself (``store_for``). ``encode``: the node encodes its files first
    (a release of a delta chain). A failed task's exception takes its place."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    @ray.remote(num_cpus=0, num_gpus=0)
    def _upload(directory: str, files: dict[str, int], key_prefix: str, path: str, drop: bool,
                flips: dict[str, Any] | None, how: dict[str, Any] | None) -> dict[str, Any]:
        from yeto.rl.engine.release_nodes import upload_node_share
        from yeto.rl.engine.resume import store_for

        return upload_node_share(directory, files, key_prefix, store_for(path).objects, remove=drop, measure=flips,
                                 encode=how)

    refs = [_upload.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=share.node, soft=False))
            .remote(staged, dict(share.files), prefix, store_path, bool(remove), measure, encode) for share in shares]
    out: list[Any] = []
    for ref in refs:
        try:
            out.append(ray.get(ref))
        except Exception as error:  # noqa: BLE001 - publish_node_shares names the node
            out.append(error)
    return out


def ray_settle_shares(shares: Any, staged: str, stamp: Any, keep: bool, *, wait_s: float = 0.0) -> list[Any]:
    """Each share's ``release_baseline.settle_measured`` on its own node (a Ray task pinned
    there), one node after the other: a staging directory two writers share is promoted
    once. A published release's measurements still running on the nodes are waited for on
    every node at once first, up to ``wait_s`` (``release_flips.join_held``, the waits do
    not add up); each result is ``{"settled", "flips"}``. A failed task's exception takes
    its place."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    @ray.remote(num_cpus=0, num_gpus=0)
    def _join(directory: str, wait: float) -> list[dict[str, Any]]:
        from yeto.rl.engine.release_flips import join_held

        return join_held(directory, wait)

    @ray.remote(num_cpus=0, num_gpus=0)
    def _settle(directory: str, stamp_json: dict[str, Any] | None, kept: bool) -> dict[str, Any]:
        from yeto.rl.engine.release_baseline import settle_measured

        return settle_measured(directory, stamp_json, keep=kept)  # what the joins left: stopped

    def pinned(share: Any) -> NodeAffinitySchedulingStrategy:
        return NodeAffinitySchedulingStrategy(node_id=share.node, soft=False)

    stamp_json = None if stamp is None else stamp.to_json()
    joined: list[list[dict[str, Any]]] = [[] for _ in shares]
    if stamp is not None and float(wait_s) > 0:
        refs = [_join.options(scheduling_strategy=pinned(share)).remote(staged, float(wait_s)) for share in shares]
        for i, ref in enumerate(refs):
            try:
                joined[i] = list(ray.get(ref))
            except Exception:  # noqa: BLE001 - its outcomes are missing: the head reports an error
                pass
    out: list[Any] = []
    for share, flips in zip(shares, joined, strict=True):
        try:
            result = ray.get(_settle.options(scheduling_strategy=pinned(share)).remote(staged, stamp_json, bool(keep)))
            out.append({**result, "flips": [*flips, *(result.get("flips") or [])]})
        except Exception as error:  # noqa: BLE001 - settle_node_shares names the node
            out.append(error)
    return out


def base_checkpoint_fingerprint(miles_args: Any, *, lora: bool, lane: Any) -> str | None:
    """The ``checkpoint_fingerprint`` of the base checkpoint a synced lane trainer's v0
    is (``ReleasingPublisher(base_fingerprint=...)``), else None: no lane (a single
    trainer releases no v0), LoRA, weights from a release (``--rl-init-from-release``)
    or a warm start (Megatron ``--load``), or no local ``--hf-checkpoint`` directory."""
    from yeto.rl.engine.policy_release import checkpoint_fingerprint

    if lora or lane is None or getattr(miles_args, "yeto_rl_init_release", None) is not None:
        return None
    if getattr(miles_args, "load", None):
        return None
    return checkpoint_fingerprint(_local_dir(getattr(miles_args, "hf_checkpoint", None)))


def _local_dir(path: Any) -> Path | None:
    """``--hf-checkpoint`` when it is a directory on this node (else None)."""
    return Path(path) if path and Path(path).is_dir() else None


class RoundCutsOffRestartError(SampleBufferRolloutError):
    """``--rl-round-cuts off`` over a store that holds releases, without the release loaded."""


def trainer_policy_digest(miles_args: Any) -> dict[str, Any] | None:
    """How this trainer hashes its policy (``PolicyRelease.manifest`` block
    ``policy_digest``, set by the island entry on a no-sync full-parameter island that
    hashes with the scheme-2 identity); None otherwise."""
    from yeto.rl.engine.full_parameter_identity import POLICY_DIGEST_KEY

    return (getattr(miles_args, "yeto_rl_release_manifest", None) or {}).get(POLICY_DIGEST_KEY)


class LoadedReleaseCheck:
    """``ReleasingPublisher(loaded_release=...)`` of a trainer that loaded a release
    (``--rl-init-from-release``): its first publication is the weights it loaded, before
    any round; their policy hash is checked against the release's
    (``init_from_release.check_loaded_release``) and reported in
    ``rl_trainer_init_from_release``. A lossless release whose hash differs stops the
    trainer (the error names both hashes and the release); with ``hash_check`` ``warn``
    (``--rl-init-from-release-hash-check``) it prints a warning and the trainer goes on."""

    def __init__(self, record: Mapping[str, Any], emit: Callable[..., None], *,
                 trainer_digest: Mapping[str, Any] | None,
                 cut_restored: Callable[[], bool] = lambda: False,
                 hash_check: str | None = None) -> None:
        self.record = dict(record)
        self.emit = emit
        self.trainer_digest = None if trainer_digest is None else dict(trainer_digest)
        self.cut_restored = cut_restored
        self.hash_check = hash_check

    def __call__(self, state: Any) -> None:
        from yeto.rl.engine.init_from_release import check_loaded_release

        fields, error = check_loaded_release(
            self.record, state.policy_tensor_hash(), version=int(state.policy_version),
            trainer_digest=self.trainer_digest, verified=getattr(state, "verified", True) is not False,
            cut_restored=bool(self.cut_restored()), hash_check=self.hash_check)
        self.emit("rl_trainer_init_from_release", **fields)
        if fields.get("mismatch_allowed"):
            print(f"[rl] WARNING: release {fields['release']} (seq {fields['seq']}, v{fields['version']}): "
                  f"the loaded weights hash to {fields['loaded_policy_hash']}, the release records "
                  f"{fields['policy_hash']} (a lossless {fields['release_export']} export hashed the same "
                  "way); --rl-init-from-release-hash-check warn: training from the loaded weights", flush=True)
        if error is not None:
            raise error


def _round_cut_restored(driver: Any) -> bool:
    """The driver's sync restored a round cut (``RoundCutCheckpoint.resumed``): the
    trainer holds that cut's weights, not the release it loaded first."""
    cuts = getattr(getattr(driver, "sync", None), "round_cuts", None)
    return getattr(cuts, "resumed", None) is not None


def _resume_single_trainer(driver: Any, releases: PolicyReleaseStore,
                           init_release: dict[str, Any] | None = None, *,
                           round_cuts_off: bool = False,
                           trainer_digest: Mapping[str, Any] | None = None,
                           hash_check: str | None = None) -> dict[str, Any]:
    """A single trainer relaunched over a store that holds releases (module doc,
    relaunch): its account continues at the highest release vK, and the versions
    below it are restored with the hashes the store recorded. Returns the
    ``ReleasingPublisher`` keywords ({} for a store without releases).
    ``init_release``: the record of the release the trainer loaded
    (``--rl-init-from-release``); vK must be that release, and the first publication
    checks the loaded weights against it (:class:`LoadedReleaseCheck`; ``trainer_digest``:
    :func:`trainer_policy_digest`; ``hash_check``: ``--rl-init-from-release-hash-check``)."""
    limit = getattr(driver, "_max_policy_age", None)
    resumed = resumed_releases(releases, int(limit()) if callable(limit) else 0)
    loaded: dict[str, Any] = {}
    if init_release is not None:
        from yeto.rl.engine.init_from_release import check_resumed

        check_resumed(init_release, None if resumed is None else resumed.base_version,
                      () if resumed is None else resumed.history())
        loaded["loaded_release"] = LoadedReleaseCheck(init_release, driver.emit, trainer_digest=trainer_digest,
                                                      cut_restored=lambda: _round_cut_restored(driver),
                                                      hash_check=hash_check)
    if resumed is None:
        return {}
    if round_cuts_off and init_release is None:
        # No cut restores the weights: this process holds the base checkpoint, yet the
        # numbering continues at vK and the buffer at what vK was trained up to, so the
        # groups below that position would never reach the weights.
        raise RoundCutsOffRestartError(
            f"--rl-round-cuts off: the store already holds policy releases up to v{resumed.base_version} "
            "but this trainer loaded the base checkpoint (no --rl-init-from-release). Relaunch with "
            "--rl-init-from-release latest (yeto launch adds it on every trainer node; yeto run up on a "
            "restart), or start a new run under a fresh run prefix / store")
    # without a round cut this process trains from what it loaded: the base checkpoint
    # (policy v0), unless it loaded a release
    driver.base_policy_is_start_state = init_release is None
    resume_at = getattr(getattr(driver, "sync", None), "resume_at", None)
    if callable(resume_at):
        resume_at(resumed.start_version, behind_round_cuts=True)
    round_cuts = getattr(getattr(driver, "sync", None), "round_cuts", None)
    if round_cuts is not None and resumed.buffer_trained is not None:
        # Without a round cut to restore, the buffer is read on from the position the
        # weights of vK are trained up to, not from 0 (a restored cut's watermark wins,
        # RoundCutCheckpoint.resume). A record without it (an earlier yeto) reads from
        # 0: its read position (buffer_selected) may lie past groups vK never trained.
        round_cuts.buffer_start_without_cut = int(resumed.buffer_trained)
    start_buffer = getattr(driver, "buffer_start_without_cuts", None)
    sync = getattr(driver, "sync", None)
    if round_cuts is None and callable(start_buffer) and resumed.buffer_trained is not None:
        # --rl-round-cuts off (entry._wire_round_cuts_off): no cut keeps the watermark,
        # so the buffer is read on from where the weights of vK were trained up to
        # (at the sync's start, when the reader exists)
        if sync is None or not hasattr(sync, "buffer_start_without_cuts"):
            # reading from 0 instead would train groups vK already holds a second time
            raise RoundCutsOffRestartError(
                f"--rl-round-cuts off: the sync {type(sync).__name__} has no buffer_start_without_cuts "
                f"hook, so the buffer cannot be read on from v{resumed.base_version}'s trained "
                f"position {int(resumed.buffer_trained)}")
        position = int(resumed.buffer_trained)
        sync.buffer_start_without_cuts = lambda: _start_buffer_at(driver, start_buffer, position)
    driver.published_policy_history = resumed.history
    driver.emit("rl_buffer_resume_versions", base_version=resumed.base_version,
                start_version=resumed.start_version, account_resumed=callable(resume_at),
                known_versions=list(resumed.known_versions()),
                buffer_trained=resumed.buffer_trained)
    return {"resumed_base": resumed.base_version, **loaded}


def _start_buffer_at(driver: Any, start_buffer: Any, position: int) -> None:
    """``--rl-round-cuts off``: read the buffer on from ``position``. A position the buffer
    refuses (beyond the index this store holds) is handled as with round cuts
    (``RoundCutCheckpoint._start_buffer_without_cut``): reported, and the buffer is read
    from 0, where the policy-age gate passes over what is too old."""
    try:
        start_buffer(int(position))
    except Exception as error:  # noqa: BLE001 - reported; position 0 is always valid
        if int(position) == 0:
            raise
        driver.emit("rl_buffer_start_position_refused", position=int(position), error=repr(error)[:500])
        start_buffer(0)


def start_trainer_releaser(miles_args: Any, config: Any, environ: Any = None) -> Any:
    """FP8 rollout (tier 2), trainer side: a thread of this driver converts every BF16 release
    into an FP8 release (``yeto.rl.quant.release.scoped_releaser``) for the sampler islands."""
    import threading

    from yeto.rl.engine.resume import store_for
    from yeto.rl.quant.release import scoped_releaser, start_scoped_releaser

    if lora_mode(miles_args):
        raise SampleBufferRolloutError("rollout quant tier 2 needs full-parameter releases")
    env = os.environ if environ is None else environ
    template = Path(env.get("YETO_RL_WORK_DIR") or Path.home() / "yeto-rl") / "fp8-template"
    releaser = scoped_releaser(store_for(config.store, environ=environ), Path(miles_args.hf_checkpoint),
                               template, FP8_FFN_CHANNEL)
    return start_scoped_releaser(releaser, threading.Event())
