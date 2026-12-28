"""``TrainerGroup`` port over the upstream actor ``TrainGroup`` (task 3.3).

``train_step`` hands the opaque ``RolloutDataPack`` straight to
``actor_model.train`` (data plane never enters yeto), reads the step's grad
norm via the state plugin, and always releases the rollout object-store refs
(upstream ``remove_rollout_data_refs``). The receipt is built from handle
metadata only; ``base_policy_hash`` is the published ``policy_tensor_hash``
(the hash inside the policy token). The group must consist of exactly one cell
; the adapter never touches cells itself.

``step_metrics()`` is the driver's grad_norm source for the per-round
gradient invariant. ``grad_norm`` and ``applied_lrs`` (the LR each optimizer
step applied, read before the scheduler advances) come from the state plugin;
loss and Miles' logged post-step lr are not surfaced by upstream
``actor_model.train`` and stay ``None``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import threading
import time
import math
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from typing import Any

from yeto.rl.contracts import LocalStepReceipt

from yeto.rl.engine.cut import CutContext  # noqa: F401 - re-exported (moved to the core, decoupling 2.2)
from yeto.rl.engine.cut import uploaded_shard_checksums, uploaded_shard_sizes
from yeto.rl.engine.ports import RolloutBatchHandle
from . import LoopRunner
from .rollout import policy_token, require_policy_tokens
from .state_plugin import (
    ACTOR_RECORDERS,
    APPLIED_LRS,
    CRITIC_RECORDERS,
    CRITIC_STATE_SUMMARY,
    GRAD_NORM,
    PING_WORKER,
    STEP_LOSSES,
)


class TrainStepError(RuntimeError):
    pass


# seconds a liveness ping of the train ranks may take before its answer counts as unknown
WORKER_PROBE_TIMEOUT_S = 120.0


class WorkerLoss:
    """``reason``: why a train rank is gone (None while every rank answers)."""

    def __init__(self) -> None:
        self.reason: str | None = None



def _is_expert_tensor(name: str) -> bool:
    """A routed-expert tensor (Megatron ``mlp.experts.*``; not ``shared_experts``)."""
    return ".mlp.experts." in name

def _native_rank_layout(results: list[dict[str, Any]], workers: int) -> dict[str, dict[str, Any]]:
    """Require full parameter coverage across the ranks that share each LoRA parameter."""
    if len(results) != workers or {r.get("coord", {}).get("global_rank") for r in results} != set(range(workers)):
        raise TrainStepError("native optimizer requires one ownership report per trainer rank")
    by_rank = {}
    coverage = {}
    for report in results:
        coord = report["coord"]
        ranges = report.get("owned_ranges")
        if ranges is None or not report.get("adapter_names"):
            raise TrainStepError("native optimizer missing owned-range evidence")
        by_rank[report["path"]] = ranges
        for name in report["adapter_names"]:
            key = (coord["tp"], coord["pp"], coord.get("ep", 0) if _is_expert_tensor(name) else None, name)
            spans = coverage.setdefault(key, set())
            if name in ranges:
                spans.add(tuple(ranges[name]))
    for key, spans in coverage.items():
        cursor = 0
        sizes = {size for _, _, size in spans}
        for start, end, size in sorted(spans):
            if start > cursor or not 0 <= start < end <= size:
                raise TrainStepError(f"native optimizer has a gap in the owned ranges for {key[-1]}")
            cursor = max(cursor, end)  # replicas may own the same complete range
        if sizes != {cursor}:
            raise TrainStepError(f"native optimizer lacks complete ownership of {key[-1]}")
    return by_rank


def optimizer_coverage_problems(summaries: list[dict[str, Any]]) -> list[str]:
    """Check that every adapter tensor has optimizer state on at least one rank of
    the group that shards it (DistOpt ranges); marks ``has_optimizer_state`` False on
    the ranks of a group that fails. Expert tensors are sharded over the expert-DP
    ranks of one (tp, pp, ep); every other tensor over all DP ranks of its (tp, pp),
    which with EP>1 spans the EP ranks too (Modal run-16: the dense tensors were
    checked per EP rank and found missing)."""
    problems: list[str] = []
    covered: dict[tuple[int, ...], tuple[set[str], set[str]]] = {}
    for s in summaries:
        tp, pp, ep = s["coord"]["tp"], s["coord"]["pp"], s["coord"].get("ep", 0)
        optimized = set(s.get("optimizer_names") or ())
        for name in s.get("adapter_names") or ():
            key = (tp, pp, ep) if _is_expert_tensor(name) else (tp, pp)
            names, owned = covered.setdefault(key, (set(), set()))
            names.add(name)
            if name in optimized:
                owned.add(name)
    if not covered:
        problems.append("no rank reported any adapter tensor")
    for key, (adapters, optimized) in sorted(covered.items()):
        if not adapters <= optimized:
            missing = sorted(adapters - optimized)[:4]
            for s in summaries:
                if (s["coord"]["tp"], s["coord"]["pp"]) == key[:2] and (
                        len(key) == 2 or s["coord"].get("ep", 0) == key[2]):
                    s["has_optimizer_state"] = False
            where = f"tp{key[0]}/pp{key[1]}" + (f"/ep{key[2]}" if len(key) == 3 else " (dense)")
            problems.append(f"{where}: no optimizer state for {missing}")
    return problems



def batch_hash(batch: RolloutBatchHandle) -> str:
    """Content identity of the trained batch, computed from metadata only."""

    payload = {
        "rollout_id": batch.rollout_id,
        "policy_version": batch.policy_version,
        "policy_hash": batch.policy_hash,
        "groups": [
            {
                "group_id": g.group_id,
                "sample_ids": list(g.sample_ids),
                "policy_token": g.policy_token,
                "reward_mean": None if math.isnan(g.reward_mean) else g.reward_mean,
                "reward_std": None if math.isnan(g.reward_std) else g.reward_std,
                "token_count": g.token_count,
            }
            for g in batch.groups
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def receipt_trajectory_ids(batch: RolloutBatchHandle) -> tuple[str, ...]:
    """One id per trained trajectory, in batch order.

    CompactionRL trains one sample per segment; the segments of one rollout
    keep its sample index, so ``g.sample_ids`` repeats it (observed:
    "local-step receipt contains duplicate trajectories"). The
    segments are one trajectory: repeated ids collapse to the first. The
    sample-level ``sample_ids`` (batch hash, trained_sample_indices check,
    pooled reward) stay unchanged; trained_tokens still sums every segment.
    """

    return tuple(dict.fromkeys(
        f"r{batch.rollout_id}:{g.group_id}:{s}" for g in batch.groups for s in g.sample_ids
    ))


MASKED_FRACTION_KEYS = ("masked_fraction", "train/masked_fraction")


def masked_fraction(outputs: Any) -> float | None:
    """Masked-token fraction from the train outputs' metrics, else None.

    Upstream Miles does not report it by default; a masking mechanism's
    change wires its metric to one of ``MASKED_FRACTION_KEYS``
    (rl-algorithm-capabilities). Unknown (None) keeps the R0 rule.
    """

    from yeto.rl.engine.algorithm import valid_masked_fraction

    values = []
    for output in outputs or ():
        metrics = getattr(output, "metrics", output)
        if not isinstance(metrics, dict):
            continue
        for key in MASKED_FRACTION_KEYS:
            if metrics.get(key) is not None:
                values.append(valid_masked_fraction(metrics[key]))
                break
    # Only non-bool real numbers in [0, 1]; anything else -> unknown (None).
    if not values or any(v is None for v in values):
        return None
    return min(values)  # conservative: fully masked only if every cell is


# Estimators whose masked fraction comes from the per-step clip fraction
# (rl-algo-seq-and-adv: GSPO clips whole sequences).
CLIPFRAC_MASKED_ESTIMATORS = frozenset({"gspo"})
# Policy-loss variants whose gradient rule reads the clip fraction
# (rl-algo-loss-variants: GMPO, global gmpo_clip_num / gmpo_clip_den).
# CISPO keeps gradients on clipped tokens and SAPO never clips: not listed.
CLIPFRAC_LOSS_VARIANTS = frozenset({"gmpo"})


def clipfrac_masked_fraction(step_losses: list[dict[str, Any]]) -> float | None:
    """GSPO ``masked_fraction`` via ``yeto.rl.algos.seq_adv.clipfrac_from_losses``.

    Optional import: without the rl-algo-seq-and-adv module the value stays
    None (unknown keeps the R0 gradient rule).
    """
    try:
        from yeto.rl.algos.seq_adv import clipfrac_from_losses
    except ImportError:
        return None
    tokens = [s.get("loss_tokens") for s in step_losses]
    return clipfrac_from_losses(step_losses, None if None in tokens else tokens)


# Miles loss-dict keys that are train/rollout mismatch diagnostics
# (rl-algo-mismatch-correction; alignment A5 labels them per round).
MISMATCH_KEY_MARKERS = ("train_rollout_kl", "tis", "mis_", "ois", "mismatch", "opsm")


def _has_corrections(spec: Any) -> bool:
    if spec is None or getattr(spec, "correction", None) is None:
        return False
    try:
        from yeto.rl.algos.mismatch_correction import selected_corrections
    except ImportError:
        return False
    return bool(selected_corrections(spec))


def mean_step_metrics(step_losses: list[dict[str, Any]] | None) -> dict[str, float]:
    """Per-key mean over the round's optimizer steps of Miles' loss-dict scalars."""
    sums: dict[str, list[float]] = {}
    for step in step_losses or ():
        for key, value in (step.get("metrics") or {}).items():
            sums.setdefault(key, []).append(float(value))
    return {k: sum(v) / len(v) for k, v in sums.items()}


# Miles loss-dict KL keys, in preference order (first present wins). ``mean_kl`` is
# recorded as the current-vs-rollout KL (``train/train_rollout_kl``,
# ``rl/current_vs_rollout_kl``), so Miles' train_rollout_kl wins over kl_loss and
# ppo_kl: with one optimizer step per rollout ppo_kl is 0 by construction.
KL_METRIC_KEYS = ("mean_kl", "train_rollout_kl", "kl_loss", "kl", "ppo_kl")


def _metric(round_metrics: dict[str, float], *names: str) -> float | None:
    for name in names:
        for key in (name, f"train/{name}"):
            if key in round_metrics:
                return round_metrics[key]
    return None


def mismatch_metrics(round_metrics: dict[str, float]) -> dict[str, float]:
    return {
        k: v for k, v in sorted(round_metrics.items())
        if any(m in k.removeprefix("train/") for m in MISMATCH_KEY_MARKERS)
    }


def correction_masked_fraction(spec: Any, round_metrics: dict[str, float]) -> float | None:
    """1a ``masked_fraction_from_metrics`` (optional import; absent -> None)."""
    try:
        from yeto.rl.algos.mismatch_correction import masked_fraction_from_metrics
    except ImportError:
        return None
    return masked_fraction_from_metrics(spec, round_metrics)


def _mean_clipfrac(step_losses: list[dict[str, Any]] | None) -> float | None:
    values = [s.get("pg_clipfrac") for s in step_losses or ()]
    if not values or any(v is None for v in values):
        return None
    return sum(values) / len(values)


def _outcome_ok(output: Any) -> bool:
    outcome = getattr(output, "outcome", output)
    return str(getattr(outcome, "name", outcome)).lower() == "normal"


def _default_release(args: Any, data_pack: Any) -> None:
    from miles.utils.data import remove_rollout_data_refs

    remove_rollout_data_refs(args, data_pack)


def _default_release_outputs(outputs: Any) -> None:
    from miles.utils.data import remove_train_output_refs

    remove_train_output_refs(outputs)


# rl-algo-critic-family 3.2: critic loss-dict scalars surfaced per round
# (Miles value_loss_function: value_loss, value_clipfrac; explained_variance is
# added by the state plugin's value-metrics recorder).
CRITIC_METRIC_KEYS = ("value_loss", "value_clipfrac", "explained_variance")


def critic_round_metrics(step_losses: list[dict[str, Any]] | None,
                         grad_norm: float | None) -> dict[str, float]:
    means = mean_step_metrics(step_losses)
    out = {}
    for key in CRITIC_METRIC_KEYS:
        value = _metric(means, key)  # bare or "train/"-prefixed loss-dict key
        if value is not None:
            out[f"critic/{key}"] = value
    if grad_norm is not None:
        out["critic/grad_norm"] = float(grad_norm)
    return out


def _own_storage(value: Any) -> Any:
    """A tensor that owns exactly its own bytes, so pickling it ships only them.

    Pickle (and Ray's serializer) writes a tensor's whole storage, not the view:
    the critic channel hands over views into one flat fp32 buffer
    (``tensors_from_flat_owned``), so each of ~300 views shipped the whole
    ~2.4 GB buffer to the critic rank -- hundreds of GiB in the driver and a
    hang in ``import_critic_state`` (observed on GPU)."""

    import torch

    if not isinstance(value, torch.Tensor):
        return value
    value = value.detach()
    if value.is_contiguous() and value.storage_offset() == 0 and \
            value.untyped_storage().nbytes() == value.numel() * value.element_size():
        return value
    return value.clone(memory_format=torch.contiguous_format)


class MilesTrainerGroup:
    def __init__(
        self,
        *,
        args: Any,
        actor_model: Any,
        learner_id: int,
        learner_generation: int,
        parameter_layout_hash: Callable[[], str],
        algorithm: str = "grpo",
        release_refs: Callable[[Any, Any], None] | None = None,
        check_policy_tokens: bool = True,
        runner: LoopRunner | None = None,
        spec: Any = None,
        critic_model: Any = None,
        release_outputs: Callable[[Any], None] | None = None,
        install_actor_recorders: bool = False,
    ) -> None:
        self._spec = spec
        # rl-algo-critic-family 3.1: shared actor/critic PPO (Miles train.py
        # order: critic.train -> critic.offload -> actor.train(external_data)).
        self._critic = critic_model
        self._release_outputs = release_outputs or _default_release_outputs
        self.last_critic_metrics: dict[str, float] = {}
        self._args = args
        self._actor = actor_model
        self._learner_id = learner_id
        self._generation = learner_generation
        self._layout_hash = parameter_layout_hash
        self._algorithm = algorithm
        self._release = release_refs or _default_release
        self._check_tokens = check_policy_tokens
        self._runner = runner or LoopRunner()
        self._run = self._runner.run
        self.last_grad_norm: float | None = None
        self.last_applied_lrs: tuple[float, ...] | None = None
        self.last_masked_fraction: float | None = None
        self.last_step_losses: list[dict[str, Any]] | None = None
        self.last_outputs: list[Any] | None = None
        # fleet-dashboard 1.1: every drained step-loss record of the last round
        # (``last_step_losses`` stays gated on the mechanisms that consume it).
        self.last_round_step_losses: list[dict[str, Any]] | None = None
        self.optimizer_steps_total = 0
        self._native_seed_samples: int | None = None
        self._native_layout: dict[str, dict[str, Any]] | None = None
        # the restored cut's resume manifest until the first step after it is checked
        self._resume_reference: Any = None
        # ... and whether the data cursor the driver restored was compared with it
        # (confirm_resumed_data_cursor); the first step refuses an unconfirmed one.
        self._resume_cursor_confirmed = True
        # A LoRA actor installs its step recorders through the state plugins
        # the publisher calls before the first step; a full-parameter actor
        # calls none of them, so the trainer installs the recorders itself.
        self._actor_recorders_installed = not install_actor_recorders

    def probe_workers(self, timeout_s: float = WORKER_PROBE_TIMEOUT_S) -> str | None:
        """Ping every train rank (``run_plugin`` of :data:`PING_WORKER`) on the island
        loop while another call holds it (the round's wait for its batch): None when
        every rank answered or the answer is unknown (no answer within ``timeout_s``, the
        loop not running), else why a rank is gone. Upstream's ``run_plugin`` raises on a
        dead rank (and tears its cell down), as a train call into it would."""
        loop = self._runner.loop
        if loop.is_closed() or not loop.is_running():
            return None  # nothing would answer the ping: unknown

        async def ping() -> Any:
            return await self._actor.run_plugin(PING_WORKER, {})

        try:
            future = asyncio.run_coroutine_threadsafe(ping(), loop)
        except RuntimeError:  # the loop is closed: unknown
            return None
        try:
            future.result(timeout=float(timeout_s))
        except concurrent.futures.TimeoutError:
            future.cancel()
            return None
        except concurrent.futures.CancelledError:
            return None
        except Exception as error:  # noqa: BLE001 - a rank that cannot be called is gone
            return f"trainer worker lost while the round waited for its batch: {type(error).__name__}: {error}"[:500]
        return None

    @contextmanager
    def watch_workers(self, interval_s: float, *, timeout_s: float = WORKER_PROBE_TIMEOUT_S):
        """Around a wait for the round's batch (the driver's ``_trainer_watch``): a
        thread calls :meth:`probe_workers` every ``interval_s``; on a lost rank it sets
        ``loss.reason`` and cancels the tasks of the island loop, so the wait raises
        instead of lasting until the sample-wait limit. Yields ``loss``."""
        loss = WorkerLoss()
        stop = threading.Event()
        loop = self._runner.loop

        def interrupt() -> None:
            if stop.is_set():  # the wait is over: never cancel a later call
                return
            for task in asyncio.all_tasks(loop):
                task.cancel()

        def monitor() -> None:
            while not stop.wait(float(interval_s)):
                reason = self.probe_workers(timeout_s)
                if reason is None:
                    continue
                loss.reason = reason
                try:
                    loop.call_soon_threadsafe(interrupt)
                except RuntimeError:  # the loop is closed
                    pass
                return

        thread = threading.Thread(target=monitor, name="yeto-trainer-probe", daemon=True)
        thread.start()
        try:
            yield loss
        finally:
            stop.set()
            thread.join(timeout=1.0)

    def train_step(self, batch: RolloutBatchHandle) -> LocalStepReceipt:
        if batch.payload is None:
            raise TrainStepError("rollout batch handle carries no engine payload")
        self.last_grad_norm = None
        self.last_applied_lrs = None
        self.last_masked_fraction = None
        self.last_step_losses = None
        self.last_round_step_losses = None
        self.last_critic_metrics = {}
        critic_outputs = None
        try:
            self._reshard_guard(batch)
            if self._check_tokens:  # spec: reject before training
                # the generating publication (rollout ahead: one version behind the round)
                require_policy_tokens(batch, policy_token(batch.policy_version, batch.policy_hash))
            critic_outputs = self._train_critic(batch) if self._critic is not None else None
            self._install_actor_recorders()
            if critic_outputs is None:
                outputs = self._run(self._actor.train(batch.rollout_id, batch.payload))
            else:
                outputs = self._run(self._actor.train(
                    batch.rollout_id, batch.payload, external_data=critic_outputs))
            outputs = list(outputs or [])
            self.last_outputs = outputs
            self.last_masked_fraction = masked_fraction(outputs)
            # Upstream returns one output per train WORKER of the single cell
            # (TrainerController.train flattens cell -> worker results); the
            # single-cell invariant itself is checked at startup.
            workers = int(getattr(self._args, "actor_num_nodes", 1) or 1) * int(
                getattr(self._args, "actor_num_gpus_per_node", 1) or 1
            )
            if len(outputs) != workers:
                raise TrainStepError(
                    f"expected {workers} train outputs (one per worker of the single-cell group), "
                    f"got {len(outputs)}"
                )
            succeeded = all(_outcome_ok(o) for o in outputs)
            if succeeded:
                norms = [float(n) for n in self._run(self._actor.run_plugin(GRAD_NORM, {}))]
                if not norms or any(not math.isfinite(n) for n in norms):
                    raise TrainStepError(f"non-finite grad norm {norms}")
                self.last_grad_norm = max(norms)
                self.last_applied_lrs = self._applied_lrs()
                corrections = _has_corrections(self._spec)
                # The receipt label is the role family ("grpo"); the estimator
                # comes from the spec (review R1: gating on the label never
                # collected GSPO clip fractions).
                estimator = getattr(self._spec, "advantage_estimator", self._algorithm)
                # Clip fraction / mismatch diagnostics are collected when a
                # mechanism needs them (R0 GRPO keeps its RPC set unchanged).
                # rl-algo-loss-variants: GMPO needs pg_clipfrac, passed as
                # TrainStepMetrics.clip_fraction (never as masked_fraction,
                # which corrections may fill with their own mask).
                clipfrac_variant = (
                    getattr(getattr(self._spec, "loss", None), "policy_loss_variant", None)
                    in CLIPFRAC_LOSS_VARIANTS
                )
                # Drain the per-step loss records every successful round, even
                # when no mechanism consumes them: otherwise they accumulate
                # without bound and a later save_cut refuses the cut as "not
                # drained" (integ-s2 review finding 1).
                step_losses = self._step_losses()
                self.last_round_step_losses = step_losses
                if estimator in CLIPFRAC_MASKED_ESTIMATORS or corrections or clipfrac_variant:
                    self.last_step_losses = step_losses
                    round_metrics = mean_step_metrics(self.last_step_losses)
                    if self.last_masked_fraction is None and corrections:
                        self.last_masked_fraction = correction_masked_fraction(
                            self._spec, round_metrics
                        )
                    if (
                        self.last_masked_fraction is None
                        and estimator in CLIPFRAC_MASKED_ESTIMATORS
                    ):
                        self.last_masked_fraction = clipfrac_masked_fraction(
                            self.last_step_losses
                        )
        finally:
            try:
                if critic_outputs:
                    self._release_outputs(critic_outputs)
            finally:
                self._release(self._args, batch.payload)
        steps = int(self._args.num_steps_per_rollout) if succeeded else 0
        self.optimizer_steps_total += steps
        if steps:
            self._native_seed_samples = None
        if succeeded and self._resume_reference is not None:
            self._check_first_step_after_resume(steps)
        return LocalStepReceipt(
            algorithm=self._algorithm,
            learner_id=self._learner_id,
            learner_generation=self._generation,
            base_policy_version=batch.policy_version,
            base_policy_hash=batch.policy_hash,
            input_batch_hash=batch_hash(batch),
            trajectory_ids=receipt_trajectory_ids(batch),
            trained_tokens=sum(g.token_count for g in batch.groups),
            optimizer_steps=steps,
            optimizer_step_succeeded=succeeded,
            parameter_layout_hash=self._layout_hash(),
        )

    def _rank_resume_states(self, results: list[Mapping[str, Any]], what: str) -> dict[str, Any]:
        from yeto.rl.engine.cut import CutError
        from yeto.rl.engine.resume_manifest import OptimizerResumeState

        refused = sorted({str(r["refused"]) for r in results if "refused" in r})
        if refused:
            raise CutError(f"{what}: rank could not report its optimizer state: " + "; ".join(refused))
        return {str(r["path"]): OptimizerResumeState.from_dict(r["resume"]) for r in results}

    def native_lora_progress(self) -> int:
        """Read the Adam and scheduler counters that Miles loaded before Yeto starts.

        An iteration directory names a zero-based rollout. Read actual optimizer
        state on every rank, since the source could use multiple steps per rollout.
        """
        from yeto.rl.engine.resume_manifest import ResumeManifest, require_saveable
        from .cut_plugin import RESUME_STATE

        from .native_seed import native_seed

        expected = native_seed()
        options = {} if expected is None else {"required_adam_step": expected[0]}
        results = list(self._run(self._actor.run_plugin(RESUME_STATE, options)))
        ranks = self._rank_resume_states(results, "native LoRA optimizer")
        if len(ranks) != trainer_workers(self._args):
            raise TrainStepError("missing or duplicate ranks reporting native LoRA optimizer progress")
        samples = {state.scheduler_progress for state in ranks.values()}
        batch = int(self._args.global_batch_size)
        if len(samples) != 1 or batch <= 0:
            raise TrainStepError(f"invalid native LoRA scheduler counters {sorted(samples)} or batch {batch}")
        progress = samples.pop()
        steps, remainder = divmod(progress, batch)
        if steps <= 0 or remainder:
            raise TrainStepError(f"native LoRA scheduler at {progress} samples is incompatible with batch {batch}")
        if expected is not None:
            if (steps, progress) != expected or int(self._args.num_steps_per_rollout) != 1:
                raise TrainStepError(f"native LoRA seed requires Adam step {expected[0]}, scheduler at "
                                     f"{expected[1]} samples and one update per rollout, got {steps} and {progress}")
            self._native_layout = _native_rank_layout(results, trainer_workers(self._args))
        seed = ResumeManifest(steps, 0, batch, ranks)
        require_saveable(seed)
        for name, state in ranks.items():
            if state.moments and (not state.adam_steps or any(g.min != steps for g in state.adam_steps.values())):
                raise TrainStepError(f"{name}: native LoRA Adam step disagrees with scheduler step {steps}")
        self.optimizer_steps_total = steps
        self._native_seed_samples = progress
        self._resume_reference = seed
        return steps

    def _prepare_native_restore(self, manifest: Any) -> None:
        """Replace a freshly imported Miles seed with a newer Yeto cut.

        Megatron adds the saved sample count. Only a verified, unstepped
        seed can be rewound here. The normal cut checks still run on every rank.
        """
        from .cut_plugin import REWIND_SCHEDULER

        samples = getattr(self, "_native_seed_samples", None)
        if samples is None:
            return
        if manifest.progress.scheduler_samples < samples:
            raise TrainStepError("the Yeto cut predates the native LoRA optimizer seed")
        if getattr(self, "_native_layout", None) is not None:
            batch = int(self._args.global_batch_size)
            expected = samples // batch + int(manifest.progress.next_rollout_id)
            if (int(manifest.progress.local_step) != expected
                    or int(manifest.progress.global_batch_size) != batch
                    or int(manifest.progress.scheduler_samples) != expected * batch):
                raise TrainStepError("native LoRA cut optimizer clock disagrees with seed and rollout")
        self._run(self._actor.run_plugin(REWIND_SCHEDULER, {"expected_samples": samples}))
        self._native_seed_samples = None

    def _check_first_step_after_resume(self, steps: int) -> None:
        """The first round after ``restore_cut`` advanced every rank's Adam step and the
        LR scheduler by exactly ``steps`` optimizer steps."""
        from yeto.rl.engine.resume_manifest import ResumeAssertionError, ResumeManifest, require_first_step
        from .cut_plugin import RESUME_STATE

        if not self._resume_cursor_confirmed:
            raise ResumeAssertionError(
                "first step after resume, but the restored data cursor was never compared with the cut's "
                "data watermark (confirm_resumed_data_cursor not called); refusing to continue")
        saved, self._resume_reference = self._resume_reference, None
        layout = getattr(self, "_native_layout", None)
        options = {} if layout is None else {"required_adam_step": saved.global_step + steps}
        results = [dict(r) for r in self._run(self._actor.run_plugin(RESUME_STATE, options))]
        now = ResumeManifest(
            global_step=saved.global_step + steps,  # the driver owns the global counter
            data_watermark=saved.data_watermark,
            scheduler_increment=saved.scheduler_increment,
            ranks=self._rank_resume_states(results, "first step after resume"),
        )
        unowned = frozenset()
        if layout is not None:
            if steps != 1 or _native_rank_layout(results, trainer_workers(self._args)) != layout:
                raise TrainStepError("native LoRA first step changed the optimizer ownership or update count")
            unowned = frozenset(path for path, entries in layout.items() if not entries)
        require_first_step(saved, now, steps=steps, unowned_ranks=unowned)

    def confirm_resumed_data_cursor(self, cursor: Mapping[str, int]) -> None:
        """Compare the data cursor the run actually resumed from with the restored
        cut's data watermark. Called by whoever restored the cursor
        after ``restore_cut`` / ``restore_cut_resharded``: the driver after its
        seek landed (restart), or the trainer rebuild after its live re-read.
        A no-op when no restore is pending its first step."""
        from yeto.rl.engine.resume_manifest import require_data_watermark

        if self._resume_reference is None:
            return
        require_data_watermark(self._resume_reference, int(cursor["sample_offset"]))
        self._resume_cursor_confirmed = True

    def _install_actor_recorders(self) -> None:
        """Record every optimizer step's applied LR and grad norm in the actor
        processes, once per trainer; without them ``_applied_lrs`` finds no
        steps."""

        if self._actor_recorders_installed:
            return
        installed = list(self._run(self._actor.run_plugin(ACTOR_RECORDERS, {})))
        if not installed or not all(installed):
            raise TrainStepError(f"actor step recorders could not be installed: {installed}")
        self._actor_recorders_installed = True

    def _workers(self) -> int:
        return int(getattr(self._args, "actor_num_nodes", 1) or 1) * int(
            getattr(self._args, "actor_num_gpus_per_node", 1) or 1
        )

    def _train_critic(self, batch: RolloutBatchHandle) -> list[Any]:
        """One critic round before the actor (rl-algo-critic-family 3.1/3.2).

        The critic shares the actor's GPUs (Miles placement_group.py:320) and
        is offloaded before the actor trains when ``offload_train`` (forced for
        shared PPO, arguments.py:3708-3716). Its outputs carry the values the
        actor's GAE needs (``external_data``); the caller releases them.
        """

        critic = self._critic
        self._run(critic.run_plugin(CRITIC_RECORDERS, {}))
        outputs = list(self._run(critic.train(batch.rollout_id, batch.payload)) or [])
        try:
            if len(outputs) != self._workers():
                raise TrainStepError(
                    f"expected {self._workers()} critic train outputs (one per worker), "
                    f"got {len(outputs)}"
                )
            if not all(_outcome_ok(o) for o in outputs):
                raise TrainStepError("critic train step did not finish normally")
            norms = [float(n) for n in self._run(critic.run_plugin(GRAD_NORM, {}))]
            per_rank = [list(v) for v in self._run(critic.run_plugin(STEP_LOSSES, {}))]
            step_losses = next((v for v in per_rank if v), [])
            self.last_critic_metrics = critic_round_metrics(
                step_losses, max(norms) if norms else None)
            if getattr(self._args, "offload_train", False):
                self._run(critic.offload())
        except BaseException:
            self._release_outputs(outputs)
            raise
        return outputs

    def critic_round_receipt(self, rollout_id: int):
        """rl-algo-critic-family 4.1/4.4: the critic record of the round just trained.

        Every rank reports its critic parameter specs and weight hash; the
        layout hash covers all ranks' specs (rank-tagged), the weight hash all
        ranks' hashes. The value head is Miles' critic ``output_layer``
        (model_provider.py:340-341).
        """

        if self._critic is None:
            return None
        import hashlib

        from yeto.rl.critic_state import CriticRoundReceipt, critic_layout_hash

        summaries = sorted(self._run(self._critic.run_plugin(CRITIC_STATE_SUMMARY, {})),
                           key=lambda s: s["rank"])
        specs = [(f"r{s['rank']}:{name}", shape, dtype)
                 for s in summaries for name, shape, dtype in s["specs"]]
        bins = self._value_head_bins()
        heads = [name for name, shape, _ in specs
                 if name.endswith("output_layer.weight") and shape and shape[0] == bins]
        critic = getattr(self._spec, "critic", None)
        param_mode = getattr(critic, "param_mode", None) or "full"
        weights = hashlib.sha256(
            "".join(s["weights_sha256"] for s in summaries).encode()).hexdigest()
        metrics = self.last_critic_metrics or {}
        return CriticRoundReceipt(
            rollout_id=rollout_id,
            actor_layout_hash=self._layout_hash(),
            critic_layout_hash=critic_layout_hash(
                specs, value_head=heads[0] if heads else "", param_mode=param_mode,
                value_bins=bins),
            critic_param_mode=param_mode,
            critic_init=getattr(critic, "init", None) or "copy_actor_backbone",
            critic_init_sha256=getattr(self._args, "yeto_rl_critic_init_sha256", None),
            critic_weights_sha256=weights,
            value_loss=metrics.get("critic/value_loss"),
            explained_variance=metrics.get("critic/explained_variance"),
        )

    def _value_head_bins(self) -> int:
        """Rows of the critic value head: 1 (scalar / MSE) or Miles' ``value_num_bins``
        when ``value_loss_type='classification'`` (HL-Gauss / two-hot; fork
        model_provider.py ``_value_head_output_size``)."""
        if getattr(self._args, "value_loss_type", "mse") == "classification":
            return int(getattr(self._args, "value_num_bins", 51) or 51)
        return 1

    # -- rl-algo-critic-family 4.2.2 / 4.3: critic tensors and critic cut ---------------

    def critic_layout(self) -> str:
        """critic_layout_hash over every critic rank's trainable specs (same as the receipt)."""
        receipt = self.critic_round_receipt(0)  # only the layout hash is read
        if receipt is None:
            raise TrainStepError("no critic in this trainer")
        return receipt.critic_layout_hash

    def export_critic_state(self) -> dict[str, Any]:
        """All critic ranks' full-parameter tensors (fp32 CPU), keyed ``r<rank>:<index>:<name>``."""
        from .state_plugin import EXPORT_CRITIC_TENSORS
        from yeto.rl.critic_state import critic_weights_sha256

        if self._critic is None:
            raise TrainStepError("no critic in this trainer")
        out: dict[str, Any] = {}
        for part in self._run(self._critic.run_plugin(EXPORT_CRITIC_TENSORS, {})):
            if critic_weights_sha256(part["tensors"]) != part["weights_sha256"]:
                raise TrainStepError(f"critic rank {part['rank']} export fails its hash")
            out.update({f"r{part['rank']}:{k}": v for k, v in part["tensors"].items()})
        if not out:
            raise TrainStepError("critic exported no tensors")
        return out

    def import_critic_state(self, tensors: Mapping[str, Any]) -> str:
        """Write ``export_critic_state``-shaped tensors back to every critic rank; each
        rank re-hashes what it wrote. Returns the combined content hash."""
        from .state_plugin import IMPORT_CRITIC_TENSORS
        from yeto.rl.critic_state import CriticStateError, critic_weights_sha256

        if self._critic is None:
            raise TrainStepError("no critic in this trainer")
        by_rank: dict[int, dict[str, Any]] = {}
        for key, value in tensors.items():
            prefix, _, rest = key.partition(":")
            if not prefix.startswith("r") or not rest:
                raise CriticStateError(f"critic tensor key {key!r} has no rank prefix")
            by_rank.setdefault(int(prefix[1:]), {}).setdefault("tensors", {})[rest] = _own_storage(value)
        for entry in by_rank.values():
            entry["sha256"] = critic_weights_sha256(entry["tensors"])
        results = list(self._run(self._critic.run_plugin(IMPORT_CRITIC_TENSORS, {"by_rank": by_rank})))
        refused = [r["refused"] for r in results if "refused" in r]
        if refused:
            raise CriticStateError("critic write-back refused: " + "; ".join(sorted(set(refused))))
        if sorted(r["rank"] for r in results) != sorted(by_rank):
            raise CriticStateError(f"critic ranks {sorted(r['rank'] for r in results)} != {sorted(by_rank)}")
        return critic_weights_sha256(dict(tensors))

    def _save_critic_cut(self, directory: Any, round_id: int) -> dict[str, Any] | None:
        if self._critic is None:
            return None
        from .state_plugin import SAVE_CRITIC_CUT

        ranks = sorted((dict(r) for r in self._run(self._critic.run_plugin(
            SAVE_CRITIC_CUT, {"directory": str(directory), "round_id": int(round_id)}))),
            key=lambda r: r["rank"])
        if not ranks:
            raise TrainStepError("critic saved no cut shard")
        # the pointer records the critic round next to the actor's policy_version
        return {"round": int(round_id), "directory": "critic",
                "ranks": [{k: r[k] for k in ("rank", "weights_sha256", "optimizer_sha256")} for r in ranks]}

    def _restore_critic_cut(self, directory: Any, manifest: Any) -> None:
        from yeto.rl.engine.cut import CutError

        pointer = (manifest.runtime or {}).get("critic")
        if self._critic is None:
            if pointer is not None:
                raise CutError("the cut carries critic state but this trainer has no critic")
            return
        if pointer is None:
            raise CutError("this trainer has a critic but the cut carries no critic state")
        actor_round = int(manifest.progress.policy_version)
        if int(pointer["round"]) != actor_round:
            raise CutError(f"cut actor round {actor_round} != critic round {pointer['round']}; "
                           "actor and critic must come from the same committed round")
        from .state_plugin import RESTORE_CRITIC_CUT

        results = {r["rank"]: dict(r) for r in self._run(self._critic.run_plugin(
            RESTORE_CRITIC_CUT, {"directory": str(directory), "actor_round": actor_round,
                                 "critic_round": int(pointer["round"])}))}
        refused = [r["refused"] for r in results.values() if "refused" in r]
        if refused:
            raise CutError("critic restore refused: " + "; ".join(sorted(set(refused))))
        saved = {r["rank"]: r["weights_sha256"] for r in pointer["ranks"]}
        got = {rank: r["weights_sha256"] for rank, r in results.items()}
        if got != saved:
            raise CutError(f"restored critic weights differ from the cut (ranks {sorted(saved)} vs {sorted(got)})")

    def _reshard_guard(self, batch: RolloutBatchHandle) -> None:
        """After a DP change: refuse a batch the fork would split on its unscheduled path (4.6 review M2)."""
        plan = getattr(self, "_reshard_plan", None)
        if plan is None:
            return
        from .cut_plugin import TRAIN_PARALLEL_CONFIG
        from .reshard import batch_guard_problems

        configs = [dict(c) for c in self._run(self._actor.run_plugin(TRAIN_PARALLEL_CONFIG, {}))]
        # The fork's rollout id is the sample index (one sample per rollout), or the index
        # the samples of one compacted trial share (buffer_rollout.renumber_group): one
        # rollout per distinct sample id of the batch (``s<index>``: unique across groups).
        rollouts: dict[str, int] = {}
        rollout_indices = [rollouts.setdefault(str(s), len(rollouts))
                           for g in batch.groups for s in g.sample_ids]
        problems = batch_guard_problems(plan, rank_configs=configs, rollout_indices=rollout_indices,
                                        steps=int(getattr(self._args, "num_steps_per_rollout", 1) or 1))
        if problems:
            raise TrainStepError("batch refused after a DP change: " + "; ".join(problems))

    def _applied_lrs(self) -> tuple[float, ...]:
        per_rank = [list(v) for v in self._run(self._actor.run_plugin(APPLIED_LRS, {}))]
        steps = int(self._args.num_steps_per_rollout)
        if not per_rank or any(len(v) != steps for v in per_rank):
            raise TrainStepError(
                f"expected {steps} applied learning rates per rank, got {per_rank}"
            )
        if any(v != per_rank[0] for v in per_rank[1:]):
            raise TrainStepError(f"ranks disagree on the applied learning rates {per_rank}")
        return tuple(float(x) for x in per_rank[0])

    def algorithm_metrics(self) -> dict[str, float]:
        """Mismatch diagnostics of the last round (empty when not collected)."""
        steps = getattr(self, "last_step_losses", None)
        return mismatch_metrics(mean_step_metrics(steps)) if steps else {}

    def round_metrics(self) -> dict[str, float]:
        """1.1: per-key round mean of every Miles loss-dict scalar (empty if none);
        a critic run adds ``critic/*`` (value_loss, explained_variance ...)."""
        out = mean_step_metrics(getattr(self, "last_round_step_losses", None))
        out.update(getattr(self, "last_critic_metrics", None) or {})
        return out

    def _step_losses(self) -> list[dict[str, Any]]:
        # Only the last pipeline stage records losses; take the first rank that did.
        per_rank = [list(v) for v in self._run(self._actor.run_plugin(STEP_LOSSES, {}))]
        return next((v for v in per_rank if v), [])

    def step_metrics(self):
        """Telemetry of the last ``train_step`` (NaN grad_norm if it failed)."""

        from yeto.rl.engine.driver import TrainStepMetrics  # lazy: driver imports torch

        norm = self.last_grad_norm
        means = self.round_metrics()
        lrs = getattr(self, "last_applied_lrs", None)
        return TrainStepMetrics(
            grad_norm=math.nan if norm is None else float(norm),
            loss=_metric(means, "loss"),
            pg_loss=_metric(means, "pg_loss"),
            mean_kl=_metric(means, *KL_METRIC_KEYS),
            ess_ratio=_metric(means, "ess_ratio"),
            lr=float(lrs[-1]) if lrs else None,
            train_step=getattr(self, "optimizer_steps_total", None) if norm is not None else None,
            applied_lrs=self.last_applied_lrs,
            masked_fraction=self.last_masked_fraction,
            clip_fraction=self._clip_fraction(),
        )

    def _clip_fraction(self) -> float | None:
        """Mean ``pg_clipfrac``; for GMPO the global num/den clip fraction.

        rl-algo-loss-variants: GMPO's gradient rule needs
        sum(gmpo_clip_num) / sum(gmpo_clip_den) over the round, not the
        per-sequence-mean ``pg_clipfrac`` (which stays in the step metrics).
        """
        step_losses = getattr(self, "last_step_losses", None)
        loss = getattr(getattr(self, "_spec", None), "loss", None)
        if getattr(loss, "policy_loss_variant", None) in CLIPFRAC_LOSS_VARIANTS:
            try:
                from yeto.rl.algos.loss_variants import gmpo_clip_fraction
            except ImportError:
                return None
            return gmpo_clip_fraction(step_losses)
        return _mean_clipfrac(step_losses)

    @property
    def publish_offloaded(self) -> bool:
        """Upstream train.py order: ``offload_train()`` (actor ``sleep``) runs *before*
        ``update_weights`` and the engines' ``onload_kv``; ``update_weights`` reads the
        host backups while asleep. The driver offloads before publishing when set."""
        return bool(getattr(self._args, "colocate", False)) and bool(
            getattr(self._args, "offload_train", False))

    def onload(self) -> None:
        # Upstream wake_up asserts --offload-train; without it the actor stays resident.
        if getattr(self._args, "offload_train", False):
            self._run(self._actor.onload())

    def offload(self) -> None:
        if getattr(self._args, "offload_train", False):
            self._run(self._actor.offload())
        else:
            self._run(self._actor.clear_memory())

    # ------------------------------------------------------------------
    # ReconfigurationCut: explicit, off the default
    # checkpoint path. The driver calls these only at a quiescent cut.
    # ------------------------------------------------------------------

    def layout(self) -> dict[str, int]:
        return trainer_layout(self._args)

    @contextmanager
    def retained_payloads(self):
        """Cut-equivalence harness: train the SAME frozen batch in two arms.

        Inside the block ``train_step`` does not release the rollout refs; the
        caller releases them once with :meth:`release_payload` afterwards.
        """
        release = self._release
        self._release = lambda _args, _payload: None
        try:
            yield
        finally:
            self._release = release

    def release_payload(self, batch: RolloutBatchHandle) -> None:
        self._release(self._args, batch.payload)

    def rebind_args(self, args: Any) -> None:
        """Follow the Miles args of the rebuilt trainer (4.6/4.7: another DP size / bundle set)."""
        layout = trainer_layout(args)  # validates world % (tp*pp*cp)
        self._args = args
        plan = getattr(self, "_reshard_plan", None)
        if plan is not None and layout != dict(plan.target):
            # back on another layout (e.g. REBUILD_OLD / restore_source): the DP-change batch guard
            # of the abandoned target no longer applies (review L-1); restore_cut_resharded sets it again.
            self._reshard_plan = None

    def save_cut(self, *, epoch: int, context: "CutContext") -> str:
        """Write every rank's shard, then commit the manifest; returns the cut id.

        Refuses (``CutError``) an incomplete cut: missing optimizer/RNG on any
        rank, scheduler progress that disagrees with the driver's local step,
        a non-zero ``carried_over``/ready-unconsumed ledger, an unsettled outer
        commit or a missing data cursor.
        """
        return self.finish_cut(self.start_cut(epoch=epoch, context=context, background=False))

    def start_cut(self, *, epoch: int, context: "CutContext", background: bool = True) -> dict[str, Any]:
        """The part of :meth:`save_cut` that must run at the step boundary: the
        context checks and every rank's state capture. With ``background`` the ranks
        write and hash their shards in a thread while training goes on; :meth:`finish_cut`
        (later, before the next cut) collects them and commits the manifest. Nothing
        names the cut until the manifest is committed. Returns the pending cut."""
        from yeto.rl.engine.cut import CutError, context_problems, cut_dir
        from .cut_plugin import SAVE_CUT_SHARD, config_problems

        cut_id = context.cut_id
        runtime = self._runtime(context)
        # Everything that does not need the shards is refused before any rank writes.
        problems = context_problems(
            cut_id=cut_id, progress=context.progress, algorithm=context.algorithm, data=context.data,
            ledger=context.ledger, outer=context.outer, runtime=runtime,
            in_flight=tuple(getattr(context, "in_flight", ()) or ()),
            max_policy_age=int((context.ledger or {}).get("max_policy_age", 0) or 0),
        ) + config_problems(self._args)
        if problems:
            raise CutError("refusing to save a cut: " + "; ".join(problems))
        directory = cut_dir(context.root, cut_id)
        # the critic cut runs in finish_cut and reads the critic as it is then: inline only
        background = bool(background) and self._critic is None
        critic = self._save_critic_cut(directory / "critic", context.progress.policy_version)
        kwargs = {"directory": str(directory), "cut_id": cut_id, **({"background": True} if background else {})}
        results = [dict(s) for s in self._run(self._actor.run_plugin(SAVE_CUT_SHARD, kwargs))]
        # how each rank took its state (device copies or host path, and why)
        capture = [dict(s["capture"]) for s in results if isinstance(s.get("capture"), Mapping)]
        return {"epoch": int(epoch), "context": context, "runtime": runtime, "directory": directory,
                "background": background, "results": results, "critic": critic,
                **({"capture": capture} if capture else {})}

    def finish_cut(self, pending: Mapping[str, Any]) -> str:
        """Collect the shards of :meth:`start_cut` and commit the manifest; returns the cut id."""
        return self.collect_cut(pending)()

    def collect_cut(self, pending: Mapping[str, Any]) -> Callable[[], str]:
        """The trainer part of :meth:`finish_cut` (collect and check every rank's
        shard summary, build the manifest). Returns the commit of that manifest: plain
        filesystem work (no trainer call), so the caller may run it on another thread.
        Raises like :meth:`finish_cut` before anything is committed."""
        from yeto.rl.engine.cut import CutError, CutFile, CutManifest, commit_manifest
        from .cut_plugin import FINISH_CUT_SHARD

        epoch, context, runtime = pending["epoch"], pending["context"], pending["runtime"]
        cut_id = context.cut_id
        summaries = list(pending["results"])
        if pending["background"]:
            started = [s for s in summaries if "refused" not in s]
            summaries = [s for s in summaries if "refused" in s]
            if started:
                summaries += [dict(s) for s in self._run(
                    self._actor.run_plugin(FINISH_CUT_SHARD, {"cut_id": cut_id}))]
        # where each rank's background shard was written (writer process, or this
        # thread after a writer-process failure); reported with rl_cut_committed
        self.last_cut_writer = [dict(s["writer"]) for s in summaries if isinstance(s.get("writer"), Mapping)]
        problems: list[str] = []
        refused = [f"[{s.get('refusal_kind', 'refused')}] {s['refused']}" for s in summaries if "refused" in s]
        if refused:
            raise CutError("rank refused the cut: " + "; ".join(sorted(set(refused))))
        expected = trainer_workers(self._args)
        if len(summaries) != expected:
            raise TrainStepError(f"expected {expected} cut shards (one per rank), got {len(summaries)}")
        problems += optimizer_coverage_problems(summaries)
        if problems:
            raise CutError("refusing an incomplete cut: " + "; ".join(problems))
        resume = self._resume_manifest(context, summaries)
        critic = pending.get("critic")
        if critic is not None:  # 4.3; absent for every critic-free trainer (manifest unchanged)
            runtime = {**runtime, "critic": critic}
        manifest = CutManifest(
            cut_id=cut_id,
            epoch=int(epoch),
            runtime=runtime,
            progress=context.progress,
            algorithm=context.algorithm,
            data=context.data,
            ledger=context.ledger,
            outer=context.outer,
            in_flight=tuple(getattr(context, "in_flight", ()) or ()),
            resume=resume.to_dict(),
            created_unix=time.time(),
            files=tuple(
                CutFile(s["path"], s["sha256"], int(s["bytes"]), s["coord"]) for s in summaries
            ),
            rank_summaries=tuple(
                {k: s[k] for k in ("path", "scheduler_samples", "has_optimizer_state", "has_rng",
                                   "state_digest", "rng_digest", "components", "train_state_digest",
                                   "weight_version", "object_key", "object_bytes", "object_checksum") if k in s}
                for s in summaries
            ),
        )
        if problems:
            raise CutError("refusing an incomplete cut: " + "; ".join(problems))
        root, check_files = context.root, context.shared_filesystem
        store = getattr(context, "store", None)

        def commit() -> str:
            commit_manifest(root, manifest, check_files=check_files,
                            remote_sizes=uploaded_shard_sizes(store, summaries),
                            remote_checksums=uploaded_shard_checksums(store, summaries))
            return cut_id

        return commit

    def _resume_manifest(self, context: "CutContext", summaries: list[Mapping[str, Any]]) -> Any:
        """Resume manifest of this cut: run counters plus every rank's optimizer state."""
        from yeto.rl.engine.resume_manifest import ResumeManifest, require_saveable

        manifest = ResumeManifest(
            global_step=int(context.progress.local_step),
            data_watermark=int(context.data["sample_offset"]),
            scheduler_increment=int(context.progress.global_batch_size),
            ranks=self._rank_resume_states(list(summaries), "save_cut"),
        )
        require_saveable(manifest)
        return manifest

    def _runtime(self, context: "CutContext") -> dict[str, Any]:
        return {
            "backend_fingerprint": context.backend_fingerprint,
            "layout": self.layout(),
            "rng_policy": "exact",
            "precision": "fp16" if getattr(self._args, "fp16", False) else (
                "bf16" if getattr(self._args, "bf16", False) else "fp32"),
            "distributed_optimizer": bool(getattr(self._args, "use_distributed_optimizer", False)),
            "shard_schema": "yeto.cut_shard/v1",
        }

    def reshard_problems(self, plan: Any, *, args: Any = None, spec: Any = None,
                         spec_sha256: str | None = None, certified: Any = None) -> list[str]:
        """``CuttableTrainer.reshard_problems``: the Miles DP-change checks (:func:`.reshard.reshard_problems`)."""
        from .reshard import reshard_problems

        return reshard_problems(plan, args=args, spec=spec, spec_sha256=spec_sha256, certified=certified)

    def actual_layout(self) -> dict[str, int]:
        """Layout read back from the running ranks (not from args)."""
        from .cut_plugin import RANK_COORDS

        coords = [dict(c) for c in self._run(self._actor.run_plugin(RANK_COORDS, {}))]
        if not coords:
            raise TrainStepError("trainer reported no ranks")
        first = coords[0]
        return {
            "world": len(coords),
            "tp": int(first.get("tp_size", 1)),
            "pp": int(first.get("pp_size", 1)),
            "cp": int(first.get("cp_size", 1)),
            "ep": int(first.get("ep_size", 1)),
            "dp": int(first.get("dp_size", 1)),
        }

    def restore_cut(self, cut_id: str, *, epoch: int, root: str, expect: Any,
                    shared_filesystem: bool = True) -> Any:
        """Verify the cut against the running trainer, load it on every rank and check the digests.

        After loading, each rank re-exports its state; the digest of adapter +
        optimizer (FP32 main, moments, step, hyper-parameters) + scheduler +
        Megatron counters, and the RNG digest, must equal the saved ones.

        Only for a freshly built trainer (its LR scheduler must be at 0:
        Megatron ``load_state_dict`` adds the saved progress). ANY exception
        raised here leaves the trainer in an unknown state: the caller treats
        it as RECOVERY_REQUIRED and never resumes training on it.
        """
        from yeto.rl.engine.cut import CutError, cut_dir, verify_cut
        from yeto.rl.engine.resume_manifest import require
        from .cut_plugin import RESTORE_CUT_SHARD

        self._reshard_plan = None  # exact same-shape restore: no DP change to guard (review L-1)

        manifest = verify_cut(root, cut_id, expect, check_files=shared_filesystem)
        if manifest.epoch > epoch:
            raise CutError(f"cut epoch {manifest.epoch} is newer than the restoring epoch {epoch}")
        actual = self.actual_layout()
        if dict(manifest.runtime["layout"]) != actual:
            raise CutError(f"cut layout {manifest.runtime['layout']} != running trainer layout {actual}")
        if not shared_filesystem and manifest.runtime.get("distributed_optimizer") and actual["dp"] > 1:
            # A DistOpt rank merges every DP shard of its (tp, pp): they must all be readable here.
            raise CutError("DistributedOptimizer with DP>1 needs a shared cut filesystem")
        self._prepare_native_restore(manifest)
        files = [f.to_dict() for f in manifest.files]
        results = [
            dict(r) for r in self._run(
                self._actor.run_plugin(
                    RESTORE_CUT_SHARD,
                    {"directory": str(cut_dir(root, cut_id)), "files": files, "cut_id": cut_id},
                )
            )
        ]
        refused = [f"[{r.get('refusal_kind', 'refused')}] {r['refused']}" for r in results if "refused" in r]
        if refused:
            # every rank refused before writing, or some ranks wrote: the
            # caller treats any restore_cut error as RECOVERY_REQUIRED either way
            raise CutError("rank refused the restore: " + "; ".join(sorted(set(refused))))
        saved = {s["path"]: s for s in manifest.rank_summaries}
        if len(results) != len(saved) or {r["path"] for r in results} != set(saved):
            raise CutError(f"restored shards {sorted(r['path'] for r in results)} != cut {sorted(saved)}")
        reference, resume_problems = self._restored_resume(manifest, expect, results)
        # The resume assertions name a reset Adam step / LR scheduler; the digest
        # diagnostics below locate any other difference. Both go into one error.
        prefix = ("resume assertions failed: " + "; ".join(resume_problems) + "; ") if resume_problems else ""
        for r in results:
            s = saved[r["path"]]
            for key in ("scheduler_samples", "state_digest", "rng_digest"):
                if r[key] != s[key]:
                    saved_c, now_c = s.get("components") or {}, r.get("components") or {}
                    differ = sorted(k for k in set(saved_c) | set(now_c) if saved_c.get(k) != now_c.get(k))
                    raise CutError(f"{prefix}{r['path']}: restored {key} differs from the cut; "
                                   f"cut->reexport {r.get('optimizer_cut_vs_reexport')}; "
                                   f"cut->after_load {r.get('optimizer_cut_vs_after_load')}; "
                                   f"after_load->reexport {r.get('optimizer_after_load_vs_reexport')}; "
                                   f"rank diff {r.get('diff')}; "
                                   f"differing components ({len(differ)}): {differ[:40]}")
        require(resume_problems, "restored optimizer does not continue the cut; refusing to resume")
        self._restore_critic_cut(cut_dir(root, cut_id) / "critic", manifest)
        self.optimizer_steps_total = int(manifest.progress.local_step)
        self._resume_reference = reference
        self._resume_cursor_confirmed = False
        return manifest

    def _restored_resume(self, manifest: Any, expect: Any,
                         results: list[Mapping[str, Any]]) -> tuple[Any, list[str]]:
        """The cut's resume manifest and every resume assertion the restored ranks fail
        (guards against a silently reset Adam step). The data watermark is
        not checked here: the data cursor is restored after this call, by the driver
        or the trainer rebuild, which then call :meth:`confirm_resumed_data_cursor`."""
        from yeto.rl.engine.cut import CutError
        from yeto.rl.engine.resume_manifest import ResumeManifest, restore_problems

        if not manifest.resume:
            raise CutError(f"cut {manifest.cut_id!r} has no resume manifest (written by an older version); "
                           "refusing to resume without the optimizer-continuity checks")
        saved = ResumeManifest.from_dict(manifest.resume)
        now = ResumeManifest(
            global_step=int(expect.local_step),
            data_watermark=saved.data_watermark,  # unused: check_data_watermark=False
            scheduler_increment=saved.scheduler_increment,
            ranks=self._rank_resume_states(results, "restore_cut"),
        )
        return saved, restore_problems(saved, now, check_data_watermark=False)

    def _resharded_resume(self, manifest: Any, expect: Any, results: list[Mapping[str, Any]]) -> Any:
        """Resume assertions for a DP change. Shard names and optimizer
        ranges change, so per-rank moment fingerprints have no counterpart; the
        run-wide counters (global step, every rank's Adam step, LR scheduler
        progress, applied LRs) must still continue the cut. Moments are covered by
        the plugin's slice check; the data watermark by confirm_resumed_data_cursor."""
        from yeto.rl.engine.cut import CutError
        from yeto.rl.engine.resume_manifest import ResumeManifest, require, restore_problems, run_wide_reference

        if not manifest.resume:
            raise CutError(f"cut {manifest.cut_id!r} has no resume manifest (written by an older version); "
                           "refusing to resume without the optimizer-continuity checks")
        ranks = self._rank_resume_states(results, "restore_cut_resharded")
        reference = run_wide_reference(ResumeManifest.from_dict(manifest.resume), ranks)
        now = ResumeManifest(int(expect.local_step), reference.data_watermark, reference.scheduler_increment, ranks)
        require(restore_problems(reference, now, check_data_watermark=False),
                "resharded optimizer does not continue the cut; refusing to resume")
        return reference

    def restore_cut_resharded(self, cut_id: str, *, epoch: int, root: str, expect: Any, plan: Any,
                              certified: Any = None, shared_filesystem: bool = True) -> dict[str, Any]:
        """Load a cut written at ``plan.source`` DP into this freshly built trainer at ``plan.target`` DP (4.6).

        ``expect`` describes the run with the SOURCE layout (the cut's). The
        edge is refused before any rank writes when :func:`.reshard.reshard_problems`
        finds anything (layout other than DP changes, batch/loss normalization,
        uncertified algorithm, unsupported precision/optimizer) or the ranks
        cannot read every DP shard. After loading, every rank's re-exported
        optimizer ranges must equal the gathered cut, the gathered full-state
        digest must agree across the DP ranks of each (tp, pp), and the RNG
        source of every rank must match the recorded mapping. As with
        :meth:`restore_cut`, ANY exception means RECOVERY_REQUIRED.
        """
        from dataclasses import replace

        from yeto.rl.engine.cut import CutError, cut_dir, verify_cut
        from .cut_plugin import RANK_COORDS, RESTORE_RESHARDED_SHARD
        from .reshard import ReshardRefused, reshard_problems, rng_mapping
        if getattr(self, "_critic", None) is not None:  # rl-algo-critic-family 4.3 (critic excludes elastic)
            raise CutError("a resharded (DP-change) restore with a critic is not supported")

        problems = reshard_problems(plan, args=self._args, spec=self._spec, certified=certified)
        if not shared_filesystem:
            problems.append("a DP change needs a shared cut filesystem (every rank reads all DP shards)")
        if problems:
            raise ReshardRefused("DP edge refused: " + "; ".join(problems))
        manifest = verify_cut(root, cut_id, replace(expect, layout=dict(plan.source)), check_files=True)
        if manifest.epoch > epoch:
            raise CutError(f"cut epoch {manifest.epoch} is newer than the restoring epoch {epoch}")
        coords = [dict(c) for c in self._run(self._actor.run_plugin(RANK_COORDS, {}))]
        actual = self.actual_layout()
        if actual != dict(plan.target):
            raise CutError(f"running trainer layout {actual} != planned target {dict(plan.target)}")
        mapping = rng_mapping(plan, coords, self._args)
        self._prepare_native_restore(manifest)
        files = [f.to_dict() for f in manifest.files]
        results = [
            dict(r) for r in self._run(
                self._actor.run_plugin(
                    RESTORE_RESHARDED_SHARD,
                    {"directory": str(cut_dir(root, cut_id)), "files": files, "cut_id": cut_id,
                     "source_dp": int(plan.source["dp"]), "rng_policy": plan.rng_policy},
                )
            )
        ]
        if len(results) != int(plan.target["world"]):
            raise CutError(f"{len(results)} ranks restored, target world is {plan.target['world']}")
        by_group: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for r in results:
            if r["scheduler_samples"] != manifest.progress.scheduler_samples:
                raise CutError(f"rank {r['coord']}: scheduler at {r['scheduler_samples']} samples after restore")
            by_group.setdefault((r["coord"]["tp"], r["coord"]["pp"]), []).append(r)
        for key, group in sorted(by_group.items()):
            if len({r["full_state_digest"] for r in group}) != 1:
                raise CutError(f"tp{key[0]}/pp{key[1]}: DP ranks gathered different states")
            covered = set().union(*(set(r["optimizer_names"]) for r in group))
            if not set(group[0]["adapter_names"]) <= covered:
                raise CutError(f"tp{key[0]}/pp{key[1]}: optimizer ranges do not cover every adapter")
        expected = {(m["coord"]["tp"], m["coord"]["pp"], m["coord"]["dp"]): m["source"] for m in mapping}
        for r in results:
            c = r["coord"]
            if expected.get((c["tp"], c["pp"], c["dp"])) != r["rng"]:
                raise CutError(f"rank {c}: RNG {r['rng']} does not follow the recorded mapping")
        reference = self._resharded_resume(manifest, expect, results)
        self._reshard_plan = plan  # every later batch is guarded (batch_guard_problems)
        self.optimizer_steps_total = int(manifest.progress.local_step)
        self._resume_reference = reference
        self._resume_cursor_confirmed = False
        return {"manifest": manifest, "plan": plan.to_dict(), "rng_mapping": mapping,
                "full_state_digests": {f"tp{k[0]}_pp{k[1]}": g[0]["full_state_digest"]
                                       for k, g in sorted(by_group.items())},
                "ranks": results}


def trainer_workers(args: Any) -> int:
    return int(getattr(args, "actor_num_nodes", 1) or 1) * int(getattr(args, "actor_num_gpus_per_node", 1) or 1)


def trainer_layout(args: Any) -> dict[str, int]:
    """TP/PP/CP/EP and the derived DP of the single trainer cell."""
    tp = int(getattr(args, "tensor_model_parallel_size", 1) or 1)
    pp = int(getattr(args, "pipeline_model_parallel_size", 1) or 1)
    cp = int(getattr(args, "context_parallel_size", 1) or 1)
    ep = int(getattr(args, "expert_model_parallel_size", 1) or 1)
    world = trainer_workers(args)
    if world % (tp * pp * cp):
        raise TrainStepError(f"world size {world} is not divisible by tp*pp*cp={tp * pp * cp}")
    return {"world": world, "tp": tp, "pp": pp, "cp": cp, "ep": ep, "dp": world // (tp * pp * cp)}
