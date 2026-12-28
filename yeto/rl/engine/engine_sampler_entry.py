"""Process entry of the engine sampler island (``python -m
yeto.rl.engine.engine_sampler --spec SPEC.json``).

:func:`~.engine_sampler.build_engine_sampler` wires the island from objects;
this module builds those objects from one JSON spec file that the launch
layer writes (the stage-1 plan writes it with ``yeto-stage1 plan``), then runs
the island to its data end. It adds no sampling logic of its own.

The spec (:class:`SamplerSpec`, every key below is required unless marked):

* ``sampler_id``: the sampler's buffer shard and sample id prefix;
* ``engine``: ``{"factory": "module:callable", ...}``; the factory (adapter
  layer, e.g. ``yeto.rl.adapters.sampler_engines.from_spec:build``) builds the
  engine from this section;
* ``sampling``: :class:`~.sampler_engine.SamplingParams` fields;
* ``rollout_fields`` (optional): ``{"routed_experts": bool, "top_logprobs_num": int,
  "fp32_lm_head": bool}``, the per-token fields every sample must carry
  (R3 routed experts; the top-K log-probs of score_centering, K default 128;
  the fp32 lm-head the trainer's ``engine.version_fields`` check expects). The
  section is handed to the engine factory inside the engine section and checked
  against the built engine's capabilities (:func:`check_rollout_fields`); with
  top-K log-probs the sampling must be score_centering's (temperature 1, top_p 1,
  top_k -1, neutral penalties, no log-prob mode switch);
* ``platform`` (optional): ``cuda`` (default) / ``rocm`` / ``ppu`` / ``npu``, the
  accelerator the engine runs on; handed to the engine factory the same way
  (``rocm`` turns on the SGLang ROCm environment preset and the AMD card check);
* ``num_rollouts`` (optional with ``until_trainers_end``), ``max_backlog_groups``, ``max_prompt_tokens``;
  optional ``base_version`` (0), ``base_dir`` (the engine's base weights),
  ``start_on_latest`` (false: start on ``base_dir``; true: on the store's newest
  release, ``role_switch.sampler_spec_on_release``, so a restarted sampler does
  not generate its first round on the base weights),
  ``min_round_s``, ``poll_s``, ``live_poll_s``, ``max_consecutive_load_failures``;
  ``reload_max_defer_s`` (default 600; null: no bound): the longest a release
  waits on running agentic trials before it is loaded anyway;
* ``store``: the run's checkpoint store (``store_for``; an ``oss://`` store
  needs the store environment of :mod:`yeto.cloud.oss_store`);
  ``release_dir``: the release directory the sampler follows (optional,
  default ``policy-releases``); ``buffer_root``: the store holding
  ``sample-buffer/`` (optional, default ``store``); ``buffer_shards``: the
  sampler shards of a run with several samplers on one shared directory
  (optional; the sampler writes its own shard, the trainer merges them, as
  ``--rl-buffer-shards`` on the Miles sampler);
* ``prompts``: ``{"path": JSONL, "input_key", "label_key", "groups_per_round",
  "format": "text" | "chat"}`` -- round ``r`` takes the
  ``groups_per_round`` rows after row ``r * groups_per_round`` (wrapping);
  optional ``"data_slot": "I/N"``: the sampler draws only rows ``i % N == I``
  (``sample_roles.DataSlot``; several samplers of one run draw disjoint prompts);
  ``chat`` applies the tokenizer's chat template of ``tokenizer`` (default
  ``base_dir``) to a message list (``trust_remote_code``: optional, false);
  ``agentic`` rows carry an agent task mapping in ``task_key`` (default
  ``metadata``): before any engine starts, every task the sampler would draw
  must have its task directory under ``HARBOR_TASKS_DIR`` (:func:`check_task_dirs`);
  ``missing_tasks``: ``"error"`` (default: refuse the start, naming the first ids
  and the count) or ``"skip"`` (draw only the rows whose task is staged, and say
  which were left out; not with ``dispense``);
* ``reward``: ``"module:function"`` called as ``function(item, completion)``
  -> float, or a Miles reward (``async score(args, sample)``) when
  ``reward_kind`` is ``"miles"``;
* ``checks``: :class:`~.sampler_checks.PostLoadChecks` keyword overrides
  (optional; e.g. ``expected_expert_matrices``);
* ``expert_selection_sha256`` (optional): the partial-experts selection the
  trainer runs with (Kimi-K3.1, INTERFACES 2.3); a release whose record's
  ``manifest.expert_selection_sha256`` differs is refused and the served
  weights are kept;
* ``expert_trainable_sha256`` (optional): the selection's ``trainable_sha256``; when
  set the gate compares ``manifest.partial_experts.trainable_sha256`` instead, so a
  trainer running the same trainable experts under another EP layout (another slot
  order, hence another ``expert_selection_sha256``) is accepted;
* ``rollout_quant``: optional ``{"tier", "apply"}``, applied first
  (:func:`apply_rollout_quant`);
* ``incarnation_lease``: optional (default on, in the buffer store): ``false``, or
  ``{"store", "poll_s", "write_check_s", "max_unread_s"}`` (:mod:`.incarnation_lease`):
  the incarnation claims the island's lease at join and leaves FENCED, writing no
  more groups, once another incarnation holds it; a lease it could not read for
  ``max_unread_s`` (default 60; null: no bound) holds its group writes back until
  a read succeeds again (``rl_sampler_write_deferred``);
* ``write_defer_max_s``: optional (default 600): the longest group writes wait for
  a store that does not answer whether the sampler still holds the task and the
  shard; past it (or when the sampler is asked to stop) a waiting group is given
  up and its task released (``EngineRound._write_refusal``);
* ``vram_guard``: optional ``{"high_frac", "realert_s", "interval_s"}`` of the
  card sampler's high-VRAM alert (``vram_guard.VramWatch``; default 0.97, every
  600 s while high, a sample every 60 s): ``rl_sampler_vram_high`` /
  ``rl_sampler_vram_ok`` on the tape;
* ``max_read_outage_s`` (default 1800; null: no bound) / ``max_damaged_latest_reads``
  (default 120): optional, the store read outage that ends the island
  (``sampler_loop.StoreReadOutage``);
* ``breakers``: optional, a breakers section (``yeto.breakers``; the ``sampler`` and
  ``harness`` entries apply here). Every limit above is also a breaker registry
  entry (``yeto.breakers.layers.sampler``) whose spec alias is the key named here;
  a section value that disagrees with the key refuses the start. Each trip writes
  ``rl_breaker`` on the tape next to its own event;
* ``until_trainers_end`` (optional, default 0: off): generate until this many
  trainers that read the store wrote their end record in its
  ``sample-buffer/trainers-ended/`` (the record a Miles trainer writes when its run
  ends normally, ``sampler_resume.write_trainer_end``; the convention of a Miles
  sampler island with ``--rl-sampler-until-trainers-end``): no round starts after
  that, the round in flight writes its groups, and the sampler leaves FINISHED
  after ``rl_sampler_trainers_ended``. Only the store's own records count (an
  external pool of trainer k reads ``trainer<k>/``); ``num_rollouts`` may then be
  left out (no round limit). r2 data path only;
* ``island`` (optional, default null): the learner id of the trainer the sampler
  feeds; ``rl_sampler_start`` carries it with the ``store``;
* ``event_tape``: the JSONL tape file of the island's events; each
  incarnation writes its own file next to it (``events.<incarnation>.jsonl``),
  so a replacement container never overwrites an earlier one's tape.

Replacement: the process is one incarnation of the sampler
(``sampler_resume.new_incarnation``). It reads where the earlier incarnations
got to from the buffer (``sampler_resume.resume_point``), starts at the next
round, and writes ``rl_sampler_join`` / ``rl_sampler_leave`` plus one member
record per incarnation in the buffer store. With ``YETO_SPOT_RECLAIM_MARKER``
set, SIGINT/SIGTERM write the reclaim marker; the island then starts no new
round, writes no more groups and leaves as PREEMPTED. The process exits with
``RECLAIM_EXIT_CODE`` within ``RECLAIM_DEADLINE_S`` of the marker, also when a
trial or a boat sandbox call still blocks (``ReclaimDeadline``).

A session host runs without the marker (it refuses one at start), so on a host
SIGTERM and SIGINT stop the host, not the run (:class:`HostStopSignals`): no new
round and no new agentic group starts (the groups that never started are left
unrun), the started groups run their trials to the end and settle, a call that
finds no engine up ends at once (as at the wait limit) instead of waiting; a second
signal gives up the trials still running, as a reclaim does. The host leaves
STOPPED with ``signal`` in the leave detail (no ``rl_learner_finalized``: the next
host incarnation continues), gives its dispensed rows back, stops its engine
registry and its side of the pool (the engines keep running and registered), and
exits 0. An engine pool's run end counts only FINISHED, so the engines stay for the
host that comes back. A signal during the last round stops the loop before its
flush and its data end (the queued groups would never start): the round's started
groups settle, the host leaves STOPPED, and the next incarnation, with no round
left, writes the data end and leaves FINISHED. A run that ended before the signal
(the data end written, the island's stop, the trainers' end) leaves FINISHED. Every
other sampler's signal handling is unchanged.

Nothing here was run on a PPU or NPU node.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib
import inspect
import json
import os
import sys
import threading
import time
import types
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

from yeto.exact_argparse import ExactArgumentParser
from .engine_sampler import START_EVENT, EngineSamplerConfig, PromptItem, Reward, build_engine_sampler
from .sampler_checks import PostLoadChecks
from .data_split import DataSlot
from .sampler_engine import (
    Completion,
    SamplerEngine,
    SamplerEngineError,
    SamplingParams,
    returns_routed_experts,
    score_centering_logprob_mode_problems,
    score_centering_sampling_problems,
    top_logprobs_num,
    version_fields,
)

PROMPT_FORMATS = ("text", "chat", "agentic")
MISSING_TASKS = ("error", "skip")  # prompts.missing_tasks
MISSING_TASKS_SHOWN = 10  # task ids a missing-task message names
TASKS_DIR_ENV = "HARBOR_TASKS_DIR"
ROLLOUT_FIELDS = "rollout_fields"
ROLLOUT_FIELD_KEYS = ("routed_experts", "top_logprobs_num", "fp32_lm_head")
PLATFORM = "platform"
PLATFORMS = ("cuda", "rocm", "ppu", "npu")
REWARD_KINDS = ("neutral", "miles")
UNTIL_TRAINERS_END = "until_trainers_end"
ISLAND = "island"


class SamplerSpecError(ValueError):
    """The sampler spec file is incomplete or contradicts itself."""


# the stderr line of a refused spec (exit 2): a pool fails at the first one instead of
# ordering another machine for the same spec (yeto.launch.pool.island_pool.SPEC_REJECTED_MARKERS)
SPEC_REJECTED_MARKER = "[engine-sampler] spec rejected:"


class SamplerStartError(RuntimeError):
    """The sampler could not start for a reason outside its spec: the spec file could not
    be read on this node, the sandbox gateway or docker daemon did not answer, the
    readiness manifest's store failed a read. It may pass on another try or another node,
    so it exits :data:`START_ERROR_EXIT_CODE` with :data:`START_ERROR_MARKER`, never the
    spec-rejected exit 2 a pool fails on at once."""


START_ERROR_EXIT_CODE = 4
START_ERROR_MARKER = "[engine-sampler] start failed (not the spec):"
DOCKER_HOST_ENV = "DOCKER_HOST"  # yeto.rl.harness.harbor.remote_docker_env.DOCKER_HOST_ENV
HOST_ENGINES_HEARTBEAT_S = 60.0  # a session host waiting for its engine pool's first engine says so this often


def _require(doc: Mapping[str, Any], key: str, where: str = "spec") -> Any:
    if key not in doc:
        raise SamplerSpecError(f"{where}.{key} is required")
    return doc[key]


def _import(target: str) -> Any:
    module, _, attr = str(target).partition(":")
    if not module or not attr:
        raise SamplerSpecError(f"{target!r} is not 'module:attribute'")
    return getattr(importlib.import_module(module), attr)


# ------------------------------------------------------------------- engine

def build_engine(spec: Mapping[str, Any]) -> SamplerEngine:
    """The engine adapter of ``spec["engine"]``: ``factory`` (``module:callable``,
    an adapter-layer function) builds it from the engine section. The neutral
    core names no adapter (import boundaries, ``yeto/rl/engine/README.md``)."""
    engine = dict(_require(spec, "engine"))
    fields = spec.get(ROLLOUT_FIELDS)
    if fields is not None:
        if not isinstance(fields, Mapping) or set(fields) - set(ROLLOUT_FIELD_KEYS):
            raise SamplerSpecError(f"{ROLLOUT_FIELDS} must be a mapping with keys from {ROLLOUT_FIELD_KEYS}")
        if ROLLOUT_FIELDS in engine and dict(engine[ROLLOUT_FIELDS]) != dict(fields):
            raise SamplerSpecError(f"{ROLLOUT_FIELDS} given twice (spec and engine section) and they differ")
        engine[ROLLOUT_FIELDS] = dict(fields)
    platform = spec.get(PLATFORM)
    if platform is not None:
        if platform not in PLATFORMS:
            raise SamplerSpecError(f"{PLATFORM} must be one of {PLATFORMS}, got {platform!r}")
        if PLATFORM in engine and engine[PLATFORM] != platform:
            raise SamplerSpecError(f"{PLATFORM} given twice (spec and engine section) and they differ")
        engine[PLATFORM] = platform
    agentic = spec.get("agentic")
    if isinstance(agentic, Mapping) and agentic.get("fast_lane") is not None \
            and engine.get("adapter") in ("vllm-server", "vllm-remote", "vllm-agent"):
        from yeto.rl.agentic import HarnessConfigError  # noqa: PLC0415

        from .agentic_round import fast_lane_settings  # noqa: PLC0415

        try:
            fl = fast_lane_settings(spec)
        except HarnessConfigError as error:
            raise SamplerSpecError(str(error)) from None
        if fl is not None and fl.pass_vllm_priority:
            options = dict(engine.get("options") or {})
            options.setdefault("pass_vllm_priority", True)
            engine["options"] = options
    factory = _import(_require(engine, "factory", "engine"))
    try:
        built = factory(engine)
    except (KeyError, TypeError, ValueError) as error:
        raise SamplerSpecError(f"engine: {error}") from None
    check_rollout_fields(spec, built)
    return built


def session_host_pool(spec: Mapping[str, Any], host: Any, *, store: Any = None,
                      emit: Callable[..., None] | None = None, should_stop: Callable[[], bool] = lambda: False,
                      environ: Mapping[str, str] | None = None, registry_kw: Mapping[str, Any] | None = None,
                      heartbeat_s: float = HOST_ENGINES_HEARTBEAT_S) -> Any:
    """The engine of a session host: a :class:`~.host_loader.HostEnginePool` of
    ``vllm-agent`` adapters (:func:`~.session_host.agent_engine_spec`, built by the
    spec's engine factory) with the section's wait limit and health failures: one
    per ``session_host.engines.static`` entry, or, with ``engines.pool``, the
    engines an engine pool registers in the member store ``store``
    (:class:`~.engine_registry.EngineRegistry`: the first live ones build the pool,
    then the registry adds and takes out engines as their records come and go until
    the pool stops). The wait for the first engine has no limit but ``should_stop()``
    (an ``rl_sampler_waiting reason=engines`` event every ``heartbeat_s``); a stop
    before any engine registered raises :class:`HostStopped` (:func:`run` leaves for
    the stop's reason)."""
    from .host_loader import WAITING_EVENT, WAITING_FOR_ENGINES, build_host_pool  # noqa: PLC0415
    from .session_host import agent_engine_spec  # noqa: PLC0415

    kw: dict[str, Any] = {
        "wait_limit_s": host.wait_limit_s,
        "health_failures": host.health_failures,
        "group_affinity": host.group_affinity,
        "group_overflow_inflight": host.group_overflow_inflight,
        "group_overflow_slack": host.group_overflow_slack,
        "group_overflow_tokens": host.group_overflow_tokens,
    }
    fast_lane = getattr(host, "fast_lane", None)
    if fast_lane is None and isinstance(spec.get("agentic"), Mapping) and spec["agentic"].get("fast_lane") is not None:
        from .agentic_round import fast_lane_settings  # noqa: PLC0415

        fast_lane = fast_lane_settings(spec)
    if fast_lane is not None and getattr(fast_lane, "reserve_slots", 0) > 0:
        kw["fast_lane_reserve_slots"] = int(fast_lane.reserve_slots)
    if host.pool is None:
        engines = [(entry.id, build_engine(agent_engine_spec(spec, host, entry))) for entry in host.static]
        return build_host_pool(engines, **kw)
    from .engine_registry import EngineRegistry, agent_identity_check  # noqa: PLC0415

    if store is None:
        raise SamplerSpecError("session_host.engines.pool: the host reads its engines' records from the member "
                               "store, and none was given")
    say = emit or (lambda event, **fields: None)
    registry = EngineRegistry(store, lambda record: build_engine(agent_engine_spec(spec, host, record.entry)),
                              ports=host.pool, verify=agent_identity_check(host_agent_secret(host, environ)),
                              emit=say, **dict(registry_kw or {}))
    began = time.monotonic()
    while True:
        engines = registry.first_engines(wait_s=heartbeat_s, should_stop=should_stop)
        if engines:
            break
        if should_stop():
            raise HostStopped("session_host.engines.pool: stopped before any engine of the engine pool registered")
        say(WAITING_EVENT, reason=WAITING_FOR_ENGINES, waited_s=round(time.monotonic() - began, 1), engines={},
            registry=f"{len(registry.admitted())} admitted")
    pool = build_host_pool(engines, **kw)
    registry.attach(pool)
    pool.registry = registry  # stopped first by pool.stop()
    registry.start()
    return pool


HOST_SIGNAL_DETAIL = "signal"  # the leave detail of a session host stopped by SIGTERM / SIGINT


class HostStopSignals:
    """SIGTERM / SIGINT of a session host: the host stops, the run does not (module
    doc). A session host refuses the reclaim marker at start, so without this the
    signal ended the process at once, with no leave and its dispensed rows and
    sandboxes left to the next incarnation's sweeps. :meth:`install_for` sets the
    handlers on the main thread of a session host only (None for any other sampler,
    or with the reclaim marker armed: :func:`.sampler_resume.install_marker_signals`
    owns the signals then); the run reads the signal through :meth:`stop_with` (the
    island's stop) and :meth:`reason_with` (the leave: STOPPED, which an engine pool's
    run end does not count, so the engines stay for the next host incarnation), and
    :meth:`restore` puts the earlier handlers back. ``run_ended()``: whether the run
    itself ended (the loop wrote the data end before the signal; the caller's stop,
    the data path's, the trainers' end); then the leave is FINISHED as without a
    signal (:meth:`stops_host`). The first signal stops new groups (``stopping``: the
    island's stop, the loop's ``stopped_before_end``, the agentic round's
    ``stops_new_groups``, the engine pool's ``stop_waiting``); the second (``abandoning``) gives up the
    trials still running, as a reclaim does, and the host leaves at once (still
    STOPPED, exit 0)."""

    SIGNALS = ("SIGTERM", "SIGINT")

    def __init__(self, signal_mod: Any = None) -> None:
        import signal as _signal  # noqa: PLC0415

        self._signal = signal_mod or _signal
        self.received: str | None = None
        self.count = 0  # signals received
        self.run_ended: Callable[[], bool] = lambda: False
        self._previous: dict[int, Any] = {}

    @classmethod
    def install_for(cls, spec: Mapping[str, Any], environ: Mapping[str, str],
                    signal_mod: Any = None) -> "HostStopSignals | None":
        from .sampler_resume import RECLAIM_MARKER_ENV  # noqa: PLC0415

        if spec.get("session_host") is None or environ.get(RECLAIM_MARKER_ENV):
            return None
        if threading.current_thread() is not threading.main_thread():
            return None
        signals = cls(signal_mod)
        for name in cls.SIGNALS:
            num = getattr(signals._signal, name, None)
            if num is not None:
                signals._previous[num] = signals._signal.signal(num, signals._on_signal)
        return signals

    def _on_signal(self, signum: int, _frame: Any) -> None:
        self.count += 1  # flags only: the handler runs between any two bytecodes of the main thread
        if self.received is None:
            names = {getattr(self._signal, n, None): n for n in self.SIGNALS}
            self.received = names.get(signum) or f"signal {signum}"

    def stopping(self) -> bool:
        """A signal came: no new group starts, a call finds no engine: it ends."""
        return self.received is not None

    def abandoning(self) -> bool:
        """A second signal came: the trials still running are given up (the reclaim's cut)."""
        return self.count >= 2

    def stops_host(self) -> bool:
        """The loop stopped for the signal: the run did not end on its own meanwhile."""
        return self.received is not None and not self.run_ended()

    def stop_with(self, stop: Callable[[], bool] | None) -> Callable[[], bool]:
        return lambda: self.received is not None or (stop is not None and bool(stop()))

    def reason_with(self, stop_reason: Callable[[], Any] | None) -> Callable[[], Any]:
        """``stop_reason`` (the data path's), else, once a signal came and the run did
        not end, STOPPED with ``signal``: the host stopped and comes back."""
        def reason() -> Any:
            why = None if stop_reason is None else stop_reason()
            if why is not None or not self.stops_host():
                return why
            from yeto.rl.pool_client import LeaveReason  # noqa: PLC0415

            print(f"[engine-sampler] session host: {self.received} received: the host stops, its engines stay "
                  "(start the host again to continue the run)", flush=True)
            return LeaveReason.STOPPED, {HOST_SIGNAL_DETAIL: self.received}

        return reason

    @staticmethod
    def host_stopped(reason: Any, detail: Mapping[str, Any] | None) -> bool:
        """Whether a leave is a host stopped by a signal (its run goes on: no
        ``rl_learner_finalized``)."""
        return getattr(reason, "name", None) == "STOPPED" and HOST_SIGNAL_DETAIL in dict(detail or {})

    def restore(self) -> None:
        for num, previous in self._previous.items():
            if previous is not None:
                self._signal.signal(num, previous)
        self._previous = {}


class HostStopped(RuntimeError):
    """A session host stopped (reclaim, fence, trainers ended, the caller's stop) while
    it waited for the first engine of its engine pool: :func:`run` leaves for that
    reason, as an island stopped before its first round."""


def host_docker_host(parsed: Any, env: MutableMapping[str, str]) -> str | None:
    """``DOCKER_HOST`` of a session host: its own daemon (``session_host.docker_host``),
    so the trials' docker calls stay on this machine. For providers that do not use a
    local Docker daemon (``agentenv``, ``boat`` with ``docker_host`` unset), returns
    None without touching ``DOCKER_HOST``. Otherwise: unset -> set to it (returned);
    the same -> nothing (None); another daemon -> :class:`SamplerSpecError`."""
    if not parsed.docker_host:
        return None
    have = str(env.get(DOCKER_HOST_ENV) or "").strip()
    if not have:
        env[DOCKER_HOST_ENV] = parsed.docker_host
        return parsed.docker_host
    if have.rstrip("/") != parsed.docker_host.rstrip("/"):
        raise SamplerSpecError(f"session_host.docker_host {parsed.docker_host}: {DOCKER_HOST_ENV} is {have}; a "
                               "session host drives the docker daemon of its own machine (the trial containers are "
                               f"local to it): unset {DOCKER_HOST_ENV} or set it to {parsed.docker_host}")
    return None


def stale_handoff_detail(host: Any, stale: Any) -> dict[str, Any]:
    """The leave detail of a session host that took over a stale stop request at its join
    (``join_check``): its identity, which the engine pool's run end then ignores
    (``RunEndWatch``). Empty for any other sampler (its member record is unchanged) and
    without such a request."""
    if host is None or stale is None:
        return {}
    return {STALE_HANDOFF_DETAIL: list(stale)}


def host_stopped_leave(stopped: HostStopped, *, reclaimed: bool, fenced: bool, lease: Any,
                       stop_reason: Callable[[], Any] | None, until: Any, trainers_ended: Any,
                       leave: Callable[..., None], emit: Callable[..., None], node: Any = None,
                       prompts: Any = None) -> int:
    """The end of a session host stopped before its first engine (:class:`HostStopped`),
    as the island's own exit path decides it with no round run: a reclaim leaves
    PREEMPTED (the process then exits with the reclaim code, ``hold_after_reclaim``), a
    fence FENCED, the caller's stop reason its own leave, else (trainers ended, a stop)
    FINISHED with ``rl_finalized``. Returns the rounds run: 0."""
    from yeto.rl.pool_client import LeaveReason  # noqa: PLC0415

    print(f"[engine-sampler] {stopped}", flush=True)
    if until and getattr(trainers_ended, "seen", False) and not reclaimed:
        from .sampler_resume import TRAINERS_ENDED_EVENT  # noqa: PLC0415

        emit(TRAINERS_ENDED_EVENT, trainers=until, rounds=0)
    fence = None if reclaimed else (LeaveReason.FENCED, lease.detail()) if fenced and lease is not None \
        else None if stop_reason is None else stop_reason()
    why = {"rounds": 0, "dropped_groups": 0, "engines": "none registered"}
    continues = fence is not None and HostStopSignals.host_stopped(*fence)  # the host comes back
    if fence is not None:
        reason, detail = fence
        leave(reason, **{**why, **dict(detail)})
    else:
        reason = LeaveReason.PREEMPTED if reclaimed else LeaveReason.FINISHED
        leave(reason, **why)
    close = getattr(prompts, "close", None)
    if callable(close):  # the rows this sampler holds go back to the dispenser
        try:
            emit("rl_dispense_close", **(close() or {}))
        except Exception as error:  # noqa: BLE001 - the lease returns them anyway
            emit("rl_dispense_close", error=f"{type(error).__name__}: {error}")
    if not reclaimed and not continues:
        from yeto.rl.event_echo import FINALIZED_EVENT  # noqa: PLC0415

        emit(FINALIZED_EVENT, rounds=0)
    if node is not None:
        node.exit(RECLAIM_EXIT_CODE if reclaimed else 0, reason.name)
    return 0


def host_agent_secret(host: Any, environ: Mapping[str, str] | None = None) -> str:
    """The engine agents' shared secret of ``session_host.engines.agent_secret``: the
    file's content or the variable's value, stripped (never printed)."""
    how, ref = host.agent_secret
    if how == "path":
        try:
            value = Path(os.path.expanduser(ref)).read_text(encoding="utf-8").strip()
        except OSError as error:
            raise SamplerSpecError(f"session_host.engines.agent_secret: cannot read {ref}: "
                                   f"{error.strerror or error}") from None
    else:
        value = str((os.environ if environ is None else environ).get(ref) or "").strip()
    if not value:
        raise SamplerSpecError(f"session_host.engines.agent_secret: {ref} is empty")
    return value


def wait_for_lora_seed(config: EngineSamplerConfig, releases: Any, emit: Callable[..., None],
                       should_stop: Callable[[], bool], *, sleep: Callable[[float], None] = time.sleep,
                       ) -> EngineSamplerConfig | None:
    """Bind an immutable seed before launching the server or the agentic loop.

    A cold store may acquire its first release after start_on_latest took its
    snapshot. Preserve any previously resolved adapter, including version zero.
    """
    from .policy_release import LORA, ReleaseIncomplete

    waiting = False
    while not should_stop():
        seed = config.initial_lora_release or releases.latest()
        if seed is not None:
            if seed.weights != LORA:
                raise SamplerSpecError("live LoRA requires a LoRA seed, got a full release")
            try:
                directory = (config.initial_lora_dir if config.initial_lora_release is not None else None)
                directory = directory or Path(releases.resolve(seed))
            except ReleaseIncomplete:
                pass
            else:
                if should_stop():
                    return None
                if waiting:
                    emit("rl_sampler_policy_ready", rollout_id=0, policy_version=seed.version)
                return dataclasses.replace(config, initial_lora_release=seed, initial_lora_dir=directory,
                                           require_release=True)
        if not waiting:
            emit("rl_sampler_waiting_policy", rollout_id=0, reason="initial_lora_release")
            waiting = True
        sleep(max(0.05, min(config.poll_s, 1.0)))
    return None


def host_start_on_latest(releases: Any, config: Any, emit: Callable[..., None]) -> Any:
    """``start_on_latest`` on a session host: ``config`` with the newest release's
    version as its base version (the follower then serves that release,
    ``started_on_release``). The engines' agents fetch it; this host never resolves
    a release (no directory: ``base_dir`` None)."""
    latest = releases.latest()
    if latest is not None:
        config = dataclasses.replace(config, base_version=int(latest.version))
    emit("rl_sampler_start_on_latest", base_version=config.base_version, base_dir=None, resolved_on="engines")
    return config


def check_rollout_fields(spec: Mapping[str, Any], engine: Any, *,
                         environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The built engine must return every field ``spec["rollout_fields"]`` asks
    for (the trainer refuses a buffer without them much later, after GPU time
    was spent). Returns what the engine will write: the R3 flag, K and the
    ``engine.version_fields`` of the spec's sampling.

    Top-K log-probs (K > 0, asked for or returned) serve only score_centering, whose
    behavior distribution is the returned log-probs at temperature 1, top_p 1, no
    top-k and neutral penalties: any other sampling, vLLM ``--logprobs-mode`` in the
    engine's ``extra_args`` or a true ``SGLANG_RETURN_ORIGINAL_LOGPROB`` in its
    ``extra_env`` / ``environ`` (the sampler process environment the engine server
    inherits; None: the spec only, as in a pool dry run off the node) is refused
    (:func:`check_score_centering`)."""
    fields = spec.get(ROLLOUT_FIELDS) or {}
    sampling = dict(spec.get("sampling") or {"max_tokens": 1})
    sampling["stop"] = tuple(sampling.get("stop") or ())
    have = {"routed_experts": returns_routed_experts(engine), "top_logprobs_num": top_logprobs_num(engine),
            "version_fields": version_fields(engine, SamplingParams(**sampling))}
    if fields.get("routed_experts") and not have["routed_experts"]:
        raise SamplerSpecError(f"{ROLLOUT_FIELDS}.routed_experts: the engine {type(engine).__name__} returns "
                               "no routed experts (R3)")
    want_k = fields.get("top_logprobs_num", 128 if fields else 0) or 0
    if int(want_k) > 0 and have["top_logprobs_num"] < int(want_k):
        raise SamplerSpecError(f"{ROLLOUT_FIELDS}.top_logprobs_num = {want_k}: the engine returns "
                               f"{have['top_logprobs_num']}")
    if fields.get("fp32_lm_head") and not have["version_fields"]["fp32_lm_head"]:
        raise SamplerSpecError(f"{ROLLOUT_FIELDS}.fp32_lm_head: the engine serves no fp32 lm-head")
    check_score_centering(spec, engine, environ)
    return have


def check_score_centering(spec: Mapping[str, Any], engine: Any, environ: Mapping[str, str] | None = None) -> None:
    """Refuse a sampler whose top-K log-probs (K of ``rollout_fields`` or of the engine,
    > 0: score_centering is their only consumer) would not be the distribution its tokens
    are sampled from (:func:`score_centering_problems`). Nothing without top-K."""
    fields = spec.get(ROLLOUT_FIELDS) or {}
    k = max(int(fields.get("top_logprobs_num", 128 if fields else 0) or 0), top_logprobs_num(engine))
    if k <= 0:
        return
    problems = score_centering_problems(spec, environ)
    if problems:
        raise SamplerSpecError(
            f"{ROLLOUT_FIELDS}.top_logprobs_num {k}: the top-K log-probs are score_centering's behavior "
            f"distribution, valid only at temperature 1, top_p 1, top_k -1 and neutral penalties with the "
            f"engine's default log-probs; got {'; '.join(problems)}. The trainer would train on a "
            f"distribution the tokens were not sampled from. Fix the sampling, or set {ROLLOUT_FIELDS}."
            "top_logprobs_num 0 if the trainer does not train with score_centering")


def check_engine_host(engine: Any) -> None:
    """The adapter's own refusals of this machine (``check_this_host``, when the
    adapter has one), before anything starts: e.g. ``vllm-remote`` with R3 and no
    MoE layer count readable here. Raises :class:`SamplerSpecError`."""
    check = getattr(engine, "check_this_host", None)
    if not callable(check):
        return
    try:
        check()
    except SamplerEngineError as error:
        raise SamplerSpecError(str(error)) from None


def score_centering_problems(spec: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> list[str]:
    """Why the spec's sampling and engine section break score_centering's behavior
    distribution ([] when they do not): :func:`.sampler_engine.score_centering_sampling_problems`
    of ``spec["sampling"]`` and the log-prob mode switches of the engine's
    ``server.extra_args`` / ``server.extra_env`` and of ``environ``."""
    engine = spec.get("engine") if isinstance(spec.get("engine"), Mapping) else {}
    server = engine.get("server") if isinstance(engine.get("server"), Mapping) else {}
    problems = score_centering_sampling_problems(dict(spec.get("sampling") or {}))
    env = {**dict(environ or {}), **dict(server.get("extra_env") or {})}  # extra_env wins, as on the server
    problems += score_centering_logprob_mode_problems(server.get("extra_args") or (), env)
    return problems


def apply_rollout_quant(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    """``spec["rollout_quant"] = {"tier", "apply": "module:function"}`` (written by
    the launch layer) fills the tier's engine settings on this node; the adapter-layer
    function returns the new spec. No section: the spec is used as written."""
    section = spec.get("rollout_quant")
    if not section:
        return spec
    try:
        return _import(_require(section, "apply", "rollout_quant"))(spec)
    except ValueError as error:
        raise SamplerSpecError(f"rollout_quant: {error}") from None


# ------------------------------------------------------------------ prompts

class JsonlPrompts:
    """``prompts(rollout_id)`` over a local JSONL file (module doc)."""

    def __init__(self, path: str | Path, *, input_key: str, label_key: str | None, groups_per_round: int,
                 render: Callable[[Any], str] = str, data_slot: str | None = None,
                 task_key: str | None = None, task_check: TaskDirCheck | None = None) -> None:
        """``task_key``: the row field holding the agent task mapping (format
        ``agentic``); it goes into the item metadata as ``agent_task``.
        ``task_check``: the task directories this slot's rows must have
        (:func:`check_task_dirs`)."""
        self.path = Path(path)
        rows = list(enumerate(json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()
                              if line.strip()))
        if not rows:
            raise SamplerSpecError(f"prompts file {self.path} has no rows")
        try:
            self.slot = DataSlot.parse(data_slot)
            rows = self.slot.rows(rows)
        except ValueError as error:
            raise SamplerSpecError(f"prompts.data_slot: {error}") from None
        if task_check is not None and task_key is not None:
            rows = task_check.apply(rows, task_key, where=f"{self.path}"
                                    + ("" if data_slot is None else f" (slot {data_slot})"))
        # the prompt ids keep the file's row numbers, so two slots never share one
        self.row_numbers = [i for i, _ in rows]
        self.rows = [row for _, row in rows]
        if int(groups_per_round) < 1:
            raise SamplerSpecError("prompts.groups_per_round must be >= 1")
        if int(groups_per_round) > len(self.rows):
            # rounds wrap over the file, but one round drawing a row twice would write two
            # groups under one key (the payload name carries the row): refuse before any GPU time
            raise SamplerSpecError(f"prompts.groups_per_round {int(groups_per_round)} exceeds the {len(self.rows)} "
                                   f"rows of {self.path}{'' if data_slot is None else f' in slot {data_slot}'}: "
                                   "a round would draw a prompt twice")
        self.input_key, self.label_key = input_key, label_key
        self.groups_per_round = int(groups_per_round)
        self.render = render
        self.task_key = task_key

    def cursor(self, rollout_id: int) -> dict[str, int]:
        """The data position after round ``rollout_id`` drew its prompts (the
        ``sampler_round`` record; rounds draw by rollout id, so it only documents)."""
        return {"row_offset": (int(rollout_id) + 1) * self.groups_per_round}

    def __call__(self, rollout_id: int) -> list[PromptItem]:
        start = int(rollout_id) * self.groups_per_round
        items = []
        for offset in range(self.groups_per_round):
            index = self.row_numbers[(start + offset) % len(self.rows)]
            row = self.rows[(start + offset) % len(self.rows)]
            if self.input_key not in row:
                raise SamplerSpecError(f"{self.path} row {index} has no {self.input_key!r}")
            metadata: dict[str, Any] = {"row": index}
            if self.task_key is not None:
                task = row.get(self.task_key)
                if not isinstance(task, Mapping):
                    raise SamplerSpecError(f"{self.path} row {index}: {self.task_key!r} is not an agent task mapping")
                metadata["agent_task"] = dict(task)
            items.append(PromptItem(prompt_id=f"row{index}", prompt=self.render(row[self.input_key]),
                                    label=row.get(self.label_key) if self.label_key else None,
                                    metadata=metadata))
        return items


class TaskDirCheck:
    """Every agent task a sampler draws has its task directory under ``root``
    (``HARBOR_TASKS_DIR``; ``trust.task_dir``): a trial of a task that was never
    staged fails as ``HarnessConfigError: no task directory`` and is recorded
    INFRA_FAILED, round after round. ``mode`` ``error`` refuses the start,
    ``skip`` leaves those rows out (``prompts.missing_tasks``)."""

    def __init__(self, root: str | Path, *, mode: str = "error", defaults: Mapping[str, Any] | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        if mode not in MISSING_TASKS:
            raise SamplerSpecError(f"prompts.missing_tasks {mode!r} is not one of {MISSING_TASKS}")
        self.root, self.mode, self.defaults = Path(root), mode, dict(defaults or {})
        self.log = log or (lambda line: print(line, file=sys.stderr, flush=True))

    def task_id(self, row: Mapping[str, Any], task_key: str) -> Any:
        task = row.get(task_key)
        if not isinstance(task, Mapping):
            return None  # the row's own error comes when it is drawn
        merged = {**self.defaults, **{k: v for k, v in task.items() if v is not None}}
        return merged.get("task_id", merged.get("instance_id"))

    def missing(self, rows: Sequence[tuple[int, Mapping[str, Any]]], task_key: str,
                has_dir: Callable[[str], bool] | None = None) -> list[tuple[int, str]]:
        """``(row number, task id)`` of the rows whose task directory is not there.
        ``has_dir(task_id)``: whether the task's directory is under the root somewhere
        else than this host (``pool --dry-run`` lists a Modal volume's ``tasks_dir``);
        default: this host's file system."""
        from yeto.rl.agentic import AgentTask  # noqa: PLC0415
        from yeto.rl.agentic.trust import task_dir  # noqa: PLC0415

        out = []
        for index, row in rows:
            task_id = self.task_id(row, task_key)
            if not isinstance(task_id, str) or not task_id:
                continue
            probe = AgentTask(task_id=task_id, agent="probe", provider="probe")  # an unsafe id raises here
            if has_dir is not None:
                if not has_dir(task_id):
                    out.append((index, task_id))
                continue
            try:
                task_dir(self.root, probe)  # a task id escaping the root raises TrustViolation
            except FileNotFoundError:
                out.append((index, task_id))
        return out

    def compose_without_planner(self, rows: Sequence[tuple[int, Any]], task_key: str,
                                which: Callable[[str], str | None] | None = None,
                                version: Callable[[str], str | None] | None = None) -> str | None:
        """Why the AgentENV compose tasks of ``rows`` cannot start on this host, or None.

        A compose task is what the trial treats as one
        (:func:`yeto.rl.harness.harbor.trial.task_has_compose`: ``environment/``
        only).  A task with a compose file under ``tests/`` alone is a task
        definition error (:func:`~yeto.rl.harness.harbor.trial.compose_shape_error`),
        refused here as the trial would refuse it.  A compose project is planned on
        the sampler's host by ``aenv-compose-plan``
        (:mod:`yeto.rl.harness.harbor.agentenv_compose`); without it every trial of
        such a task fails as infrastructure within seconds and the dispenser settles
        the task exhausted for every sampler, although nothing is wrong with the task.
        A planner older than AgentENV 0.2.6 fails every trial the same way
        (``version``: :func:`~yeto.rl.harness.harbor.agentenv_compose.planner_version_problem`)."""
        import shutil  # noqa: PLC0415

        from yeto.rl.agentic import AgentTask  # noqa: PLC0415
        from yeto.rl.harness.harbor.agentenv_compose import PLANNER_NAME  # noqa: PLC0415
        from yeto.rl.harness.harbor.trial import compose_shape_error, task_has_compose  # noqa: PLC0415

        ids: list[str] = []
        shapes: dict[str, str] = {}
        for _, row in rows:
            task = row.get(task_key) if isinstance(row, Mapping) else None
            if not isinstance(task, Mapping):
                continue
            merged = {**self.defaults, **{k: v for k, v in task.items() if v is not None}}
            task_id = merged.get("task_id", merged.get("instance_id"))
            if merged.get("provider") != "agentenv" or not isinstance(task_id, str) or not task_id:
                continue
            probe = AgentTask(task_id=task_id, agent="probe", provider="agentenv")
            try:
                shape = compose_shape_error(self.root, probe)
                compose = task_has_compose(self.root, probe)
            except FileNotFoundError:
                continue  # an unstaged task: :meth:`missing` names it
            if shape is not None:
                shapes[task_id] = shape
            elif compose:
                ids.append(task_id)
        if shapes:
            bad = sorted(shapes)
            shown = "; ".join(shapes[i] for i in bad[:MISSING_TASKS_SHOWN]) + (
                " ..." if len(bad) > MISSING_TASKS_SHOWN else "")
            return f"{len(bad)} AgentENV task definition error(s): {shown}"
        if not ids:
            return None
        ids = sorted(set(ids))
        shown = ", ".join(ids[:MISSING_TASKS_SHOWN]) + (" ..." if len(ids) > MISSING_TASKS_SHOWN else "")
        planner = (which or shutil.which)(PLANNER_NAME)
        if planner:
            if version is None:
                from yeto.rl.harness.harbor import agentenv_compose  # noqa: PLC0415

                version = agentenv_compose.planner_version_problem
            old = version(str(planner))
            return None if old is None else f"{len(ids)} AgentENV compose task(s) ({shown}): {old}"
        return (f"{len(ids)} AgentENV compose task(s) ({shown}) need the compose planner {PLANNER_NAME} on "
                "this sampler's PATH (installed beside aenv by the aenv installer); none is found, so "
                "every trial of them would fail as infrastructure and use up their dispense attempts")

    def apply(self, rows: list[tuple[int, Any]], task_key: str, *, where: str) -> list[tuple[int, Any]]:
        """``rows`` without the rows of unstaged tasks (``skip``), or raise (``error``).
        Also raise when the rows' AgentENV compose tasks cannot be planned here
        (:meth:`compose_without_planner`), whatever the mode."""
        rows = self._apply_missing(rows, task_key, where=where)
        problem = self.compose_without_planner(rows, task_key)
        if problem is not None:
            raise SamplerSpecError(f"{where}: {problem}")
        return rows

    def _apply_missing(self, rows: list[tuple[int, Any]], task_key: str, *, where: str) -> list[tuple[int, Any]]:
        missing = self.missing(rows, task_key)
        if not missing:
            return rows
        ids = sorted({task_id for _, task_id in missing})
        shown = ", ".join(ids[:MISSING_TASKS_SHOWN]) + (" ..." if len(ids) > MISSING_TASKS_SHOWN else "")
        what = (f"{len(missing)} of {len(rows)} prompt row(s) of {where} name {len(ids)} task(s) with no "
                f"task directory under {self.root}: {shown}")
        if self.mode == "error":
            raise SamplerSpecError(f"{what}; stage them (agentic.setup.tasks ids), drop those rows from the "
                                   "prompts file, or set prompts.missing_tasks \"skip\"")
        dropped = {index for index, _ in missing}
        kept = [(i, row) for i, row in rows if i not in dropped]
        if not kept:
            raise SamplerSpecError(f"{what}; prompts.missing_tasks skip leaves no row to draw")
        self.log(f"[sampler] prompts.missing_tasks skip: {what}; drawing the other {len(kept)} row(s)")
        return kept


def check_gateway_dispenser(spec: Mapping[str, Any]) -> None:
    """A sampler whose ``agentic.envs`` names AgentENV gateways
    (``agentenv_gateways``) dispenses only the tasks ready on its gateway, and only
    the store dispenser (``prompts.dispense.backend`` ``store``) reads the readiness
    manifest: any other prompt source would give out every task, ready or not, so
    the start is refused."""
    agentic = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    envs = agentic.get("envs") if isinstance(agentic.get("envs"), Mapping) else {}
    gateways = envs.get("agentenv_gateways") or []
    if not gateways:
        return
    dispense = (spec.get("prompts") or {}).get("dispense")
    backend = str((dispense or {}).get("backend") or "tcp") if isinstance(dispense, Mapping) else None
    if backend == "store":
        return
    names = ", ".join(str(g.get("name", "?")) if isinstance(g, Mapping) else str(g) for g in gateways)
    what = "no prompts.dispense" if backend is None else f"prompts.dispense backend {backend!r}"
    raise SamplerSpecError(
        f"agentic.envs names AgentENV gateway(s) {names} but the sampler has {what}: only the store "
        "dispenser (prompts.dispense.backend \"store\") holds back the tasks not ready on the gateway; "
        "any other prompt source would give out every task. Use the store dispenser, or drop "
        "agentic.envs.agentenv_gateways")


def check_task_dirs(spec: Mapping[str, Any], environ: Any = None) -> TaskDirCheck | None:
    """The task directory check of an agentic sampler (``prompts.missing_tasks``):
    None for another prompt format, or when ``HARBOR_TASKS_DIR`` is not set (the
    harness then names no local task root)."""
    prompts = spec.get("prompts") or {}
    mode = str(prompts.get("missing_tasks") or "error")
    if mode not in MISSING_TASKS:
        raise SamplerSpecError(f"prompts.missing_tasks {mode!r} is not one of {MISSING_TASKS}")
    if str(prompts.get("format", "text")) != "agentic":
        return None
    env = os.environ if environ is None else environ
    root = str(env.get(TASKS_DIR_ENV) or "").strip()
    if not root:
        return None
    agentic = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    if agentic.get("agent_server_url"):
        return None  # The remote server owns the task directories.
    defaults = agentic.get("task_defaults") if isinstance(agentic.get("task_defaults"), Mapping) else {}
    return TaskDirCheck(root, mode=mode, defaults=defaults)


def dispensed_prompts(path: str | Path, config: Mapping[str, Any], *, input_key: str,
                      label_key: str | None, groups_per_round: int,
                      render: Callable[[Any], str] = str, key: bytes | None = None,
                      environ: Any = None, task_key: str | None = None) -> "Any":
    """The engine sampler's prompts from the task dispenser: the
    sibling of :class:`JsonlPrompts` that a sampler island of any backend uses
    (``task_dispense.DispensedPrompts``). ``config``: ``prompts.dispense`` of the
    spec (address, island id, seed, prefetch blocks; the mix / label streams)."""
    from .task_dispense import DispensedPrompts

    return DispensedPrompts.open(path, config, input_key=input_key, label_key=label_key,
                                 groups_per_round=groups_per_round, render=render, key=key,
                                 environ=environ, task_key=task_key)


def sandbox_store(spec: Mapping[str, Any], own: Any, environ: Any = None) -> Any:
    """The store whose ``agentic.envs.ready_key`` the sandbox gate reads: the spec's
    ``sandbox_store`` (a store path or URI, ``resume.store_at``; an island fleet's pool
    names the run store, where ``yeto sandbox prepare`` wrote the manifest, while its
    own store is ``trainer<k>``), else ``own`` (the sampler's own store)."""
    from yeto.sandbox.gate import spec_sandbox_store  # noqa: PLC0415

    from .resume import store_at  # noqa: PLC0415

    try:
        location = spec_sandbox_store(spec)
        return own if location is None else store_at(location, environ=environ)
    except ValueError as error:
        raise SamplerSpecError(f"the sandbox readiness manifest's store: {error}") from error


def store_dispensed_prompts(spec: Mapping[str, Any], *, render: Callable[[Any], str] = str,
                            task_key: str | None = None, environ: Any = None) -> "Any":
    """The engine sampler's prompts from the store ledger (``prompts.dispense``
    with ``backend: "store"``; ``store_dispense.StoreDispensedPrompts``): the
    ledger lives under ``namespace`` of the run's store (``dispense.store``, else the
    spec's ``dispense_store``, else ``buffer_root`` / ``store``; the first two a store
    path or URI, ``resume.store_at``), so samplers that
    share only the bucket share the tasks; ``dispense_store`` (a fleet's shared
    ledger) moves only the ledger, the sandbox gate and the lease records stay in
    the sampler's own store (the gate's manifest: ``sandbox_store`` when the spec
    names one, :func:`sandbox_store`). The holder is the sampler id, the incarnation this process's.
    On a plan written by older code (version 2) the incarnation lease records of
    the other samplers (same store) free the claims of a fenced one at once; from
    plan version 3 on the pool's retire marker and the new incarnation's recover
    do, and the lease record is not read (``store_dispense`` module doc)."""
    from .incarnation_lease import read_lease  # noqa: PLC0415
    from .resume import store_at, store_for  # noqa: PLC0415
    from .sampler_breakers import dispense_limits, spec_breakers  # noqa: PLC0415
    from .store_dispense import StoreDispensedPrompts, spec_dispense_store  # noqa: PLC0415
    from .task_dispense import SAMPLER_INCARNATION_ENV, DispenseError  # noqa: PLC0415

    prompts = spec["prompts"]
    config = dict(prompts["dispense"])
    env = os.environ if environ is None else environ
    incarnation = env.get(SAMPLER_INCARNATION_ENV)
    if not incarnation:
        raise SamplerSpecError("prompts.dispense backend store needs the sampler incarnation "
                               f"({SAMPLER_INCARNATION_ENV}; set by engine_sampler_entry.run)")
    try:
        shared = spec_dispense_store(spec)  # dispense_store / dispense.store: a ledger shared across stores
    except DispenseError as error:
        raise SamplerSpecError(str(error)) from error
    root = str(shared or spec.get("buffer_root") or _require(spec, "store"))
    try:
        # a shared ledger may be a store URI (a fleet's <run store>/fleet/dispense, which no
        # island path names): the island's store implementation opens it like its own store
        store = store_at(root, environ=environ)
    except ValueError as error:
        raise SamplerSpecError(f"the task ledger's store {root}: {error}") from error
    # dispense_store moves the ledger only: the gate's manifest and the lease records stay in the own store
    own = store if config.get("store") or not spec.get("dispense_store") else store_for(
        str(spec.get("buffer_root") or _require(spec, "store")), environ=environ)
    lease_store = own
    section = spec.get("incarnation_lease", True)
    if isinstance(section, Mapping) and section.get("store"):
        lease_store = store_for(str(section["store"]), environ=environ)
    lease_off = section is False or section is None

    def lease_of_holder(sampler: str) -> str | None:
        record = read_lease(lease_store, sampler)
        return None if not record or record.get("incarnation") is None else str(record["incarnation"])

    try:
        gate = None
        if isinstance(spec.get("agentic"), Mapping) and spec["agentic"].get("envs"):
            # sandbox readiness manifest + free capacity (yeto.sandbox.gate); a runtime filter, not in the plan
            from yeto.sandbox.gate import gate_from_spec  # noqa: PLC0415
            from yeto.sandbox.envs import EnvsError  # noqa: PLC0415

            from .store_dispense import ledger_objects  # noqa: PLC0415

            from yeto.sandbox.docker import DockerError  # noqa: PLC0415

            from yeto.sandbox.gate import GateUnreachable  # noqa: PLC0415

            try:
                gate = gate_from_spec(spec, ledger_objects(sandbox_store(spec, own, environ)), environ=env)
                if gate is not None:
                    gate.check_room()  # a cap below the group size: no group ever starts
                    gate.check_docker()  # an unreachable daemon fails the start, not a silent capacity wait
            except (GateUnreachable, DockerError) as error:  # an outage, not the spec: another try may pass
                raise SamplerStartError(str(error)) from error
            except EnvsError as error:
                raise SamplerSpecError(str(error)) from error
        return StoreDispensedPrompts.open(
            _require(prompts, "path", "prompts"), config, store=store, holder=str(_require(spec, "sampler_id")),
            incarnation=str(incarnation), input_key=str(_require(prompts, "input_key", "prompts")),
            label_key=prompts.get("label_key"),
            groups_per_round=int(_require(prompts, "groups_per_round", "prompts")), render=render,
            task_key=task_key, lease_of_holder=None if lease_off else lease_of_holder, gate=gate,
            limits=dispense_limits(spec_breakers(spec)))
    except DispenseError as error:
        raise SamplerSpecError(str(error)) from error


CHECKPOINT_ENCODER = Path("encoding") / "encoding.py"  # DeepSeek-V4.1's prompt encoder


def _has_chat_template(tokenizer_dir: Path) -> bool:
    """Whether the tokenizer directory carries a chat template (a ``chat_template``
    in ``tokenizer_config.json`` or a ``chat_template.jinja`` / ``.json`` file)."""
    if (tokenizer_dir / "chat_template.jinja").is_file() or (tokenizer_dir / "chat_template.json").is_file():
        return True
    try:
        config = json.loads((tokenizer_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(isinstance(config, dict) and config.get("chat_template"))


def checkpoint_encoder_renderer(encoder: Path, *, template_kwargs: Mapping[str, Any] | None = None
                                ) -> Callable[[Any], str]:
    """A renderer of the checkpoint's own ``encode_messages`` (``chat_renderer``)."""
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location(f"_yeto_checkpoint_encoding_{abs(hash(str(encoder)))}", encoder)
    if spec is None or spec.loader is None:
        raise SamplerSpecError(f"{encoder}: not a loadable Python file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encode = getattr(module, "encode_messages", None)
    if not callable(encode):
        raise SamplerSpecError(f"{encoder}: no encode_messages")
    kwargs = {"thinking_mode": "thinking", **dict(template_kwargs or {})}

    def render(messages: Any) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        return str(encode(list(messages), **kwargs))

    return render


def chat_renderer(tokenizer_dir: str | Path, *, remote_code: bool = False,
                  template_kwargs: Mapping[str, Any] | None = None, tokenizer: Any = None) -> Callable[[Any], str]:
    """``template_kwargs``: extra chat template variables (``prompts.chat_template_kwargs``,
    e.g. Kimi-K3.1's ``{"thinking_effort": "low"}``).

    A checkpoint without a chat template that ships its prompt encoder as
    ``encoding/encoding.py`` with ``encode_messages`` (DeepSeek-V4.1; vLLM's
    ``deepseek_v41`` tokenizer mode encodes with the same code) is rendered with it:
    ``template_kwargs`` go to ``encode_messages`` (``thinking_mode`` defaults to
    ``"thinking"``; ``reasoning_effort`` as the encoder takes it)."""
    extra = dict(template_kwargs or {})
    encoder = Path(tokenizer_dir) / CHECKPOINT_ENCODER
    if tokenizer is None and encoder.is_file() and not _has_chat_template(Path(tokenizer_dir)):
        return checkpoint_encoder_renderer(encoder, template_kwargs=extra)
    if tokenizer is None:
        from transformers import AutoTokenizer  # noqa: PLC0415 - only the chat format needs it

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=remote_code)

    def render(messages: Any) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)

    return render


def check_prompts_static(spec: Mapping[str, Any]) -> None:
    """The prompt section's conflicts a sampler refuses at start that need no file, no
    store and no remote host (:func:`check_spec_static`): the format, a chat format's
    tokenizer source, the agentic section, the AgentENV gateways' dispenser, the
    ``prompts.missing_tasks`` mode and what goes with ``prompts.dispense``."""
    prompts = _require(spec, "prompts")
    fmt = str(prompts.get("format", "text"))
    if fmt not in PROMPT_FORMATS:
        raise SamplerSpecError(f"prompts.format {fmt!r} is not one of {PROMPT_FORMATS}")
    if fmt == "chat":
        tokenizer = prompts.get("tokenizer") or spec.get("base_dir") \
            or (spec.get("engine") or {}).get("server", {}).get("base_dir")
        if not tokenizer:
            raise SamplerSpecError("prompts.format chat needs prompts.tokenizer or a base_dir")
        if not isinstance(prompts.get("chat_template_kwargs") or {}, Mapping):
            raise SamplerSpecError("prompts.chat_template_kwargs must be an object")
    if (fmt == "agentic") != bool(spec.get("agentic")):
        raise SamplerSpecError("prompts.format agentic and the spec's agentic section go together")
    agentic = spec.get("agentic")
    if isinstance(agentic, Mapping):
        from yeto.rl.agentic import HarnessConfigError  # noqa: PLC0415

        from .agentic_round import fast_lane_settings, harness_settings, turn_rolling_settings  # noqa: PLC0415

        try:
            harness_settings(agentic)
            if agentic.get("turn_rolling") is not None:
                turn_rolling_settings(spec)
            if agentic.get("fast_lane") is not None:
                fast_lane_settings(spec)
        except HarnessConfigError as error:
            raise SamplerSpecError(str(error)) from None
    check_gateway_dispenser(spec)
    mode = str(prompts.get("missing_tasks") or "error")
    if mode not in MISSING_TASKS:
        raise SamplerSpecError(f"prompts.missing_tasks {mode!r} is not one of {MISSING_TASKS}")
    if prompts.get("dispense"):
        if prompts.get("data_slot"):
            raise SamplerSpecError("prompts.dispense and prompts.data_slot exclude each other")
        if fmt == "agentic" and mode == "skip":
            # every sampler of a dispenser draws from one plan over the whole file
            raise SamplerSpecError("prompts.missing_tasks skip does not apply with prompts.dispense: "
                                   "drop the rows of unstaged tasks from the prompts file instead")


def check_spec_static(spec: Mapping[str, Any]) -> EngineSamplerConfig:
    """Every refusal of the sampler's start that the spec alone decides (no file, no
    store, no engine, no remote host): the island config (required keys, sampling
    parameters, the counts), the event tape and the prompt section
    (:func:`check_prompts_static`). The sampler runs it at start (:func:`run`) and
    ``pool --dry-run`` on the spec of every member (``yeto.launch.nc.pool_run.check_sampler_spec``),
    so a conflict found here never reaches a started machine. A spec with ``session_host``
    also passes :func:`.session_host.check_session_host_static`. Returns the island config."""
    config = island_config(spec)
    if not spec.get("event_tape"):
        raise SamplerSpecError("spec.event_tape is required")
    check_prompts_static(spec)
    if spec.get("session_host") is not None:
        from .session_host import SessionHostError, check_session_host_static  # noqa: PLC0415

        try:
            check_session_host_static(spec)
        except SessionHostError as error:
            raise SamplerSpecError(str(error)) from None
    return config


def build_prompts(spec: Mapping[str, Any], environ: Any = None) -> JsonlPrompts:
    check_prompts_static(spec)
    prompts = spec["prompts"]
    fmt = str(prompts.get("format", "text"))
    render: Callable[[Any], str] = str
    if fmt == "chat":
        tokenizer = prompts.get("tokenizer") or spec.get("base_dir") \
            or (spec.get("engine") or {}).get("server", {}).get("base_dir")
        render = chat_renderer(tokenizer, remote_code=bool(prompts.get("trust_remote_code", False)),
                               template_kwargs=prompts.get("chat_template_kwargs") or {})
    task_key = str(prompts.get("task_key", "metadata")) if fmt == "agentic" else None
    task_check = check_task_dirs(spec, environ)
    if prompts.get("dispense"):  # Rows from the task dispenser, not a slot
        if task_check is not None:
            path = Path(_require(prompts, "path", "prompts"))
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            task_check.apply(list(enumerate(rows)), task_key, where=str(path))
        if str((prompts["dispense"] or {}).get("backend") or "tcp") == "store":
            return store_dispensed_prompts(spec, render=render, task_key=task_key, environ=environ)
        from yeto.protocol import island_hmac_key_from_env  # noqa: PLC0415

        return dispensed_prompts(_require(prompts, "path", "prompts"), prompts["dispense"],
                                 input_key=str(_require(prompts, "input_key", "prompts")),
                                 label_key=prompts.get("label_key"),
                                 groups_per_round=int(_require(prompts, "groups_per_round", "prompts")),
                                 render=render, key=island_hmac_key_from_env(), environ=environ,
                                 task_key=task_key)
    return JsonlPrompts(_require(prompts, "path", "prompts"), input_key=str(_require(prompts, "input_key", "prompts")),
                        label_key=prompts.get("label_key"),
                        groups_per_round=int(_require(prompts, "groups_per_round", "prompts")), render=render,
                        data_slot=prompts.get("data_slot"), task_key=task_key, task_check=task_check)


# ------------------------------------------------------------------- reward

def miles_reward(score: Callable[..., Any]) -> Reward:
    """A Miles reward (``async score(args, sample)``) as an engine-sampler reward:
    the sample carries ``response``, ``label``, a ``metadata`` dict, ``tokens``
    (prompt ids when the engine gave them, then the response ids) and
    ``response_length``, as a Miles ``Sample`` does."""

    def reward(item: PromptItem, completion: Completion) -> float:
        response = list(getattr(completion, "token_ids", ()))
        prompt_ids = list(getattr(completion, "prompt_token_ids", ()))
        sample = types.SimpleNamespace(prompt=item.prompt, response=completion.text, label=item.label,
                                       metadata=dict(item.metadata), tokens=prompt_ids + response,
                                       response_length=len(response))
        value = score(None, sample)
        return float(asyncio.run(value) if inspect.isawaitable(value) else value)

    return reward


def build_reward(spec: Mapping[str, Any]) -> Reward:
    if spec.get("agentic") and not spec.get("reward"):  # The Harbor verifier scores
        return lambda item, completion: 0.0
    kind = str(spec.get("reward_kind", "neutral"))
    if kind not in REWARD_KINDS:
        raise SamplerSpecError(f"reward_kind {kind!r} is not one of {REWARD_KINDS}")
    function = _import(_require(spec, "reward"))
    if kind != "miles" and inspect.iscoroutinefunction(function):
        # A plain reward is called as ``reward(item, completion)`` and must return a
        # number; an async Miles ``score(args, sample)`` would return a coroutine and
        # crash the sampler at its first group, after the node is billed.
        raise SamplerSpecError(f"reward {spec['reward']!r} is an async Miles score function: "
                               f"set \"reward_kind\": \"miles\" (reward_kind is {kind!r})")
    return miles_reward(function) if kind == "miles" else function


# -------------------------------------------------------------------- store

def build_stores(spec: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> tuple[Any, Any]:
    """(release store, sample buffer) of the spec's r2 data path
    (:func:`~.rollout_data_path.open_r2`)."""
    from .rollout_data_path import open_r2  # noqa: PLC0415

    path = open_r2(spec, environ)
    return path.weights, path.samples


def incarnation_tape(path: str | Path, incarnation: str) -> Path:
    """``events.jsonl`` -> ``events.<incarnation>.jsonl`` (one tape per incarnation)."""
    tape = Path(path).expanduser()
    return tape.with_name(f"{tape.stem}.{incarnation}{tape.suffix or '.jsonl'}")


def tape_writer(path: str | Path, sampler_id: str, island_id: int | None = None) -> Callable[..., None]:
    """``island_id``: the launcher island this sampler runs as; its records then
    carry it, so the launcher accepts the file as the island's event tape
    (``yeto.rl.event_echo.REQUIRED_KEYS``)."""
    from yeto.rl.event_echo import append_record  # noqa: PLC0415

    tape = Path(path).expanduser()
    tape.parent.mkdir(parents=True, exist_ok=True)
    head = {"sampler_id": sampler_id} if island_id is None else {"island_id": int(island_id), "sampler_id": sampler_id}

    def emit(event: str, **fields: Any) -> None:
        append_record(tape, {**head, "time_unix": time.time(), "event": event, **fields})

    return emit


# ---------------------------------------------------------------------- run

def backlog_note(spec: Mapping[str, Any]) -> tuple[Any, str | None]:
    """``(max_backlog_groups, note)`` without the required-key check: the spec's
    value (note None, or the note of an ``"auto"`` the pool resolved), or for
    ``"auto"`` the cap ``yeto run up`` derived, else the fallback
    (:func:`~.sample_roles.resolve_auto_backlog`)."""
    from .sample_roles import AUTO_BACKLOG_NOTE_KEY, resolve_auto_backlog  # noqa: PLC0415

    cap, note = resolve_auto_backlog(spec.get("max_backlog_groups"))
    if note is None and spec.get(AUTO_BACKLOG_NOTE_KEY):
        note = str(spec[AUTO_BACKLOG_NOTE_KEY])
    return cap, note


def backlog_cap(spec: Mapping[str, Any]) -> tuple[int, str | None]:
    """``(max_backlog_groups, note)`` of a spec that must set it (:func:`backlog_note`)."""
    _require(spec, "max_backlog_groups")
    cap, note = backlog_note(spec)
    return int(cap), note


def _count(spec: Mapping[str, Any], key: str) -> int:
    """``spec[key]``: an integer >= 0 (absent: 0)."""
    value = spec.get(key, 0)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SamplerSpecError(f"spec.{key} must be an integer >= 0, got {value!r}")
    return value


def until_trainers_end(spec: Mapping[str, Any]) -> int:
    """``spec["until_trainers_end"]`` (0: off): the sampler generates until this many
    trainers that read its store wrote their end record, as a Miles sampler island
    of a synced group does (``sample_roles`` module doc); it needs the r2 data path
    (the records are in the store's ``sample-buffer/trainers-ended/``)."""
    from .rollout_data_path import R2, resolve_data_path  # noqa: PLC0415

    count = _count(spec, UNTIL_TRAINERS_END)
    if count and resolve_data_path(spec) != R2:
        raise SamplerSpecError(f"spec.{UNTIL_TRAINERS_END} needs the r2 data path (the trainers' end "
                               "records are in the store; on the syncer path the syncer ends the run)")
    return count


class TrainersEndWatch:
    """The ``should_stop`` part of a sampler that runs until ``trainers`` trainers
    that read ``store`` ended (``sampler_resume.stop_when_trainers_ended``; never
    for 0). Sticky: once they ended the store is not listed again (``seen``). A
    listing that fails counts as not ended (the sampler keeps generating and the
    next poll lists again); ``emit`` gets one ``rl_sampler_store_read_failed`` per
    outage and one ``rl_sampler_store_read_ok`` at its end."""

    def __init__(self, store: Any, trainers: int, emit: Callable[..., None] | None = None) -> None:
        from .sampler_resume import stop_when_trainers_ended  # noqa: PLC0415

        self._ended = stop_when_trainers_ended(store, trainers)
        self.emit = emit
        self.seen = False
        self.failed_reads = 0

    def __call__(self) -> bool:
        if self.seen:
            return True
        try:
            self.seen = bool(self._ended())
        except Exception as error:  # noqa: BLE001 - unknown: keep generating, list again later
            self.failed_reads += 1
            if self.failed_reads == 1 and self.emit is not None:
                self.emit("rl_sampler_store_read_failed", what="trainers_ended",
                          error=f"{type(error).__name__}: {error}"[:300])
            return False
        if self.failed_reads:
            if self.emit is not None:
                self.emit("rl_sampler_store_read_ok", what="trainers_ended", failed_reads=self.failed_reads)
            self.failed_reads = 0
        return self.seen


def sampler_island(spec: Mapping[str, Any]) -> int | None:
    """``spec["island"]``: the learner id of the trainer the sampler feeds (an
    integer >= 0), or None."""
    value = spec.get(ISLAND)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SamplerSpecError(f"spec.{ISLAND} must be a learner id (an integer >= 0) or null, got {value!r}")
    return value


def island_config(spec: Mapping[str, Any]) -> EngineSamplerConfig:
    """The island's config; its breaker limits come from the registry
    (:func:`~.sampler_breakers.spec_breakers`). A sampler that runs until its
    trainers end (:func:`until_trainers_end`) may leave ``num_rollouts`` out (no
    round limit)."""
    from .rollout_data_path import NO_LIMIT_ROUNDS  # noqa: PLC0415
    from .sampler_breakers import spec_breakers  # noqa: PLC0415

    resolved = spec_breakers(spec)
    sampling = dict(_require(spec, "sampling"))
    sampling["stop"] = tuple(sampling.get("stop") or ())
    from .policy_release import PolicyRelease  # noqa: PLC0415

    base_dir = spec.get("base_dir")
    initial = spec.get("initial_lora_release")
    num_rollouts = spec.get("num_rollouts")
    if until_trainers_end(spec) and num_rollouts is None:  # a bad value fails here, before any engine starts
        num_rollouts = NO_LIMIT_ROUNDS  # the trainers' end stops it
    if num_rollouts is None:
        raise SamplerSpecError(f"spec.num_rollouts is required (only a sampler with {UNTIL_TRAINERS_END} "
                               "may leave it out)")
    return EngineSamplerConfig(
        sampler_id=str(_require(spec, "sampler_id")), num_rollouts=int(num_rollouts),
        max_backlog_groups=backlog_cap(spec)[0],
        sampling=SamplingParams(**sampling), max_prompt_tokens=int(_require(spec, "max_prompt_tokens")),
        base_version=int(spec.get("base_version", 0)), base_dir=None if base_dir is None else Path(base_dir),
        require_release=spec.get("require_release", ((spec.get("engine") or {}).get("options") or {}).get("enable_lora")),
        initial_lora_release=PolicyRelease.from_record(initial) if initial else None,
        initial_lora_dir=Path(spec["initial_lora_dir"]) if initial and spec.get("initial_lora_dir") else None,
        min_round_s=spec.get("min_round_s"), poll_s=float(spec.get("poll_s", 5.0)),
        live_poll_s=None if spec.get("live_poll_s") is None else float(spec["live_poll_s"]),
        reload_max_defer_s=resolved.get("sampler.drain.reload_max_defer_s"),
        max_consecutive_load_failures=resolved.get("sampler.load_failures.max_consecutive_n"),
        expert_selection_sha256=(None if spec.get("expert_selection_sha256") is None
                                 else str(spec["expert_selection_sha256"])),
        expert_trainable_sha256=(None if spec.get("expert_trainable_sha256") is None
                                 else str(spec["expert_trainable_sha256"])),
        drop_zero_variance_groups=bool(spec.get("drop_zero_variance_groups", False)),
        island=sampler_island(spec), store=None if spec.get("store") is None else str(spec["store"]))


def member_spec(spec: Mapping[str, Any], env: Mapping[str, str]) -> tuple[Mapping[str, Any], int]:
    """Resolve the server rank before opening any sampler state."""
    engine = spec.get("engine") or {}
    if engine.get("adapter") != "sglang-server":
        return spec, 0
    options = dict(engine.get("options") or {})

    def value(key: str, default: Any) -> Any:
        return env.get("YETO_MEMBER_" + key) or env.get("SKYPILOT_" + key) or default

    count = int(value("NUM_NODES", options.get("nnodes", 1)))
    rank = int(value("NODE_RANK", options.get("node_rank", 0)))
    if not 0 <= rank < count:
        raise SamplerSpecError(f"node rank {rank} is outside a member of {count} nodes")
    if count == 1:
        if options.get("nnodes", 1) != 1 or options.get("node_rank", 0) != 0:
            raise SamplerSpecError("single-node allocation conflicts with the distributed engine options")
        return spec, 0
    ips = value("NODE_IPS", "").replace(",", " ").split()
    port = int(env.get("YETO_MEMBER_DIST_PORT") or spec.get("dist_port", 29500))
    if not options.get("dist_init_addr"):
        if not ips or not 0 < port < 65536:
            raise SamplerSpecError("distributed serving needs a head node IP and a valid dist_port")
        options["dist_init_addr"] = f"{ips[0]}:{port}"
    options.update(nnodes=count, node_rank=rank)
    return {**spec, "engine": {**engine, "options": options}}, rank


def run(spec: Mapping[str, Any], *, environ: Mapping[str, str] | None = None,
        resource_sampler: Callable[[Callable[..., None]], Any] | None = None,
        incarnation: str | None = None, stop: Callable[[], bool] | None = None,
        on_event: Callable[..., None] | None = None,
        stores: Callable[[str, Callable[..., None]], tuple[Any, Any]] | None = None,
        stop_reason: Callable[[], tuple[Any, Mapping[str, Any]] | None] | None = None,
        reclaim_deadline: "ReclaimDeadline | None" = None,
        on_data_path: Callable[[Any], Any] | None = None) -> int:
    """Build every part of the island from ``spec``, run it from the resume
    point, stop the engine; returns the rounds this incarnation ran.
    ``resource_sampler(emit)`` returns a started telemetry thread (default:
    ``telemetry.ResourceSampler`` of the island's device family; None from the
    factory = no telemetry). ``stop()``: the caller's own end condition (no new
    round starts; the island leaves FINISHED, not PREEMPTED). ``on_event(event,
    **fields)`` sees every tape record after it is written. ``stores(incarnation,
    emit)``: the (release store, sample buffer) pair instead of the spec's data path
    (``data_path``: :mod:`.rollout_data_path`; an older caller's hook).
    ``on_data_path(path)``: sees the opened :class:`~.rollout_data_path.DataPath`.
    ``reclaim_deadline``: armed when the reclaim marker appears; it ends the
    process at its deadline even when a trial or a cleanup step still blocks.
    ``stop_reason()``: after the loop ends, (LeaveReason, detail) to leave with
    instead of FINISHED, or None (a fenced spot sampler leaves FENCED)."""
    import os  # noqa: PLC0415

    from .sampler_resume import new_incarnation  # noqa: PLC0415

    from .rollout_data_path import R2, normalize_spec, open_r2, resolve_data_path  # noqa: PLC0415

    env = os.environ if environ is None else environ
    from .sampler_breakers import apply_harness_env  # noqa: PLC0415

    spec, rank = member_spec(spec, env)
    startup_path = None
    options = (spec.get("engine") or {}).get("options") or {}
    if (spec.get("start_on_latest") and spec.get("store") is not None and stores is None
            and spec.get("session_host") is None and int(options.get("nnodes") or 1) > 1
            and resolve_data_path(spec) == R2):
        # Workers need the manifest-derived adapter options before building their CLI.
        # Keep this snapshot on the head even if LATEST advances during startup.
        from .role_switch import sampler_spec_on_release  # noqa: PLC0415

        startup_path = open_r2(spec, environ)
        spec = sampler_spec_on_release(spec, startup_path.weights)
    if rank:
        if startup_path is not None:
            startup_path.close()
        worker = build_engine(apply_rollout_quant(spec))
        worker.run_worker(Path(spec["base_dir"]) if spec.get("base_dir") else None, stop=stop)
        return 0

    for change in apply_harness_env(spec):  # the run's breakers.harness values (yeto run up)
        print(f"[engine-sampler] breakers: {change}", flush=True)
    if stores is None:
        spec = normalize_spec(spec)
    spec = apply_rollout_quant(spec)
    config = check_spec_static(spec)  # what pool --dry-run also checks, on every member's spec
    parsed_host = None
    if spec.get("session_host") is not None:
        from .session_host import SessionHostError, refuse_session_host_start  # noqa: PLC0415

        try:  # the refusals only the host decides, then what this host runtime cannot run
            parsed_host = refuse_session_host_start(spec, env)
        except SessionHostError as error:
            raise SamplerSpecError(str(error)) from None
        if parsed_host is not None and isinstance(env, MutableMapping):
            docker = host_docker_host(parsed_host, env)
            if docker is not None:
                print(f"[engine-sampler] session host: {DOCKER_HOST_ENV}={docker} (this machine's docker daemon)",
                      flush=True)
    _cap, note = backlog_note(spec)
    if note is not None:
        print(f"[engine-sampler] max_backlog_groups {config.max_backlog_groups} ({note})", flush=True)
    incarnation = incarnation or new_incarnation()
    durable_phase1 = None
    if parsed_host is not None and parsed_host.durable is not None:
        from .session_host import resolve_proxy_secret  # noqa: PLC0415
        from .session_recovery import phase1_open_wal  # noqa: PLC0415
        from .session_wal import path_secret_digest  # noqa: PLC0415

        durable_phase1 = phase1_open_wal(
            parsed_host.durable,
            run_prefix=str(spec.get("run_prefix") or ""),
            sampler_id=config.sampler_id,
            incarnation=incarnation,
            proxy_listen=parsed_host.proxy_listen,
            path_secret_sha256=path_secret_digest(resolve_proxy_secret(parsed_host, env)),
        )
        incarnation = durable_phase1.host_meta.incarnation
    if env.get("YETO_BOAT_RUN_ID") and env.get("YETO_BOAT_INCARNATION") != incarnation:
        # An engine sampler (the release-store path, e.g. the 120B spot island) labels its
        # boat sandboxes with its incarnation too and sweeps its earlier incarnations' ones; before
        # this only the spot_rollout sampler did, so these sandboxes carried an empty incarnation
        # ("ytl1.<run>.<island>..") that no sweep selects
        from yeto.rl.spot_rollout.sampler import label_boat_sandboxes  # noqa: PLC0415

        label_boat_sandboxes(spec, incarnation, environ=env)
    try:
        with _member_incarnation_env(env, incarnation, shard=spec.get("sampler_id")):
            result = _run(spec, env, config, incarnation, environ=environ, resource_sampler=resource_sampler,
                          stop=stop, on_event=on_event, stores=stores, stop_reason=stop_reason,
                          reclaim_deadline=reclaim_deadline, on_data_path=on_data_path,
                          durable_phase1=durable_phase1, startup_path=startup_path)
        if durable_phase1 is not None:
            durable_phase1.wal.mark_clean_stop()
        return result
    finally:
        if durable_phase1 is not None:
            durable_phase1.wal.close()


@contextlib.contextmanager
def _member_incarnation_env(env: Any, incarnation: str, *, shard: Any = None):
    """The member incarnation of every channel this process opens to the
    head (task dispenser, spot subscriber, relay) derives from the process
    incarnation (``task_dispense.member_incarnation``), as on a Miles sampler
    island; the variable is restored afterwards (in-process callers, tests)."""
    from .task_dispense import SAMPLER_INCARNATION_ENV  # noqa: PLC0415

    if not isinstance(env, MutableMapping):
        yield
        return
    from yeto.sandbox.trial_labels import SHARD_ENV  # noqa: PLC0415

    # the sampler id labels this process's Harbor trial containers (ai.yeto.shard, with ai.yeto.inc)
    values = {SAMPLER_INCARNATION_ENV: incarnation}
    if shard:
        values[SHARD_ENV] = str(shard)
    previous = {k: env.get(k) for k in values}
    env.update(values)
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v


def sweep_agentenv_orphans(spec: Mapping[str, Any], env: Any, emit: Callable[..., None], *,
                           exclude_ids: Any = ()) -> list[str]:
    """Delete the AgentENV microVMs an earlier incarnation of this shard left (a killed
    sampler deletes none): only those whose metadata names this run, this shard and
    another incarnation (:mod:`yeto.rl.harness.harbor.agentenv_labels`). Only on an
    AgentENV sampler; never fails the start."""
    agentic = spec.get("agentic") if isinstance(spec.get("agentic"), Mapping) else {}
    if agentic.get("agent_server_url"):
        return []  # Sandbox lifecycle belongs to the external server.
    defaults = agentic.get("task_defaults") if isinstance(agentic.get("task_defaults"), Mapping) else {}
    if str(env.get("HARBOR_ENV_TYPE") or defaults.get("provider") or "") != "agentenv":
        return []
    try:
        from yeto.rl.harness.harbor.agentenv_client import process_client  # noqa: PLC0415
        from yeto.rl.harness.harbor.agentenv_labels import owner_from_env, sweep_stale  # noqa: PLC0415

        owner = owner_from_env(env)
        if owner is None:
            print("[engine-sampler] agentenv orphan sweep skipped: no run label (YETO_SANDBOX_RUN_LABEL / "
                  "YETO_NC_RUN_PREFIX) or shard", flush=True)
            return []
        if exclude_ids:
            return sweep_stale(process_client(), owner, emit=emit, exclude_ids=exclude_ids)
        return sweep_stale(process_client(), owner, emit=emit)
    except Exception as error:  # noqa: BLE001 - orphans only cost room until their TTL
        print(f"[engine-sampler] agentenv orphan sweep failed: {type(error).__name__}: {error}"[:300], flush=True)
        return []


POOL_FENCE_PREFIX = "pool-fence:"  # yeto.launch.nc.elastic.FENCE_PREFIX: the lease a pool fence writes

# An incarnation that does not run at all - a stop request (handoff record) on its shard
# that it obeys, or a shard whose data already ended - says why on its tape
# (``rl_sampler_not_run``: reason, the successor the request names / who ended the shard),
# in its member record's LEAVE (``not_run``), and with its exit code: the pool tells it
# from a sampler that ran to the end of its data (exit 0; yeto.launch.pool.status
# NOT_RUN_EXIT_CODES). A stop request it obeys while it runs is the designed handoff:
# ``rl_sampler_handed_off`` and exit 0. One it takes over as stale at its join
# (``sampler_resume.judge_handoff``): ``rl_sampler_handoff_stale``.
NOT_RUN_EVENT = "rl_sampler_not_run"
HANDED_OFF_EVENT = "rl_sampler_handed_off"
STALE_HANDOFF_EVENT = "rl_sampler_handoff_stale"
# a session host's leave detail: the identity (successor, requested_at) of the stale stop
# request it took over at its join (yeto.launch.nc.engine_role.RunEndWatch ignores it)
STALE_HANDOFF_DETAIL = "stale_handoff"
SHARD_HANDED_OFF = "shard_handed_off"
SHARD_ENDED = "shard_ended"
NOT_RUN_EXIT_CODE = 3
JOIN_READ_ATTEMPTS = 3  # reads of the shard's stop request at the join before the sampler fails
JOIN_READ_PAUSE_S = 2.0  # the first pause between them (doubled after each)


def store_identity(spec: Mapping[str, Any], data_path: Any) -> tuple[str | None, str | None]:
    """``(store, local_store)`` of ``rl_sampler_start``: the URI of the spec's store
    (``spec["store_uri"]``, else the opened store's own ``uri``: an s3 / OSS store
    over a staging directory) and the spec's store path when it differs; a store
    without a URI (a shared directory, a bucket mount): ``(path, None)``."""
    local = None if spec.get("store") is None else str(spec["store"])
    uri = spec.get("store_uri")
    if not uri:
        candidate = getattr(getattr(getattr(data_path, "weights", None), "store", None), "uri", None)
        uri = candidate if isinstance(candidate, str) and "://" in candidate else None
    if not uri:
        return local, None
    return str(uri), (local if local is not None and local != str(uri) else None)


class NotRun(int):
    """What :func:`run` returns for an incarnation that did not run: its rounds (0), and
    ``not_run``, the reason (:data:`SHARD_HANDED_OFF` / :data:`SHARD_ENDED`); ``main``
    exits with :data:`NOT_RUN_EXIT_CODE` on it."""

    not_run: str

    def __new__(cls, rounds: int, reason: str) -> "NotRun":
        out = super().__new__(cls, int(rounds))
        out.not_run = str(reason)
        return out


def _successor_of(record: Mapping[str, Any] | None) -> str | None:
    return None if not record or record.get("successor") is None else str(record["successor"])


def _leave_detail(detail: Mapping[str, Any]) -> dict[str, Any]:
    """The not-run detail for the member record (no key that LEAVE sets itself)."""
    return {k: v for k, v in detail.items() if k not in ("reason", "rounds", "policy_version")}


def _mark_end(buffer: Any, why: Mapping[str, Any]) -> None:
    """``buffer.mark_data_end`` with the reason the shard ends early, where the buffer
    records one (the syncer path's relay buffer does not)."""
    try:
        takes_why = "why" in inspect.signature(buffer.mark_data_end).parameters
    except (TypeError, ValueError):
        takes_why = False
    if takes_why:
        buffer.mark_data_end(why=dict(why))
    else:
        buffer.mark_data_end()


def join_check(buffer: Any, member_store: Any, sampler: str, incarnation: str, superseded: Any,
               emit: Callable[..., None]) -> tuple[tuple[str, dict[str, Any]] | None, Any]:
    """At the join, after the lease claim: ``(not_run, stale)``. ``not_run``: ``(reason,
    detail)`` when this incarnation must not run - its shard's data already ended
    (``shard_ended``: who ended it and why, from the end record), or a stop request on
    its shard that it obeys (``shard_handed_off``: the successor, why it is obeyed);
    None: it runs. ``stale``: the identity of a stop request it took over as stale
    (:func:`~.sampler_resume.judge_handoff`; set aside here, and ignored by the
    sampler's later polls if that failed). ``superseded``: the lease claim's list
    (None: no lease). A store read that fails while the request is judged raises: the
    sampler crashes and its restart judges again (never a stop on an unread store)."""
    from .sampler_resume import handoff_identity, judge_handoff, read_handoff, set_aside_handoff  # noqa: PLC0415

    if buffer.data_ended:
        end = dict(getattr(buffer, "end_record", None) or {})
        why = end.get("why") if isinstance(end.get("why"), Mapping) else {}
        return (SHARD_ENDED, {"ended_by": end.get("incarnation"), "end_why": why.get("reason"),
                              "successor": why.get("successor"),
                              "dispense_end": bool(end.get("dispense"))}), None
    def unread(error: BaseException) -> None:  # unjudged, a stale request would stop a later poll
        raise error

    for attempt in range(JOIN_READ_ATTEMPTS):
        try:
            record = read_handoff(member_store, sampler, on_error=unread)
            break
        except Exception as error:  # noqa: BLE001 - read again, then the sampler fails (and restarts)
            if attempt + 1 == JOIN_READ_ATTEMPTS:
                raise
            print(f"[engine-sampler] stop request of {sampler} not read at the join ({type(error).__name__}: "
                  f"{error}); reading again"[:300], flush=True)
            time.sleep(JOIN_READ_PAUSE_S * 2 ** attempt)
    if record is None:
        return None, None
    verdict = judge_handoff(member_store, sampler, record, superseded=superseded)
    if verdict.obey:
        return (SHARD_HANDED_OFF, {"successor": verdict.successor, "why": verdict.why,
                                   "successor_state": verdict.successor_state,
                                   "requested_at": record.get("requested_at")}), None
    try:
        aside = set_aside_handoff(member_store, sampler, only=record,
                                  reason=f"stale at the join of incarnation {incarnation}: {verdict.why}")
        set_aside = aside is not None
    except Exception as error:  # noqa: BLE001 - its polls ignore that record anyway
        print(f"[engine-sampler] the stale stop request of {sampler} was not set aside: "
              f"{type(error).__name__}: {error}"[:300], flush=True)
        set_aside = False
    emit(STALE_HANDOFF_EVENT, successor=verdict.successor, why=verdict.why,
         successor_state=verdict.successor_state, requested_at=record.get("requested_at"), set_aside=set_aside)
    return None, handoff_identity(record)


def sweep_gate(spec: Mapping[str, Any], environ: Any = None) -> Any:
    """A sandbox gate of ``spec["agentic"]["envs"]`` for the predecessor sweep only
    (no readiness manifest is read); None without that section."""
    from yeto.sandbox.gate import gate_from_spec  # noqa: PLC0415

    try:
        return gate_from_spec(spec, None, environ=environ)
    except Exception as error:  # noqa: BLE001 - orphans only cost room
        print(f"[engine-sampler] no sandbox gate for the predecessor sweep: {type(error).__name__}: {error}",
              flush=True)
        return None


def predecessor_fenced(member_store: Any, predecessor: str) -> bool:
    """Whether a pool fence holds ``predecessor``'s incarnation lease (its node is
    taken for gone: no incarnation of it writes again)."""
    from .incarnation_lease import read_lease  # noqa: PLC0415

    try:
        lease = read_lease(member_store, predecessor) or {}
    except Exception:  # noqa: BLE001 - unknown: not fenced (nothing is swept)
        return False
    return str(lease.get("incarnation") or "").startswith(POOL_FENCE_PREFIX)


def sweep_predecessor(prompts: Any, member_store: Any, predecessor: str, left: bool,
                      emit: Callable[..., None], *, spec: Mapping[str, Any] | None = None,
                      environ: Any = None) -> int:
    """A replacement (``continues_shard``) runs in a new shard id, so the stale sweep
    of its own shard never reaches the trial containers the predecessor left on the
    sandbox host (a node evicted or killed runs no teardown). Once the predecessor
    left or a pool fence holds its lease, remove them (``rl_sandbox_orphans_removed``
    with ``shard``). A predecessor still running unfenced is left alone. Without a
    store dispenser's sandbox gate (e.g. the syncer path's task dispenser), a gate
    of the spec's ``agentic.envs`` does the sweep."""
    sweep = getattr(getattr(prompts, "gate", None), "sweep_shard", None)
    if not callable(sweep) and not (spec is not None and isinstance(spec.get("agentic"), Mapping)
                                    and spec["agentic"].get("envs")):
        return 0
    if not (left or predecessor_fenced(member_store, predecessor)):
        return 0
    if not callable(sweep):
        sweep = getattr(sweep_gate(spec, environ), "sweep_shard", None)
    if not callable(sweep):
        return 0
    removed = int(sweep(predecessor) or 0)
    if removed:
        emit("rl_sandbox_orphans_removed", removed=removed, shard=predecessor,
             why="predecessor_left" if left else "predecessor_fenced")
    return removed


def dispense_fence_detail(error: BaseException) -> dict[str, Any] | None:
    """The FENCED leave detail of a task-dispenser fence that ends this incarnation
    for good (WorkContract: superseded or retired by the controller; the store
    ledger's ``DispenseFencedEnd``); None for any other error."""
    from .task_dispense import (  # noqa: PLC0415
        DispenseFenced,
        DispenseFencedEnd,
        is_retired_by_controller,
        is_superseded,
    )

    if isinstance(error, DispenseFencedEnd):
        return {"fenced": "dispenser", "error": str(error)[:200]}
    if isinstance(error, DispenseFenced):
        if is_retired_by_controller(error):
            return {"fenced": "retired", "error": str(error)[:200]}
        if is_superseded(error):
            return {"fenced": "superseded", "error": str(error)[:200]}
    return None


def predecessor_entries_of(buffer: Any, predecessor: str) -> list[Any]:
    """The predecessor shard's index entries (the data path's ``shard_entries``; an
    older sink: its store's shard index)."""
    read = getattr(buffer, "shard_entries", None)
    if callable(read):
        return list(read(predecessor))
    from .sample_buffer import FileSampleBuffer, shard_index  # noqa: PLC0415

    return FileSampleBuffer(buffer.store, batch_size=1, index=shard_index(str(predecessor)),
                            create_index=False).entries()


PREDECESSOR_RETIRED = "predecessor_retired"  # spec: the pool stopped / retired the predecessor


def continue_predecessor(data_path: Any, spec: Mapping[str, Any], prompts: Any, predecessor: str,
                         successor: str, emit: Callable[..., None], *, environ: Any = None) -> int | None:
    """The first round of a fresh replacement (``continues_shard``), and the sweep of
    the predecessor's orphan trial containers.

    On a data path whose member store every host shares (r2) the handoff waits for
    the predecessor's LEAVE unless the pool has retired or fenced it. On one whose member
    store is the host's own (syncer) there is no record to wait on: the syncer's
    member table fences the predecessor, the task dispenser hands out the rows, and
    sample ids carry the incarnation, so the replacement starts at round 0 at once.
    The pool says it retired the predecessor with ``predecessor_retired`` in the
    spec; that (or the predecessor's LEAVE / pool fence on r2) allows the sweep."""
    from .sampler_resume import HANDOFF_EVENT, handoff_start  # noqa: PLC0415

    member_store = data_path.member_store
    retired = bool(spec.get(PREDECESSOR_RETIRED))
    if getattr(data_path, "shares_member_store", True):
        # A retired or fenced member may never publish LEAVE. Still request
        # handoff and use handoff_start's conservative cursor for an unclean exit.
        configured_wait = spec.get("handoff_wait_s")
        wait_s = 900.0 if configured_wait is None else float(configured_wait)
        if retired or predecessor_fenced(member_store, predecessor):
            wait_s = 0.0
        start, detail = handoff_start(member_store, predecessor, successor,
                                      lambda: predecessor_entries_of(data_path.samples, predecessor),
                                      wait_s=wait_s)
    else:
        start, detail = None, {"predecessor": predecessor, "predecessor_left": retired,
                               "start_rollout_id": None, "data_path": str(data_path.kind)}
    emit(HANDOFF_EVENT, **detail)
    sweep_predecessor(prompts, member_store, predecessor, bool(detail.get("predecessor_left")) or retired, emit,
                      spec=spec, environ=environ)
    return start


def _run(spec: Mapping[str, Any], env: Any, config: Any, incarnation: str, *,
         environ: Mapping[str, str] | None, resource_sampler: Callable[[Callable[..., None]], Any] | None,
         stop: Callable[[], bool] | None, on_event: Callable[..., None] | None,
         stores: Callable[[str, Callable[..., None]], tuple[Any, Any]] | None,
         stop_reason: Callable[[], tuple[Any, Mapping[str, Any]] | None] | None = None,
         reclaim_deadline: "ReclaimDeadline | None" = None,
         on_data_path: Callable[[Any], Any] | None = None,
         durable_phase1: Any = None, startup_path: Any = None) -> int:
    tape = incarnation_tape(_require(spec, "event_tape"), incarnation)
    write = tape_writer(tape, config.sampler_id, spec.get("island_id"))
    status: list[Any] = [None]  # the breaker status thread (started by the sampler's start event)

    def emit(event: str, **fields: Any) -> None:
        write(event, **fields)
        if on_event is not None:
            on_event(event, **fields)
        if status[0] is None:
            return
        if event == "rl_breaker":
            status[0].note({"event": event, **fields})  # its last trip in the next snapshot
        elif event == START_EVENT:
            status[0].start()  # the first snapshot follows the sampler's own start record

    from .rollout_data_path import LegacyDataPath, member_store_of, open_data_path  # noqa: PLC0415

    if startup_path is not None:
        data_path = startup_path
    elif stores is None:
        data_path = open_data_path(spec, environ=environ, incarnation=incarnation, emit=emit)
    else:  # an older caller's (release store, sample buffer) hook
        data_path = LegacyDataPath(*stores(incarnation, emit), member_store_of(spec, environ))
    if on_data_path is not None:
        on_data_path(data_path)

    from yeto.breakers.status import status_thread  # noqa: PLC0415

    # rl_breaker_status: the sampler / harness settings this sampler runs with (spec + env)
    status[0] = status_thread(lambda record: emit(**record), ("sampler", "harness"),
                              scope={"sampler_id": config.sampler_id}, spec=spec,
                              env=os.environ if environ is None else environ)
    host_signals = HostStopSignals.install_for(spec, env)  # None: not a session host (signals unchanged)
    if host_signals is not None:
        caller_stop = stop
        host_signals.run_ended = lambda: data_path.stopping() or (caller_stop is not None and caller_stop())
        stop = host_signals.stop_with(caller_stop)
        stop_reason = host_signals.reason_with(stop_reason if stop_reason is not None else data_path.stop_reason)
    try:
        return _run_on(data_path, spec, env, config, incarnation, emit=emit, tape=tape, environ=environ,
                       resource_sampler=resource_sampler, stop=stop, stop_reason=stop_reason,
                       reclaim_deadline=reclaim_deadline, host_signals=host_signals,
                       durable_phase1=durable_phase1, latest_resolved=startup_path is not None)
    finally:
        if host_signals is not None:
            host_signals.restore()
        data_path.close()
        if status[0] is not None:
            status[0].stop()


def _run_on(data_path: Any, spec: Mapping[str, Any], env: Any, config: Any, incarnation: str, *,
            emit: Callable[..., None], tape: Path, environ: Mapping[str, str] | None,
            resource_sampler: Callable[[Callable[..., None]], Any] | None, stop: Callable[[], bool] | None,
            stop_reason: Callable[[], tuple[Any, Mapping[str, Any]] | None] | None,
            reclaim_deadline: "ReclaimDeadline | None", host_signals: HostStopSignals | None = None,
            durable_phase1: Any = None, latest_resolved: bool = False) -> int:
    from yeto.rl.pool_client import LeaveReason  # noqa: PLC0415

    from .incarnation_lease import FENCED_EVENT, LEASE_EVENT  # noqa: PLC0415
    from .sampler_resume import (  # noqa: PLC0415
        RECLAIM_MARKER_ENV,
        ReclaimWatcher,
        SamplerMembership,
        install_marker_signals,
        reclaim_marker,
        reclaim_requested,
        resume_point,
    )

    releases, buffer = data_path.weights, data_path.samples
    if stop_reason is None:
        stop_reason = data_path.stop_reason
    caller_stop = stop
    stop = lambda: data_path.stopping() or (caller_stop is not None and caller_stop())  # noqa: E731
    from .session_host import parse_session_host  # noqa: PLC0415

    host = parse_session_host(spec)  # a session host (session_host_pool); None: the engine runs in this process
    if spec.get("start_on_latest") and host is not None:
        config = host_start_on_latest(releases, config, emit)
    elif spec.get("start_on_latest"):
        # a restarted sampler starts its engine on the newest release (no first round
        # on the base weights; the follower then never reloads it)
        from .policy_release import ReleaseIncomplete  # noqa: PLC0415
        from .role_switch import sampler_spec_on_release  # noqa: PLC0415

        if not latest_resolved:
            try:
                spec = sampler_spec_on_release(spec, releases)
            except ReleaseIncomplete:
                # The live adapter waits below, once reclaim and stop watchers
                # are active. Other engines retain their startup behavior.
                if not ((spec.get("engine") or {}).get("options") or {}).get("miles_live_lora"):
                    raise
            config = island_config(spec)
        initial = config.initial_lora_release
        emit("rl_sampler_start_on_latest", base_version=config.base_version,
             base_dir=None if config.base_dir is None else str(config.base_dir),
             **({"lora_version": initial.version} if initial else {}))
    prompts, reward = build_prompts(spec, env), build_reward(spec)
    checks = PostLoadChecks(**dict(spec.get("checks") or {}))
    reclaim_marker(env).unlink(missing_ok=True)  # a restarted machine keeps its /tmp
    if env.get(RECLAIM_MARKER_ENV):
        install_marker_signals(env)
    buffer.refresh()
    member_store = data_path.member_store
    # nodes/<ticket>/g<generation>/{ready,heartbeat,exit} in the store: only a start that names its ticket
    # (YETO_NODE_TICKET, the node runtime) writes them (and imports yeto.node); every other start is unchanged
    node = None
    if str(env.get("YETO_NODE_TICKET") or "").strip():
        from yeto.node import report as node_report  # noqa: PLC0415

        node = node_report.from_env(env, member_store, spec)
        if node is not None:  # every tape event is progress to the pool, as on the SSH probe
            emit = node.watching(emit)
    node_exit: list[Any] = [None, None]  # exit code, reason of an unsupervised start
    from .sampler_breakers import spec_breakers  # noqa: PLC0415

    limits = spec_breakers(spec)  # the registry's sampler entries (yeto.breakers.layers.sampler)
    lease, lease_poll_s = incarnation_lease(spec, config.sampler_id, incarnation, member_store, environ,
                                            buffer=buffer, resolved=limits)
    recovery_plan = None
    if durable_phase1 is not None and host is not None and host.durable is not None:
        from .session_recovery import check_lease_continuity, reconcile_and_probe  # noqa: PLC0415

        fenced_by = (
            check_lease_continuity(member_store, config.sampler_id, incarnation, buffer=buffer, prompts=prompts)
            if durable_phase1.continued_incarnation
            else None
        )
        if fenced_by is not None:
            if lease is not None:
                lease.fenced_by = fenced_by
        elif lease is not None and lease.take_shard() is not None:
            buffer.refresh()
        if getattr(prompts, "emit", False) is None:
            prompts.emit = emit
        recovery_plan = reconcile_and_probe(
            durable_phase1,
            spec=spec,
            env=env,
            durable=host.durable,
            sampler_id=config.sampler_id,
            buffer_entries=buffer.entries(),
            prompts=prompts,
            emit=emit,
            fenced_by=fenced_by,
        )
        resume = resume_point(buffer.entries(), config.sampler_id)
        max_rec_rid = recovery_plan.max_recovered_rollout_id
        if max_rec_rid is not None and resume.next_rollout_id <= max_rec_rid:
            resume = dataclasses.replace(resume, next_rollout_id=max_rec_rid + 1)
    else:
        if lease is not None and lease.take_shard() is not None:
            buffer.refresh()  # the resume point below sees every valid write of an earlier incarnation
        sweep_agentenv_orphans(spec, env, emit)  # the lease is ours: no earlier incarnation still runs trials
        resume = resume_point(buffer.entries(), config.sampler_id)
        if callable(getattr(prompts, "recover", None)):  # store dispenser: settle what was written, free the rest
            if getattr(prompts, "emit", False) is None:
                prompts.emit = emit
            prompts.recover(buffer.entries())
    membership = SamplerMembership(member_store, config.sampler_id, incarnation, resume, emit,
                                   node=None if node is None else node.member_fields())
    reclaimed = lambda: reclaim_requested(env)  # noqa: E731
    until = until_trainers_end(spec)
    trainers_ended = TrainersEndWatch(member_store, until, emit)  # no new round once they ended
    if host_signals is not None:  # the run's own end wins over a signal: the leave is FINISHED then
        run_ended = host_signals.run_ended
        # the loop's own end (its last round, the end of the data) marks the shard's data end;
        # the trainers' end is asked again, not read from what an earlier poll saw
        host_signals.run_ended = lambda: (bool(buffer.data_ended) or bool(until and trainers_ended())
                                          or run_ended())
    # the shard writer's own verdict too: a write refused by the shard's ownership records
    fenced = lambda: ((lease is not None and lease.fenced) or bool(getattr(buffer, "fenced", False))  # noqa: E731
                      or bool(recovery_plan is not None and recovery_plan.fenced_by is not None))
    island = None
    from .sampler_resume import handoff_identity, read_handoff  # noqa: PLC0415

    handoff_unread = [0]  # failed reads of the handoff record in a row
    stale_handoff: list[Any] = [None]  # identity of the stop request this incarnation took over at its join
    last_handoff: list[Any] = [None]  # the stop request handed_off() last obeyed

    def handed_off() -> bool:
        def unread(error: BaseException) -> None:
            handoff_unread[0] += 1
            if handoff_unread[0] == 1:  # one event per outage; the next poll reads again
                emit("rl_sampler_store_read_failed", what="handoff",
                     error=f"{type(error).__name__}: {error}"[:300])

        failed = handoff_unread[0]
        record = read_handoff(member_store, config.sampler_id, on_error=unread)
        if failed and handoff_unread[0] == failed:  # read again
            handoff_unread[0] = 0
            emit("rl_sampler_store_read_ok", what="handoff", failed_reads=failed)
        if record is not None and stale_handoff[0] is not None and handoff_identity(record) == stale_handoff[0]:
            return False  # the stale request it took over (its set-aside failed): no stop
        if record is not None:
            last_handoff[0] = record
        return record is not None

    predecessor = spec.get("continues_shard")
    if predecessor is not None and str(predecessor) == config.sampler_id:
        raise SamplerSpecError("continues_shard names this sampler's own shard")

    def leave(reason: LeaveReason, **detail: Any) -> None:
        version = None if island is None else island.follower.version
        detail = {**detail, **stale_handoff_detail(host, stale_handoff[0])}
        membership.leave(reason.name, policy_version=version, buffer_end=len(buffer), **detail)
        if node is not None:
            node.left(reason.name, rounds=detail.get("rounds"), policy_version=version)
            node_exit[1] = reason.name

    if host is None:
        engine = build_engine(spec)
        check_score_centering(spec, engine, env)  # the environment the engine server inherits, too
        check_engine_host(engine)
    else:  # the engines' agents check their own environment and cards (engine_agent_entry)
        try:  # a pending handoff request is judged after join_check (the island's stop), never here
            engine = session_host_pool(spec, host, store=member_store, emit=emit, environ=env,
                                       should_stop=lambda: (reclaimed() or fenced() or trainers_ended()
                                                            or (stop is not None and stop())))
        except HostStopped as stopped:
            return host_stopped_leave(stopped, reclaimed=reclaimed(), fenced=fenced(), lease=lease,
                                      stop_reason=stop_reason, until=until, trainers_ended=trainers_ended,
                                      leave=leave, emit=emit, node=node, prompts=prompts)
        engine.on_event = emit  # the pool's membership events and stats on this tape
        if host_signals is not None:  # stopping: a call with no engine up ends now, not at wait_limit_s
            engine.stop_waiting = host_signals.stopping
    if resource_sampler is None:
        from .telemetry import ResourceSampler  # noqa: PLC0415

        from .vram_guard import VramWatch  # noqa: PLC0415

        def resource_sampler(sink: Callable[..., None]) -> Any:
            emit_ = lambda event, **fields: sink(event, **fields)  # noqa: E731
            if host is not None:  # no cards here: the agents watch the engines' memory
                return ResourceSampler(emit_).start()
            watch = VramWatch(emit_, high_frac=limits.get("sampler.vram_guard.high_frac_ratio"),
                              realert_s=limits.get("sampler.vram_guard.realert_s"))
            interval_s = limits.get("sampler.vram_guard.interval_s")
            kw = {"interval_s": interval_s} if interval_s else {}
            return ResourceSampler(emit_, vram_watch=watch, **kw).start()

    telemetry = resource_sampler(emit)
    def on_reclaim() -> None:
        if reclaim_deadline is not None:  # first: a blocking LEAVE must not delay the deadline
            reclaim_deadline.arm(reclaim_seen_at(env))
        leave(LeaveReason.PREEMPTED)

    if reclaim_deadline is not None:
        reclaim_deadline.add_cleanup("engine", engine.stop)
    watcher = ReclaimWatcher(reclaimed, on_reclaim).start()
    if node is not None:  # stopped in the finally below
        node.start()
    fence_watcher = None
    # the dashboard reads every island's tape from the store (tapes/<sampler>/<incarnation>/)
    from .tape_upload import TapeUploader, store_objects, upload_interval_s  # noqa: PLC0415

    upload_s = upload_interval_s(spec.get("tape_upload_s"), env)
    uploader = None
    if upload_s is not None:
        try:
            uploader = TapeUploader(store_objects(member_store), tape, island=config.sampler_id,
                                    incarnation=incarnation, interval_s=upload_s).start()
        except Exception as error:  # noqa: BLE001 - observation only
            print(f"[engine-sampler] tape upload off: {type(error).__name__}: {error}", flush=True)
    try:
        island_stop = lambda: (reclaimed() or fenced() or handed_off() or trainers_ended()  # noqa: E731
                               or (stop is not None and stop()))
        if getattr(engine, "requires_lora_seed", False) is True:
            # join_check later adjudicates a predecessor's stale handoff.
            seeded = wait_for_lora_seed(config, releases, emit,
                                        lambda: reclaimed() or fenced() or trainers_ended() or stop())
            if seeded is None:
                preempted = reclaimed()
                node_exit[0] = RECLAIM_EXIT_CODE if preempted else 0
                return host_stopped_leave(HostStopped("stopped before the initial LoRA release"),
                                          reclaimed=preempted, fenced=fenced(), lease=lease,
                                          stop_reason=stop_reason, until=until, trainers_ended=trainers_ended,
                                          leave=leave, emit=emit)
            config = seeded
        make_round = None
        if spec.get("agentic"):  # Harbor trials through the records proxy
            from .agentic_round import round_factory  # noqa: PLC0415

            make_round = (
                round_factory(spec, engine, env, wal=durable_phase1.wal)
                if durable_phase1 is not None
                else round_factory(spec, engine, env)
            )
            if reclaim_deadline is not None:
                from yeto.rl.harness.harbor.boat_pool import close_pools_now  # noqa: PLC0415

                reclaim_deadline.add_cleanup("boat_sandboxes", close_pools_now)
        store, local_store = store_identity(spec, data_path)
        config = dataclasses.replace(config, store=store, local_store=local_store)
        island_releases, loader = releases, None
        if host is not None:  # the engines' agents fetch and load the releases (host_loader)
            from .host_loader import AgentResolvingReleases, PoolReleaseLoader  # noqa: PLC0415

            turn_rolling = None
            if isinstance(spec.get("agentic"), Mapping):
                from .agentic_round import turn_rolling_settings  # noqa: PLC0415

                turn_rolling = turn_rolling_settings(spec)
            island_releases = AgentResolvingReleases(releases, engine, quorum_s=host.prefetch_quorum_s, emit=emit)
            loader = PoolReleaseLoader(engine, emit, max_consecutive_failures=config.max_consecutive_load_failures,
                                       should_stop=island_stop, rolling=turn_rolling)
        island_reclaimed = lambda: reclaimed() or fenced()  # noqa: E731
        if host_signals is not None:  # a second signal cuts the round as a reclaim would (no marker, no leave)
            island_reclaimed = lambda: reclaimed() or fenced() or host_signals.abandoning()  # noqa: E731
        island = build_engine_sampler(config, engine=engine, releases=island_releases, buffer=buffer, emit=emit,
                                      prompts=prompts, reward=reward, checks=checks,
                                      should_stop=island_stop,
                                      reclaimed=island_reclaimed, incarnation=incarnation,
                                      resume=resume,
                                      data_cursor=getattr(prompts, "cursor", None), make_round=make_round,
                                      **({} if loader is None else {"loader": loader}))
        island.round.write_defer_max_s = limits.get("sampler.write_defer.limit_s")
        if host_signals is not None:  # a loop that ran its last round writes no data end after a signal
            island.loop.stopped_before_end = host_signals.stopping
            if hasattr(island.round, "stops_new_groups"):  # an agentic round
                island.round.stops_new_groups = host_signals.stopping
        island.loop.max_read_outage_s = limits.get("sampler.store_read_outage.limit_s")
        island.loop.max_damaged_latest_reads = limits.get("sampler.store_read_outage.max_damaged_latest_n")
        latest = releases.latest()
        membership.join(tape=str(tape), latest_release=None if latest is None else
                        {"seq": latest.seq, "policy_version": latest.version})
        if node is not None:
            node.progress = lambda: {"rounds": int(getattr(island.loop, "rounds_done", 0) or 0),
                                     "policy_version": island.follower.version}
            node.ready(shard=config.sampler_id, incarnation=incarnation, tape=str(tape))
        if lease is not None and not fenced():  # this incarnation now owns the island's shard
            from yeto.rl.engine.incarnation_lease import claim_patiently  # noqa: PLC0415

            claimed = claim_patiently(lease, buffer.entries, resume.incarnations,
                                      should_stop=lambda: reclaimed() or (stop is not None and stop()))
        else:
            claimed = None
        # stopped (a reclaim, a stop) while the previous lease could not be read: no round runs
        unclaimed = lease is not None and claimed is None and not fenced()
        if lease is not None and not unclaimed and claimed is not None:
            emit(LEASE_EVENT, incarnation=incarnation, generation=claimed["generation"],
                 superseded=claimed["superseded"], sealed=claimed["sealed"], owned=lease.owned)
            if lease.owned:  # the shard's ownership record is the fence (sample_buffer module doc)
                from .sample_buffer import OWNER_EVENT  # noqa: PLC0415

                emit(OWNER_EVENT, shard=config.sampler_id, incarnation=incarnation, by=lease.owner.by,
                     epoch=lease.owner.epoch, pos=lease.owner.pos)
            island.round.write_fenced = lease.check_before_write
            island.round.write_unknown = lease.unread_too_long  # unread for too long: the group waits
            if hasattr(prompts, "fenced"):  # store dispenser: a fenced incarnation renews and writes nothing
                prompts.fenced = lambda: lease.fenced

            def on_fenced() -> None:
                print(f"[engine-sampler] fenced: incarnation {lease.fenced_by} holds the lease of "
                      f"{config.sampler_id}; no group is written from now on", flush=True)
                emit(FENCED_EVENT, incarnation=incarnation, superseded_by=lease.fenced_by)

            lease_unread = [False]

            def poll_lease() -> bool:
                owned = lease.owned
                failures = lease.read_failures
                superseded = lease.poll()
                if (lease.read_failures > failures) != lease_unread[0]:  # one event per outage, one at its end
                    lease_unread[0] = not lease_unread[0]
                    emit("rl_sampler_store_read_failed" if lease_unread[0] else "rl_sampler_store_read_ok",
                         what="lease", **lease.health())
                if lease.adopted and not owned:  # the trainer's generation lease came after the join
                    from .sample_buffer import OWNER_EVENT  # noqa: PLC0415

                    emit(OWNER_EVENT, shard=config.sampler_id, incarnation=incarnation, by=lease.owner.by,
                         epoch=lease.owner.epoch, pos=lease.owner.pos, adopted=True)
                return superseded

            fence_watcher = ReclaimWatcher(poll_lease, on_fenced, poll_s=lease_poll_s,
                                           name="sampler-lease-watcher").start()
        not_run = None
        if not unclaimed and not fenced():  # before a replacement asks its predecessor to stop: this one may not run
            superseded = None if lease is None or claimed is None else list(claimed.get("superseded") or ())
            not_run, stale_handoff[0] = join_check(buffer, member_store, config.sampler_id, incarnation,
                                                   superseded, emit)
        if not_run is not None:
            why, detail = not_run
            print(f"[engine-sampler] not running: {why} {dict(detail)} (exit {NOT_RUN_EXIT_CODE})", flush=True)
            emit(NOT_RUN_EVENT, reason=why, **detail)
        start = None
        if predecessor and not resume.resumed and not unclaimed and not_run is None:
            # a fresh replacement: continue the predecessor's prompts
            start = continue_predecessor(data_path, spec, prompts, str(predecessor), config.sampler_id, emit,
                                         environ=env)
        dispense_fence = None
        try:
            if recovery_plan is not None:
                if recovery_plan.fenced_by is not None or fenced():
                    from .session_recovery import RECOVERED_EVENT  # noqa: PLC0415

                    emit(RECOVERED_EVENT, **recovery_plan.event_fields())
                elif not buffer.data_ended and not unclaimed and not_run is None:
                    recover_fn = getattr(island.round, "recover_from_plan", None)
                    if callable(recover_fn):
                        recover_fn(recovery_plan)
                    else:
                        from .session_recovery import RECOVERED_EVENT  # noqa: PLC0415

                        emit(RECOVERED_EVENT, **recovery_plan.event_fields())
            rounds = 0 if buffer.data_ended or unclaimed or not_run is not None or fenced() else island.run(start)
            settle = getattr(island.round, "settle_stopped", None)
            if host_signals is not None and callable(settle) and host_signals.stops_host():
                settle()  # the loop stopped for the signal: the started groups run out and settle
        except BaseException as error:
            dispense_fence = dispense_fence_detail(error)
            if dispense_fence is None:
                raise
            # WorkContract: a member fenced as superseded or retired by the controller
            # stops for good (it leaves FENCED and the process ends cleanly, so no
            # supervisor restarts it into a new incarnation)
            print(f"[engine-sampler] the task dispenser fenced this incarnation: {error}", flush=True)
            emit("rl_sampler_dispense_fenced", **dispense_fence)
            rounds = int(getattr(island.loop, "rounds_done", 0))
        if lease is not None and not lease.fenced:
            lease.poll()  # a fenced incarnation does not end the shard: its owner may still write
        if until and trainers_ended.seen and not reclaimed():
            from .sampler_resume import TRAINERS_ENDED_EVENT  # noqa: PLC0415

            emit(TRAINERS_ENDED_EVENT, trainers=until, rounds=rounds)  # as the Miles sampler island
        handed = handed_off()
        if handed and not_run is None and not reclaimed() and not fenced():
            # stopped for a successor while it ran (the designed handoff): said with the successor
            emit(HANDED_OFF_EVENT, reason=SHARD_HANDED_OFF, successor=_successor_of(last_handoff[0]),
                 rounds=rounds)
        if handed and not buffer.data_ended and not reclaimed() and not fenced():
            # a successor continues the prompts in its own shard: this shard gets no more
            # groups, so it ends (the trainer's merged index ends once every shard has)
            from .sample_buffer import ShardFenced  # noqa: PLC0415

            try:
                _mark_end(buffer, {"reason": SHARD_HANDED_OFF, "successor": _successor_of(last_handoff[0]),
                                   "incarnation": incarnation})
            except ShardFenced as error:  # fenced between the poll and the write: nothing written
                print(f"[engine-sampler] the shard's data end was not written: {error}", flush=True)
        preempted = reclaimed()
        fence_detail = (
            lease.detail()
            if lease is not None
            else {"fenced_by": getattr(recovery_plan, "fenced_by", None)}
        )
        fence = None if preempted else (LeaveReason.FENCED, fence_detail) if fenced() \
            else (LeaveReason.FENCED, dispense_fence) if dispense_fence is not None \
            else None if stop_reason is None else stop_reason()
        # the member record says why this incarnation did not run (the pool reads it)
        not_run_detail = {} if not_run is None else {"not_run": not_run[0], **_leave_detail(not_run[1])}
        if fence is not None:  # E.g. FENCED, fenced="other run"
            reason, detail = fence
            print(f"[engine-sampler] leaving {reason.name}: {dict(detail)}", flush=True)
            leave(reason, rounds=rounds, dropped_groups=island.round.dropped_groups,
                  **{**not_run_detail, **dict(detail)})
        else:
            leave(LeaveReason.PREEMPTED if preempted else LeaveReason.FINISHED, rounds=rounds,
                  dropped_groups=island.round.dropped_groups, **not_run_detail)
        if not preempted and not (host is not None and fence is not None and HostStopSignals.host_stopped(*fence)):
            from yeto.rl.event_echo import FINALIZED_EVENT  # noqa: PLC0415

            # a launcher island's complete tape ends with this record (yeto.launch.tapes);
            # a reclaimed incarnation's tape stays open: the next incarnation continues
            emit(FINALIZED_EVENT, rounds=rounds)
        node_exit[0] = RECLAIM_EXIT_CODE if preempted else 0 if not_run is None else NOT_RUN_EXIT_CODE
        return rounds if not_run is None else NotRun(rounds, not_run[0])
    except BaseException as error:
        node_exit[0] = RECLAIM_EXIT_CODE if reclaimed() else 1
        from .sampler_breakers import stop_reason_of  # noqa: PLC0415

        tripped = stop_reason_of(error)  # a breaker that stops the sampler: "breaker:<name>"
        try:
            leave(LeaveReason.PREEMPTED if reclaimed() else LeaveReason.FENCED if fenced()
                  else LeaveReason.INFRA_FAILED,
                  error=f"{type(error).__name__}: {error}"[:300],
                  **({} if tripped is None else {"stop_reason": tripped}))
        except Exception:  # noqa: BLE001 - the original error is the one to report
            pass
        raise
    finally:
        watcher.stop()
        if node is not None:
            node.stop()
            node.exit(node_exit[0], node_exit[1])
        if uploader is not None:
            uploader.stop()
        if fence_watcher is not None:
            fence_watcher.stop()
        closer = getattr(getattr(island, "round", None), "close", None)
        if callable(closer):  # An agentic round deletes its boat sandboxes
            try:
                closer()
            except Exception as error:  # noqa: BLE001 - the island's own error is the one to report
                emit("rl_agentic_close", error=f"{type(error).__name__}: {error}")
        close = getattr(prompts, "close", None)
        if callable(close):  # The rows this sampler holds go back to the dispenser
            try:
                emit("rl_dispense_close", **(close() or {}))
            except Exception as error:  # noqa: BLE001 - the lease returns them anyway
                emit("rl_dispense_close", error=f"{type(error).__name__}: {error}")
        try:
            engine.stop()
        finally:
            if telemetry is not None:
                telemetry.stop()


def incarnation_lease(spec: Mapping[str, Any], sampler_id: str, incarnation: str, default_store: Any,
                      environ: Mapping[str, str] | None = None, *, buffer: Any = None,
                      resolved: Any = None) -> tuple[Any, float]:
    """``(IncarnationLease | None, poll seconds)`` of ``spec["incarnation_lease"]``:
    absent or ``true`` = on, in the buffer store; ``false`` = off; a mapping may name
    ``store`` (another store path every incarnation reads, e.g. a shared bucket mount),
    ``poll_s`` (watcher period, default 30), ``write_check_s`` (the longest a group
    write trusts the last read, default 1) and ``max_unread_s`` (the longest the lease
    may stay unread before group writes are held back, default 60; null: no bound).
    ``buffer``: the sampler's shard writer; where its shard can hold ownership records
    they are the fence (``incarnation_lease`` module doc) and ``store`` /
    ``write_check_s`` only place and pace the observation record. On and
    ``max_unread_s`` are the registry's ``sampler.incarnation_lease`` (``resolved``:
    the spec's resolved breakers, default resolved here)."""
    from .incarnation_lease import DEFAULT_POLL_S, DEFAULT_WRITE_CHECK_S, IncarnationLease  # noqa: PLC0415
    from .sampler_breakers import spec_breakers  # noqa: PLC0415

    resolved = spec_breakers(spec) if resolved is None else resolved
    if not resolved.enabled("sampler.incarnation_lease"):
        return None, DEFAULT_POLL_S
    section = spec.get("incarnation_lease", True)
    section = dict(section) if isinstance(section, Mapping) else {}
    store = default_store
    if section.get("store"):
        from .resume import store_for  # noqa: PLC0415

        store = store_for(str(section["store"]), environ=environ)
    lease = IncarnationLease(store, sampler_id, incarnation, buffer=buffer,
                             write_check_s=float(section.get("write_check_s", DEFAULT_WRITE_CHECK_S)),
                             max_unread_s=resolved.get("sampler.incarnation_lease.max_unread_s"))
    return lease, float(section.get("poll_s", DEFAULT_POLL_S))


def load_spec(path: str | Path) -> dict[str, Any]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as error:  # the file the pool put on this node is not there (yet): not the spec
        raise SamplerStartError(f"cannot read the sampler spec {path}: {error}") from None
    try:
        doc = json.loads(text)
    except ValueError as error:
        raise SamplerSpecError(f"cannot read the sampler spec {path}: {error}") from None
    if not isinstance(doc, dict):
        raise SamplerSpecError(f"{path}: the sampler spec must be a JSON object")
    return doc


RECLAIM_HOLD_S = 300.0  # after a reclaim LEAVE: wait this long for the cloud to stop the container
RECLAIM_DEADLINE_S = 300.0  # from the reclaim marker to the process exit, whatever still runs
RECLAIM_EXIT_MARGIN_S = 15.0  # the deadline fires this long before the limit: cleanup + exit
RECLAIM_CLEANUP_S = 10.0  # the longest one forced cleanup step may take at the deadline
# A reclaimed process exits with this code (EX_TEMPFAIL): a watchdog or patrol tells a
# reclaim exit (run the island again) from a finished run (0) and from a failure.
RECLAIM_EXIT_CODE = 75
RECLAIM_EXIT_LOG = "[engine-sampler] reclaim exit"


def reclaim_seen_at(environ: Mapping[str, str], *, clock: Callable[[], float] = time.time) -> float:
    """When the reclaim marker was written (its ``time`` field, else its mtime), never later than now."""
    from .sampler_resume import reclaim_marker  # noqa: PLC0415

    now = clock()
    path = reclaim_marker(environ)
    try:
        doc = json.loads(path.read_text(encoding="utf-8") or "{}")
        stamp = float(doc["time"]) if isinstance(doc, dict) and "time" in doc else path.stat().st_mtime
    except (OSError, ValueError, TypeError, KeyError):
        return now
    return min(stamp, now)


def _flush_std() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001 - exiting anyway
            pass


def reclaim_exit(reason: str, *, code: int = RECLAIM_EXIT_CODE,
                 exit_now: Callable[[int], Any] | None = None) -> None:
    """End a reclaimed process now with ``code``. ``os._exit``: the interpreter's
    shutdown joins every executor worker thread, and a trial blocked in a boat
    sandbox call (``asyncio.to_thread``) would hold the exit for as long as that
    call blocks."""
    print(f"{RECLAIM_EXIT_LOG} code={code} reason={reason}", flush=True)
    _flush_std()
    (os._exit if exit_now is None else exit_now)(code)


class ReclaimDeadline:
    """Once armed with the marker time, a daemon thread waits until ``deadline_s``
    minus ``margin_s`` after it; if the process is still up then, it runs each
    registered cleanup (bounded by ``cleanup_s``) and calls :func:`reclaim_exit`.
    The normal path (the island leaves, closes, holds, exits) ends earlier."""

    def __init__(self, *, deadline_s: float = RECLAIM_DEADLINE_S, margin_s: float = RECLAIM_EXIT_MARGIN_S,
                 cleanup_s: float = RECLAIM_CLEANUP_S, clock: Callable[[], float] = time.time,
                 exit_now: Callable[[int], Any] | None = None) -> None:
        self.deadline_s, self.margin_s, self.cleanup_s = float(deadline_s), float(margin_s), float(cleanup_s)
        self.clock, self.exit_now = clock, exit_now
        self.cleanups: list[tuple[str, Callable[[], Any]]] = []
        self.armed_at: float | None = None
        self.fired = threading.Event()
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def add_cleanup(self, name: str, fn: Callable[[], Any]) -> None:
        self.cleanups.append((name, fn))

    def exit_at(self) -> float | None:
        """The wall time the process must be gone by, minus the margin (None: not armed)."""
        return None if self.armed_at is None else self.armed_at + self.deadline_s - self.margin_s

    def remaining(self) -> float | None:
        at = self.exit_at()
        return None if at is None else max(0.0, at - self.clock())

    def arm(self, seen_at: float | None = None) -> "ReclaimDeadline":
        with self._lock:
            if self._thread is not None:
                return self
            self.armed_at = self.clock() if seen_at is None else float(seen_at)
            self._thread = threading.Thread(target=self._run, name="sampler-reclaim-deadline", daemon=True)
            self._thread.start()
        return self

    def cancel(self) -> None:
        self._cancel.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        left = self.remaining() or 0.0
        if self._cancel.wait(left):
            return
        self.fired.set()
        print(f"[engine-sampler] reclaim deadline reached ({self.deadline_s:g} s after the marker); "
              "forcing the cleanup and the exit", flush=True)
        for name, fn in self.cleanups:
            worker = threading.Thread(target=self._cleanup, args=(name, fn), daemon=True,
                                      name=f"sampler-reclaim-cleanup-{name}")
            worker.start()
            worker.join(self.cleanup_s)
            if worker.is_alive():
                print(f"[engine-sampler] reclaim cleanup {name} still blocks after {self.cleanup_s:g} s",
                      flush=True)
        reclaim_exit("deadline", exit_now=self.exit_now)

    @staticmethod
    def _cleanup(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Exception as error:  # noqa: BLE001 - exiting anyway
            print(f"[engine-sampler] reclaim cleanup {name} failed: {type(error).__name__}: {error}",
                  flush=True)


def hold_after_reclaim(environ: Mapping[str, str] | None = None, *, hold_s: float = RECLAIM_HOLD_S,
                       sleep: Callable[[float], None] | None = None,
                       deadline: ReclaimDeadline | None = None) -> bool:
    """After a reclaim the process stays up until the cloud stops the container:
    a clean early exit could end the cloud's input as finished instead of letting
    the cloud run the island again (as the Miles sampler island does). With
    ``deadline`` the hold ends at its exit time (a reclaim no cloud follows, e.g.
    a manual marker, still ends the process in time). Returns whether a reclaim
    was requested (False: returns at once)."""
    from .sampler_resume import reclaim_requested  # noqa: PLC0415

    env = os.environ if environ is None else environ
    if not reclaim_requested(env):
        return False
    if deadline is not None:
        deadline.arm(reclaim_seen_at(env, clock=deadline.clock))
        hold_s = min(hold_s, deadline.remaining() or 0.0)
    print(f"[engine-sampler] reclaimed: waiting up to {hold_s:g} s for the container to stop", flush=True)
    (time.sleep if sleep is None else sleep)(hold_s)
    return True


def main(argv: Sequence[str] | None = None, *, default_data_path: str | None = None,
         prog: str = "python -m yeto.rl.engine.engine_sampler") -> int:
    """``default_data_path``: the ``data_path`` of a spec that names none (the spot
    sampler entry passes ``syncer``)."""
    parser = ExactArgumentParser(prog=prog, description="run a sampler island from a spec file")
    parser.add_argument("--spec", required=True, help="the sampler spec JSON (module doc)")
    args = parser.parse_args(argv)
    deadline = ReclaimDeadline()
    try:
        spec = load_spec(args.spec)
        if default_data_path is not None:
            spec.setdefault("data_path", default_data_path)
        rounds = run(spec, reclaim_deadline=deadline)
    except SamplerSpecError as error:
        print(f"{SPEC_REJECTED_MARKER} {error}", file=sys.stderr)
        return 2
    except SamplerStartError as error:
        print(f"{START_ERROR_MARKER} {error} (exit {START_ERROR_EXIT_CODE})", file=sys.stderr, flush=True)
        return START_ERROR_EXIT_CODE
    except Exception as error:
        from yeto.rl.agentic import SandboxDependencyError  # noqa: PLC0415

        if isinstance(error, SandboxDependencyError):
            # deterministic on every node: a configuration error (its pool halts until pool-retry)
            print(f"[engine-sampler] configuration error: {error}", file=sys.stderr, flush=True)
            return 2
        from .sampler_breakers import stop_reason_of  # noqa: PLC0415

        tripped = stop_reason_of(error)
        if tripped is not None:  # the exit code stays the error's; the line names the breaker
            print(f"[engine-sampler] stopped: stop_reason={tripped}", file=sys.stderr, flush=True)
        # after a reclaim, an ordinary error is most likely the teardown under way;
        # KeyboardInterrupt and SystemExit are not converted, and the original type
        # stays in the log line so a real failure can still be told apart
        if deadline.armed_at is None:
            raise
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        reclaim_exit(f"error after the reclaim: {type(error).__module__}.{type(error).__qualname__}: "
                     f"{str(error)[:200]}")
        raise
    print(f"[engine-sampler] done: {rounds} round(s)", flush=True)
    if hold_after_reclaim(deadline=deadline):
        reclaim_exit("held")
    not_run = getattr(rounds, "not_run", None)
    if not_run:  # not the end of the data: the pool must not read it as a normal finish
        print(f"[engine-sampler] did not run: {not_run} (exit {NOT_RUN_EXIT_CODE})", file=sys.stderr, flush=True)
        return NOT_RUN_EXIT_CODE
    return 0


if __name__ == "__main__":  # ``-m`` on this module, next to the documented ``-m ...engine_sampler``
    raise SystemExit(main())
