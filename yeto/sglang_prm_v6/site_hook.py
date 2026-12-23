"""Opt-in runtime hooks that mount PRM-V6 into a stock SGLang process.

Two entry points:

* ``install_runtime_hooks(target_modules=None)`` -- called by the repo ``sitecustomize.py``
  only when ``YETO_SGLANG_PRM_V6=1``. It idempotently patches (in place if the module is
  already imported, otherwise lazily through a ``sys.meta_path`` import hook):

  1. ``sglang.srt.server_args``: ``ServerArgs.add_cli_args`` also registers every PRM-V6
     flag (``--enable-prm-v6``, ``--prm-archive-dir``, ``--prm-storage-mode``,
     ``--prm-active-banks``, ``--prm-radix-mode``, ``--prm-pre-attn-override``), class-level
     defaults back every PRM field, and ``ServerArgs.from_cli_args`` carries the parsed PRM
     values onto the instance and exports them to the environment so spawned scheduler /
     TP worker processes see the same switch.
  2. ``sglang.srt.mem_cache.radix_cache``: ``RadixCache.__init__`` attaches
     ``self._yeto_prm_adapter`` when PRM-V6 is enabled, and ``RadixCache.match_prefix`` /
     ``RadixCache.insert`` are really wrapped so every lookup / insert goes through the
     anti-poisoning key transform (``salt`` namespace or 51-bit ``turn_composite`` keys).
     Without an adapter the wrappers are a single dict lookup followed by the original call.
  3. ``sglang.srt.models.registry``: Kimi-K3.x model classes get ``KimiK31PRMModelOverlay``
     attached after construction, with forward hooks on the mounted decoder layers.
  4. ``sglang.srt.managers.scheduler_components.output_streamer`` / ``tokenizer_manager``:
     ``SchedulerOutputStreamer.stream_output`` stages the serialized routing of each finished
     request that asked for ``return_prm_routing`` into SGLang's ``Req.customized_info`` ->
     ``BatchTokenIDOutput.customized_info`` channel, and the tokenizer side lands it as a dict
     in ``meta_info["prm_routing"]``.
  5. ``sglang.srt.model_executor.forward_batch_info``: ``ForwardBatch.init_new`` (the batch
     the ``ModelRunner`` hands to ``model.forward``) is the per-token input producer. From
     each request's context (``Req.custom_params["prm_v6"]`` / banks recorded with
     ``set_request_prm_routing`` or locked by the RadixCache transform) it writes
     ``prm_stage1_bank_ids`` [T, 4], ``prm_active_mask`` [T] and ``prm_system_prefix_len``
     onto the ForwardBatch, or the online Stage-1 routing inputs for a single request.

Trained artifacts: ``--prm-router-path``, ``--prm-sealed-dense-path`` and
``--prm-sealed-sha256-path`` are injected into ``ServerArgs`` with the other PRM flags and
carried to the model mount hook (and to spawned schedulers through the environment). With
``--enable-prm-v6`` the server refuses to start unless the fitted router, the sealed dense
state and the archive are given, exist and verify; the mount hook then loads them into the
overlay and writes the trained pre_attn over the base model (again after ``load_weights``,
and checked once more before the first PRM forward). Every exported ``prm_routing`` carries
the SHA-256 of the router and the sealed dense state the server really loaded.

Fail-closed rules (only once ``--enable-prm-v6`` is really active): a PRM-mounted model
forward without PRM inputs raises instead of silently serving the base model; a batch
whose PRM inputs cannot be produced raises; an SGLang internal a hook needs that is
missing (API drift) raises when the PRM model is built; so does a server without
``--disable-cuda-graph`` (a replayed CUDA graph runs neither ``ForwardBatch.init_new`` nor the
model's Python ``forward``, i.e. none of the PRM hooks). Without ``--enable-prm-v6`` a
missing internal only logs a warning and every wrapper calls straight through.

* ``install()`` -- the original narrow hook (RadixCache only, gated on
  ``YETO_SGLANG_ENABLE_PRM_V6`` / ``--enable-prm-v6``), kept for backward compatibility.

Nothing here imports torch or SGLang at module import time; unflagged processes are untouched.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import dataclasses
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import random
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import ModuleType
from typing import (
    Any,
)

from yeto.sglang_prm_v6.prm_radix_wrapper import (
    CACHE_MODE_SALT,
    CACHE_MODE_TURN_COMPOSITE,
    VALID_CACHE_MODES,
    PRMRadixKeyAdapter,
    TurnBankCache,
    _extract_extra_key,
    _extract_token_ids,
    _reconstruct_key,
    compute_tokens_sha256,
    encode_composite_token_id,
    pack_sorted_4banks,
)

logger = logging.getLogger(__name__)

ENV_INSTALL_RUNTIME = "YETO_SGLANG_PRM_V6"
ENV_ENABLE_PRM = "YETO_SGLANG_ENABLE_PRM_V6"
CLI_ENABLE_PRM = "--enable-prm-v6"
ENV_CACHE_MODE = "YETO_SGLANG_PRM_CACHE_MODE"
CLI_CACHE_MODE = "--prm-cache-mode"
CLI_RADIX_MODE = "--prm-radix-mode"
ENV_ARCHITECTURES = "YETO_SGLANG_PRM_ARCHS"
ENV_STAGE1_LAYER = "YETO_SGLANG_PRM_STAGE1_LAYER"
ENV_ALLOW_UNPATCHED_CACHE = "YETO_SGLANG_PRM_ALLOW_UNPATCHED_CACHE"
# Environment mirror of the parsed CLI flags, exported for spawned SGLang subprocesses.
ENV_ARG_PREFIX = "YETO_SGLANG_PRM_ARG_"
# SGLang's own --disable-cuda-graph / --disable-radix-cache, mirrored by export_prm_args_to_env
# for spawned schedulers.
CLI_DISABLE_CUDA_GRAPH = "--disable-cuda-graph"
ENV_DISABLE_CUDA_GRAPH = ENV_ARG_PREFIX + "DISABLE_CUDA_GRAPH"
CLI_DISABLE_RADIX_CACHE = "--disable-radix-cache"
ENV_DISABLE_RADIX_CACHE = ENV_ARG_PREFIX + "DISABLE_RADIX_CACHE"
# SGLang prefix-cache flags incompatible with PRM-V6 until bank-aware UnifiedRadixCache /
# external-cache adapters are wired (follow-up).
CONFLICTING_RADIX_ARGS: tuple[tuple[str, str], ...] = (
    ("radix_cache_backend", "--radix-cache-backend"),
    ("enable_hierarchical_cache", "--enable-hierarchical-cache"),
    ("enable_lmcache", "--enable-lmcache"),
    ("enable_flexkv", "--enable-flexkv"),
    ("enable_session_radix_cache", "--enable-session-radix-cache"),
    ("enable_unified_cache_external_linker", "--enable-unified-cache-external-linker"),
)

TARGET_SERVER_ARGS = "sglang.srt.server_args"
TARGET_RADIX_CACHE = "sglang.srt.mem_cache.radix_cache"
TARGET_MODEL_REGISTRY = "sglang.srt.models.registry"
TARGET_SCHEDULER_OUTPUT = "sglang.srt.managers.scheduler_components.output_streamer"
TARGET_TOKENIZER_MANAGER = "sglang.srt.managers.tokenizer_manager"
TARGET_FORWARD_BATCH = "sglang.srt.model_executor.forward_batch_info"
SCHEDULER_TARGET_MODULES: tuple[str, ...] = (
    TARGET_SERVER_ARGS,
    TARGET_RADIX_CACHE,
    TARGET_MODEL_REGISTRY,
    TARGET_SCHEDULER_OUTPUT,
    TARGET_FORWARD_BATCH,
)
DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    TARGET_SERVER_ARGS,
    TARGET_RADIX_CACHE,
    TARGET_MODEL_REGISTRY,
    TARGET_SCHEDULER_OUTPUT,
    TARGET_TOKENIZER_MANAGER,
    TARGET_FORWARD_BATCH,
)
# Scheduler -> tokenizer carrier key in SGLang's per-request ``customized_info`` channel.
PRM_ROUTING_INFO_KEY = "prm_routing"
REQ_ROUTING_ATTR = "_yeto_prm_routing"

DEFAULT_PRM_ARCHITECTURES: tuple[str, ...] = (
    "KimiK31ForConditionalGeneration",
    "KimiK31ForCausalLM",
    "KimiK3ForConditionalGeneration",
    "KimiK3ForCausalLM",
    "KimiK3LinearForCausalLM",
)
DEFAULT_STAGE1_LAYER = 2

# Request-level PRM context key inside ``sampling_params.custom_params``.
CUSTOM_PARAMS_KEY = "prm_v6"
REQ_CTX_ATTR = "_yeto_prm_ctx"
ADAPTER_ATTR = "_yeto_prm_adapter"
OVERLAY_ATTR = "_yeto_prm_overlay"

_MISSING = object()
_installed = False
_runtime_lock = threading.RLock()
_installed_targets: set[str] = set()
_runtime_patched_modules: set[str] = set()
# (owner, attribute, previous value or _MISSING) in patch order, for uninstall_runtime_hooks().
_restore_log: list[tuple[Any, str, Any]] = []
# "<Class>.<attr>" -> why: SGLang internals a hook needed but did not find (API drift).
_missing_hooks: dict[str, str] = {}


def _record_missing_hook(name: str, reason: str) -> None:
    _missing_hooks[name] = reason
    logger.warning(
        "PRM-V6 hook target %s is %s (SGLang API drift?); that hook is not installed. "
        "This is fatal only once --enable-prm-v6 is active.",
        name,
        reason,
    )


def _hook_target(owner: Any, attr: str) -> Any:
    """``getattr(owner, attr, None)``; a missing or non-callable target is recorded and warned about."""
    target = getattr(owner, attr, None)
    if not callable(target):
        name = f"{getattr(owner, '__name__', type(owner).__name__)}.{attr}"
        reason = "missing" if target is None else f"not callable ({type(target).__name__})"
        _record_missing_hook(name, reason)
        return None
    return target


def missing_runtime_hooks() -> dict[str, str]:
    """SGLang internals the PRM-V6 hooks could not patch, ``{"Class.attr": reason}``."""
    return dict(_missing_hooks)


def _module_spec_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError, ImportError):
        return False


def _is_target_patched(name: str, module: Any) -> bool:
    if name == TARGET_SERVER_ARGS:
        owner = getattr(module, "ServerArgs", None)
    elif name == TARGET_RADIX_CACHE:
        owner = getattr(module, "RadixCache", None)
    elif name == TARGET_MODEL_REGISTRY:
        owner = getattr(module, "ModelRegistry", None)
    elif name == TARGET_SCHEDULER_OUTPUT:
        owner = getattr(module, "SchedulerOutputStreamer", None)
        if not isinstance(owner, type):
            owner = getattr(module, "SchedulerOutputProcessorMixin", None)
    elif name == TARGET_TOKENIZER_MANAGER:
        owner = getattr(module, "TokenizerManager", None)
    elif name == TARGET_FORWARD_BATCH:
        owner = getattr(module, "ForwardBatch", None)
    else:
        return False
    return bool(owner is not None and getattr(owner, "__dict__", {}).get("_yeto_prm_v6_patched", False))


def _apply_patcher(name: str, module: Any, patcher: Callable[[ModuleType], Any]) -> str:
    changed = patcher(module)
    patched = _is_target_patched(name, module) if name in _PATCHERS else bool(changed)
    if patched:
        _runtime_patched_modules.add(name)
        return "patched" if changed else "already-patched"
    _runtime_patched_modules.discard(name)
    return "missing"


def _check_target_patched(name: str) -> str | None:
    """Return a failure reason if ``name`` is not actually patched, else ``None``."""
    if name in _runtime_patched_modules:
        loaded = sys.modules.get(name)
        if loaded is None or _is_target_patched(name, loaded):
            return None
        _runtime_patched_modules.discard(name)
    loaded = sys.modules.get(name)
    patcher = _PATCHERS.get(name)
    if loaded is not None and patcher is not None:
        if _apply_patcher(name, loaded, patcher) in ("patched", "already-patched"):
            _pending_lazy.pop(name, None)
            return None
        return "patch failed (missing class/method)"
    if name in _pending_lazy:
        if not _module_spec_exists(name):
            return "target module not found (lazy hook never triggered)"
        return "lazy hook still pending (target module not imported/patched)"
    if not _module_spec_exists(name):
        return "target module not found (hook not installed)"
    return "hook not installed/patched"


def assert_runtime_hooks_complete(
    required_targets: Iterable[str] | None = None,
    *,
    allow_deferred_tokenizer: bool = False,
) -> None:
    """Raise when PRM-V6 is active but any hook is missing, unpatched, or stuck lazy (fail closed).

    ``required_targets`` defaults to the targets registered by ``install_runtime_hooks()``
    (or ``DEFAULT_TARGET_MODULES`` when ``install_runtime_hooks()`` was never called).
    ``allow_deferred_tokenizer=True`` is used by ``Model.__init__`` inside an SGLang
    Scheduler/TP-worker process where ``TokenizerManager`` runs in a separate process:
    all scheduler-side hooks must be actively patched, and ``TARGET_TOKENIZER_MANAGER``
    must exist as an importable module.
    """
    if not is_runtime_enabled():
        return
    with _runtime_lock:
        problems: dict[str, str] = dict(_missing_hooks)
        if required_targets is not None:
            targets = tuple(required_targets)
        elif _installed_targets:
            targets = tuple(sorted(_installed_targets))
        else:
            targets = DEFAULT_TARGET_MODULES

        for name in targets:
            if (
                allow_deferred_tokenizer
                and name == TARGET_TOKENIZER_MANAGER
                and name in _pending_lazy
                and name not in sys.modules
            ):
                if not _module_spec_exists(name):
                    problems[name] = "target module not found (lazy hook never triggered)"
                continue
            reason = _check_target_patched(name)
            if reason is not None:
                problems.setdefault(name, reason)

        if problems:
            raise RuntimeError(
                "PRM-V6 is enabled (--enable-prm-v6) but required SGLang runtime hooks are incomplete "
                f"(missing or unpatched internals): {sorted(problems.items())}. The PRM path would be "
                "incomplete; use the pinned SGLang of docker/sampler-k31-prm or update "
                "yeto/sglang_prm_v6/site_hook.py."
            )


# ----------------------------------------------------------------------------
# Enable switches
# ----------------------------------------------------------------------------
def is_enabled() -> bool:
    """Return True if PRM-V6 runtime is enabled via env var or CLI argument."""
    val = os.environ.get(ENV_ENABLE_PRM, "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    return CLI_ENABLE_PRM in sys.argv


def _global_server_args() -> Any:
    mod = sys.modules.get(TARGET_SERVER_ARGS)
    getter = getattr(mod, "get_global_server_args", None) if mod is not None else None
    if getter is None:
        return None
    try:
        return getter()
    except Exception:
        return None


def is_runtime_enabled() -> bool:
    """PRM-V6 enabled for this process: env / argv switch or the global SGLang server args."""
    if is_enabled():
        return True
    return bool(getattr(_global_server_args(), "enable_prm_v6", False))


def cuda_graph_disabled(server_args: Any = None) -> bool:
    """Whether this SGLang process runs with ``--disable-cuda-graph``.

    ``server_args`` (or the global SGLang server args) decides when it carries
    ``disable_cuda_graph``; otherwise the environment mirror :data:`ENV_DISABLE_CUDA_GRAPH`
    written by :func:`export_prm_args_to_env`, then the process argv.
    """
    args = server_args if server_args is not None else _global_server_args()
    if args is not None and hasattr(args, "disable_cuda_graph"):
        return bool(getattr(args, "disable_cuda_graph", False))
    if os.environ.get(ENV_DISABLE_CUDA_GRAPH, "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    return CLI_DISABLE_CUDA_GRAPH in sys.argv


def assert_cuda_graph_disabled(server_args: Any = None) -> None:
    """Refuse PRM-V6 serving with CUDA graphs on.

    A captured CUDA graph replays decode without running ``ForwardBatch.init_new`` or the
    model's Python ``forward``, so the PRM-V6 producer hook and the overlay's forward hooks
    never run: decode would silently serve (or crash on) stale PRM inputs.
    """
    if not cuda_graph_disabled(server_args):
        raise RuntimeError(
            "PRM-V6 is enabled but SGLang CUDA graphs are on: CUDA graph capture/replay bypasses "
            "ForwardBatch.init_new and the model's Python forward, so the PRM-V6 ForwardBatch producer "
            "and overlay hooks would not run on replayed batches. Relaunch the sampler with "
            f"{CLI_DISABLE_CUDA_GRAPH} (yeto.prm_v6.opd_bank_stratifier.SAMPLER_CLI_ARGS carries it)."
        )


def _conflicting_radix_flags(args_obj: Any, *, check_argv: bool = False) -> list[str]:
    conflicts: list[str] = []
    if args_obj is not None:
        for attr, flag in CONFLICTING_RADIX_ARGS:
            val = getattr(args_obj, attr, None)
            if val:
                conflicts.append(f"{flag}={val!r}" if isinstance(val, str) else flag)
        if getattr(args_obj, "enable_radix_cache", False):
            conflicts.append("--enable-radix-cache")
    if check_argv:
        for flag in ("--no-disable-radix-cache", "--enable-radix-cache"):
            if flag in sys.argv and flag not in conflicts:
                conflicts.append(flag)
    return conflicts


def enforce_prm_radix_cache_policy(args_obj: Any) -> None:
    """Force ``disable_radix_cache=True`` when ``--enable-prm-v6`` is active and refuse explicit
    radix/external prefix-cache options.

    Stock SGLang >= 0.5.x constructs ``UnifiedRadixCache`` (or PureSWA / LMCache / FlexKV), none
    of which subclass legacy ``RadixCache``, so legacy ``RadixCache`` hooks would not intercept
    them and cross-bank prefix KV sharing would silently poison generations. Until a bank-aware
    ``UnifiedRadixCache`` adapter is wired, PRM-V6 fails closed by disabling prefix caching.
    """
    if not getattr(args_obj, "enable_prm_v6", False):
        return
    if os.environ.get(ENV_ALLOW_UNPATCHED_CACHE) == "1":
        return
    conflicts = _conflicting_radix_flags(args_obj, check_argv=True)
    if conflicts:
        raise ValueError(
            "--enable-prm-v6 forces --disable-radix-cache because SGLang's UnifiedRadixCache / "
            "PureSWA / LMCache / FlexKV backends are not yet wrapped for bank-aware prefix isolation; "
            f"refusing conflicting flags: {', '.join(conflicts)}. Remove them (or set "
            f"{ENV_ALLOW_UNPATCHED_CACHE}=1 to explicitly accept unprotected prefix sharing)."
        )
    try:
        setattr(args_obj, "disable_radix_cache", True)
    except (AttributeError, TypeError):
        object.__setattr__(args_obj, "disable_radix_cache", True)


def radix_cache_disabled(server_args: Any = None) -> bool:
    """Whether this SGLang process runs with ``--disable-radix-cache``."""
    args = server_args if server_args is not None else _global_server_args()
    if args is not None:
        if _conflicting_radix_flags(args):
            return False
        if hasattr(args, "disable_radix_cache"):
            return bool(getattr(args, "disable_radix_cache", False))
    if os.environ.get(ENV_DISABLE_RADIX_CACHE, "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    return CLI_DISABLE_RADIX_CACHE in sys.argv


def assert_radix_cache_disabled(server_args: Any = None) -> None:
    """Refuse PRM-V6 serving with SGLang prefix caching active (fail closed against
    unwrapped ``UnifiedRadixCache`` / PureSWA / LMCache / FlexKV cross-bank KV poisoning)."""
    if os.environ.get(ENV_ALLOW_UNPATCHED_CACHE) == "1":
        return
    args = server_args if server_args is not None else _global_server_args()
    conflicts = _conflicting_radix_flags(args, check_argv=True)
    if conflicts:
        raise RuntimeError(
            "PRM-V6 is enabled but conflicting SGLang prefix-cache options are active "
            f"({', '.join(conflicts)}): UnifiedRadixCache / PureSWA / LMCache / FlexKV are not yet "
            f"wrapped for bank-aware isolation. Remove those flags or set {ENV_ALLOW_UNPATCHED_CACHE}=1."
        )
    if not radix_cache_disabled(args):
        raise RuntimeError(
            "PRM-V6 is enabled but SGLang radix prefix caching is not disabled: SGLang's "
            "UnifiedRadixCache / PureSWA / LMCache / FlexKV bypass the legacy RadixCache hook and "
            f"would share prefix KV across different PRM banks. Launch with {CLI_DISABLE_RADIX_CACHE} "
            f"(enforced automatically by ServerArgs.from_cli_args) or set {ENV_ALLOW_UNPATCHED_CACHE}=1."
        )


def get_cache_mode() -> str:
    """Return configured PRM cache mode ('salt' or 'turn_composite')."""
    val = os.environ.get(ENV_CACHE_MODE, "").strip().lower()
    if val in (CACHE_MODE_SALT, CACHE_MODE_TURN_COMPOSITE):
        return val
    for i, arg in enumerate(sys.argv):
        for flag in (CLI_RADIX_MODE, CLI_CACHE_MODE):
            if arg == flag and i + 1 < len(sys.argv):
                mode = sys.argv[i + 1].strip().lower()
                if mode in (CACHE_MODE_SALT, CACHE_MODE_TURN_COMPOSITE):
                    return mode
            if arg.startswith(f"{flag}="):
                mode = arg.split("=", 1)[1].strip().lower()
                if mode in (CACHE_MODE_SALT, CACHE_MODE_TURN_COMPOSITE):
                    return mode
    mode = getattr(_global_server_args(), "prm_radix_mode", None)
    if mode in VALID_CACHE_MODES:
        return str(mode)
    return CACHE_MODE_TURN_COMPOSITE


def _record_patch(owner: Any, attr: str) -> None:
    _restore_log.append((owner, attr, owner.__dict__.get(attr, _MISSING) if hasattr(owner, "__dict__") else _MISSING))


def _set_patched(owner: Any, attr: str, value: Any) -> None:
    _record_patch(owner, attr)
    setattr(owner, attr, value)


# ----------------------------------------------------------------------------
# 1. ServerArgs CLI injection
# ----------------------------------------------------------------------------
def _prm_arg_defaults() -> dict[str, Any]:
    from yeto.sglang_prm_v6.kimi_k31_prm_v6 import prm_v6_arg_defaults

    return prm_v6_arg_defaults()


def export_prm_args_to_env(server_args: Any) -> None:
    """Mirror parsed PRM-V6 flags into the environment for spawned SGLang subprocesses."""
    if not getattr(server_args, "enable_prm_v6", False):
        return
    os.environ[ENV_ENABLE_PRM] = "1"
    os.environ[ENV_DISABLE_CUDA_GRAPH] = "1" if bool(getattr(server_args, "disable_cuda_graph", False)) else "0"
    os.environ[ENV_DISABLE_RADIX_CACHE] = "1" if bool(getattr(server_args, "disable_radix_cache", False)) else "0"
    mode = getattr(server_args, "prm_radix_mode", None)
    if mode in VALID_CACHE_MODES:
        os.environ[ENV_CACHE_MODE] = str(mode)
    for dest in _prm_arg_defaults():
        value = getattr(server_args, dest, None)
        if value is not None and not isinstance(value, bool):
            os.environ[ENV_ARG_PREFIX + dest.upper()] = str(value)


# ServerArgs dest -> CLI flag of the trained artifacts a PRM-V6 server cannot start without.
REQUIRED_ARTIFACT_ARGS: tuple[tuple[str, str], ...] = (
    ("prm_router_path", "--prm-router-path"),
    ("prm_sealed_dense_path", "--prm-sealed-dense-path"),
    ("prm_archive_dir", "--prm-archive-dir"),
)
OPTIONAL_ARTIFACT_ARGS: tuple[tuple[str, str], ...] = (
    ("prm_sealed_sha256_path", "--prm-sealed-sha256-path"),
    ("prm_pre_attn_override", "--prm-pre-attn-override"),
)
# Keys stamped on every exported prm_routing: what this server process really loaded.
ROUTING_ATTESTATION_KEYS: tuple[str, ...] = ("router_sha256", "sealed_dense_sha256")
_loaded_artifacts: dict[str, Any] = {}


def loaded_prm_artifacts() -> dict[str, Any]:
    """Paths and SHA-256 digests of the trained artifacts the mounted overlay loaded (empty: none)."""
    return dict(_loaded_artifacts)


def assert_prm_artifact_args(server_args: Any) -> None:
    """Fail at argument time (before the slow base-weight load) when ``--enable-prm-v6`` is set but a
    trained artifact path is missing or does not exist. The mount hook verifies contents and digests."""
    if not getattr(server_args, "enable_prm_v6", False):
        return
    problems: list[str] = []
    for dest, flag in REQUIRED_ARTIFACT_ARGS:
        value = getattr(server_args, dest, None)
        if not value:
            problems.append(f"{flag} is not set")
        elif not os.path.exists(str(value)):
            problems.append(f"{flag} {value} does not exist")
    for dest, flag in OPTIONAL_ARTIFACT_ARGS:
        value = getattr(server_args, dest, None)
        if value and not os.path.exists(str(value)):
            problems.append(f"{flag} {value} does not exist")
    if problems:
        raise ValueError(
            "--enable-prm-v6 needs every trained PRM-V6 artifact (" + "; ".join(problems) + "): refusing to "
            "start with a randomly initialized router / Reader or an un-overridden pre_attn"
        )


def patch_server_args_module(module: ModuleType) -> bool:
    """Inject PRM-V6 flags into ``ServerArgs.add_cli_args`` / ``from_cli_args`` (idempotent)."""
    server_args_cls = getattr(module, "ServerArgs", None)
    if not isinstance(server_args_cls, type):
        _record_missing_hook(f"{getattr(module, '__name__', type(module).__name__)}.ServerArgs", "missing")
        return False
    if server_args_cls.__dict__.get("_yeto_prm_v6_patched", False):
        return False

    from yeto.sglang_prm_v6.kimi_k31_prm_v6 import register_prm_v6_args

    if _hook_target(server_args_cls, "add_cli_args") is None:
        return False
    raw_add = server_args_cls.__dict__.get("add_cli_args")
    orig_add = raw_add.__func__ if isinstance(raw_add, staticmethod) else server_args_cls.add_cli_args

    def add_cli_args(parser: Any) -> Any:
        result = orig_add(parser)
        register_prm_v6_args(parser)
        return result

    add_cli_args.__wrapped__ = orig_add  # type: ignore[attr-defined]
    _set_patched(server_args_cls, "add_cli_args", staticmethod(add_cli_args))

    # Default-value fallback: every PRM field resolves on any ServerArgs instance, including
    # ones built without the CLI or copied by dataclasses.replace (which drops non-fields).
    for dest, default in _prm_arg_defaults().items():
        if not hasattr(server_args_cls, dest) and dest not in getattr(server_args_cls, "__dataclass_fields__", {}):
            _set_patched(server_args_cls, dest, default)

    raw_from = server_args_cls.__dict__.get("from_cli_args")
    if isinstance(raw_from, classmethod):
        orig_from = raw_from.__func__

        def from_cli_args(cls: Any, args: Any) -> Any:
            if getattr(args, "enable_prm_v6", False):
                enforce_prm_radix_cache_policy(args)
            instance = orig_from(cls, args)
            for dest in _prm_arg_defaults():
                if hasattr(args, dest):
                    try:
                        setattr(instance, dest, getattr(args, dest))
                    except (AttributeError, TypeError):  # frozen / slotted ServerArgs variants
                        object.__setattr__(instance, dest, getattr(args, dest))
            enforce_prm_radix_cache_policy(instance)
            assert_prm_artifact_args(instance)
            export_prm_args_to_env(instance)
            return instance

        from_cli_args.__wrapped__ = orig_from  # type: ignore[attr-defined]
        _set_patched(server_args_cls, "from_cli_args", classmethod(from_cli_args))

    _set_patched(server_args_cls, "_yeto_prm_v6_patched", True)
    return True


# ----------------------------------------------------------------------------
# 2. RadixCache anti-poisoning interception
# ----------------------------------------------------------------------------
@dataclasses.dataclass
class PRMRequestCacheContext:
    """Per-request PRM routing context consumed by the RadixCache key transform.

    ``turn_spans`` are absolute ``[start, end)`` token positions of PRM-active turns (the
    io_protocol contract: positions outside the spans and the system prefix are PRM-off and
    keep their plain token id). ``stage1_banks[i]`` are the 4 Stage-1 banks of turn ``i`` when
    known (OPD forced banks or a finished forward); unknown turns resolve through the
    adapter's ``TurnBankCache``.
    """

    system_prefix_len: int = 0
    turn_spans: list[tuple[int, int]] = dataclasses.field(default_factory=list)
    stage1_banks: list[tuple[int, int, int, int] | None] = dataclasses.field(default_factory=list)
    cache_salt: str | None = None
    full_token_ids: Sequence[int] | None = None
    return_prm_routing: bool = False
    # Banks already used to encode a turn (keys of one request never change encoding).
    locked_banks: dict[int, tuple[int, int, int, int]] = dataclasses.field(default_factory=dict)
    # Turns inserted before their banks were known: request-private sentinel encoding.
    private_turns: set = dataclasses.field(default_factory=set)
    _private_packed: int | None = None

    def __post_init__(self) -> None:
        self.system_prefix_len = max(0, int(self.system_prefix_len))
        spans: list[tuple[int, int]] = []
        prev_end = self.system_prefix_len
        for span in self.turn_spans or []:
            start, end = int(span[0]), int(span[1])
            if start < prev_end or end <= start:
                raise ValueError(
                    f"PRM turn span [{start}, {end}) must be ordered, non-empty and start at/after {prev_end}"
                )
            spans.append((start, end))
            prev_end = end
        self.turn_spans = spans
        banks: list[tuple[int, int, int, int] | None] = []
        for b in self.stage1_banks or []:
            if b is None:
                banks.append(None)
                continue
            if len(b) != 4:
                raise ValueError(f"stage1_banks entries must have exactly 4 bank IDs, got {b}")
            banks.append(tuple(sorted(int(x) for x in b)))  # type: ignore[arg-type]
        self.stage1_banks = banks

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], full_token_ids: Sequence[int] | None = None) -> PRMRequestCacheContext:
        return cls(
            system_prefix_len=int(data.get("system_prefix_len", 0) or 0),
            turn_spans=[tuple(s) for s in (data.get("turn_spans") or [])],  # type: ignore[misc]
            stage1_banks=list(data.get("stage1_banks") or []),
            cache_salt=data.get("cache_salt"),
            full_token_ids=full_token_ids,
            return_prm_routing=bool(data.get("return_prm_routing", False)),
        )

    def private_packed_banks(self) -> int:
        """32-bit packed value no sorted 4-bank set can produce (b0 = 255 > b1), unique per request."""
        if self._private_packed is None:
            nonce = random.SystemRandom().getrandbits(24)
            b1 = nonce % 255  # b1 in [0, 254] keeps b0 (255) > b1: never a pack_sorted_4banks output
            self._private_packed = 0xFF | (b1 << 8) | ((nonce >> 8) << 16)
        return self._private_packed


_ACTIVE_REQ_CTX: contextvars.ContextVar[PRMRequestCacheContext | None] = contextvars.ContextVar(
    "yeto_prm_v6_request_ctx", default=None
)


@contextlib.contextmanager
def prm_request_scope(ctx: PRMRequestCacheContext | None) -> Iterator[PRMRequestCacheContext | None]:
    """Make ``ctx`` the PRM routing context of RadixCache calls issued inside the block."""
    token = _ACTIVE_REQ_CTX.set(ctx)
    try:
        yield ctx
    finally:
        _ACTIVE_REQ_CTX.reset(token)


def attach_prm_request_context(req: Any, ctx: PRMRequestCacheContext | Mapping[str, Any]) -> PRMRequestCacheContext:
    """Attach a PRM context to an SGLang ``Req`` (or any request object)."""
    if not isinstance(ctx, PRMRequestCacheContext):
        ctx = PRMRequestCacheContext.from_mapping(ctx, full_token_ids=getattr(req, "origin_input_ids", None))
    try:
        setattr(req, REQ_CTX_ATTR, ctx)
    except (AttributeError, TypeError):
        object.__setattr__(req, REQ_CTX_ATTR, ctx)
    return ctx


def request_context_from_req(req: Any) -> PRMRequestCacheContext | None:
    """Resolve (and memoize) the PRM context of an SGLang ``Req``.

    Sources: an attached ``req._yeto_prm_ctx``, else ``req.sampling_params.custom_params["prm_v6"]``
    (the request-level carrier the OPD rollout runner sends through stock SGLang HTTP).
    """
    if req is None:
        return None
    ctx = getattr(req, REQ_CTX_ATTR, None)
    if isinstance(ctx, PRMRequestCacheContext):
        return ctx
    sampling_params = getattr(req, "sampling_params", None)
    custom = getattr(sampling_params, "custom_params", None)
    if isinstance(custom, Mapping) and isinstance(custom.get(CUSTOM_PARAMS_KEY), Mapping):
        try:
            return attach_prm_request_context(req, custom[CUSTOM_PARAMS_KEY])
        except ValueError as exc:
            logger.warning("Ignoring malformed PRM-V6 request context: %s", exc)
    return None


def _resolve_ctx(target: Any, explicit: PRMRequestCacheContext | None) -> PRMRequestCacheContext | None:
    if explicit is not None:
        return explicit
    active = _ACTIVE_REQ_CTX.get()
    if active is not None:
        return active
    ctx = request_context_from_req(getattr(target, "req", None))
    if ctx is not None:
        return ctx
    key = getattr(target, "key", target)
    attached = getattr(key, REQ_CTX_ATTR, None)
    return attached if isinstance(attached, PRMRequestCacheContext) else None


def _turn_banks(
    adapter: PRMRadixKeyAdapter,
    ctx: PRMRequestCacheContext,
    turn_idx: int,
    span_tokens: list[int] | None,
    sys_hash: str,
) -> tuple[int, int, int, int] | None:
    if turn_idx in ctx.locked_banks:
        return ctx.locked_banks[turn_idx]
    if turn_idx < len(ctx.stage1_banks) and ctx.stage1_banks[turn_idx] is not None:
        return ctx.stage1_banks[turn_idx]
    if span_tokens is None:
        return None
    key = TurnBankCache.make_key(sys_hash, turn_idx, compute_tokens_sha256(span_tokens))
    return adapter.turn_bank_cache.get(key)


def encode_runtime_token_ids(
    adapter: PRMRadixKeyAdapter,
    token_ids: Sequence[int],
    ctx: PRMRequestCacheContext,
    *,
    for_insert: bool,
) -> list[int]:
    """Position-preserving ``turn_composite`` encoding of a flat token key.

    * ``[0, system_prefix_len)`` and positions outside every turn span keep their plain id
      (``composite(t, prm_on=0, banks=0) == t``), so system/tool pages are shared by all banks.
    * Tokens of a turn with known banks become ``composite(t, 1, pack(banks))``.
    * ``match_prefix`` truncates the key at the first turn whose banks are unknown.
    * ``insert`` never truncates (the caller's KV value tensor stays aligned and nothing
      leaks): an unknown turn is encoded with a request-private sentinel bank pack that no
      other request can produce, then stays private for the life of the request.
    """
    tokens = list(token_ids)
    n = len(tokens)
    sys_len = min(ctx.system_prefix_len, n)
    source = list(ctx.full_token_ids) if ctx.full_token_ids is not None else None
    if source is not None and len(source) >= ctx.system_prefix_len:
        sys_hash = compute_tokens_sha256(source[: ctx.system_prefix_len])
    else:
        sys_hash = compute_tokens_sha256(tokens[:sys_len])
    out: list[int] = tokens[:sys_len]
    cursor = sys_len
    for turn_idx, (start, end) in enumerate(ctx.turn_spans):
        if start >= n:
            break
        out.extend(tokens[cursor:start])  # PRM-off gap tokens
        if end <= n:
            span_tokens: list[int] | None = tokens[start:end]
        elif source is not None and len(source) >= end:
            span_tokens = list(source[start:end])
        else:
            span_tokens = None
        if turn_idx in ctx.private_turns:
            packed = ctx.private_packed_banks()
        else:
            banks = _turn_banks(adapter, ctx, turn_idx, span_tokens, sys_hash)
            if banks is None:
                if not for_insert:
                    return out
                ctx.private_turns.add(turn_idx)
                packed = ctx.private_packed_banks()
            else:
                packed = pack_sorted_4banks(*banks)
                ctx.locked_banks.setdefault(turn_idx, tuple(banks))  # type: ignore[arg-type]
                if for_insert and span_tokens is not None:
                    key = TurnBankCache.make_key(sys_hash, turn_idx, compute_tokens_sha256(span_tokens))
                    adapter.turn_bank_cache.register(key, banks)
        stop = min(end, n)
        out.extend(encode_composite_token_id(t, 1, packed) for t in tokens[start:stop])
        cursor = stop
    out.extend(tokens[cursor:])
    return out


def _salt_extra_key(orig_extra: Any, salt: str | None) -> Any:
    if not salt:
        return orig_extra
    if orig_extra is None or orig_extra == "":
        return salt
    if isinstance(orig_extra, str) and salt in orig_extra:
        return orig_extra
    return f"{orig_extra}|{salt}"


def transform_radix_key(
    adapter: PRMRadixKeyAdapter,
    key: Any,
    ctx: PRMRequestCacheContext | None,
    *,
    for_insert: bool,
) -> Any:
    """Return the anti-poisoning key for ``key`` (same type: SGLang RadixKey, RadixKey or list)."""
    if ctx is None:
        # Unannotated request: served PRM-off, so its plain ids already are the PRM-off
        # composite namespace (composite(t, 0, 0) == t). Nothing to change.
        return key
    extra_key = _extract_extra_key(key)
    if adapter.mode == CACHE_MODE_SALT:
        new_extra = _salt_extra_key(extra_key, ctx.cache_salt)
        if new_extra == extra_key:
            return key
        return _reconstruct_key(key, list(_extract_token_ids(key)), new_extra)

    raw = list(_extract_token_ids(key))
    if getattr(key, "is_bigram", False) and raw and isinstance(raw[0], (tuple, list)):
        flat = [pair[0] for pair in raw] + [raw[-1][1]]
        enc = encode_runtime_token_ids(adapter, flat, ctx, for_insert=for_insert)
        new_ids: list[Any] = [(enc[i], enc[i + 1]) for i in range(len(enc) - 1)]
    else:
        new_ids = encode_runtime_token_ids(adapter, raw, ctx, for_insert=for_insert)
    return _reconstruct_key(key, new_ids, extra_key)


_CTX_KWARGS = ("system_prefix_len", "turn_spans", "stage1_banks", "cache_salt", "system_hash")


def _pop_call_context(kwargs: dict[str, Any]) -> PRMRequestCacheContext | None:
    explicit = kwargs.pop("prm_context", None)
    legacy = {k: kwargs.pop(k) for k in _CTX_KWARGS if k in kwargs}
    legacy.pop("system_hash", None)
    if explicit is None and legacy:
        explicit = PRMRequestCacheContext.from_mapping(legacy)
    return explicit


def _replace_params_key(params: Any, new_key: Any) -> Any:
    if new_key is params.key:
        return params
    if dataclasses.is_dataclass(params) and not isinstance(params, type):
        return dataclasses.replace(params, key=new_key)
    clone = copy.copy(params)
    clone.key = new_key
    return clone


def _transform_call_args(
    adapter: PRMRadixKeyAdapter,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    for_insert: bool,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    explicit = _pop_call_context(kwargs)
    if args:
        target, rest, kw_name = args[0], args[1:], None
    else:
        kw_name = next((k for k in ("params", "key") if k in kwargs), None)
        if kw_name is None:
            return args, kwargs
        target, rest = kwargs[kw_name], ()
    ctx = _resolve_ctx(target, explicit)
    if hasattr(target, "key") and not hasattr(target, "token_ids"):
        new_target = _replace_params_key(target, transform_radix_key(adapter, target.key, ctx, for_insert=for_insert))
    else:
        new_target = transform_radix_key(adapter, target, ctx, for_insert=for_insert)
    if kw_name is None:
        return (new_target, *rest), kwargs
    kwargs = dict(kwargs)
    kwargs[kw_name] = new_target
    return args, kwargs


class _OriginalRadixView:
    """Lets ``PRMRadixKeyAdapter`` call the unwrapped tree methods (no wrapper recursion)."""

    def __init__(self, cache: Any, match: Callable[..., Any], insert: Callable[..., Any]) -> None:
        self._cache = cache
        self._match = match
        self._insert = insert

    def match_prefix(self, *args: Any, **kwargs: Any) -> Any:
        return self._match(self._cache, *args, **kwargs)

    def insert(self, *args: Any, **kwargs: Any) -> Any:
        return self._insert(self._cache, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cache, name)


def _wrap_scope_method(orig: Callable[..., Any]) -> Callable[..., Any]:
    def wrapped(self: Any, req: Any, *args: Any, **kwargs: Any) -> Any:
        if self.__dict__.get(ADAPTER_ATTR) is None:
            return orig(self, req, *args, **kwargs)
        with prm_request_scope(request_context_from_req(req)):
            return orig(self, req, *args, **kwargs)

    wrapped.__name__ = getattr(orig, "__name__", "wrapped")
    wrapped.__wrapped__ = orig  # type: ignore[attr-defined]
    return wrapped


def patch_radix_cache_module(module: ModuleType, mode: str | None = None, force_enable: bool | None = None) -> bool:
    """Wrap ``RadixCache.__init__`` / ``match_prefix`` / ``insert`` (and the per-request
    ``cache_finished_req`` / ``cache_unfinished_req`` scopes) in ``module`` (idempotent)."""
    radix_cls = getattr(module, "RadixCache", None)
    if not isinstance(radix_cls, type):
        _record_missing_hook(f"{getattr(module, '__name__', type(module).__name__)}.RadixCache", "missing")
        return False
    if radix_cls.__dict__.get("_yeto_prm_v6_patched", False):
        return False

    original_init = _hook_target(radix_cls, "__init__")
    original_match = _hook_target(radix_cls, "match_prefix")
    original_insert = _hook_target(radix_cls, "insert")
    if original_init is None or original_match is None or original_insert is None:
        return False

    def wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        enabled = is_runtime_enabled() if force_enable is None else force_enable
        if not enabled:
            return
        cls = type(self)
        if (cls.match_prefix is not radix_cls.match_prefix or cls.insert is not radix_cls.insert) and (
            os.environ.get(ENV_ALLOW_UNPATCHED_CACHE) != "1"
        ):
            raise RuntimeError(
                f"PRM-V6 is enabled but {cls.__name__} overrides match_prefix/insert, so the "
                "anti-poisoning key transform cannot be enforced. Use the plain RadixCache or set "
                f"{ENV_ALLOW_UNPATCHED_CACHE}=1 to accept unprotected prefix sharing."
            )
        adapter = PRMRadixKeyAdapter(
            radix_cache=_OriginalRadixView(self, original_match, original_insert),
            mode=mode or get_cache_mode(),
            page_size=getattr(self, "page_size", 16),
        )
        self.__dict__[ADAPTER_ATTR] = adapter

    def wrapped_match_prefix(self: Any, *args: Any, **kwargs: Any) -> Any:
        adapter = self.__dict__.get(ADAPTER_ATTR)
        if adapter is None:
            return original_match(self, *args, **kwargs)
        args, kwargs = _transform_call_args(adapter, args, kwargs, for_insert=False)
        return original_match(self, *args, **kwargs)

    def wrapped_insert(self: Any, *args: Any, **kwargs: Any) -> Any:
        adapter = self.__dict__.get(ADAPTER_ATTR)
        if adapter is None:
            return original_insert(self, *args, **kwargs)
        args, kwargs = _transform_call_args(adapter, args, kwargs, for_insert=True)
        return original_insert(self, *args, **kwargs)

    for fn, orig in ((wrapped_init, original_init), (wrapped_match_prefix, original_match), (wrapped_insert, original_insert)):
        fn.__wrapped__ = orig  # type: ignore[attr-defined]
        fn.__name__ = orig.__name__
        fn.__qualname__ = getattr(orig, "__qualname__", orig.__name__)
        fn.__doc__ = orig.__doc__

    _set_patched(radix_cls, "__init__", wrapped_init)
    _set_patched(radix_cls, "match_prefix", wrapped_match_prefix)
    _set_patched(radix_cls, "insert", wrapped_insert)
    for name in ("cache_finished_req", "cache_unfinished_req"):
        orig = radix_cls.__dict__.get(name)
        if callable(orig):
            _set_patched(radix_cls, name, _wrap_scope_method(orig))
    _set_patched(radix_cls, "_yeto_prm_v6_patched", True)
    return True


# ----------------------------------------------------------------------------
# 3. Model overlay mounting and prm_routing export
# ----------------------------------------------------------------------------
@dataclasses.dataclass
class PRMForwardInputs:
    """Per-forward PRM inputs: forced per-token banks, or what Stage-1 needs to route online."""

    stage1_bank_ids: Any = None  # [T, 4] long
    active_mask: Any = None  # [T] bool
    system_prefix_len: int | None = None
    turn_boundaries: list[tuple[int, int, int]] | None = None


@dataclasses.dataclass
class _ForwardState:
    overlay: Any
    inputs: PRMForwardInputs
    input_ids: Any = None
    bank_ids: Any = None
    active_mask: Any = None
    turn_states: Any = None
    h_prev: dict[int, Any] = dataclasses.field(default_factory=dict)
    mlp_inputs: dict[int, Any] = dataclasses.field(default_factory=dict)
    delta_layers: list[int] = dataclasses.field(default_factory=list)


_FWD_STATE: contextvars.ContextVar[_ForwardState | None] = contextvars.ContextVar("yeto_prm_v6_forward", default=None)
_FWD_INPUTS: contextvars.ContextVar[PRMForwardInputs | None] = contextvars.ContextVar(
    "yeto_prm_v6_forward_inputs", default=None
)


@contextlib.contextmanager
def prm_forward_scope(inputs: PRMForwardInputs | None) -> Iterator[PRMForwardInputs | None]:
    """Provide PRM inputs to the next model forward(s) issued inside the block."""
    token = _FWD_INPUTS.set(inputs)
    try:
        yield inputs
    finally:
        _FWD_INPUTS.reset(token)


def _find_decoder_layers(model: Any) -> Any:
    for path in ("model.layers", "language_model.model.layers", "model.language_model.layers", "language_model.layers", "layers"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "__len__") and hasattr(obj, "__getitem__"):
            return obj
    return None


def _first_tensor(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            if isinstance(item, torch.Tensor):
                return item
    return None


def _residual_stream(output: Any) -> Any:
    """Residual stream after a decoder layer: SGLang returns ``(hidden_states, residual)``."""
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        if len(output) > 1 and isinstance(output[1], torch.Tensor) and output[1].shape == output[0].shape:
            return output[0] + output[1]
        return output[0]
    return None


def _forward_inputs_from_batch(forward_batch: Any) -> PRMForwardInputs | None:
    if forward_batch is None:
        return None
    banks = getattr(forward_batch, "prm_stage1_bank_ids", None)
    mask = getattr(forward_batch, "prm_active_mask", None)
    sys_len = getattr(forward_batch, "prm_system_prefix_len", None)
    turns = getattr(forward_batch, "prm_turn_boundaries", None)
    if banks is None and sys_len is None:
        return None
    return PRMForwardInputs(stage1_bank_ids=banks, active_mask=mask, system_prefix_len=sys_len, turn_boundaries=turns)


def _install_layer_hooks(model: Any, overlay: Any, stage1_layer: int) -> list[Any]:
    import torch

    layers = _find_decoder_layers(model)
    if layers is None:
        raise RuntimeError(f"Cannot locate decoder layers on {type(model).__name__} to mount PRM-V6")
    num_layers = len(layers)
    mounted = [l for l in overlay.config.mounted_layers if 0 <= l < num_layers]
    handles: list[Any] = []

    def _route_if_needed(state: _ForwardState, h_early: Any) -> None:
        if state.bank_ids is not None or state.inputs.system_prefix_len is None or state.input_ids is None:
            return
        token_ids = state.input_ids.reshape(-1).to(torch.long)
        with torch.no_grad():
            bank_ids, mask, turn_states = overlay.route_tokens(
                token_ids=token_ids,
                h_early=h_early.reshape(token_ids.shape[0], -1),
                system_prefix_len=int(state.inputs.system_prefix_len),
                turn_boundaries=state.inputs.turn_boundaries,
            )
        state.bank_ids, state.active_mask, state.turn_states = bank_ids, mask, turn_states

    if 0 <= stage1_layer < num_layers:

        def stage1_hook(_module: Any, _inputs: Any, output: Any) -> None:
            state = _FWD_STATE.get()
            if state is not None and state.overlay is overlay:
                h = _residual_stream(output)
                if h is not None:
                    _route_if_needed(state, h.detach())

        handles.append(layers[stage1_layer].register_forward_hook(stage1_hook))

    for layer_id in mounted:
        prev_idx = layer_id - 2
        if 0 <= prev_idx < num_layers:

            def prev_hook(_module: Any, _inputs: Any, output: Any, _target: int = layer_id, _prev: int = prev_idx) -> None:
                state = _FWD_STATE.get()
                if state is None or state.overlay is not overlay:
                    return
                h = _residual_stream(output)
                if h is None:
                    return
                state.h_prev[_target] = h.detach()
                if state.bank_ids is not None:
                    overlay.notify_layer_completed(_prev, state.h_prev[_target], state.bank_ids)

            handles.append(layers[prev_idx].register_forward_hook(prev_hook))

        layer = layers[layer_id]
        mlp = getattr(layer, "mlp", None)
        site = mlp if isinstance(mlp, torch.nn.Module) else layer

        def pre_hook(_module: Any, args: Any, kwargs: Any = None, _layer: int = layer_id) -> None:
            state = _FWD_STATE.get()
            if state is None or state.overlay is not overlay:
                return
            x = None
            if kwargs:
                x = kwargs.get("hidden_states")
            if x is None:
                for item in args:
                    if isinstance(item, torch.Tensor) and item.dim() >= 2:
                        x = item
                        break
            state.mlp_inputs[_layer] = x

        def post_hook(_module: Any, _args: Any, output: Any, _layer: int = layer_id) -> Any:
            state = _FWD_STATE.get()
            if state is None or state.overlay is not overlay or state.bank_ids is None:
                return None
            x = state.mlp_inputs.pop(_layer, None)
            h_prev = state.h_prev.get(_layer)
            y = _first_tensor(output)
            if x is None or h_prev is None or y is None:
                return None
            mask = state.active_mask
            if mask is None:
                mask = torch.ones(y.shape[0], dtype=torch.bool, device=y.device)
            with torch.no_grad():
                delta = overlay.compute_layer_prm(
                    layer_id=_layer,
                    x=x.reshape(-1, x.shape[-1]),
                    y_mlp=y.reshape(-1, y.shape[-1]),
                    h_prev=h_prev.reshape(-1, h_prev.shape[-1]),
                    bank_ids=state.bank_ids.reshape(-1, state.bank_ids.shape[-1]).to(torch.long),
                    prm_active_mask=mask.reshape(-1).to(torch.bool),
                ).reshape(y.shape).to(y.dtype)
            state.delta_layers.append(_layer)
            new_y = y + delta
            if isinstance(output, torch.Tensor):
                return new_y
            return (new_y, *output[1:])

        handles.append(site.register_forward_pre_hook(pre_hook, with_kwargs=True))
        handles.append(site.register_forward_hook(post_hook))
    return handles


def attach_prm_overlay_to_model(
    model: Any,
    config: Any = None,
    *,
    server_args: Any = None,
    stage1_layer: int | None = None,
    device: Any = None,
) -> Any:
    """Mount ``KimiK31PRMModelOverlay`` on a loaded Kimi-K3.1 SGLang model (idempotent).

    The overlay is stored outside the module tree (``model._yeto_prm_overlay``) so SGLang's
    weight loader, quantization passes and parameter iteration never see it. Forward hooks on
    the mounted layers' MLP add the soft-capped PRM delta to the MLP output; layer ``l-2``
    hooks cache ``h_{l-2}`` and trigger the Delta_L = 2 lookahead prefetch.
    """
    import torch

    from yeto.sglang_prm_v6.kimi_k31_prm_v6 import (
        KimiK31PRMModelOverlay,
        KimiK31PRMV6Config,
    )

    existing = model.__dict__.get(OVERLAY_ATTR)
    if existing is not None:
        return existing
    if config is None:
        args = server_args if server_args is not None else _global_server_args()
        overrides: dict[str, Any] = {}
        hidden = getattr(getattr(model, "config", None), "hidden_size", None)
        if isinstance(hidden, int):
            overrides["hidden_size"] = hidden
        if args is None:
            args = _server_args_from_env()
        config = KimiK31PRMV6Config.from_server_args(args, **overrides)
    if not isinstance(config, KimiK31PRMV6Config):
        raise TypeError(f"config must be KimiK31PRMV6Config, got {type(config).__name__}")
    if device is None:
        param = next(iter(model.parameters()), None) if hasattr(model, "parameters") else None
        device = param.device if param is not None else torch.device("cpu")
    # Building the overlay loads and verifies the router, the sealed dense state (Readers, Centerers,
    # gamma) and the archive seal; with PRM-V6 enabled any missing or mismatching artifact raises here.
    overlay = KimiK31PRMModelOverlay(config, device=device).to(device)
    overlay.eval()
    # The trained pre_attn goes over the base model now, and again after SGLang's load_weights.
    _apply_pre_attn_override(model, overlay)
    if stage1_layer is None:
        stage1_layer = int(os.environ.get(ENV_STAGE1_LAYER, DEFAULT_STAGE1_LAYER))
    handles = _install_layer_hooks(model, overlay, stage1_layer)
    model.__dict__[OVERLAY_ATTR] = overlay
    model.__dict__["_yeto_prm_hook_handles"] = handles
    _loaded_artifacts.clear()
    _loaded_artifacts.update(overlay.loaded_artifacts)
    if overlay.loaded_artifacts:
        logger.info("PRM-V6 trained artifacts loaded: %s", overlay.loaded_artifacts)
    return overlay


def _apply_pre_attn_override(model: Any, overlay: Any) -> int:
    """Write the overlay's trained pre_attn tensors over ``model``; returns how many were written.

    Raises when PRM-V6 must serve trained artifacts and there is nothing to write or a tensor does
    not fit the base model. The first PRM forward re-checks the written values.
    """
    applied = overlay.apply_pre_attn_override(model)
    overlay.__dict__["_yeto_pre_attn_verified"] = False
    return len(applied)


def _verify_pre_attn_once(model: Any, overlay: Any) -> None:
    if overlay.__dict__.get("_yeto_pre_attn_verified", False):
        return
    overlay.verify_pre_attn_override(model)
    overlay.__dict__["_yeto_pre_attn_verified"] = True


def detach_prm_overlay_from_model(model: Any) -> None:
    for handle in model.__dict__.pop("_yeto_prm_hook_handles", []):
        handle.remove()
    if model.__dict__.pop(OVERLAY_ATTR, None) is not None:
        _loaded_artifacts.clear()


def _server_args_from_env() -> Any:
    from types import SimpleNamespace

    from yeto.sglang_prm_v6.kimi_k31_prm_v6 import prm_v6_arg_defaults

    values: dict[str, Any] = {}
    for dest, default in prm_v6_arg_defaults().items():
        raw = os.environ.get(ENV_ARG_PREFIX + dest.upper())
        if raw is None:
            values[dest] = default
        elif isinstance(default, int) and not isinstance(default, bool):
            values[dest] = int(raw)
        else:
            values[dest] = raw
    values["enable_prm_v6"] = is_enabled()
    values["prm_radix_mode"] = get_cache_mode()
    return SimpleNamespace(**values)


def _find_forward_batch(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    fb = kwargs.get("forward_batch")
    if fb is not None:
        return fb
    for item in args:
        if hasattr(item, "forward_mode") or hasattr(item, "prm_stage1_bank_ids") or hasattr(item, "prm_system_prefix_len"):
            return item
    return None


def patch_model_class_for_prm_v6(model_cls: type, force_enable: bool | None = None) -> bool:
    """Patch a model class so instances mount the PRM-V6 overlay and run its forward hooks."""
    if model_cls.__dict__.get("_yeto_prm_v6_patched", False):
        return False
    original_init = _hook_target(model_cls, "__init__")
    original_forward = _hook_target(model_cls, "forward")
    if original_init is None or original_forward is None:
        return False

    def wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        enabled = is_runtime_enabled() if force_enable is None else force_enable
        if enabled:
            assert_cuda_graph_disabled()  # before the (slow) weight load
            assert_radix_cache_disabled()  # refuse unwrapped UnifiedRadixCache / external KV caches
        original_init(self, *args, **kwargs)
        if enabled:
            assert_runtime_hooks_complete(allow_deferred_tokenizer=True)
            attach_prm_overlay_to_model(self)

    def wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        overlay = self.__dict__.get(OVERLAY_ATTR)
        if overlay is None:
            return original_forward(self, *args, **kwargs)
        forward_batch = _find_forward_batch(args, kwargs)
        inputs = _FWD_INPUTS.get() or _forward_inputs_from_batch(forward_batch)
        if inputs is None:
            if is_runtime_enabled():
                raise RuntimeError(
                    f"PRM-V6 is enabled but {type(self).__name__}.forward received no PRM inputs "
                    "(ForwardBatch.prm_stage1_bank_ids / prm_system_prefix_len unset): the ForwardBatch producer "
                    f"hook ({TARGET_FORWARD_BATCH}) did not run. Refusing to serve the base model silently."
                )
            return original_forward(self, *args, **kwargs)
        _verify_pre_attn_once(self, overlay)  # the base weights must still hold the trained pre_attn
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        state = _ForwardState(overlay=overlay, inputs=inputs, input_ids=input_ids)
        if inputs.stage1_bank_ids is not None:
            state.bank_ids = inputs.stage1_bank_ids
            state.active_mask = inputs.active_mask
        token = _FWD_STATE.set(state)
        try:
            result = original_forward(self, *args, **kwargs)
        finally:
            _FWD_STATE.reset(token)
        if state.bank_ids is not None:
            overlay.__dict__["_yeto_last_routing"] = {
                "bank_ids": state.bank_ids,
                "active_mask": state.active_mask,
                "turn_states": state.turn_states,
                "system_prefix_len": inputs.system_prefix_len,
                "delta_layers": list(state.delta_layers),
            }
            if inputs.stage1_bank_ids is None:
                _lock_online_routed_banks(forward_batch, state.bank_ids)
        return result

    wrapped: list[tuple[Any, Any]] = [(wrapped_init, original_init), (wrapped_forward, original_forward)]
    # SGLang fills the base weights through ``load_weights`` after ``__init__`` (i.e. after the overlay
    # is mounted), which would silently undo the pre_attn override: write it again right after.
    original_load_weights = getattr(model_cls, "load_weights", None)
    if callable(original_load_weights):

        def wrapped_load_weights(self: Any, *args: Any, **kwargs: Any) -> Any:
            result = original_load_weights(self, *args, **kwargs)
            overlay = self.__dict__.get(OVERLAY_ATTR)
            if overlay is not None:
                _apply_pre_attn_override(self, overlay)
            return result

        wrapped.append((wrapped_load_weights, original_load_weights))
        _set_patched(model_cls, "load_weights", wrapped_load_weights)

    for fn, orig in wrapped:
        fn.__wrapped__ = orig  # type: ignore[attr-defined]
        fn.__name__ = orig.__name__
        fn.__qualname__ = getattr(orig, "__qualname__", orig.__name__)
    _set_patched(model_cls, "__init__", wrapped_init)
    _set_patched(model_cls, "forward", wrapped_forward)
    _set_patched(model_cls, "_yeto_prm_v6_patched", True)
    return True


def _target_architectures(architectures: Iterable[str] | None) -> tuple[str, ...]:
    if architectures is not None:
        return tuple(architectures)
    env = os.environ.get(ENV_ARCHITECTURES, "").strip()
    if env:
        return tuple(a.strip() for a in env.split(",") if a.strip())
    return DEFAULT_PRM_ARCHITECTURES


def patch_model_registry_for_prm_v6(registry_or_module: Any, architectures: Iterable[str] | None = None) -> int:
    """Patch Kimi-K3.x classes in an SGLang ``ModelRegistry`` (or its module) for PRM-V6.

    Already-registered classes are patched eagerly; ``resolve_model_cls`` is wrapped so classes
    registered later (or lazily) are patched when SGLang resolves them. Returns the number of
    classes patched now.
    """
    registry = getattr(registry_or_module, "ModelRegistry", registry_or_module)
    archs = _target_architectures(architectures)
    patched = 0
    models = getattr(registry, "models", {}) or {}
    for arch in archs:
        cls = models.get(arch)
        if isinstance(cls, type) and patch_model_class_for_prm_v6(cls):
            patched += 1

    if not registry.__dict__.get("_yeto_prm_v6_patched", False) and hasattr(registry, "resolve_model_cls"):
        original_resolve = registry.resolve_model_cls

        def resolve_model_cls(architectures_arg: Any, *args: Any, **kwargs: Any) -> Any:
            result = original_resolve(architectures_arg, *args, **kwargs)
            try:
                model_cls, arch = result
            except (TypeError, ValueError):
                return result
            if arch in archs and isinstance(model_cls, type):
                patch_model_class_for_prm_v6(model_cls)
            return result

        resolve_model_cls.__wrapped__ = original_resolve  # type: ignore[attr-defined]
        _set_patched(registry, "resolve_model_cls", resolve_model_cls)
        _set_patched(registry, "_yeto_prm_v6_patched", True)
    return patched


def prm_routing_from_per_token(
    stage1_bank_ids: Any,
    prm_active_mask: Any,
    system_prefix_len: int,
    turn_spans: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Serialize per-token ``prm_stage1_bank_ids`` / ``prm_active_mask`` via io_protocol.

    With ``turn_spans`` the banks of each span are taken at its first token; otherwise turns
    are the maximal runs of active tokens sharing the same 4-bank set.
    """
    import numpy as np

    from yeto.sglang_prm_v6.io_protocol import serialize_prm_routing

    banks = np.asarray(stage1_bank_ids.detach().cpu() if hasattr(stage1_bank_ids, "detach") else stage1_bank_ids)
    mask = np.asarray(prm_active_mask.detach().cpu() if hasattr(prm_active_mask, "detach") else prm_active_mask).astype(bool)
    seq_len = int(mask.shape[0])
    spans: list[list[int]] = []
    span_banks: list[list[int]] = []
    if turn_spans is not None:
        for start, end in turn_spans:
            start, end = int(start), int(min(int(end), seq_len))
            if end <= start:
                continue
            spans.append([start, end])
            span_banks.append([int(b) for b in banks[start]])
    else:
        i = 0
        while i < seq_len:
            if not mask[i]:
                i += 1
                continue
            j = i + 1
            while j < seq_len and mask[j] and np.array_equal(banks[j], banks[i]):
                j += 1
            spans.append([i, j])
            span_banks.append([int(b) for b in banks[i]])
            i = j
    return serialize_prm_routing(system_prefix_len, seq_len, spans, span_banks)


def attest_prm_routing(routing: dict[str, Any]) -> dict[str, Any]:
    """Stamp the SHA-256 of the router and the sealed dense state this process loaded onto a routing
    payload, so an OPD sampler can prove its rollouts came from the fitted artifacts. A server that
    loaded none (unit tests) stamps nothing."""
    for key in ROUTING_ATTESTATION_KEYS:
        value = _loaded_artifacts.get(key)
        if value:
            routing[key] = value
    return routing


def export_last_prm_routing(model_or_overlay: Any) -> dict[str, Any] | None:
    """Serialize the routing of the overlay's last forward into the ``prm_routing`` dict."""
    overlay = getattr(model_or_overlay, "__dict__", {}).get(OVERLAY_ATTR, model_or_overlay)
    last = getattr(overlay, "__dict__", {}).get("_yeto_last_routing")
    if not last:
        return None
    spans = None
    if last.get("turn_states"):
        spans = [(s.turn_start, s.turn_end) for s in sorted(last["turn_states"], key=lambda st: st.turn_start)]
    sys_len = last.get("system_prefix_len")
    if sys_len is None:
        mask = last["active_mask"]
        active = [i for i, m in enumerate(mask.tolist()) if m] if mask is not None else []
        sys_len = active[0] if active else 0
    mask = last["active_mask"]
    if mask is None:
        import torch

        mask = torch.ones(last["bank_ids"].shape[0], dtype=torch.bool)
    return prm_routing_from_per_token(last["bank_ids"], mask, int(sys_len), spans)


def inject_prm_routing_meta_info(meta_info: dict[str, Any], request_params: Any, prm_routing: dict[str, Any] | None) -> dict[str, Any]:
    """Set ``meta_info["prm_routing"]`` when the request asked for it (``return_prm_routing``)."""
    from yeto.sglang_prm_v6.io_protocol import KEY_PRM_ROUTING, is_prm_routing_requested

    requested = is_prm_routing_requested(request_params if isinstance(request_params, dict) else None)
    if not requested and isinstance(request_params, dict):
        sp = request_params.get("sampling_params") or {}
        custom = (sp.get("custom_params") or {}) if isinstance(sp, dict) else {}
        requested = is_prm_routing_requested(custom.get(CUSTOM_PARAMS_KEY))
    if requested and prm_routing is not None:
        meta_info[KEY_PRM_ROUTING] = prm_routing
    return meta_info


# ----------------------------------------------------------------------------
# 4. HTTP response channel: Req.customized_info -> meta_info["prm_routing"]
# ----------------------------------------------------------------------------
def set_request_prm_routing(req: Any, prm_routing: Mapping[str, Any]) -> None:
    """Record the serialized routing of a request (forward-side producer hook)."""
    setattr(req, REQ_ROUTING_ATTR, dict(prm_routing))


def prm_routing_for_request(req: Any) -> dict[str, Any] | None:
    """Serialized ``prm_routing`` for a finished request that asked for it, else ``None``.

    Source order: an explicit ``req._yeto_prm_routing`` (set by the forward path), else the
    request context when every turn has known banks (forced OPD banks or the banks the
    RadixCache transform locked). The last turn ending at the prompt end is extended over
    the generated tokens: an OPD turn continues into its own sampled answer.
    """
    ctx = request_context_from_req(req)
    if ctx is None or not ctx.return_prm_routing:
        return None
    explicit = getattr(req, REQ_ROUTING_ATTR, None)
    if isinstance(explicit, Mapping):
        return dict(explicit)
    from yeto.sglang_prm_v6.io_protocol import (
        PRMRoutingProtocolError,
        serialize_prm_routing,
    )

    prompt_len = len(getattr(req, "origin_input_ids", None) or [])
    seq_len = prompt_len + len(getattr(req, "output_ids", None) or [])
    spans = [list(span) for span in ctx.turn_spans]
    banks: list[Any] = []
    for idx in range(len(spans)):
        b = ctx.locked_banks.get(idx)
        if b is None and idx < len(ctx.stage1_banks):
            b = ctx.stage1_banks[idx]
        if b is None:
            return None
        banks.append(list(b))
    if spans and spans[-1][1] == prompt_len:
        spans[-1][1] = seq_len
    try:
        return serialize_prm_routing(ctx.system_prefix_len, seq_len, spans, banks)
    except PRMRoutingProtocolError as exc:
        logger.warning("Dropping PRM-V6 routing of request %s: %s", getattr(req, "rid", "?"), exc)
        return None


def _is_finished(req: Any) -> bool:
    finished = getattr(req, "finished", None)
    try:
        return bool(finished()) if callable(finished) else bool(finished)
    except Exception:  # noqa: BLE001 - a probe must never break output streaming
        return False


def _stage_prm_routing(reqs: Sequence[Any]) -> None:
    """Put each finished request's routing into ``customized_info`` before SGLang ships it.

    SGLang appends ``customized_info[k][send_token_offset:len(output_ids)]`` per sent request
    and the tokenizer reads ``customized_info[k][i]`` by batch index, so once any request of
    the batch carries the key every request gets an entry (``None`` padding) to keep the
    per-index alignment. The payload sits on the last output position, inside the slice.
    """
    if not is_runtime_enabled():
        return
    payloads: list[tuple[Any, dict[str, Any]]] = []
    for req in reqs:
        if req is None or not _is_finished(req):
            continue
        routing = prm_routing_for_request(req)
        if routing is not None:
            payloads.append((req, attest_prm_routing(routing)))
    if not payloads:
        return
    staged = {id(req) for req, _ in payloads}
    for req, routing in payloads:
        n = max(1, len(getattr(req, "output_ids", None) or []))
        info = req.customized_info if isinstance(getattr(req, "customized_info", None), dict) else {}
        info[PRM_ROUTING_INFO_KEY] = [None] * (n - 1) + [routing]
        req.customized_info = info
    for req in reqs:
        if req is None or id(req) in staged:
            continue
        info = getattr(req, "customized_info", None)
        if isinstance(info, dict) and PRM_ROUTING_INFO_KEY in info:
            continue
        n = max(1, len(getattr(req, "output_ids", None) or []))
        info = info if isinstance(info, dict) else {}
        info[PRM_ROUTING_INFO_KEY] = [None] * n
        try:
            req.customized_info = info
        except AttributeError:
            pass


def _unwrap_prm_routing_entries(recv_obj: Any) -> None:
    info = getattr(recv_obj, "customized_info", None)
    if not isinstance(info, dict) or PRM_ROUTING_INFO_KEY not in info:
        return
    unwrapped = []
    for entry in info[PRM_ROUTING_INFO_KEY]:
        if isinstance(entry, (list, tuple)):
            entry = next((e for e in reversed(entry) if isinstance(e, Mapping)), None)
        unwrapped.append(entry if isinstance(entry, Mapping) else None)
    info[PRM_ROUTING_INFO_KEY] = unwrapped


def patch_response_meta_info_for_prm_v6(scheduler_output_cls: Any = None, tokenizer_manager_cls: Any = None) -> bool:
    """Wire ``meta_info["prm_routing"]`` through stock SGLang's ``customized_info`` channel.

    * scheduler side (``SchedulerOutputStreamer.stream_output`` in
      ``sglang.srt.managers.scheduler_components.output_streamer``, with legacy fallback for
      an explicitly passed ``SchedulerOutputProcessorMixin.stream_output_generation``): stage
      the routing of finished requests that asked for it
      (``custom_params["prm_v6"]["return_prm_routing"]``);
    * tokenizer side (``TokenizerManager._handle_batch_output``): turn the per-token carrier
      list back into the routing dict so ``meta_info["prm_routing"]`` is exactly the
      io_protocol payload.

    Accepts the classes or their modules; idempotent; returns True if anything was patched.
    """
    changed = False
    if scheduler_output_cls is not None:
        sched: type | None = None
        method_name = "stream_output"
        if isinstance(scheduler_output_cls, type):
            sched = scheduler_output_cls
            if not sched.__dict__.get("_yeto_prm_v6_patched", False):
                if callable(getattr(sched, "stream_output", None)):
                    method_name = "stream_output"
                elif callable(getattr(sched, "stream_output_generation", None)):
                    method_name = "stream_output_generation"
                elif sched.__name__ == "SchedulerOutputProcessorMixin":
                    method_name = "stream_output_generation"
        else:
            streamer_cls = getattr(scheduler_output_cls, "SchedulerOutputStreamer", None)
            if isinstance(streamer_cls, type):
                sched = streamer_cls
                method_name = "stream_output"
            else:
                legacy_cls = getattr(scheduler_output_cls, "SchedulerOutputProcessorMixin", None)
                if isinstance(legacy_cls, type):
                    sched = legacy_cls
                    method_name = "stream_output_generation"
                else:
                    mod_name = getattr(scheduler_output_cls, "__name__", type(scheduler_output_cls).__name__)
                    _record_missing_hook(f"{mod_name}.SchedulerOutputStreamer", "missing")

        original_stream = None
        if sched is not None and not sched.__dict__.get("_yeto_prm_v6_patched", False):
            original_stream = _hook_target(sched, method_name)
        if sched is not None and original_stream is not None:

            def wrapped_stream(self: Any, *args: Any, **kwargs: Any) -> Any:
                reqs = args[0] if args else kwargs.get("reqs")
                try:
                    _stage_prm_routing(list(reqs or []))
                except Exception:
                    logger.exception("PRM-V6 routing staging failed; continuing without prm_routing")
                return original_stream(self, *args, **kwargs)

            wrapped_stream.__wrapped__ = original_stream  # type: ignore[attr-defined]
            wrapped_stream.__name__ = original_stream.__name__
            _set_patched(sched, method_name, wrapped_stream)
            _set_patched(sched, "_yeto_prm_v6_patched", True)
            changed = True

    if tokenizer_manager_cls is not None:
        if isinstance(tokenizer_manager_cls, type):
            tok: type | None = tokenizer_manager_cls
        else:
            cand = getattr(tokenizer_manager_cls, "TokenizerManager", None)
            if isinstance(cand, type):
                tok = cand
            else:
                mod_name = getattr(tokenizer_manager_cls, "__name__", type(tokenizer_manager_cls).__name__)
                _record_missing_hook(f"{mod_name}.TokenizerManager", "missing")
                tok = None
        original_handle = None
        if tok is not None and not tok.__dict__.get("_yeto_prm_v6_patched", False):
            original_handle = _hook_target(tok, "_handle_batch_output")
        if tok is not None and original_handle is not None:

            def _handle_batch_output(self: Any, recv_obj: Any, *args: Any, **kwargs: Any) -> Any:
                _unwrap_prm_routing_entries(recv_obj)
                return original_handle(self, recv_obj, *args, **kwargs)

            _handle_batch_output.__wrapped__ = original_handle  # type: ignore[attr-defined]
            _handle_batch_output.__name__ = original_handle.__name__
            _set_patched(tok, "_handle_batch_output", _handle_batch_output)
            _set_patched(tok, "_yeto_prm_v6_patched", True)
            changed = True
    return changed


# ----------------------------------------------------------------------------
# 5. ForwardBatch producer: per-token PRM inputs from the request contexts
# ----------------------------------------------------------------------------
FWD_REQS_ATTR = "_yeto_prm_reqs"
FWD_WINDOW_ATTR = "_yeto_prm_windows"


def _mode_is(forward_mode: Any, name: str) -> bool:
    probe = getattr(forward_mode, name, None)
    if callable(probe):
        try:
            return bool(probe())
        except Exception:  # noqa: BLE001
            return False
    return str(forward_mode).lower().endswith(name[3:])


_Turn = tuple[int, int, "tuple[int, int, int, int] | None", bool]


def _request_turns(req: Any, ctx: PRMRequestCacheContext) -> list[_Turn]:
    """``(start, end, banks or None, extends)`` of each PRM turn. ``extends``: the last turn ends
    at the prompt end and continues over the generated tokens (an OPD turn covers its answer)."""
    explicit = getattr(req, REQ_ROUTING_ATTR, None)
    if isinstance(explicit, Mapping) and explicit.get("turn_spans") is not None:
        spans = [(int(s), int(e)) for s, e in explicit["turn_spans"]]
        banks = [tuple(sorted(int(b) for b in bs)) for bs in explicit.get("stage1_banks") or []]
        return [(s, e, banks[i] if i < len(banks) else None, False)  # type: ignore[misc]
                for i, (s, e) in enumerate(spans)]
    prompt_len = len(getattr(req, "origin_input_ids", None) or [])
    out: list[_Turn] = []
    for idx, (start, end) in enumerate(ctx.turn_spans):
        banks = ctx.locked_banks.get(idx)
        if banks is None and idx < len(ctx.stage1_banks):
            banks = ctx.stage1_banks[idx]
        extends = idx == len(ctx.turn_spans) - 1 and end == prompt_len
        out.append((start, end, banks, extends))
    return out


def _turn_covers(turn: _Turn, pos: int) -> bool:
    start, end, _, extends = turn
    return start <= pos and (pos < end or extends)


def _turn_touches(turn: _Turn, w_start: int, w_end: int) -> bool:
    start, end, _, extends = turn
    return start < w_end and (end > w_start or extends)


def _forward_windows(batch: Any, n_reqs: int) -> list[tuple[int, int]]:
    """``[start, end)`` absolute positions every request contributes to this forward."""
    mode = getattr(batch, "forward_mode", None)
    seq_lens = getattr(batch, "seq_lens_cpu", None)
    if seq_lens is None:
        seq_lens = getattr(batch, "seq_lens", None)
    seq = [int(x) for x in (seq_lens.tolist() if hasattr(seq_lens, "tolist") else list(seq_lens or []))]
    if _mode_is(mode, "is_decode") or _mode_is(mode, "is_idle"):
        if len(seq) != n_reqs:
            raise RuntimeError(f"PRM-V6 producer: {len(seq)} seq_lens for {n_reqs} decode requests")
        return [(n - 1, n) for n in seq]
    prefix = list(getattr(batch, "extend_prefix_lens", None) or [])
    extend = list(getattr(batch, "extend_seq_lens", None) or [])
    if len(prefix) != n_reqs or len(extend) != n_reqs:
        raise RuntimeError(
            f"PRM-V6 producer: forward mode {mode!r} has {len(prefix)} prefix / {len(extend)} extend lengths "
            f"for {n_reqs} requests (unsupported batch layout, e.g. speculative decoding)"
        )
    return [(int(p), int(p) + int(e)) for p, e in zip(prefix, extend)]


def build_forward_batch_prm_inputs(reqs: Sequence[Any], windows: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """PRM inputs of one forward from its requests (pure; plain Python lists).

    Returns ``{"prm_stage1_bank_ids": [[b0..b3]] * T, "prm_active_mask": [bool] * T,
    "prm_system_prefix_len": int | None, "prm_turn_boundaries": None}`` when every PRM-active
    token's banks are known (requests without a PRM context are all-inactive), or the online
    Stage-1 inputs ``{"prm_stage1_bank_ids": None, "prm_active_mask": None,
    "prm_system_prefix_len": s, "prm_turn_boundaries": [(start, prompt_end, end)]}`` (positions
    relative to the window) for a single request whose unknown-bank turns lie whole inside
    its window. Anything else raises ``RuntimeError`` (fail closed).
    """
    if len(reqs) != len(windows):
        raise RuntimeError(f"PRM-V6 producer: {len(reqs)} requests but {len(windows)} token windows")
    banks_out: list[list[int]] = []
    mask_out: list[bool] = []
    unknown: list[tuple[int, Any, PRMRequestCacheContext, list[tuple[int, int]]]] = []
    sys_lens: list[int] = []
    for idx, (req, (w_start, w_end)) in enumerate(zip(reqs, windows)):
        ctx = request_context_from_req(req)
        if ctx is None:
            banks_out.extend([[0, 0, 0, 0]] * (w_end - w_start))
            mask_out.extend([False] * (w_end - w_start))
            continue
        sys_lens.append(ctx.system_prefix_len)
        turns = _request_turns(req, ctx)
        missing_turns = [t for t in turns if t[2] is None and _turn_touches(t, w_start, w_end)]
        if missing_turns:
            unknown.append((idx, req, ctx, missing_turns))
        for pos in range(w_start, w_end):
            hit = next((t for t in turns if _turn_covers(t, pos)), None)
            if hit is None or hit[2] is None:
                banks_out.append([0, 0, 0, 0])
                mask_out.append(False)
            else:
                banks_out.append(list(hit[2]))
                mask_out.append(True)
    if not unknown:
        return {
            "prm_stage1_bank_ids": banks_out,
            "prm_active_mask": mask_out,
            "prm_system_prefix_len": sys_lens[0] if len(reqs) == 1 and sys_lens else None,
            "prm_turn_boundaries": None,
        }
    idx, req, ctx, missing_turns = unknown[0]
    w_start, w_end = windows[idx]
    rid = getattr(req, "rid", "?")
    missing_spans = [(t[0], t[1]) for t in missing_turns]
    if len(reqs) != 1:
        raise RuntimeError(
            f"PRM-V6: request {rid} has turns {missing_spans} without Stage-1 banks in a {len(reqs)}-request batch; "
            "online Stage-1 routing needs the request alone in its prefill. Send stage1_banks in "
            "custom_params['prm_v6'] or run the PRM sampler with one prefill per batch."
        )
    inside = [t for t in _request_turns(req, ctx) if _turn_touches(t, w_start, w_end)]
    if any(t[2] is not None for t in inside) or any(s < w_start or e > w_end for s, e in missing_spans):
        raise RuntimeError(
            f"PRM-V6: request {rid} needs online Stage-1 routing for turns {missing_spans}, but forward window "
            f"[{w_start}, {w_end}) does not hold them whole (chunked prefill / prefix-cache hit inside a turn / "
            "decode of a never-routed turn / mixed known turns). Send stage1_banks or disable chunked prefill "
            "for the PRM sampler."
        )
    boundaries = [(s - w_start, e - w_start, e - w_start) for s, e, _, _ in inside]
    return {
        "prm_stage1_bank_ids": None,
        "prm_active_mask": None,
        "prm_system_prefix_len": max(0, ctx.system_prefix_len - w_start),
        "prm_turn_boundaries": boundaries,
    }


def stage_forward_batch_prm_inputs(forward_batch: Any, model_worker_batch: Any, device: Any = None) -> bool:
    """Write the PRM inputs of ``model_worker_batch.reqs`` onto ``forward_batch`` (no-op unless enabled)."""
    if not is_runtime_enabled():
        return False
    reqs = list(getattr(model_worker_batch, "reqs", None) or [])
    if not reqs:
        ids = getattr(forward_batch, "input_ids", None)
        n_tokens = int(ids.shape[0]) if hasattr(ids, "shape") and len(ids.shape) else len(ids or [])
        values: dict[str, Any] = {
            "prm_stage1_bank_ids": [[0, 0, 0, 0]] * n_tokens,
            "prm_active_mask": [False] * n_tokens,
            "prm_system_prefix_len": None,
            "prm_turn_boundaries": None,
        }
        windows: list[tuple[int, int]] = []
    else:
        windows = _forward_windows(model_worker_batch, len(reqs))
        values = build_forward_batch_prm_inputs(reqs, windows)
    import torch

    if device is None:
        ids = getattr(forward_batch, "input_ids", None)
        device = ids.device if isinstance(ids, torch.Tensor) else torch.device("cpu")
    if values["prm_stage1_bank_ids"] is not None:
        values["prm_stage1_bank_ids"] = torch.tensor(
            values["prm_stage1_bank_ids"], dtype=torch.long, device=device
        ).reshape(-1, 4)
        values["prm_active_mask"] = torch.tensor(values["prm_active_mask"], dtype=torch.bool, device=device)
    values[FWD_REQS_ATTR] = reqs
    values[FWD_WINDOW_ATTR] = windows
    for key, value in values.items():
        try:
            setattr(forward_batch, key, value)
        except (AttributeError, TypeError):
            object.__setattr__(forward_batch, key, value)
    return True


def _lock_online_routed_banks(forward_batch: Any, bank_ids: Any) -> None:
    """After an online-routed forward, lock each routed turn's banks into the request context
    so its decode steps (and the returned prm_routing) use exactly those banks."""
    reqs = getattr(forward_batch, FWD_REQS_ATTR, None) or []
    windows = getattr(forward_batch, FWD_WINDOW_ATTR, None) or []
    if len(reqs) != 1 or len(windows) != 1:
        return
    req, (w_start, w_end) = reqs[0], windows[0]
    ctx = request_context_from_req(req)
    if ctx is None:
        return
    rows = bank_ids.reshape(-1, bank_ids.shape[-1]).tolist() if hasattr(bank_ids, "reshape") else list(bank_ids)
    for idx, (start, end) in enumerate(ctx.turn_spans):
        if idx in ctx.locked_banks or not (w_start <= start < w_end):
            continue
        row = rows[start - w_start]
        if len(row) == 4:
            ctx.locked_banks[idx] = tuple(sorted(int(b) for b in row))  # type: ignore[assignment]


def patch_forward_batch_for_prm_v6(module_or_cls: Any) -> bool:
    """Wrap ``ForwardBatch.init_new(batch, model_runner)`` with the PRM input producer (idempotent)."""
    if isinstance(module_or_cls, type):
        fb_cls = module_or_cls
    else:
        fb_cls = getattr(module_or_cls, "ForwardBatch", None)
        if not isinstance(fb_cls, type):
            _record_missing_hook(f"{getattr(module_or_cls, '__name__', type(module_or_cls).__name__)}.ForwardBatch", "missing")
            return False
    if fb_cls.__dict__.get("_yeto_prm_v6_patched", False):
        return False
    if _hook_target(fb_cls, "init_new") is None:
        return False
    raw = fb_cls.__dict__.get("init_new")
    orig = raw.__func__ if isinstance(raw, classmethod) else getattr(fb_cls.init_new, "__func__", None)
    if orig is None:
        _missing_hooks[f"{fb_cls.__name__}.init_new"] = "not a classmethod"
        logger.warning("PRM-V6: %s.init_new is not a classmethod; producer hook not installed", fb_cls.__name__)
        return False

    def init_new(cls: Any, batch: Any, model_runner: Any, *args: Any, **kwargs: Any) -> Any:
        ret = orig(cls, batch, model_runner, *args, **kwargs)
        stage_forward_batch_prm_inputs(ret, batch, device=getattr(model_runner, "device", None))
        return ret

    init_new.__wrapped__ = orig  # type: ignore[attr-defined]
    init_new.__name__ = "init_new"
    _set_patched(fb_cls, "init_new", classmethod(init_new))
    _set_patched(fb_cls, "_yeto_prm_v6_patched", True)
    return True


# ----------------------------------------------------------------------------
# Import-time wiring
# ----------------------------------------------------------------------------
def _patch_model_registry_module(module: ModuleType) -> bool:
    registry = getattr(module, "ModelRegistry", None)
    if registry is None:
        _record_missing_hook(f"{getattr(module, '__name__', type(module).__name__)}.ModelRegistry", "missing")
        return False
    if not hasattr(registry, "resolve_model_cls"):
        _record_missing_hook(f"{getattr(registry, '__name__', type(registry).__name__)}.resolve_model_cls", "missing")
        return False
    already = registry.__dict__.get("_yeto_prm_v6_patched", False)
    patched = patch_model_registry_for_prm_v6(module)
    return bool(patched) or not already


_PATCHERS: dict[str, Callable[[ModuleType], Any]] = {
    TARGET_SERVER_ARGS: patch_server_args_module,
    TARGET_RADIX_CACHE: patch_radix_cache_module,
    TARGET_MODEL_REGISTRY: _patch_model_registry_module,
    TARGET_SCHEDULER_OUTPUT: lambda module: patch_response_meta_info_for_prm_v6(scheduler_output_cls=module),
    TARGET_TOKENIZER_MANAGER: lambda module: patch_response_meta_info_for_prm_v6(tokenizer_manager_cls=module),
    TARGET_FORWARD_BATCH: lambda module: patch_forward_batch_for_prm_v6(module),
}
_pending_lazy: dict[str, Callable[[ModuleType], Any]] = {}


class _PRMModuleLoader(importlib.abc.Loader):
    def __init__(self, wrapped: Any, patcher: Callable[[ModuleType], Any] | None = None) -> None:
        self.wrapped = wrapped
        self.patcher = patcher

    def create_module(self, spec: Any) -> Any:
        return self.wrapped.create_module(spec)

    def exec_module(self, module: ModuleType) -> None:
        self.wrapped.exec_module(module)
        if self.patcher is not None:
            with _runtime_lock:
                _pending_lazy.pop(module.__name__, None)
                if not _pending_lazy:
                    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _PRMRuntimeFinder)]
                _apply_patcher(module.__name__, module, self.patcher)
        elif module.__name__ == TARGET_RADIX_CACHE:
            patch_radix_cache_module(module)


class _PRMModuleFinder(importlib.abc.MetaPathFinder):
    """Legacy single-target finder used by ``install()`` (RadixCache only)."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != TARGET_RADIX_CACHE:
            return None
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PRMModuleLoader(spec.loader)
        return spec


class _PRMRuntimeFinder(importlib.abc.MetaPathFinder):
    """Patches each pending target module right after it executes, then forgets it."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        patcher = _pending_lazy.get(fullname)
        if patcher is None:
            return None
        spec = None
        for finder in list(sys.meta_path):
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PRMModuleLoader(spec.loader, patcher)
        return spec


def _arm_lazy_patch(name: str, patcher: Callable[[ModuleType], Any]) -> None:
    _pending_lazy[name] = patcher
    if not any(isinstance(f, _PRMRuntimeFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PRMRuntimeFinder())


def install_runtime_hooks(
    target_modules: None | Iterable[str] | Mapping[str, Any] = None,
) -> dict[str, str]:
    """Idempotently install the PRM-V6 SGLang runtime hooks.

    ``target_modules``: ``None`` for all of ``DEFAULT_TARGET_MODULES``; an iterable of those
    names to restrict the set; or a mapping ``{name: module_object}`` to patch the given
    module objects directly (tests, embedded engines). Returns ``{name: status}`` where
    status is ``patched``, ``already-patched`` or ``armed`` (patch on first import).
    """
    if target_modules is None:
        items: list[tuple[str, Any]] = [(name, None) for name in DEFAULT_TARGET_MODULES]
    elif isinstance(target_modules, Mapping):
        items = list(target_modules.items())
    else:
        items = [(name, None) for name in target_modules]

    status: dict[str, str] = {}
    with _runtime_lock:
        for name, module in items:
            patcher = _PATCHERS.get(name)
            if patcher is None:
                raise ValueError(f"Unknown PRM-V6 runtime hook target '{name}'. Choose from {sorted(_PATCHERS)}")
            _installed_targets.add(name)
            if module is None:
                module = sys.modules.get(name)
            if module is None:
                _arm_lazy_patch(name, patcher)
                status[name] = "armed"
                continue
            status[name] = _apply_patcher(name, module, patcher)
    return status


def uninstall_runtime_hooks() -> None:
    """Restore every attribute patched by the runtime hooks and disarm lazy import hooks."""
    with _runtime_lock:
        while _restore_log:
            owner, attr, previous = _restore_log.pop()
            if previous is _MISSING:
                try:
                    delattr(owner, attr)
                except AttributeError:
                    pass
            else:
                setattr(owner, attr, previous)
        _pending_lazy.clear()
        sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _PRMRuntimeFinder)]
        _installed_targets.clear()
        _runtime_patched_modules.clear()
        _missing_hooks.clear()
        _loaded_artifacts.clear()


# ----------------------------------------------------------------------------
# Legacy narrow hook (RadixCache only)
# ----------------------------------------------------------------------------
def install() -> bool:
    """Install PRM-V6 runtime hooks if enabled; return True if installed, False otherwise."""
    global _installed
    if not is_enabled():
        return False
    if _installed:
        return True

    if TARGET_RADIX_CACHE in sys.modules:
        patch_radix_cache_module(sys.modules[TARGET_RADIX_CACHE])
    else:
        if not any(isinstance(f, _PRMModuleFinder) for f in sys.meta_path):
            sys.meta_path.insert(0, _PRMModuleFinder())

    _installed = True
    return True


def uninstall() -> None:
    """Uninstall PRM-V6 runtime hooks (for testing)."""
    global _installed
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _PRMModuleFinder)]
    _installed = False


def sitecustomize() -> None:
    """Standard sitecustomize entry point."""
    install()
