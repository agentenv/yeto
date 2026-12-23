"""Fail-closed runtime capability and real-symbol contract probing for Miles & SGLang.

Used by ``verify_miles_runtime(..., mode="upstream_probed")`` and the standalone
CI / onboarding gate ``scripts/check_image_symbols.py`` to verify that an
upstream or overlay container image actually exposes the Miles CLI flags,
weight-transfer modes, plugin hooks, and SGLang internal symbols required by a
run before any GPU resources are allocated.

Design invariants:
- Import-light: importing this module never imports ``torch``, ``miles``, or
  ``sglang``; modules are imported lazily only when probed.
- Fail-closed: missing modules, missing attributes, missing CLI flags/choices,
  incompatible call signatures, or import errors raise
  :class:`CapabilityContractError` (never ``hasattr`` silent skip).
- Anti-mock / anti-stub: ``unittest.mock`` objects, ``types.SimpleNamespace``
  fakes, and in-memory ``types.ModuleType`` stubs without a real backing file
  on disk are rejected with status ``"mock_rejected"``.
"""

from __future__ import annotations

import argparse
import enum
import importlib
import inspect
import json
import shlex
import sys
import types
import zipimport
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

CheckKind = Literal["symbol", "cli_flag"]
CheckStatus = Literal[
    "ok",
    "missing",
    "import_error",
    "signature_mismatch",
    "mock_rejected",
    "unknown_capability",
]
SymbolKind = Literal["any", "callable", "class", "module"]

_REAL_MODULE_SUFFIXES = frozenset({".py", ".pyc", ".pyo", ".so", ".pyd", ".dylib"})
_MOCK_MODULE_PREFIXES = ("unittest.mock", "mock")


class CapabilityContractError(RuntimeError):
    """Raised when a required Miles/SGLang capability contract fails closed."""

    def __init__(
        self,
        message: str,
        *,
        image_id: str = "<active-env>",
        profile: str | None = None,
        missing_items: tuple[str, ...] = (),
        expected_paths: tuple[str, ...] = (),
        failures: tuple[CheckResult, ...] = (),
    ) -> None:
        super().__init__(message)
        self.image_id = image_id
        self.profile = profile
        self.missing_items = tuple(missing_items)
        self.expected_paths = tuple(expected_paths)
        self.failures = tuple(failures)


@dataclass(frozen=True)
class SymbolCheck:
    """Declarative check for a real dotted Python symbol ``module.path:Attr.sub``."""

    symbol: str
    kind: SymbolKind = "any"
    required_params: tuple[str, ...] = ()
    description: str = ""

    def split_target(self) -> tuple[str, tuple[str, ...]]:
        if ":" in self.symbol:
            module_name, attr_path = self.symbol.split(":", 1)
            attrs = tuple(part for part in attr_path.split(".") if part)
            if not module_name or not attrs:
                raise ValueError(f"invalid symbol target: {self.symbol!r}")
            return module_name, attrs
        if not self.symbol:
            raise ValueError("symbol target must not be empty")
        return self.symbol, ()


@dataclass(frozen=True)
class CliFlagCheck:
    """Declarative check for a Miles (or SGLang) CLI option and optional choice value."""

    flag: str
    choice: str | None = None
    parser_source: Literal["miles", "sglang"] = "miles"
    description: str = ""

    @property
    def target_label(self) -> str:
        if self.choice is not None:
            return f"{self.flag}={self.choice}"
        return self.flag


@dataclass(frozen=True)
class CapabilityContract:
    """Declarative bundle of symbol and CLI checks defining one runtime capability."""

    name: str
    description: str
    symbols: tuple[SymbolCheck, ...] = ()
    cli_flags: tuple[CliFlagCheck, ...] = ()


@dataclass(frozen=True)
class CapabilityProfile:
    """Named set of required and optional capabilities for an image family."""

    name: str
    description: str
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one individual symbol or CLI flag check."""

    capability: str
    kind: CheckKind
    target: str
    ok: bool
    status: CheckStatus
    resolved_file: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "kind": self.kind,
            "target": self.target,
            "ok": self.ok,
            "status": self.status,
            "resolved_file": self.resolved_file,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CapabilityProbeResult:
    """Aggregated outcome for one named capability."""

    capability: str
    required: bool
    ok: bool
    checks: tuple[CheckResult, ...]

    @property
    def has_mock_violation(self) -> bool:
        return any(check.status == "mock_rejected" for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "required": self.required,
            "ok": self.ok,
            "has_mock_violation": self.has_mock_violation,
            "checks": [check.to_dict() for check in self.checks],
        }


@dataclass(frozen=True)
class ProbeReport:
    """Complete capability probe report for a profile or capability list."""

    ok: bool
    image_id: str
    profile: str | None
    capabilities: tuple[CapabilityProbeResult, ...]
    missing_required: tuple[str, ...]
    mock_violations: tuple[str, ...]
    manifest: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "image_id": self.image_id,
            "profile": self.profile,
            "missing_required": list(self.missing_required),
            "mock_violations": list(self.mock_violations),
            "manifest": self.manifest,
            "capabilities": [cap.to_dict() for cap in self.capabilities],
        }

    def raise_for_failures(self) -> None:
        if self.ok:
            return
        failures: list[CheckResult] = []
        missing_items: list[str] = []
        expected_paths: list[str] = []
        lines: list[str] = []
        header = f"Miles/SGLang capability contract failed for image {self.image_id!r}"
        if self.profile:
            header += f" (profile={self.profile!r})"
        lines.append(header + ":")
        for cap in self.capabilities:
            for check in cap.checks:
                if check.ok:
                    continue
                if not cap.required and check.status != "mock_rejected":
                    continue
                failures.append(check)
                missing_items.append(check.target)
                expected_paths.append(check.target)
                lines.append(
                    f"  - [{check.status}] capability={cap.capability!r} "
                    f"expected={check.target!r}: {check.detail}"
                )
        raise CapabilityContractError(
            "\n".join(lines),
            image_id=self.image_id,
            profile=self.profile,
            missing_items=tuple(missing_items),
            expected_paths=tuple(expected_paths),
            failures=tuple(failures),
        )


# ---------------------------------------------------------------------------
# Declarative capability contracts and named profiles
# ---------------------------------------------------------------------------

CAPABILITY_CONTRACTS: Mapping[str, CapabilityContract] = {
    "miles_load_function": CapabilityContract(
        name="miles_load_function",
        description="Upstream Miles dynamic plugin loader (miles.utils.misc:load_function).",
        symbols=(
            SymbolCheck(
                symbol="miles.utils.misc:load_function",
                kind="callable",
                description="Miles dotted-path plugin loader",
            ),
        ),
    ),
    "weight_hooks": CapabilityContract(
        name="weight_hooks",
        description=(
            "Upstream Miles weight-update hooks (--custom-update-weight-post-write-path, "
            "--sglang-custom-pull-weights-pre-read-hook) and plugin loader."
        ),
        symbols=(
            SymbolCheck(
                symbol="miles.utils.misc:load_function",
                kind="callable",
                description="Miles plugin loader backing hook resolution",
            ),
        ),
        cli_flags=(
            CliFlagCheck(
                flag="--custom-update-weight-post-write-path",
                parser_source="miles",
                description="Trainer-side post-write hook for weight/delta publish",
            ),
            CliFlagCheck(
                flag="--sglang-custom-pull-weights-pre-read-hook",
                parser_source="miles",
                description="SGLang rollout-side pre-read hook before pull_weights",
            ),
        ),
    ),
    "post_write_weight_hook": CapabilityContract(
        name="post_write_weight_hook",
        description="Trainer-side --custom-update-weight-post-write-path hook flag.",
        symbols=(
            SymbolCheck(
                symbol="miles.utils.misc:load_function",
                kind="callable",
                description="Miles plugin loader backing post-write hook resolution",
            ),
        ),
        cli_flags=(
            CliFlagCheck(
                flag="--custom-update-weight-post-write-path",
                parser_source="miles",
                description="Trainer-side post-write hook for weight/delta publish",
            ),
        ),
    ),
    "pre_read_weight_hook": CapabilityContract(
        name="pre_read_weight_hook",
        description="SGLang rollout-side --sglang-custom-pull-weights-pre-read-hook flag.",
        cli_flags=(
            CliFlagCheck(
                flag="--sglang-custom-pull-weights-pre-read-hook",
                parser_source="miles",
                description="SGLang rollout-side pre-read hook before pull_weights",
            ),
        ),
    ),
    "gpu_delta": CapabilityContract(
        name="gpu_delta",
        description="Upstream Miles gpu-delta weight transfer mode (--update-weight-transfer-mode gpu-delta).",
        cli_flags=(
            CliFlagCheck(
                flag="--update-weight-transfer-mode",
                choice="gpu-delta",
                parser_source="miles",
                description="Miles GPU-side XOR/gap-zstd delta weight transfer mode",
            ),
        ),
    ),
    "disk_delta": CapabilityContract(
        name="disk_delta",
        description="Upstream Miles disk-delta weight transfer mode (--update-weight-transfer-mode disk-delta).",
        cli_flags=(
            CliFlagCheck(
                flag="--update-weight-transfer-mode",
                choice="disk-delta",
                parser_source="miles",
                description="Miles disk-based delta weight transfer mode",
            ),
        ),
    ),
    "broadcast_packed": CapabilityContract(
        name="broadcast_packed",
        description="Upstream Miles broadcast_packed weight transfer mode.",
        cli_flags=(
            CliFlagCheck(
                flag="--update-weight-transfer-mode",
                choice="broadcast_packed",
                parser_source="miles",
                description="Miles packed NCCL broadcast weight transfer mode",
            ),
        ),
    ),
    "tito_model": CapabilityContract(
        name="tito_model",
        description="Miles TITO (Token-In-Token-Out) tokenizer family CLI flag (--tito-model).",
        cli_flags=(
            CliFlagCheck(
                flag="--tito-model",
                parser_source="miles",
                description="Miles --tito-model tokenizer template selector",
            ),
        ),
    ),
    "sglang_output_streamer": CapabilityContract(
        name="sglang_output_streamer",
        description="Real SGLang SchedulerOutputStreamer.stream_output output hook target.",
        symbols=(
            SymbolCheck(
                symbol=(
                    "sglang.srt.managers.scheduler_components.output_streamer"
                    ":SchedulerOutputStreamer.stream_output"
                ),
                kind="callable",
                description="SGLang scheduler output streaming hook target",
            ),
        ),
    ),
    "sglang_unified_radix_cache": CapabilityContract(
        name="sglang_unified_radix_cache",
        description="Real SGLang UnifiedRadixCache prefix-cache class.",
        symbols=(
            SymbolCheck(
                symbol="sglang.srt.mem_cache.unified_radix_cache:UnifiedRadixCache",
                kind="class",
                description="SGLang unified radix prefix cache",
            ),
        ),
    ),
    "sglang_server_args": CapabilityContract(
        name="sglang_server_args",
        description="Real SGLang ServerArgs.add_cli_args CLI registration target.",
        symbols=(
            SymbolCheck(
                symbol="sglang.srt.server_args:ServerArgs.add_cli_args",
                kind="callable",
                description="SGLang ServerArgs CLI flag registration",
            ),
        ),
    ),
}

CAPABILITY_ALIASES: Mapping[str, str] = {
    "gpu-delta": "gpu_delta",
    "disk-delta": "disk_delta",
    "broadcast-packed": "broadcast_packed",
    "tito-model": "tito_model",
    "load-function": "miles_load_function",
    "load_function": "miles_load_function",
    "weight-hooks": "weight_hooks",
}

CAPABILITY_PROFILES: Mapping[str, CapabilityProfile] = {
    "upstream-v0.2.1": CapabilityProfile(
        name="upstream-v0.2.1",
        description=(
            "Upstream radixark/miles v0.2.1+ baseline: plugin loader, weight update hooks, "
            "gpu-delta/disk-delta/broadcast_packed transfer modes, and --tito-model."
        ),
        required=(
            "miles_load_function",
            "weight_hooks",
            "gpu_delta",
            "disk_delta",
            "broadcast_packed",
            "tito_model",
        ),
        optional=(
            "sglang_output_streamer",
            "sglang_unified_radix_cache",
        ),
    ),
    "fabric-delta": CapabilityProfile(
        name="fabric-delta",
        description=(
            "Cross-cloud fabric weight streaming profile requiring post-write/pre-read hooks "
            "plus disk-delta and gpu-delta transfer modes."
        ),
        required=(
            "miles_load_function",
            "weight_hooks",
            "disk_delta",
            "gpu_delta",
        ),
        optional=("broadcast_packed",),
    ),
    "prm-v6-sglang": CapabilityProfile(
        name="prm-v6-sglang",
        description=(
            "Real SGLang PRM-V6 hook contract verifying SchedulerOutputStreamer.stream_output "
            "and UnifiedRadixCache from real installed SGLang files."
        ),
        required=(
            "sglang_output_streamer",
            "sglang_unified_radix_cache",
        ),
        optional=("sglang_server_args",),
    ),
}


def resolve_capability_name(name: str) -> str:
    """Resolve canonical capability name (accepting hyphenated aliases)."""
    cleaned = name.strip()
    return CAPABILITY_ALIASES.get(cleaned, cleaned)


_TRANSFER_MODE_TO_CAPABILITY: Mapping[str, str] = {
    "gpu-delta": "gpu_delta",
    "disk-delta": "disk_delta",
    "broadcast_packed": "broadcast_packed",
}

_WEIGHT_HOOK_FLAGS: frozenset[str] = frozenset({
    "--custom-update-weight-post-write-path",
    "--sglang-custom-pull-weights-pre-read-hook",
})


def _normalize_argv_tokens(argv: Any) -> tuple[str, ...]:
    """Flatten shell-quoted strings, JSON lists, or token sequences into raw argv tokens."""
    if argv is None or argv == "":
        return ()
    if isinstance(argv, str):
        text = argv.strip()
        if not text:
            return ()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, list) and all(isinstance(tok, str) for tok in parsed):
                return tuple(parsed)
        return tuple(shlex.split(text))
    tokens: list[str] = []
    for item in argv:
        if not isinstance(item, str):
            continue
        stripped = item.strip()
        if not stripped:
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if isinstance(parsed, list) and all(isinstance(tok, str) for tok in parsed):
                tokens.extend(parsed)
                continue
        if stripped.startswith("--") and any(ch.isspace() for ch in stripped):
            tokens.extend(shlex.split(stripped))
        else:
            tokens.append(item)
    return tuple(tokens)


def required_capabilities_for_argv(
    argv: Any = None,
    *,
    tito_model: str | None = None,
) -> tuple[str, ...]:
    """Derive required capability names from upstream Miles passthrough argv.

    Always includes ``miles_load_function``. Maps:
    - ``--update-weight-transfer-mode gpu-delta|disk-delta|broadcast_packed`` ->
      ``gpu_delta`` | ``disk_delta`` | ``broadcast_packed``
    - ``--custom-update-weight-post-write-path`` or
      ``--sglang-custom-pull-weights-pre-read-hook`` -> ``weight_hooks``
    - ``--tito-model`` (or explicit ``tito_model`` argument) -> ``tito_model``
    """
    required: list[str] = ["miles_load_function"]

    def _add(cap: str) -> None:
        if cap not in required:
            required.append(cap)

    tokens = _normalize_argv_tokens(argv)
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if "=" in token and token.startswith("--"):
            flag, value = token.split("=", 1)
            next_idx = idx + 1
        else:
            flag = token
            value = tokens[idx + 1] if (idx + 1) < len(tokens) else None
            next_idx = idx + 1

        if flag == "--update-weight-transfer-mode":
            if value is not None:
                mapped = _TRANSFER_MODE_TO_CAPABILITY.get(value.strip())
                if mapped is not None:
                    _add(mapped)
                if "=" not in token:
                    next_idx = idx + 2
        elif flag in _WEIGHT_HOOK_FLAGS:
            _add("weight_hooks")
            if "=" not in token and value is not None and not value.startswith("--"):
                next_idx = idx + 2
        elif flag == "--tito-model":
            _add("tito_model")
            if "=" not in token and value is not None and not value.startswith("--"):
                next_idx = idx + 2

        idx = next_idx

    if tito_model:
        _add("tito_model")

    return tuple(required)


# ---------------------------------------------------------------------------
# Anti-mock / anti-stub verification helpers
# ---------------------------------------------------------------------------


def _is_mock_module_name(mod_name: str | None) -> bool:
    if not mod_name:
        return False
    return any(
        mod_name == prefix or mod_name.startswith(prefix + ".")
        for prefix in _MOCK_MODULE_PREFIXES
    )


def _is_mock_object(obj: Any) -> tuple[bool, str]:
    """Detect unittest.mock / mock / SimpleNamespace / explicitly marked stubs."""
    if obj is None:
        return False, ""
    if isinstance(obj, types.SimpleNamespace):
        return True, "object is types.SimpleNamespace (stub object rejected)"
    obj_type = obj if isinstance(obj, type) else type(obj)
    try:
        mro = obj_type.__mro__
    except AttributeError:
        mro = (obj_type,)
    for cls in mro:
        cls_mod = getattr(cls, "__module__", None)
        if _is_mock_module_name(cls_mod):
            return True, f"object is a mock instance/type ({cls_mod}.{cls.__qualname__})"
    # Also check explicitly-tagged stubs or mock module attributes.
    if getattr(obj, "__yeto_stub__", False) or getattr(obj, "__is_stub__", False):
        return True, "object is explicitly flagged as a stub"
    return False, ""


def verify_real_module(mod: Any, expected_name: str) -> tuple[bool, str | None, str]:
    """Verify ``mod`` is a real file-backed Python module, never a mock or in-memory stub.

    Returns ``(ok, resolved_file, error_detail)``.
    """
    is_mock, reason = _is_mock_object(mod)
    if is_mock:
        return False, None, f"module {expected_name!r} rejected: {reason}"
    if not isinstance(mod, types.ModuleType):
        return (
            False,
            None,
            f"module {expected_name!r} is not a real ModuleType (got {type(mod).__name__})",
        )

    spec = getattr(mod, "__spec__", None)
    spec_origin = getattr(spec, "origin", None) if spec is not None else None
    loader = getattr(spec, "loader", None) if spec is not None else None
    raw_file = getattr(mod, "__file__", None) or spec_origin

    if not raw_file or raw_file in {"built-in", "frozen", "namespace"}:
        return (
            False,
            None,
            f"module {expected_name!r} has no real file on disk "
            f"(__file__={getattr(mod, '__file__', None)!r}, spec.origin={spec_origin!r}); "
            "in-memory stub/namespace modules are rejected",
        )

    # Support real zip/wheel archives loaded via zipimporter.
    if isinstance(loader, zipimport.zipimporter):
        archive_path = Path(loader.archive)
        if archive_path.is_file():
            return True, str(Path(raw_file)), ""
        return (
            False,
            None,
            f"module {expected_name!r} zip archive does not exist on disk: {archive_path}",
        )

    file_path = Path(str(raw_file))
    if not file_path.is_file():
        return (
            False,
            None,
            f"module {expected_name!r} __file__ does not exist on disk ({raw_file!r}); "
            "synthetic stub module rejected",
        )
    if file_path.suffix.lower() not in _REAL_MODULE_SUFFIXES:
        return (
            False,
            None,
            f"module {expected_name!r} backing file has non-module suffix ({file_path.suffix!r})",
        )
    return True, str(file_path.resolve()), ""


def is_mock_or_stub(obj: Any) -> tuple[bool, str]:
    """Return ``(True, reason)`` if ``obj`` is a mock, stub, or backed by a stub module."""
    if isinstance(obj, types.ModuleType):
        ok, _path, err = verify_real_module(obj, getattr(obj, "__name__", "<module>"))
        return (not ok), err
    is_mock, reason = _is_mock_object(obj)
    if is_mock:
        return True, reason
    # For callables/classes defined in Python, also verify their owning module is real.
    if isinstance(obj, type) or callable(obj):
        owner_mod_name = getattr(obj, "__module__", None)
        if _is_mock_module_name(owner_mod_name):
            return True, f"symbol defining module is {owner_mod_name!r}"
        if owner_mod_name and owner_mod_name not in {"builtins", "typing"}:
            owner_mod = sys.modules.get(owner_mod_name)
            if owner_mod is not None:
                ok, _path, err = verify_real_module(owner_mod, owner_mod_name)
                if not ok:
                    return True, f"symbol defining module invalid: {err}"
    return False, ""


def _resolve_object_file(obj: Any, fallback_file: str | None) -> str | None:
    try:
        found = inspect.getfile(obj)
    except (TypeError, OSError):
        return fallback_file
    if not found:
        return fallback_file
    path = Path(found)
    return str(path.resolve()) if path.is_file() else fallback_file


# ---------------------------------------------------------------------------
# Symbol and CLI flag probing
# ---------------------------------------------------------------------------


def probe_symbol(check: SymbolCheck, *, capability: str = "") -> CheckResult:
    """Import and verify a real dotted Python symbol, failing closed on drift or mocks."""
    module_name, attrs = check.split_target()
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        return CheckResult(
            capability=capability,
            kind="symbol",
            target=check.symbol,
            ok=False,
            status="import_error",
            resolved_file=None,
            detail=f"failed to import module {module_name!r}: {type(exc).__name__}: {exc}",
        )

    ok_mod, mod_file, mod_err = verify_real_module(mod, module_name)
    if not ok_mod:
        return CheckResult(
            capability=capability,
            kind="symbol",
            target=check.symbol,
            ok=False,
            status="mock_rejected",
            resolved_file=None,
            detail=mod_err,
        )

    current: Any = mod
    traversed: list[str] = []
    for part in attrs:
        traversed.append(part)
        try:
            current = getattr(current, part)
        except AttributeError:
            joined = ".".join(traversed)
            return CheckResult(
                capability=capability,
                kind="symbol",
                target=check.symbol,
                ok=False,
                status="missing",
                resolved_file=mod_file,
                detail=(
                    f"attribute {joined!r} not found on module {module_name!r} "
                    f"(resolved file: {mod_file})"
                ),
            )
        is_stub, stub_reason = is_mock_or_stub(current)
        if is_stub:
            return CheckResult(
                capability=capability,
                kind="symbol",
                target=check.symbol,
                ok=False,
                status="mock_rejected",
                resolved_file=mod_file,
                detail=f"symbol {check.symbol!r} rejected: {stub_reason}",
            )

    if check.kind == "callable" and not callable(current):
        return CheckResult(
            capability=capability,
            kind="symbol",
            target=check.symbol,
            ok=False,
            status="signature_mismatch",
            resolved_file=_resolve_object_file(current, mod_file),
            detail=f"expected callable at {check.symbol!r}, got {type(current).__name__}",
        )
    if check.kind == "class" and not isinstance(current, type):
        return CheckResult(
            capability=capability,
            kind="symbol",
            target=check.symbol,
            ok=False,
            status="signature_mismatch",
            resolved_file=_resolve_object_file(current, mod_file),
            detail=f"expected class at {check.symbol!r}, got {type(current).__name__}",
        )
    if check.kind == "module" and not isinstance(current, types.ModuleType):
        return CheckResult(
            capability=capability,
            kind="symbol",
            target=check.symbol,
            ok=False,
            status="signature_mismatch",
            resolved_file=_resolve_object_file(current, mod_file),
            detail=f"expected module at {check.symbol!r}, got {type(current).__name__}",
        )

    if check.required_params:
        try:
            sig = inspect.signature(current)
        except (TypeError, ValueError) as exc:
            return CheckResult(
                capability=capability,
                kind="symbol",
                target=check.symbol,
                ok=False,
                status="signature_mismatch",
                resolved_file=_resolve_object_file(current, mod_file),
                detail=f"cannot inspect signature of {check.symbol!r}: {exc}",
            )
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        missing_params = [
            name
            for name in check.required_params
            if name not in sig.parameters and not has_var_kw
        ]
        if missing_params:
            return CheckResult(
                capability=capability,
                kind="symbol",
                target=check.symbol,
                ok=False,
                status="signature_mismatch",
                resolved_file=_resolve_object_file(current, mod_file),
                detail=(
                    f"symbol {check.symbol!r} signature {sig} is missing required "
                    f"parameters {missing_params}"
                ),
            )

    resolved_file = _resolve_object_file(current, mod_file)
    return CheckResult(
        capability=capability,
        kind="symbol",
        target=check.symbol,
        ok=True,
        status="ok",
        resolved_file=resolved_file,
        detail=f"resolved {check.symbol} from {resolved_file}",
    )


@dataclass(frozen=True)
class _ParsedOptionInfo:
    option: str
    choices: tuple[str, ...] | None
    source_file: str


def _extract_action_choices(action: argparse.Action) -> tuple[str, ...] | None:
    if action.choices is not None:
        normalized: list[str] = []
        for item in action.choices:
            if isinstance(item, enum.Enum):
                normalized.append(str(item.value))
            else:
                normalized.append(str(item))
        return tuple(normalized)
    action_type = getattr(action, "type", None)
    if isinstance(action_type, type) and issubclass(action_type, enum.Enum):
        return tuple(str(member.value) for member in action_type)
    if get_origin(action_type) is Literal:
        return tuple(str(val) for val in get_args(action_type))
    return None


def _collect_parser_options(
    parser: argparse.ArgumentParser,
    source_file: str,
    target: dict[str, _ParsedOptionInfo],
) -> None:
    for action in parser._actions:
        choices = _extract_action_choices(action)
        for opt in action.option_strings:
            existing = target.get(opt)
            if existing is None:
                target[opt] = _ParsedOptionInfo(
                    option=opt,
                    choices=choices,
                    source_file=source_file,
                )
            elif choices is not None:
                merged = tuple(dict.fromkeys([*(existing.choices or ()), *choices]))
                target[opt] = _ParsedOptionInfo(
                    option=opt,
                    choices=merged,
                    source_file=existing.source_file,
                )


def _load_miles_cli_options() -> tuple[CheckStatus, dict[str, _ParsedOptionInfo], str | None, str]:
    """Build Miles CLI option index from real ``miles.utils.arguments``."""
    module_name = "miles.utils.arguments"
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        return (
            "import_error",
            {},
            None,
            f"failed to import {module_name!r}: {type(exc).__name__}: {exc}",
        )

    ok_mod, mod_file, mod_err = verify_real_module(mod, module_name)
    if not ok_mod or mod_file is None:
        return "mock_rejected", {}, None, mod_err

    options: dict[str, _ParsedOptionInfo] = {}
    populated = False

    # 1. Primary upstream Miles parser hook: get_miles_extra_args_provider()
    provider_factory = getattr(mod, "get_miles_extra_args_provider", None)
    if provider_factory is not None:
        is_stub, reason = is_mock_or_stub(provider_factory)
        if is_stub:
            return (
                "mock_rejected",
                {},
                mod_file,
                f"{module_name}:get_miles_extra_args_provider rejected: {reason}",
            )
        if not callable(provider_factory):
            return (
                "signature_mismatch",
                {},
                mod_file,
                f"{module_name}:get_miles_extra_args_provider is not callable",
            )
        try:
            provider = provider_factory()
        except Exception as exc:
            return (
                "import_error",
                {},
                mod_file,
                f"get_miles_extra_args_provider() raised {type(exc).__name__}: {exc}",
            )
        is_stub, reason = is_mock_or_stub(provider)
        if is_stub:
            return (
                "mock_rejected",
                {},
                mod_file,
                f"provider returned by get_miles_extra_args_provider() rejected: {reason}",
            )
        if not callable(provider):
            return (
                "signature_mismatch",
                {},
                mod_file,
                "get_miles_extra_args_provider() did not return a callable",
            )
        parser = argparse.ArgumentParser(add_help=False, conflict_handler="resolve")
        try:
            result_parser = provider(parser)
        except Exception as exc:
            return (
                "import_error",
                {},
                mod_file,
                f"Miles extra args provider failed populating ArgumentParser: {type(exc).__name__}: {exc}",
            )
        active_parser = result_parser if isinstance(result_parser, argparse.ArgumentParser) else parser
        _collect_parser_options(active_parser, mod_file, options)
        populated = True

    # 2. Secondary explicit parser builders if present on miles.utils.arguments
    for fn_name in ("add_miles_arguments", "add_sglang_arguments"):
        builder = getattr(mod, fn_name, None)
        if builder is None:
            continue
        is_stub, reason = is_mock_or_stub(builder)
        if is_stub:
            return (
                "mock_rejected",
                {},
                mod_file,
                f"{module_name}:{fn_name} rejected: {reason}",
            )
        if not callable(builder):
            continue
        parser = argparse.ArgumentParser(add_help=False, conflict_handler="resolve")
        try:
            result_parser = builder(parser)
        except Exception as exc:
            return (
                "import_error",
                {},
                mod_file,
                f"{module_name}:{fn_name} failed populating ArgumentParser: {type(exc).__name__}: {exc}",
            )
        active_parser = result_parser if isinstance(result_parser, argparse.ArgumentParser) else parser
        _collect_parser_options(active_parser, mod_file, options)
        populated = True

    if not populated:
        return (
            "missing",
            {},
            mod_file,
            (
                f"{module_name!r} exposes none of get_miles_extra_args_provider / "
                "add_miles_arguments / add_sglang_arguments"
            ),
        )
    return "ok", options, mod_file, ""


def _load_sglang_cli_options() -> tuple[CheckStatus, dict[str, _ParsedOptionInfo], str | None, str]:
    """Build SGLang CLI option index from real ``sglang.srt.server_args:ServerArgs.add_cli_args``."""
    module_name = "sglang.srt.server_args"
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        return (
            "import_error",
            {},
            None,
            f"failed to import {module_name!r}: {type(exc).__name__}: {exc}",
        )

    ok_mod, mod_file, mod_err = verify_real_module(mod, module_name)
    if not ok_mod or mod_file is None:
        return "mock_rejected", {}, None, mod_err

    server_args = getattr(mod, "ServerArgs", None)
    if server_args is None:
        return "missing", {}, mod_file, f"ServerArgs not found in {module_name!r}"
    is_stub, reason = is_mock_or_stub(server_args)
    if is_stub:
        return "mock_rejected", {}, mod_file, f"ServerArgs rejected: {reason}"

    add_cli_args = getattr(server_args, "add_cli_args", None)
    if not callable(add_cli_args):
        return "missing", {}, mod_file, f"ServerArgs.add_cli_args not found in {module_name!r}"
    is_stub, reason = is_mock_or_stub(add_cli_args)
    if is_stub:
        return "mock_rejected", {}, mod_file, f"ServerArgs.add_cli_args rejected: {reason}"

    parser = argparse.ArgumentParser(add_help=False, conflict_handler="resolve")
    try:
        add_cli_args(parser)
    except Exception as exc:
        return (
            "import_error",
            {},
            mod_file,
            f"ServerArgs.add_cli_args failed populating ArgumentParser: {type(exc).__name__}: {exc}",
        )
    options: dict[str, _ParsedOptionInfo] = {}
    _collect_parser_options(parser, mod_file, options)
    return "ok", options, mod_file, ""


def probe_cli_flag(
    check: CliFlagCheck,
    *,
    capability: str = "",
    parser_cache: dict[str, tuple[CheckStatus, dict[str, _ParsedOptionInfo], str | None, str]] | None = None,
) -> CheckResult:
    """Verify a CLI flag (and optional choice value) against real Miles/SGLang parsers."""
    source = check.parser_source
    cache = parser_cache if parser_cache is not None else {}
    if source not in cache:
        if source == "miles":
            cache[source] = _load_miles_cli_options()
        elif source == "sglang":
            cache[source] = _load_sglang_cli_options()
        else:
            raise ValueError(f"unsupported parser_source: {source!r}")

    load_status, options, source_file, load_err = cache[source]
    if load_status != "ok":
        return CheckResult(
            capability=capability,
            kind="cli_flag",
            target=check.target_label,
            ok=False,
            status=load_status,
            resolved_file=source_file,
            detail=load_err,
        )

    opt_info = options.get(check.flag)
    if opt_info is None:
        return CheckResult(
            capability=capability,
            kind="cli_flag",
            target=check.target_label,
            ok=False,
            status="missing",
            resolved_file=source_file,
            detail=f"CLI flag {check.flag!r} not registered in {source} parser ({source_file})",
        )

    if check.choice is not None:
        if opt_info.choices is None:
            return CheckResult(
                capability=capability,
                kind="cli_flag",
                target=check.target_label,
                ok=False,
                status="missing",
                resolved_file=opt_info.source_file,
                detail=(
                    f"CLI flag {check.flag!r} declares no choices; cannot verify support "
                    f"for {check.choice!r} ({opt_info.source_file})"
                ),
            )
        if check.choice not in opt_info.choices:
            return CheckResult(
                capability=capability,
                kind="cli_flag",
                target=check.target_label,
                ok=False,
                status="missing",
                resolved_file=opt_info.source_file,
                detail=(
                    f"CLI flag {check.flag!r} does not accept choice {check.choice!r}; "
                    f"supported choices: {list(opt_info.choices)} ({opt_info.source_file})"
                ),
            )

    detail = (
        f"CLI flag {check.flag!r} accepts choice {check.choice!r}"
        if check.choice is not None
        else f"CLI flag {check.flag!r} registered"
    )
    return CheckResult(
        capability=capability,
        kind="cli_flag",
        target=check.target_label,
        ok=True,
        status="ok",
        resolved_file=opt_info.source_file,
        detail=f"{detail} ({opt_info.source_file})",
    )


def probe_capability(
    name: str,
    *,
    required: bool = True,
    contracts: Mapping[str, CapabilityContract] | None = None,
    parser_cache: dict[str, tuple[CheckStatus, dict[str, _ParsedOptionInfo], str | None, str]] | None = None,
) -> CapabilityProbeResult:
    """Probe every symbol and CLI flag declared by a named capability contract."""
    registry = CAPABILITY_CONTRACTS if contracts is None else contracts
    canonical = resolve_capability_name(name)
    contract = registry.get(canonical)
    if contract is None:
        unknown = CheckResult(
            capability=canonical,
            kind="symbol",
            target=canonical,
            ok=False,
            status="unknown_capability",
            resolved_file=None,
            detail=(
                f"unknown capability contract {name!r}; known: "
                f"{sorted(registry)}"
            ),
        )
        return CapabilityProbeResult(
            capability=canonical,
            required=required,
            ok=False,
            checks=(unknown,),
        )

    cache = parser_cache if parser_cache is not None else {}
    results: list[CheckResult] = []
    for sym in contract.symbols:
        results.append(probe_symbol(sym, capability=contract.name))
    for flag in contract.cli_flags:
        results.append(probe_cli_flag(flag, capability=contract.name, parser_cache=cache))

    all_ok = all(item.ok for item in results)
    return CapabilityProbeResult(
        capability=contract.name,
        required=required,
        ok=all_ok,
        checks=tuple(results),
    )


def probe_capabilities(
    required: Iterable[str] = (),
    *,
    optional: Iterable[str] = (),
    image_id: str = "<active-env>",
    profile: str | None = None,
    fail_closed: bool = True,
    contracts: Mapping[str, CapabilityContract] | None = None,
    manifest: dict[str, Any] | None = None,
) -> ProbeReport:
    """Probe required and optional capabilities against the active Python environment.

    When ``fail_closed=True`` (the default), any failed required capability or
    any detected mock/stub object raises :class:`CapabilityContractError`.
    """
    cache: dict[str, tuple[CheckStatus, dict[str, _ParsedOptionInfo], str | None, str]] = {}
    seen: set[str] = set()
    cap_results: list[CapabilityProbeResult] = []

    for raw_name in required:
        canonical = resolve_capability_name(raw_name)
        if canonical in seen:
            continue
        seen.add(canonical)
        cap_results.append(
            probe_capability(canonical, required=True, contracts=contracts, parser_cache=cache)
        )

    for raw_name in optional:
        canonical = resolve_capability_name(raw_name)
        if canonical in seen:
            continue
        seen.add(canonical)
        cap_results.append(
            probe_capability(canonical, required=False, contracts=contracts, parser_cache=cache)
        )

    missing_required = tuple(
        cap.capability for cap in cap_results if cap.required and not cap.ok
    )
    mock_violations = tuple(
        f"{cap.capability}:{check.target}"
        for cap in cap_results
        for check in cap.checks
        if check.status == "mock_rejected"
    )
    overall_ok = (not missing_required) and (not mock_violations)
    report = ProbeReport(
        ok=overall_ok,
        image_id=image_id,
        profile=profile,
        capabilities=tuple(cap_results),
        missing_required=missing_required,
        mock_violations=mock_violations,
        manifest=manifest,
    )
    if fail_closed:
        report.raise_for_failures()
    return report


def probe_profile(
    profile_name: str,
    *,
    image_id: str = "<active-env>",
    fail_closed: bool = False,
    extra_required: Iterable[str] = (),
    manifest: dict[str, Any] | None = None,
    profiles: Mapping[str, CapabilityProfile] | None = None,
    contracts: Mapping[str, CapabilityContract] | None = None,
) -> ProbeReport:
    """Probe a named capability profile (e.g. ``upstream-v0.2.1``, ``fabric-delta``, ``prm-v6-sglang``)."""
    profile_map = CAPABILITY_PROFILES if profiles is None else profiles
    profile = profile_map.get(profile_name)
    if profile is None:
        raise ValueError(
            f"unknown capability profile {profile_name!r}; known: {sorted(profile_map)}"
        )
    required = (*profile.required, *tuple(extra_required))
    return probe_capabilities(
        required=required,
        optional=profile.optional,
        image_id=image_id,
        profile=profile.name,
        fail_closed=fail_closed,
        contracts=contracts,
        manifest=manifest,
    )
