"""Identity checks of the Miles checkout an island runs (moved from the legacy engine).

``verify_miles_revision`` refuses an island whose Miles tree is not the pinned
ports commit (or an exact staged source tree); ``miles_execution_source_sha256``
is the content hash both checks and the full-parameter manifest probe use.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yeto.rl.adapters.miles.capability_probe import (
    CapabilityContractError,
    ProbeReport,
    probe_capabilities,
    probe_profile,
    verify_real_module,
)
from yeto.rl.adapters.miles.pins import (
    MILES_NEXT_PINS,
    MILES_OVERLAY_LINEAGE_KINDS,
    MILES_OVERLAY_MANIFEST_PATH,
    MILES_OVERLAY_MANIFEST_SCHEMA,
    MILES_VERIFY_MODE_PIN_LOCKED,
    MILES_VERIFY_MODE_UPSTREAM_PROBED,
    MILES_VERIFY_MODES,
    MilesRevisionPins,
)

_LOWER_HEX = frozenset("0123456789abcdef")


def miles_execution_source_sha256(root: str | Path) -> str:
    """Hash the complete Miles Python/runtime-data source used by an RL job."""

    unresolved = Path(root).expanduser()
    if unresolved.is_symlink() or not unresolved.is_dir():
        raise RuntimeError("Miles source root is not a real directory")
    root = unresolved.resolve()
    sources = [root / "train.py"]
    for package_name in ("miles", "miles_plugins"):
        package = root / package_name
        if package.is_symlink() or not package.is_dir():
            raise RuntimeError(f"Miles source package is not a real directory: {package}")
        for path in package.rglob("*"):
            relative = path.relative_to(root)
            if "__pycache__" in relative.parts or path.suffix == ".pyc":
                continue
            if path.is_symlink():
                raise RuntimeError(f"Miles source contains a symlink: {relative}")
            if path.is_file():
                sources.append(path)
            elif not path.is_dir():
                raise RuntimeError(f"Miles source contains a special file: {relative}")
    if not sources[0].is_file() or sources[0].is_symlink():
        raise RuntimeError("Miles source has no regular train.py")

    digest = hashlib.sha256(b"yeto-miles-execution-source-v1\0")
    for path in sorted(sources, key=lambda value: value.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode()
        before = path.stat()
        payload = path.read_bytes()
        after = path.stat()
        identity_before = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        )
        identity_after = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        )
        if identity_before != identity_after or len(payload) != after.st_size:
            raise RuntimeError(f"Miles source changed while hashing: {relative!r}")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def verify_miles_revision(
    root: str | Path,
    *,
    expected_source_sha256: str | None = None,
    expected: MilesRevisionPins = MILES_NEXT_PINS,
) -> Path:
    """Verify either the pinned clean commit or an exact staged source tree."""

    root = Path(root).expanduser().resolve()

    if expected_source_sha256 is not None:
        source_sha256 = expected_source_sha256.lower()
        if len(source_sha256) != 64 or any(value not in _LOWER_HEX for value in source_sha256):
            raise ValueError("Miles source SHA256 is malformed")
        actual = miles_execution_source_sha256(root)
        if actual != source_sha256:
            raise RuntimeError(
                f"Miles source mismatch: expected {source_sha256}, got {actual}"
            )
        return _require_imported_from(root)

    def git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", "-C", str(root), *args],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"cannot verify Miles checkout at {root}") from exc

    commit = git("rev-parse", "HEAD")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    origin = git("config", "--get", "remote.origin.url")
    if commit != expected.commit:
        raise RuntimeError(
            f"Miles revision mismatch: expected {expected.commit}, got {commit}"
        )
    if not expected.accepts_origin(origin):
        raise RuntimeError(
            f"Miles origin mismatch: expected {expected.repository}, got {origin}"
        )
    if branch != "HEAD":
        raise RuntimeError("Miles checkout is not detached")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Miles checkout is not clean")

    return _require_imported_from(root)


def _require_imported_from(root: Path) -> Path:
    miles = importlib.import_module("miles")
    package_path = Path(miles.__file__).resolve()
    if not package_path.is_relative_to(root):
        raise RuntimeError(f"imported Miles package {package_path} is outside {root}")
    return root


@dataclass(frozen=True)
class MilesRuntimeVerification:
    """Result of dual-mode Miles runtime verification (``pin_locked`` or ``upstream_probed``)."""

    mode: str
    root: Path | None
    image_id: str
    origin: str | None = None
    commit: str | None = None
    miles_version: str | None = None
    manifest: dict[str, Any] | None = None
    probe_report: ProbeReport | None = None

    def __fspath__(self) -> str:
        if self.root is None:
            raise TypeError("MilesRuntimeVerification has no filesystem root")
        return str(self.root)


def load_overlay_manifest(
    manifest_path: str | Path = MILES_OVERLAY_MANIFEST_PATH,
) -> dict[str, Any] | None:
    """Load and validate ``/opt/yeto/overlay-manifest.json`` if present.

    Returns ``None`` when the file does not exist; raises ``RuntimeError`` when
    present but unreadable, malformed JSON, or using an unexpected schema or
    ``lineage_kind``.
    """
    path = Path(manifest_path).expanduser()
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"failed to load Miles overlay manifest at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Miles overlay manifest at {path} must be a JSON object")
    schema = data.get("schema")
    if schema != MILES_OVERLAY_MANIFEST_SCHEMA:
        raise RuntimeError(
            f"Miles overlay manifest at {path} has unsupported schema {schema!r}; "
            f"expected {MILES_OVERLAY_MANIFEST_SCHEMA!r}"
        )
    lineage_kind = data.get("lineage_kind")
    if lineage_kind is not None and lineage_kind not in MILES_OVERLAY_LINEAGE_KINDS:
        raise RuntimeError(
            f"Miles overlay manifest at {path} has invalid lineage_kind {lineage_kind!r}; "
            f"expected one of {MILES_OVERLAY_LINEAGE_KINDS}"
        )
    return data


def _probe_git_metadata(root: Path) -> tuple[str | None, str | None]:
    """Best-effort read of (commit, origin) from a git checkout; returns (None, None) if not git."""
    if not root.is_dir():
        return None, None

    def _git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), *args],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        value = proc.stdout.strip()
        return value or None

    return _git("rev-parse", "HEAD"), _git("config", "--get", "remote.origin.url")


def _detect_miles_package_metadata() -> tuple[str | None, str | None, bool, str | None]:
    """Return ``(miles_file, miles_version, imported, mock_error)`` for installed ``miles``."""
    miles_version: str | None = None
    try:
        miles_version = importlib.metadata.version("miles")
    except importlib.metadata.PackageNotFoundError:
        miles_version = None

    try:
        miles_mod = importlib.import_module("miles")
    except Exception:
        return None, miles_version, False, None

    ok_mod, miles_file, mod_err = verify_real_module(miles_mod, "miles")
    if not ok_mod:
        return None, miles_version, True, mod_err
    if miles_version is None:
        attr_ver = getattr(miles_mod, "__version__", None)
        if attr_ver is not None:
            miles_version = str(attr_ver)
    return miles_file, miles_version, True, None


def verify_miles_runtime(
    root: str | Path | None = None,
    *,
    mode: str = MILES_VERIFY_MODE_PIN_LOCKED,
    expected_source_sha256: str | None = None,
    expected: MilesRevisionPins = MILES_NEXT_PINS,
    required_capabilities: Iterable[str] = (),
    optional_capabilities: Iterable[str] = (),
    profile: str | None = None,
    manifest_path: str | Path = MILES_OVERLAY_MANIFEST_PATH,
    image_id: str | None = None,
) -> MilesRuntimeVerification:
    """Dual-mode Miles runtime verification.

    - ``mode="pin_locked"`` (default): delegates 100% untouched to
      :func:`verify_miles_revision`, preserving strict commit/origin/SHA-256
      locking for frozen ``k31/*`` and ``ports-v1`` customer images.
    - ``mode="upstream_probed"``: reads ``/opt/yeto/overlay-manifest.json``
      (if present) or installed ``miles`` package metadata without hard-locking
      to the ``agentenv/miles`` fork origin or historical SHAs, and executes
      fail-closed :mod:`yeto.rl.adapters.miles.capability_probe` checks for
      ``required_capabilities`` / ``profile``.
    """
    if mode not in MILES_VERIFY_MODES:
        raise ValueError(
            f"unsupported Miles verification mode {mode!r}; expected one of {MILES_VERIFY_MODES}"
        )

    if mode == MILES_VERIFY_MODE_PIN_LOCKED:
        if root is None:
            raise ValueError("root is required when mode='pin_locked'")
        verified_root = verify_miles_revision(
            root,
            expected_source_sha256=expected_source_sha256,
            expected=expected,
        )
        return MilesRuntimeVerification(
            mode=MILES_VERIFY_MODE_PIN_LOCKED,
            root=verified_root,
            image_id=image_id or f"pin:{expected.commit[:12]}",
            origin=expected.repository,
            commit=expected.commit,
            manifest=None,
            probe_report=None,
        )

    # mode == "upstream_probed"
    manifest = load_overlay_manifest(manifest_path)
    miles_file, miles_version, miles_imported, mock_err = _detect_miles_package_metadata()

    resolved_root: Path | None = None
    commit: str | None = None
    origin: str | None = None
    if root is not None:
        resolved_root = Path(root).expanduser().resolve()
        commit, origin = _probe_git_metadata(resolved_root)
    elif miles_file is not None:
        resolved_root = Path(miles_file).resolve().parent.parent

    if commit is None and manifest:
        ref = manifest.get("upstream_miles_commit") or manifest.get("upstream_miles_ref")
        if ref:
            commit = str(ref)
    if origin is None and manifest and manifest.get("upstream_origin"):
        origin = str(manifest["upstream_origin"])

    manifest_image_id: str | None = None
    if manifest:
        for key in ("image_ref", "base_image", "base_image_digest", "upstream_miles_ref"):
            val = manifest.get(key)
            if val:
                manifest_image_id = str(val)
                break

    resolved_image_id = (
        image_id
        or manifest_image_id
        or (f"miles=={miles_version}" if miles_version else None)
        or (f"miles@{commit[:12]}" if commit else None)
        or "<active-env>"
    )

    if mock_err is not None:
        raise CapabilityContractError(
            f"Miles runtime verification rejected mock/stub miles module for image "
            f"{resolved_image_id!r}: {mock_err}",
            image_id=resolved_image_id,
            profile=profile,
            missing_items=("miles",),
            expected_paths=("miles",),
        )

    if manifest is None and not miles_imported and miles_version is None:
        raise CapabilityContractError(
            f"upstream_probed verification failed for image {resolved_image_id!r}: "
            f"neither overlay manifest ({manifest_path}) nor installed miles package was found",
            image_id=resolved_image_id,
            profile=profile,
            missing_items=("miles",),
            expected_paths=("miles", str(manifest_path)),
        )

    req_caps = tuple(required_capabilities)
    opt_caps = tuple(optional_capabilities)
    if profile is not None:
        report = probe_profile(
            profile,
            image_id=resolved_image_id,
            fail_closed=True,
            extra_required=req_caps,
            manifest=manifest,
        )
    elif req_caps or opt_caps:
        report = probe_capabilities(
            required=req_caps,
            optional=opt_caps,
            image_id=resolved_image_id,
            fail_closed=True,
            manifest=manifest,
        )
    else:
        report = ProbeReport(
            ok=True,
            image_id=resolved_image_id,
            profile=None,
            capabilities=(),
            missing_required=(),
            mock_violations=(),
            manifest=manifest,
        )

    return MilesRuntimeVerification(
        mode=MILES_VERIFY_MODE_UPSTREAM_PROBED,
        root=resolved_root,
        image_id=resolved_image_id,
        origin=origin,
        commit=commit,
        miles_version=miles_version,
        manifest=manifest,
        probe_report=report,
    )
