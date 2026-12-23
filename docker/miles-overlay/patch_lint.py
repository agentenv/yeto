#!/usr/bin/env python3
"""Governance validator for Layer 3 emergency patches under ``patches/<target>/``.

Enforces the two hard red lines from ``miles-overlay-and-patch-governance``:
1. Every ``*.patch`` file MUST declare all four mandatory headers before the
   first unified diff header:
   - ``Target``: target upstream repo & baseline ref (e.g. ``radixark/miles@v0.2.1``)
   - ``Upstream``: upstream PR/Issue URL (``https://...``) or
     ``internal-only: <reason>``
   - ``Sunset``: retirement date (``YYYY-MM-DD``) or target upstream release
     version (e.g. ``v0.3.0`` or ``radixark/miles@v0.3.0``)
   - ``Owner``: accountable owner handle or email (e.g. ``@rl-platform``)
2. Cumulative non-blank added/modified LoC across all ``*.patch`` files for a
   single target MUST be ``<= 300`` (configurable via ``--max-loc``).
   In unified diff format, modified lines appear as ``-old`` + ``+new`` and
   purely added lines appear as ``+new``, so counting non-blank ``+`` lines
   inside hunks counts every added and modified non-blank code line once.

Also validates unified diff syntax (``---``, ``+++``, ``@@ ... @@`` hunk line
counts, non-empty diff, no binary patches) and computes each patch's SHA-256.
Stdlib only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

MAX_LOC_PER_TARGET = 300
MANDATORY_HEADERS: tuple[str, ...] = ("Target", "Upstream", "Sunset", "Owner")
OPTIONAL_HEADERS: tuple[str, ...] = ("Renewed-Until", "Subject", "Summary", "Tracking")

_HEADER_RE = re.compile(r"^(?:#\s*)?(?P<key>[A-Za-z][A-Za-z0-9_-]*)\s*:\s*(?P<value>.*)$")
_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? \+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?: .*)?$"
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VERSION_RE = re.compile(
    r"^(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@)?v?(?P<major>\d+)\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?(?:[A-Za-z0-9._+-]*)?$"
)
_URL_RE = re.compile(r"^https?://[^\s/$.?#].[^\s]*$", re.IGNORECASE)
_INTERNAL_ONLY_RE = re.compile(r"^internal-only(?:\s*[:(\-]\s*(?P<reason>.+?)\)?)?$", re.IGNORECASE)
_PLACEHOLDER_VALUES = frozenset({"tbd", "todo", "none", "n/a", "unknown", "fixme", "?"})


@dataclass(frozen=True)
class SunsetSpec:
    """Parsed ``Sunset`` header: either a calendar date or an upstream version."""

    raw: str
    kind: str  # "date" | "version"
    sunset_date: date | None = None
    version_tuple: tuple[int, int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "kind": self.kind,
            "date": self.sunset_date.isoformat() if self.sunset_date else None,
            "version_tuple": list(self.version_tuple) if self.version_tuple else None,
        }


@dataclass
class PatchReport:
    """Lint and statistics record for a single ``.patch`` file."""

    path: str
    name: str
    sha256: str
    headers: dict[str, str] = field(default_factory=dict)
    sunset: SunsetSpec | None = None
    renewed_until: date | None = None
    files_touched: list[str] = field(default_factory=list)
    hunk_count: int = 0
    loc: int = 0
    added_lines_total: int = 0
    removed_lines_non_blank: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def manifest_entry(self) -> dict[str, Any]:
        """Entry shape embedded into ``/opt/yeto/overlay-manifest.json``."""
        return {
            "name": self.name,
            "sha256": self.sha256,
            "target": self.headers.get("Target", ""),
            "upstream": self.headers.get("Upstream", ""),
            "sunset": self.headers.get("Sunset", ""),
            "owner": self.headers.get("Owner", ""),
            "loc": self.loc,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "name": self.name,
            "sha256": self.sha256,
            "ok": self.ok,
            "headers": dict(self.headers),
            "sunset": self.sunset.to_dict() if self.sunset else None,
            "renewed_until": self.renewed_until.isoformat() if self.renewed_until else None,
            "files_touched": list(self.files_touched),
            "hunk_count": self.hunk_count,
            "loc": self.loc,
            "added_lines_total": self.added_lines_total,
            "removed_lines_non_blank": self.removed_lines_non_blank,
            "errors": list(self.errors),
        }


@dataclass
class TargetLintReport:
    """Aggregate lint result for one ``patches/<target>/`` directory."""

    target: str
    directory: str
    max_loc: int
    patches: list[PatchReport] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def total_loc(self) -> int:
        return sum(p.loc for p in self.patches)

    @property
    def ok(self) -> bool:
        return not self.errors and all(p.ok for p in self.patches)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "directory": self.directory,
            "ok": self.ok,
            "max_loc": self.max_loc,
            "total_loc": self.total_loc,
            "patch_count": len(self.patches),
            "errors": list(self.errors),
            "patches": [p.to_dict() for p in self.patches],
        }


def parse_sunset(raw: str) -> SunsetSpec:
    """Parse and validate a ``Sunset`` value (``YYYY-MM-DD`` or version string)."""
    value = raw.strip()
    if not value or value.lower() in _PLACEHOLDER_VALUES:
        raise ValueError(f"invalid Sunset value {raw!r}: expected YYYY-MM-DD date or target upstream version")
    if _ISO_DATE_RE.match(value):
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"invalid Sunset calendar date {value!r}: {exc}") from exc
        return SunsetSpec(raw=value, kind="date", sunset_date=parsed)
    m = _VERSION_RE.match(value)
    if m:
        ver = (int(m.group("major")), int(m.group("minor")), int(m.group("patch") or 0))
        return SunsetSpec(raw=value, kind="version", version_tuple=ver)
    raise ValueError(
        f"invalid Sunset value {raw!r}: expected YYYY-MM-DD date (e.g. 2027-06-30) "
        "or upstream release version (e.g. v0.3.0 or radixark/miles@v0.3.0)"
    )


def parse_version_tuple(raw: str) -> tuple[int, int, int] | None:
    """Extract ``(major, minor, patch)`` from a version/tag string, or None."""
    m = _VERSION_RE.match(raw.strip())
    if not m:
        return None
    return (int(m.group("major")), int(m.group("minor")), int(m.group("patch") or 0))


def _canonical_header_key(raw_key: str) -> str:
    lower = raw_key.lower()
    for key in (*MANDATORY_HEADERS, *OPTIONAL_HEADERS):
        if key.lower() == lower:
            return key
    return raw_key


def _is_diff_start(lines: list[str], idx: int) -> bool:
    line = lines[idx]
    if line.startswith("diff --git ") or line.startswith("Index: "):
        return True
    if line.startswith("--- ") and idx + 1 < len(lines) and lines[idx + 1].startswith("+++ "):
        return True
    return False


def _validate_headers(headers: dict[str, str], report: PatchReport) -> None:
    for required in MANDATORY_HEADERS:
        val = headers.get(required, "").strip()
        if not val:
            report.errors.append(f"missing mandatory header '{required}'")
            continue
        if val.lower() in _PLACEHOLDER_VALUES:
            report.errors.append(f"header '{required}' cannot use placeholder value {val!r}")

    upstream = headers.get("Upstream", "").strip()
    if upstream and upstream.lower() not in _PLACEHOLDER_VALUES:
        if not _URL_RE.match(upstream):
            m = _INTERNAL_ONLY_RE.match(upstream)
            if not m or not (m.group("reason") or "").strip():
                report.errors.append(
                    f"invalid 'Upstream' header {upstream!r}: expected an upstream PR/Issue URL "
                    "(https://...) or 'internal-only: <reason>'"
                )

    sunset_raw = headers.get("Sunset", "").strip()
    if sunset_raw and sunset_raw.lower() not in _PLACEHOLDER_VALUES:
        try:
            report.sunset = parse_sunset(sunset_raw)
        except ValueError as exc:
            report.errors.append(str(exc))

    renewed_raw = headers.get("Renewed-Until", "").strip()
    if renewed_raw:
        if not _ISO_DATE_RE.match(renewed_raw):
            report.errors.append(
                f"invalid 'Renewed-Until' header {renewed_raw!r}: expected YYYY-MM-DD date"
            )
        else:
            try:
                report.renewed_until = date.fromisoformat(renewed_raw)
            except ValueError as exc:
                report.errors.append(f"invalid 'Renewed-Until' calendar date {renewed_raw!r}: {exc}")


def _clean_diff_path(raw: str) -> str:
    path = raw.strip().split("\t", 1)[0]
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _parse_unified_diff(lines: list[str], start_idx: int, report: PatchReport) -> None:
    """Validate unified diff structure and compute non-blank added/modified LoC."""
    if start_idx >= len(lines):
        report.errors.append("patch contains no unified diff section")
        return

    i = start_idx
    n = len(lines)
    in_file = False
    file_has_hunk = False
    has_change_line = False
    in_hunk = False
    old_expected = 0
    new_expected = 0
    old_seen = 0
    new_seen = 0
    hunk_header_line = 0

    def finish_hunk(line_no: int) -> None:
        nonlocal in_hunk
        if not in_hunk:
            return
        if old_seen != old_expected or new_seen != new_expected:
            report.errors.append(
                f"malformed hunk at line {hunk_header_line} (ended near line {line_no}): "
                f"expected -{old_expected}/+{new_expected} lines, got -{old_seen}/+{new_seen}"
            )
        in_hunk = False

    def finish_file(line_no: int) -> None:
        nonlocal in_file, file_has_hunk
        if in_file and not file_has_hunk:
            report.errors.append(f"malformed diff near line {line_no}: file header has no @@ hunk")
        in_file = False
        file_has_hunk = False

    while i < n:
        line = lines[i]
        lineno = i + 1

        if in_hunk:
            if old_seen == old_expected and new_seen == new_expected:
                if line.startswith("\\ "):
                    i += 1
                    continue
                in_hunk = False
            else:
                if line.startswith("+") and not line.startswith("+++ "):
                    new_seen += 1
                    has_change_line = True
                    report.added_lines_total += 1
                    if line[1:].strip():
                        report.loc += 1
                    i += 1
                    continue
                if line.startswith("-") and not line.startswith("--- "):
                    old_seen += 1
                    has_change_line = True
                    if line[1:].strip():
                        report.removed_lines_non_blank += 1
                    i += 1
                    continue
                if line.startswith(" "):
                    old_seen += 1
                    new_seen += 1
                    i += 1
                    continue
                if line.startswith("\\ "):
                    i += 1
                    continue
                if line.startswith(("@@ ", "diff --git ", "--- ")):
                    finish_hunk(lineno)
                    # re-process this line outside hunk
                    continue
                report.errors.append(
                    f"malformed diff line {lineno} inside hunk starting at line {hunk_header_line}: "
                    f"unexpected prefix in {line[:40]!r}"
                )
                in_hunk = False
                i += 1
                continue

        if line == "GIT binary patch" or (line.startswith("Binary files ") and line.endswith(" differ")):
            report.errors.append(f"line {lineno}: binary diffs are forbidden in overlay patches")
            i += 1
            continue

        if line.startswith("diff --git "):
            finish_hunk(lineno)
            finish_file(lineno)
            i += 1
            continue

        if line.startswith((
            "index ",
            "old mode ",
            "new mode ",
            "deleted file mode ",
            "new file mode ",
            "similarity index ",
            "dissimilarity index ",
            "rename from ",
            "rename to ",
            "copy from ",
            "copy to ",
            "Index: ",
            "===",
        )):
            i += 1
            continue

        if line.startswith("--- "):
            finish_hunk(lineno)
            finish_file(lineno)
            if i + 1 >= n or not lines[i + 1].startswith("+++ "):
                report.errors.append(f"malformed diff at line {lineno}: '--- ' not followed by '+++ '")
                i += 1
                continue
            old_path = _clean_diff_path(line[4:])
            new_path = _clean_diff_path(lines[i + 1][4:])
            touched = new_path if new_path != "/dev/null" else old_path
            if touched and touched not in report.files_touched:
                report.files_touched.append(touched)
            in_file = True
            file_has_hunk = False
            i += 2
            continue

        if line.startswith("+++ "):
            report.errors.append(f"malformed diff at line {lineno}: stray '+++ ' without preceding '--- '")
            i += 1
            continue

        if line.startswith("@@ "):
            finish_hunk(lineno)
            if not in_file:
                report.errors.append(f"malformed diff at line {lineno}: '@@' hunk before '--- '/'+++ ' headers")
                i += 1
                continue
            m = _HUNK_RE.match(line)
            if not m:
                report.errors.append(f"malformed hunk header at line {lineno}: {line!r}")
                i += 1
                continue
            old_expected = int(m.group("old_count")) if m.group("old_count") is not None else 1
            new_expected = int(m.group("new_count")) if m.group("new_count") is not None else 1
            old_seen = 0
            new_seen = 0
            hunk_header_line = lineno
            in_hunk = True
            file_has_hunk = True
            report.hunk_count += 1
            i += 1
            continue

        if line == "" or line.startswith("-- "):
            # Trailing blank line or git format-patch signature separator ("-- \n2.x.y")
            if line.startswith("-- "):
                break
            i += 1
            continue

        report.errors.append(f"malformed diff at line {lineno}: unexpected line outside hunk {line[:40]!r}")
        i += 1

    finish_hunk(n)
    finish_file(n)

    if report.hunk_count == 0:
        report.errors.append("patch contains no unified diff hunks")
    elif not has_change_line:
        report.errors.append("patch is an empty diff (no '+' or '-' change lines)")


def lint_patch_file(path: Path | str) -> PatchReport:
    """Parse and lint a single ``.patch`` file."""
    patch_path = Path(path)
    raw_bytes = patch_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    report = PatchReport(path=str(patch_path), name=patch_path.name, sha256=digest)

    if not raw_bytes.strip():
        report.errors.append("patch file is empty")
        return report

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        report.errors.append(f"patch is not valid UTF-8 text: {exc}")
        return report

    lines = text.splitlines()

    # Locate diff start and parse metadata headers appearing before it.
    diff_start = len(lines)
    for idx in range(len(lines)):
        if _is_diff_start(lines, idx):
            diff_start = idx
            break

    seen_keys: set[str] = set()
    for idx in range(diff_start):
        line = lines[idx].strip()
        if not line or line == "---":
            continue
        m = _HEADER_RE.match(lines[idx])
        if not m:
            continue
        key = _canonical_header_key(m.group("key"))
        val = m.group("value").strip()
        if key in MANDATORY_HEADERS and key in seen_keys:
            report.errors.append(f"duplicate mandatory header '{key}' at line {idx + 1}")
        seen_keys.add(key)
        report.headers[key] = val

    _validate_headers(report.headers, report)
    _parse_unified_diff(lines, diff_start, report)
    return report


def lint_target_dir(
    target_dir: Path | str,
    *,
    max_loc: int = MAX_LOC_PER_TARGET,
    target_name: str | None = None,
) -> TargetLintReport:
    """Lint all ``*.patch`` files in one ``patches/<target>/`` directory."""
    directory = Path(target_dir)
    name = target_name or directory.name
    result = TargetLintReport(target=name, directory=str(directory), max_loc=max_loc)
    if not directory.exists():
        result.errors.append(f"patches target directory does not exist: {directory}")
        return result
    if not directory.is_dir():
        result.errors.append(f"patches target path is not a directory: {directory}")
        return result

    patch_files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix == ".patch")
    for pf in patch_files:
        result.patches.append(lint_patch_file(pf))

    if result.total_loc > max_loc:
        breakdown = ", ".join(f"{p.name}={p.loc}" for p in result.patches)
        result.errors.append(
            f"target '{name}' cumulative patch budget exceeded: {result.total_loc} non-blank "
            f"added/modified LoC > {max_loc} cap ({breakdown}). Convert changes into an upstream "
            "PR or migrate into packages/yeto-miles-plugins/."
        )
    return result


def lint_patches_root(
    patches_root: Path | str,
    *,
    max_loc: int = MAX_LOC_PER_TARGET,
) -> list[TargetLintReport]:
    """Lint every ``patches/<target>/`` subdirectory under ``patches_root``."""
    root = Path(patches_root)
    if not root.exists():
        raise FileNotFoundError(f"patches root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"patches root is not a directory: {root}")

    direct_patches = sorted(p for p in root.iterdir() if p.is_file() and p.suffix == ".patch")
    subdirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))

    reports: list[TargetLintReport] = []
    if direct_patches:
        reports.append(lint_target_dir(root, max_loc=max_loc))
    for subdir in subdirs:
        reports.append(lint_target_dir(subdir, max_loc=max_loc))
    return reports


def _format_human(reports: list[TargetLintReport]) -> str:
    if not reports:
        return "[patch-lint] OK: no patch targets found (0 patches, 0 LoC)"
    lines: list[str] = []
    for rep in reports:
        status = "OK" if rep.ok else "FAIL"
        lines.append(
            f"[patch-lint] {status} target={rep.target} patches={len(rep.patches)} "
            f"loc={rep.total_loc}/{rep.max_loc}"
        )
        for p in rep.patches:
            p_status = "ok" if p.ok else "FAIL"
            lines.append(
                f"  - {p.name}: {p_status} loc={p.loc} sha256={p.sha256[:12]} "
                f"sunset={p.headers.get('Sunset', '?')} owner={p.headers.get('Owner', '?')}"
            )
            for err in p.errors:
                lines.append(f"      ERROR: {err}")
        for err in rep.errors:
            lines.append(f"  ERROR: {err}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate overlay patch governance headers, diff syntax, and <=300 LoC budget."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Patch file(s), target dir (patches/<target>), or patches root dir (default: patches).",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Explicitly lint a single patches/<target> directory.",
    )
    parser.add_argument(
        "--max-loc",
        type=int,
        default=MAX_LOC_PER_TARGET,
        help=f"Maximum cumulative non-blank added/modified LoC per target (default: {MAX_LOC_PER_TARGET}).",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report to stdout.")
    args = parser.parse_args(argv)

    reports: list[TargetLintReport] = []
    if args.target_dir is not None:
        reports.append(lint_target_dir(args.target_dir, max_loc=args.max_loc))
    else:
        targets = args.paths or [Path("patches")]
        for item in targets:
            if item.is_file():
                p_rep = lint_patch_file(item)
                t_rep = TargetLintReport(
                    target=item.parent.name,
                    directory=str(item.parent),
                    max_loc=args.max_loc,
                    patches=[p_rep],
                )
                if t_rep.total_loc > args.max_loc:
                    t_rep.errors.append(
                        f"patch '{p_rep.name}' exceeds LoC budget: {t_rep.total_loc} > {args.max_loc}. "
                        "Convert to an upstream PR or migrate into packages/yeto-miles-plugins/."
                    )
                reports.append(t_rep)
            elif item.is_dir():
                reports.extend(lint_patches_root(item, max_loc=args.max_loc))
            else:
                bad = TargetLintReport(
                    target=item.name,
                    directory=str(item),
                    max_loc=args.max_loc,
                    errors=[f"path does not exist: {item}"],
                )
                reports.append(bad)

    overall_ok = all(r.ok for r in reports)
    if args.json:
        payload = {
            "ok": overall_ok,
            "max_loc": args.max_loc,
            "targets": [r.to_dict() for r in reports],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        stream = sys.stdout if overall_ok else sys.stderr
        print(_format_human(reports), file=stream)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
