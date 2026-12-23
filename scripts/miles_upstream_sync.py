#!/usr/bin/env python3
"""Periodic upstream sync and Sunset lifecycle auditor for overlay patches.

Tests ``patches/<target>/*.patch`` in lexicographical order against a target
upstream ``radixark/miles`` git ref inside an isolated temporary git worktree
(never mutating the source repository), classifies every patch as:

* ``clean`` — applies cleanly with a non-empty diff;
* ``upstream_landed`` — already absorbed into the upstream ref (reverse check
  succeeds or 3-way/forward apply yields an empty diff); recommended for
  deletion;
* ``conflict`` — does not apply cleanly and is not already landed;
* ``lint_error`` — failed ``docker/miles-overlay/patch_lint.py`` validation.

Also evaluates every patch's ``Sunset`` header (calendar date ``YYYY-MM-DD`` or
target upstream version, honoring explicit ``Renewed-Until: YYYY-MM-DD``),
emits both structured JSON and a human-readable cleanup summary, and returns
non-zero in ``--strict`` mode when overdue ``Sunset`` patches, conflicts, or
lint violations exist.

Stdlib only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_OVERLAY_DIR = _REPO_ROOT / "docker" / "miles-overlay"
if str(_OVERLAY_DIR) not in sys.path:
    sys.path.insert(0, str(_OVERLAY_DIR))

import patch_lint  # noqa: E402


@dataclass
class PatchSyncResult:
    target: str
    name: str
    path: str
    sha256: str
    status: str  # clean | conflict | upstream_landed | lint_error
    detail: str
    loc: int
    owner: str
    upstream: str
    sunset: str
    renewed_until: str | None
    sunset_overdue: bool
    sunset_reason: str | None
    retirement_recommended: bool
    recommended_action: str
    lint_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "name": self.name,
            "path": self.path,
            "sha256": self.sha256,
            "status": self.status,
            "detail": self.detail,
            "loc": self.loc,
            "owner": self.owner,
            "upstream": self.upstream,
            "sunset": self.sunset,
            "renewed_until": self.renewed_until,
            "sunset_overdue": self.sunset_overdue,
            "sunset_reason": self.sunset_reason,
            "retirement_recommended": self.retirement_recommended,
            "recommended_action": self.recommended_action,
            "lint_errors": list(self.lint_errors),
        }


@dataclass
class SyncAuditReport:
    repo: str
    ref: str
    resolved_commit: str
    today: str
    target_version: str | None
    strict: bool
    patches: list[PatchSyncResult] = field(default_factory=list)
    budget_errors: list[str] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        out = {"clean": 0, "conflict": 0, "upstream_landed": 0, "lint_error": 0}
        for p in self.patches:
            out[p.status] = out.get(p.status, 0) + 1
        return out

    @property
    def overdue_patches(self) -> list[PatchSyncResult]:
        return [p for p in self.patches if p.sunset_overdue]

    @property
    def cleanup_candidates(self) -> list[PatchSyncResult]:
        return [p for p in self.patches if p.retirement_recommended]

    @property
    def strict_failures(self) -> list[str]:
        failures: list[str] = list(self.budget_errors)
        for p in self.patches:
            if p.sunset_overdue:
                failures.append(
                    f"expired Sunset: {p.path} (owner={p.owner}, sunset={p.sunset}, reason={p.sunset_reason})"
                )
            if p.status == "lint_error":
                failures.append(f"lint error: {p.path}: {'; '.join(p.lint_errors)}")
            elif p.status == "conflict":
                failures.append(f"conflict against {self.ref}: {p.path}: {p.detail}")
        return failures

    @property
    def ok(self) -> bool:
        if self.strict:
            return len(self.strict_failures) == 0
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "strict": self.strict,
            "repo": self.repo,
            "ref": self.ref,
            "resolved_commit": self.resolved_commit,
            "today": self.today,
            "target_version": self.target_version,
            "counts": self.counts,
            "budget_errors": list(self.budget_errors),
            "overdue_patches": [
                {
                    "path": p.path,
                    "name": p.name,
                    "owner": p.owner,
                    "sunset": p.sunset,
                    "renewed_until": p.renewed_until,
                    "reason": p.sunset_reason,
                }
                for p in self.overdue_patches
            ],
            "cleanup_candidates": [
                {
                    "path": p.path,
                    "name": p.name,
                    "status": p.status,
                    "owner": p.owner,
                    "sunset": p.sunset,
                    "sunset_overdue": p.sunset_overdue,
                    "recommended_action": p.recommended_action,
                }
                for p in self.cleanup_candidates
            ],
            "strict_failures": self.strict_failures,
            "patches": [p.to_dict() for p in self.patches],
        }


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": "yeto-sync-audit",
            "GIT_AUTHOR_EMAIL": "sync-audit@yeto.local",
            "GIT_COMMITTER_NAME": "yeto-sync-audit",
            "GIT_COMMITTER_EMAIL": "sync-audit@yeto.local",
        }
    )
    return env


def _evaluate_sunset(
    patch_rep: patch_lint.PatchReport,
    *,
    today: date,
    target_version: str | None,
) -> tuple[bool, str | None]:
    """Return ``(is_overdue, reason)`` for a parsed patch's ``Sunset`` header."""
    sunset = patch_rep.sunset
    if sunset is None:
        return False, None

    if patch_rep.renewed_until is not None:
        if patch_rep.renewed_until >= today:
            return False, None
        return True, (
            f"Renewed-Until {patch_rep.renewed_until.isoformat()} is earlier than {today.isoformat()}"
        )

    if sunset.kind == "date" and sunset.sunset_date is not None:
        if sunset.sunset_date < today:
            return True, (
                f"Sunset date {sunset.sunset_date.isoformat()} is earlier than {today.isoformat()}"
            )
        return False, None

    if sunset.kind == "version" and sunset.version_tuple is not None and target_version:
        target_tup = patch_lint.parse_version_tuple(target_version)
        if target_tup is not None and target_tup >= sunset.version_tuple:
            return True, (
                f"target upstream version {target_version} reached Sunset version {sunset.raw}"
            )
    return False, None


def _test_patch_in_worktree(worktree: Path, patch_path: Path, env: dict[str, str]) -> tuple[str, str]:
    """Classify one patch as ``clean``, ``upstream_landed``, or ``conflict``."""
    resolved = str(patch_path.resolve())

    def _run(*git_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(worktree), *git_args],
            capture_output=True,
            text=True,
            env=env,
        )

    def _reset_worktree() -> None:
        _run("reset", "--hard", "HEAD")
        _run("clean", "-fd")

    # 1. Try direct forward apply check.
    fwd_chk = _run("apply", "--check", resolved)
    if fwd_chk.returncode == 0:
        applied = _run("apply", resolved)
        if applied.returncode != 0:
            _reset_worktree()
            return "conflict", applied.stderr.strip() or "git apply failed after --check succeeded"
        status = _run("status", "--porcelain").stdout.strip()
        if not status:
            return "upstream_landed", "patch applied cleanly with empty working-tree diff"
        # Snapshot into the temporary detached worktree so later patches in the
        # queue see the cumulative state.
        _run("add", "-A")
        _run("commit", "-q", "-m", f"audit-apply {patch_path.name}")
        return "clean", "applies cleanly"

    # 2. Direct forward check failed; check if the patch is already applied in the tree.
    rev_chk = _run("apply", "--reverse", "--check", resolved)
    if rev_chk.returncode == 0:
        return "upstream_landed", "reverse check succeeded; changes are already present in upstream ref"

    # 3. Try 3-way apply (handles upstream landing or clean merge with shifted context when index hashes exist).
    three_way = _run("apply", "--3way", resolved)
    if three_way.returncode == 0:
        status = _run("status", "--porcelain").stdout.strip()
        if not status:
            return "upstream_landed", "3-way merge yielded empty diff; changes already present in upstream ref"
        _run("add", "-A")
        _run("commit", "-q", "-m", f"audit-3way {patch_path.name}")
        return "clean", "applies cleanly via 3-way merge"

    _reset_worktree()
    detail = fwd_chk.stderr.strip() or three_way.stderr.strip() or "patch failed to apply"
    return "conflict", detail


def _discover_target_dirs(patches_dir: Path, target_filter: str | None) -> list[tuple[str, Path]]:
    if not patches_dir.exists():
        raise FileNotFoundError(f"patches directory does not exist: {patches_dir}")
    direct = sorted(p for p in patches_dir.iterdir() if p.is_file() and p.suffix == ".patch")
    subdirs = sorted(d for d in patches_dir.iterdir() if d.is_dir() and not d.name.startswith("."))

    targets: list[tuple[str, Path]] = []
    if target_filter:
        candidate = patches_dir / target_filter
        if candidate.is_dir():
            return [(target_filter, candidate)]
        if patches_dir.name == target_filter:
            return [(target_filter, patches_dir)]
        raise FileNotFoundError(f"patch target {target_filter!r} not found under {patches_dir}")

    if direct or not subdirs:
        targets.append((patches_dir.name, patches_dir))
    for sub in subdirs:
        targets.append((sub.name, sub))
    return targets


def audit_upstream_sync(
    repo: Path | str,
    ref: str,
    patches_dir: Path | str,
    *,
    target: str | None = None,
    today: date | None = None,
    target_version: str | None = None,
    max_loc: int = patch_lint.MAX_LOC_PER_TARGET,
    strict: bool = False,
) -> SyncAuditReport:
    """Audit all patches under ``patches_dir`` against ``repo`` at ``ref``."""
    repo_path = Path(repo).resolve()
    patches_path = Path(patches_dir).resolve()
    today_date = today or datetime.now(timezone.utc).date()
    inferred_version = target_version or (ref if patch_lint.parse_version_tuple(ref) is not None else None)
    env = _git_env()

    rev = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "--verify", f"{ref}^{{commit}}"],
        capture_output=True,
        text=True,
        env=env,
    )
    if rev.returncode != 0:
        raise RuntimeError(
            f"cannot resolve git ref {ref!r} in {repo_path}: {rev.stderr.strip()}"
        )
    commit_sha = rev.stdout.strip()

    report = SyncAuditReport(
        repo=str(repo_path),
        ref=ref,
        resolved_commit=commit_sha,
        today=today_date.isoformat(),
        target_version=inferred_version,
        strict=strict,
    )

    target_dirs = _discover_target_dirs(patches_path, target)

    for target_name, tdir in target_dirs:
        lint_rep = patch_lint.lint_target_dir(tdir, max_loc=max_loc, target_name=target_name)
        report.budget_errors.extend(lint_rep.errors)
        if not lint_rep.patches:
            continue

        wt_parent = Path(tempfile.mkdtemp(prefix="yeto-upstream-sync-"))
        worktree = wt_parent / "wt"
        try:
            add_wt = subprocess.run(
                ["git", "-C", str(repo_path), "worktree", "add", "--detach", str(worktree), commit_sha],
                capture_output=True,
                text=True,
                env=env,
            )
            if add_wt.returncode != 0:
                raise RuntimeError(
                    f"failed to create temporary git worktree at {commit_sha}: {add_wt.stderr.strip()}"
                )

            for p_rep in lint_rep.patches:
                overdue, overdue_reason = _evaluate_sunset(
                    p_rep, today=today_date, target_version=inferred_version
                )
                if not p_rep.ok:
                    status = "lint_error"
                    detail = "; ".join(p_rep.errors)
                else:
                    status, detail = _test_patch_in_worktree(worktree, Path(p_rep.path), env)

                retire = status == "upstream_landed" or overdue
                if status == "upstream_landed":
                    action = "delete (upstream_landed)"
                elif overdue:
                    action = "retire or renew (Sunset overdue)"
                elif status == "conflict":
                    action = "rebase, migrate to yeto-miles-plugins, or upstream PR"
                elif status == "lint_error":
                    action = "fix patch governance headers/format"
                else:
                    action = "keep"

                report.patches.append(
                    PatchSyncResult(
                        target=target_name,
                        name=p_rep.name,
                        path=p_rep.path,
                        sha256=p_rep.sha256,
                        status=status,
                        detail=detail,
                        loc=p_rep.loc,
                        owner=p_rep.headers.get("Owner", "<missing>"),
                        upstream=p_rep.headers.get("Upstream", "<missing>"),
                        sunset=p_rep.headers.get("Sunset", "<missing>"),
                        renewed_until=p_rep.renewed_until.isoformat() if p_rep.renewed_until else None,
                        sunset_overdue=overdue,
                        sunset_reason=overdue_reason,
                        retirement_recommended=retire,
                        recommended_action=action,
                        lint_errors=list(p_rep.errors),
                    )
                )
        finally:
            subprocess.run(
                ["git", "-C", str(repo_path), "worktree", "remove", "--force", str(worktree)],
                capture_output=True,
                env=env,
            )
            subprocess.run(
                ["git", "-C", str(repo_path), "worktree", "prune"],
                capture_output=True,
                env=env,
            )
            shutil.rmtree(wt_parent, ignore_errors=True)

    return report


def format_human_summary(report: SyncAuditReport) -> str:
    counts = report.counts
    lines = [
        f"[miles-upstream-sync] repo={report.repo} ref={report.ref} ({report.resolved_commit[:12]}) "
        f"today={report.today} strict={report.strict}",
        f"  summary: total={len(report.patches)} clean={counts['clean']} "
        f"upstream_landed={counts['upstream_landed']} conflict={counts['conflict']} "
        f"lint_error={counts['lint_error']} overdue={len(report.overdue_patches)}",
    ]
    for p in report.patches:
        overdue_tag = " [OVERDUE]" if p.sunset_overdue else ""
        lines.append(
            f"  - [{p.status}]{overdue_tag} {p.target}/{p.name} (loc={p.loc}, owner={p.owner}, "
            f"sunset={p.sunset}) -> {p.recommended_action}"
        )
        if p.detail and p.status != "clean":
            lines.append(f"      detail: {p.detail}")
        if p.sunset_reason:
            lines.append(f"      sunset: {p.sunset_reason}")

    if report.cleanup_candidates:
        lines.append("  cleanup candidates:")
        for c in report.cleanup_candidates:
            lines.append(
                f"    * {c.path} (status={c.status}, owner={c.owner}, sunset={c.sunset}) -> {c.recommended_action}"
            )

    if report.budget_errors:
        lines.append("  budget errors:")
        for err in report.budget_errors:
            lines.append(f"    * {err}")

    if report.strict and report.strict_failures:
        lines.append("  STRICT FAILURES:")
        for err in report.strict_failures:
            lines.append(f"    * {err}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit overlay patches against an upstream radixark/miles git ref and check Sunset expiry."
    )
    parser.add_argument("--repo", type=Path, required=True, help="Local upstream git repository path.")
    parser.add_argument("--ref", default="HEAD", help="Target upstream git ref/tag/commit (default: HEAD).")
    parser.add_argument(
        "--patches-dir",
        type=Path,
        default=_REPO_ROOT / "patches",
        help="Path to patches/ root or patches/<target> directory.",
    )
    parser.add_argument("--target", default=None, help="Optional single target name under --patches-dir.")
    parser.add_argument(
        "--today",
        default=None,
        help="Override current date (YYYY-MM-DD) for deterministic Sunset expiry evaluation.",
    )
    parser.add_argument(
        "--target-version",
        default=None,
        help="Upstream release version string (e.g. v0.3.0) for version-based Sunset checks.",
    )
    parser.add_argument("--max-loc", type=int, default=patch_lint.MAX_LOC_PER_TARGET)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any patch has an expired Sunset, conflict, lint error, or budget violation.",
    )
    parser.add_argument(
        "--fail-on-landed",
        action="store_true",
        help="Also exit non-zero in --strict mode if any upstream_landed patch has not been removed yet.",
    )
    parser.add_argument("--json", action="store_true", help="Print structured JSON report to stdout.")
    parser.add_argument("--json-out", type=Path, default=None, help="Also write JSON report to a file.")
    args = parser.parse_args(argv)

    today_date: date | None = None
    if args.today:
        try:
            today_date = date.fromisoformat(args.today)
        except ValueError as exc:
            print(f"[miles-upstream-sync] ERROR: invalid --today {args.today!r}: {exc}", file=sys.stderr)
            return 2

    try:
        report = audit_upstream_sync(
            args.repo,
            args.ref,
            args.patches_dir,
            target=args.target,
            today=today_date,
            target_version=args.target_version,
            max_loc=args.max_loc,
            strict=args.strict,
        )
    except Exception as exc:
        print(f"[miles-upstream-sync] ERROR: {exc}", file=sys.stderr)
        return 2

    payload = report.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(format_human_summary(report))

    if args.strict:
        if report.strict_failures:
            return 1
        if args.fail_on_landed and report.counts["upstream_landed"] > 0:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
