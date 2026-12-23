#!/usr/bin/env python3
"""Governance checker for frozen customer delivery targets (``customer_frozen``).

Enforces the read-only frozen customer delivery SOP:
- Frozen delivery lockfiles live under
  ``docker/miles-overlay/customers/<slug>-<YYYYMMDD>.lock.json`` and carry
  ``lineage_kind: "customer_frozen"`` and
  ``customer.delivery_ref: "customer/<slug>-<YYYYMMDD>"``.
- Base image MUST be pinned by immutable ``@sha256:<64hex>`` digest.
- Once frozen, a customer target MUST NOT receive:
  * unauthorized base image upgrades,
  * general platform plugin version/hook upgrades or extra feature wheels,
  * unwhitelisted patches or general feature flags.
- Reusable improvements belong on the upstream tracking line
  (``upstream_overlay`` / ``packages/yeto-miles-plugins/``), never on a
  ``customer_frozen`` target.

Stdlib only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

LOCK_FILENAME_RE = re.compile(r"^(?P<slug>[a-z0-9][a-z0-9-]*)-(?P<date>\d{8})\.lock\.json$")
DELIVERY_REF_RE = re.compile(r"^customer/(?P<slug>[a-z0-9][a-z0-9-]*)-(?P<date>\d{8})$")
SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
BASE_IMAGE_DIGEST_RE = re.compile(r"^[^\s@]+@(?P<digest>sha256:[0-9a-f]{64})$")


@dataclass
class FrozenCheckReport:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    checked_files: list[str] = field(default_factory=list)

    def fail(self, message: str) -> None:
        self.ok = False
        self.errors.append(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_files": list(self.checked_files),
            "errors": list(self.errors),
        }


def extract_pinned_base_digest(lock: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return ``(digest, error_message)`` from a lock's ``base_image`` field."""
    base = lock.get("base_image")
    if isinstance(base, str):
        m = BASE_IMAGE_DIGEST_RE.match(base.strip())
        if not m:
            return None, f"base_image {base!r} must be pinned with '@sha256:<64-hex>'"
        return m.group("digest"), None
    if isinstance(base, dict):
        ref = base.get("ref")
        if isinstance(ref, str) and ref.strip():
            m = BASE_IMAGE_DIGEST_RE.match(ref.strip())
            if not m:
                return None, f"base_image.ref {ref!r} must be pinned with '@sha256:<64-hex>'"
            digest = m.group("digest")
            declared = base.get("manifest_digest")
            if declared and declared != digest:
                return None, f"base_image.manifest_digest ({declared}) does not match base_image.ref ({digest})"
            return digest, None
        digest = base.get("manifest_digest")
        repo = base.get("repository") or base.get("name")
        if not repo or not isinstance(repo, str):
            return None, "base_image must specify 'repository' (or 'name') and 'manifest_digest'"
        if not isinstance(digest, str) or not SHA256_DIGEST_RE.match(digest):
            return None, f"base_image.manifest_digest {digest!r} must be 'sha256:<64-hex>'"
        return digest, None
    return None, "missing or invalid 'base_image' entry"


def _whitelist_map(customer: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Parse ``customer.allowed_patches`` into ``{patch_name: entry_dict}``."""
    errors: list[str] = []
    raw = customer.get("allowed_patches", [])
    if not isinstance(raw, list):
        return {}, ["customer.allowed_patches must be a list"]
    out: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(raw):
        if isinstance(item, str):
            name = item.strip()
            if not name:
                errors.append(f"customer.allowed_patches[{idx}] must be non-empty")
                continue
            out[name] = {"name": name}
        elif isinstance(item, dict):
            name = str(item.get("name", "")).strip()
            if not name:
                errors.append(f"customer.allowed_patches[{idx}] is missing 'name'")
                continue
            out[name] = dict(item)
        else:
            errors.append(f"customer.allowed_patches[{idx}] must be a patch name string or object")
    return out, errors


def _declared_patch_names(lock: dict[str, Any]) -> list[str]:
    patches = lock.get("patches")
    if isinstance(patches, list):
        names: list[str] = []
        for item in patches:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict) and item.get("name"):
                names.append(str(item["name"]))
        return sorted(names)
    if isinstance(patches, dict):
        items = patches.get("files") or patches.get("allow") or []
        if isinstance(items, list):
            return sorted(str(x["name"] if isinstance(x, dict) else x) for x in items)
    return []


def validate_frozen_lock(lock: dict[str, Any], *, filename: str | None = None) -> FrozenCheckReport:
    """Validate the schema and read-only invariants of a ``customer_frozen`` lock."""
    report = FrozenCheckReport()
    label = filename or "<lock>"
    report.checked_files.append(label)

    if lock.get("lineage_kind") != "customer_frozen":
        report.fail(
            f"{label}: lineage_kind must be 'customer_frozen', got {lock.get('lineage_kind')!r}"
        )

    customer = lock.get("customer")
    if not isinstance(customer, dict):
        report.fail(f"{label}: missing 'customer' metadata object")
        return report

    slug = str(customer.get("slug", "")).strip()
    date_str = str(customer.get("date", "")).strip()
    delivery_ref = str(customer.get("delivery_ref", "")).strip()

    if not slug or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug):
        report.fail(f"{label}: customer.slug {slug!r} must match [a-z0-9][a-z0-9-]*")

    try:
        datetime.strptime(date_str, "%Y%m%d")
    except ValueError:
        report.fail(f"{label}: customer.date {date_str!r} must be a valid YYYYMMDD date")

    expected_ref = f"customer/{slug}-{date_str}"
    if not DELIVERY_REF_RE.match(delivery_ref) or delivery_ref != expected_ref:
        report.fail(
            f"{label}: customer.delivery_ref {delivery_ref!r} must equal {expected_ref!r}"
        )

    if filename is not None:
        base_name = Path(filename).name
        m = LOCK_FILENAME_RE.match(base_name)
        if not m:
            report.fail(
                f"{label}: frozen customer lock filename must match '<slug>-<YYYYMMDD>.lock.json'"
            )
        elif m.group("slug") != slug or m.group("date") != date_str:
            report.fail(
                f"{label}: filename slug/date ({m.group('slug')}-{m.group('date')}) does not match "
                f"customer metadata ({slug}-{date_str})"
            )

    if customer.get("frozen") is not True:
        report.fail(f"{label}: customer.frozen must be explicitly true for read-only delivery targets")

    if customer.get("allow_general_features") is True:
        report.fail(
            f"{label}: customer.allow_general_features=true is forbidden on customer_frozen targets; "
            "submit general platform features to the upstream tracking line (upstream_overlay)"
        )

    baseline_source = str(customer.get("baseline_source", "")).strip()
    if not baseline_source:
        report.fail(f"{label}: customer.baseline_source is required")

    _digest, digest_err = extract_pinned_base_digest(lock)
    if digest_err:
        report.fail(f"{label}: {digest_err}")

    whitelist, wl_errs = _whitelist_map(customer)
    for err in wl_errs:
        report.fail(f"{label}: {err}")

    for patch_name in _declared_patch_names(lock):
        if patch_name not in whitelist:
            report.fail(
                f"{label}: patch {patch_name!r} is not registered in customer.allowed_patches; "
                "submit general changes to the upstream tracking line instead of mutating a frozen customer target"
            )

    plugins = lock.get("plugins")
    if isinstance(plugins, dict):
        if plugins.get("general_features") or plugins.get("unapproved_hooks"):
            report.fail(
                f"{label}: general plugin feature additions are forbidden on customer_frozen targets; "
                "submit them to the upstream tracking line (upstream_overlay / packages/yeto-miles-plugins)"
            )

    return report


def check_frozen_modification(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    filename: str | None = None,
    allow_emergency_hotfix: bool = False,
) -> FrozenCheckReport:
    """Validate a proposed change from ``baseline`` to ``candidate`` on a frozen customer lock."""
    label = filename or "<lock>"
    report = validate_frozen_lock(candidate, filename=filename)

    if baseline.get("lineage_kind") != "customer_frozen":
        return report

    if candidate.get("lineage_kind") != "customer_frozen":
        report.fail(
            f"{label}: cannot downgrade or change lineage_kind away from 'customer_frozen'"
        )

    base_cust = baseline.get("customer") or {}
    cand_cust = candidate.get("customer") or {}
    for immutable_key in ("slug", "date", "delivery_ref", "baseline_source"):
        if base_cust.get(immutable_key) != cand_cust.get(immutable_key):
            report.fail(
                f"{label}: immutable customer field '{immutable_key}' changed "
                f"({base_cust.get(immutable_key)!r} -> {cand_cust.get(immutable_key)!r}); "
                "cut a new customer/<slug>-<YYYYMMDD> delivery instead"
            )

    base_digest, _ = extract_pinned_base_digest(baseline)
    cand_digest, _ = extract_pinned_base_digest(candidate)
    if base_digest != cand_digest:
        report.fail(
            f"{label}: unauthorized base_image digest upgrade on customer_frozen target "
            f"({base_digest} -> {cand_digest}). Base image upgrades belong on the upstream tracking "
            "line (upstream_overlay) or a new dated customer delivery."
        )

    base_plugins = baseline.get("plugins") or {}
    cand_plugins = candidate.get("plugins") or {}
    if base_plugins != cand_plugins:
        report.fail(
            f"{label}: unauthorized plugin change on customer_frozen target "
            f"({base_plugins!r} -> {cand_plugins!r}). Submit general plugin features to the "
            "upstream tracking line (upstream_overlay / packages/yeto-miles-plugins)."
        )

    if (baseline.get("extra_wheels") or []) != (candidate.get("extra_wheels") or []):
        report.fail(
            f"{label}: unauthorized extra_wheels change on customer_frozen target; "
            "submit general dependency changes to the upstream tracking line."
        )

    base_wl, _ = _whitelist_map(base_cust)
    cand_wl, _ = _whitelist_map(cand_cust)
    added_wl = sorted(set(cand_wl) - set(base_wl))
    removed_wl = sorted(set(base_wl) - set(cand_wl))

    if removed_wl:
        report.fail(
            f"{label}: removing previously frozen whitelisted patches {removed_wl} is not allowed"
        )

    for patch_name in added_wl:
        entry = cand_wl[patch_name]
        scope = str(entry.get("scope", "")).strip()
        incident = str(entry.get("incident") or entry.get("reason") or "").strip()
        if not allow_emergency_hotfix or scope != "customer_bugfix" or not incident:
            report.fail(
                f"{label}: adding patch {patch_name!r} to customer.allowed_patches on a "
                "customer_frozen target is rejected (requires --allow-emergency-hotfix, "
                "scope='customer_bugfix', and non-empty incident/reason; general features MUST "
                "go to the upstream tracking line)."
            )

    base_patches = set(_declared_patch_names(baseline))
    cand_patches = set(_declared_patch_names(candidate))
    for added in sorted(cand_patches - base_patches):
        if added not in cand_wl:
            report.fail(
                f"{label}: patch {added!r} is not in customer.allowed_patches; "
                "submit general changes to the upstream tracking line."
            )

    return report


def validate_frozen_manifest(
    manifest: dict[str, Any],
    lock: dict[str, Any],
    *,
    label: str = "overlay-manifest.json",
) -> FrozenCheckReport:
    """Verify a built ``overlay-manifest.json`` conforms to its ``customer_frozen`` lock."""
    report = validate_frozen_lock(lock, filename=None)
    report.checked_files = [label]

    if manifest.get("lineage_kind") != "customer_frozen":
        report.fail(
            f"{label}: manifest lineage_kind must be 'customer_frozen', got {manifest.get('lineage_kind')!r}"
        )

    lock_digest, _ = extract_pinned_base_digest(lock)
    if lock_digest and manifest.get("base_image_digest") != lock_digest:
        report.fail(
            f"{label}: unauthorized base_image_digest in manifest "
            f"({manifest.get('base_image_digest')!r} != locked {lock_digest!r}); "
            "base upgrades must happen on the upstream tracking line"
        )

    lock_plugins = lock.get("plugins") or {}
    pinned_version = lock_plugins.get("version")
    if pinned_version and manifest.get("plugins_version") != pinned_version:
        report.fail(
            f"{label}: unauthorized plugins_version change in manifest "
            f"({manifest.get('plugins_version')!r} != locked {pinned_version!r}); "
            "submit general plugin features to the upstream tracking line"
        )
    pinned_sha = lock_plugins.get("sha256")
    if pinned_sha and manifest.get("plugins_sha256") != pinned_sha:
        report.fail(
            f"{label}: unauthorized plugins_sha256 change in manifest "
            f"({manifest.get('plugins_sha256')!r} != locked {pinned_sha!r})"
        )

    lock_cust = lock.get("customer") or {}
    man_cust = manifest.get("customer") or {}
    if man_cust.get("delivery_ref") != lock_cust.get("delivery_ref"):
        report.fail(
            f"{label}: customer.delivery_ref mismatch "
            f"({man_cust.get('delivery_ref')!r} != {lock_cust.get('delivery_ref')!r})"
        )

    wl, _ = _whitelist_map(lock_cust)
    for patch in manifest.get("patches") or []:
        name = str(patch.get("name", ""))
        if name not in wl:
            report.fail(
                f"{label}: patch {name!r} in overlay manifest is not registered in "
                "customer.allowed_patches; submit general changes to the upstream tracking line"
            )
            continue
        expected_sha = wl[name].get("sha256")
        if expected_sha and patch.get("sha256") != expected_sha:
            report.fail(
                f"{label}: patch {name!r} sha256 mismatch "
                f"({patch.get('sha256')!r} != whitelisted {expected_sha!r})"
            )

    return report


def check_git_diff(
    repo: Path,
    base_ref: str,
    head_ref: str,
    *,
    customers_rel: str = "docker/miles-overlay/customers",
    allow_emergency_hotfix: bool = False,
) -> FrozenCheckReport:
    """Check all git changes under ``customers_rel`` between ``base_ref`` and ``head_ref``."""
    report = FrozenCheckReport()
    diff_out = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-status", "--no-renames", base_ref, head_ref, "--", customers_rel],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    for row in diff_out:
        status, rel_path = row.split("\t", 1)
        if not rel_path.endswith(".lock.json"):
            continue
        report.checked_files.append(rel_path)
        if status == "D":
            report.fail(f"{rel_path}: deleting an immutable customer_frozen lockfile is forbidden")
            continue
        head_raw = subprocess.run(
            ["git", "-C", str(repo), "show", f"{head_ref}:{rel_path}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        cand = json.loads(head_raw)
        if status == "A":
            sub = validate_frozen_lock(cand, filename=rel_path)
        else:
            base_raw = subprocess.run(
                ["git", "-C", str(repo), "show", f"{base_ref}:{rel_path}"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            base = json.loads(base_raw)
            sub = check_frozen_modification(
                base,
                cand,
                filename=rel_path,
                allow_emergency_hotfix=allow_emergency_hotfix,
            )
        for err in sub.errors:
            report.fail(err)

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce read-only frozen customer delivery discipline (customer_frozen)."
    )
    parser.add_argument(
        "--customers-dir",
        type=Path,
        default=None,
        help="Validate every *.lock.json file inside this directory.",
    )
    parser.add_argument("--lock", type=Path, default=None, help="Single frozen customer lockfile to validate.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Built overlay-manifest.json to validate against --lock.",
    )
    parser.add_argument("--baseline", type=Path, default=None, help="Baseline frozen customer lockfile.")
    parser.add_argument("--candidate", type=Path, default=None, help="Candidate modified frozen customer lockfile.")
    parser.add_argument("--git-base", default=None, help="Git base ref for CI diff validation.")
    parser.add_argument("--git-head", default=None, help="Git head ref for CI diff validation.")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Git repository root for --git-base/--git-head.")
    parser.add_argument(
        "--customers-rel",
        default="docker/miles-overlay/customers",
        help="Customers directory path relative to --repo.",
    )
    parser.add_argument(
        "--allow-emergency-hotfix",
        action="store_true",
        help="Permit adding a customer_bugfix patch entry with an explicit incident/reason.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if args.git_base and args.git_head:
        report = check_git_diff(
            args.repo,
            args.git_base,
            args.git_head,
            customers_rel=args.customers_rel,
            allow_emergency_hotfix=args.allow_emergency_hotfix,
        )
    elif args.baseline and args.candidate:
        report = check_frozen_modification(
            json.loads(args.baseline.read_text()),
            json.loads(args.candidate.read_text()),
            filename=args.candidate.name,
            allow_emergency_hotfix=args.allow_emergency_hotfix,
        )
    elif args.lock and args.manifest:
        report = validate_frozen_manifest(
            json.loads(args.manifest.read_text()),
            json.loads(args.lock.read_text()),
            label=str(args.manifest),
        )
    elif args.lock:
        report = validate_frozen_lock(json.loads(args.lock.read_text()), filename=args.lock.name)
    else:
        customers_dir = args.customers_dir or Path(__file__).resolve().parent
        report = FrozenCheckReport()
        for lock_path in sorted(customers_dir.glob("*.lock.json")):
            sub = validate_frozen_lock(json.loads(lock_path.read_text()), filename=lock_path.name)
            report.checked_files.append(str(lock_path))
            for err in sub.errors:
                report.fail(err)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        if report.ok:
            print(
                f"[customer-frozen] OK ({len(report.checked_files)} target(s) checked)"
            )
        else:
            for err in report.errors:
                print(f"[customer-frozen] FAIL: {err}", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
