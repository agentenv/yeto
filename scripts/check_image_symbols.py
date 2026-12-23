#!/usr/bin/env python3
"""Standalone CI / image-onboarding symbol and CLI capability gate.

Runs ``yeto.rl.adapters.miles.capability_probe`` against the active Python
environment (typically inside a pinned upstream ``radixark/miles`` or Yeto
overlay container) and fails closed with a non-zero exit code when any
required symbol or CLI flag is missing, signature-incompatible, or backed by a
mock/stub object.

Examples:
    python scripts/check_image_symbols.py --profile upstream-v0.2.1 --json --strict
    python scripts/check_image_symbols.py --profile fabric-delta --strict
    python scripts/check_image_symbols.py --profile prm-v6-sglang --json
    python scripts/check_image_symbols.py --list-profiles
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from yeto.rl.adapters.miles.capability_probe import (  # noqa: E402
    CAPABILITY_CONTRACTS,
    CAPABILITY_PROFILES,
    ProbeReport,
    probe_capabilities,
    probe_profile,
)
from yeto.rl.adapters.miles.pins import MILES_OVERLAY_MANIFEST_PATH  # noqa: E402
from yeto.rl.adapters.miles.revision import load_overlay_manifest  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_image_symbols.py",
        description=(
            "Fail-closed Miles & SGLang real-symbol and CLI capability contract gate "
            "for upstream/overlay container images."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=sorted(CAPABILITY_PROFILES),
        default=None,
        help="Named capability profile to verify against the active Python environment.",
    )
    parser.add_argument(
        "--capability",
        action="append",
        default=[],
        metavar="NAME",
        help="Additional required capability name to verify (may be repeated).",
    )
    parser.add_argument(
        "--image-id",
        default=None,
        help="Image digest or identifier recorded in the report (defaults to overlay manifest or env).",
    )
    parser.add_argument(
        "--manifest",
        default=MILES_OVERLAY_MANIFEST_PATH,
        help=f"Path to overlay manifest JSON (default: {MILES_OVERLAY_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print structured JSON report to stdout.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Enable strict CI gate mode (enforces valid overlay manifest if present and "
            "fails on any missing required capability or mock/stub detection)."
        ),
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="List built-in capability profiles and contracts, then exit 0.",
    )
    return parser


def _detect_image_id(explicit: str | None, manifest: dict[str, Any] | None) -> str:
    if explicit:
        return explicit
    if manifest:
        for key in ("image_ref", "base_image", "base_image_digest", "upstream_miles_ref"):
            val = manifest.get(key)
            if val:
                return str(val)
    try:
        version = importlib.metadata.version("miles")
        if version:
            return f"miles=={version}"
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        mod = importlib.import_module("miles")
        ver = getattr(mod, "__version__", None)
        if ver:
            return f"miles=={ver}"
    except Exception:
        pass
    return "<active-env>"


def _format_human_report(
    report: ProbeReport,
    *,
    strict: bool,
    manifest_error: str | None = None,
) -> str:
    status = "PASS" if (report.ok and not (strict and manifest_error)) else "FAIL"
    lines = [
        f"[check_image_symbols] status={status} profile={report.profile or '<custom>'} "
        f"image={report.image_id} strict={strict}",
    ]
    if manifest_error:
        lines.append(f"  [MANIFEST-ERROR] {manifest_error}")
    for cap in report.capabilities:
        req_tag = "required" if cap.required else "optional"
        for check in cap.checks:
            if check.ok:
                badge = "PASS"
            elif check.status == "mock_rejected":
                badge = "MOCK-REJECTED"
            elif not cap.required:
                badge = "OPTIONAL-MISSING"
            else:
                badge = "FAIL"
            path_part = f" file={check.resolved_file}" if check.resolved_file else ""
            lines.append(
                f"  [{badge}] ({req_tag}) {cap.capability} :: {check.target} "
                f"[{check.status}]{path_part} -- {check.detail}"
            )
    if report.missing_required:
        lines.append(f"Missing required capabilities: {', '.join(report.missing_required)}")
    if report.mock_violations:
        lines.append(f"Mock/stub violations detected: {', '.join(report.mock_violations)}")
    return "\n".join(lines)


def _list_profiles_payload() -> dict[str, Any]:
    return {
        "profiles": {
            name: {
                "description": prof.description,
                "required": list(prof.required),
                "optional": list(prof.optional),
            }
            for name, prof in sorted(CAPABILITY_PROFILES.items())
        },
        "capabilities": {
            name: {
                "description": contract.description,
                "symbols": [s.symbol for s in contract.symbols],
                "cli_flags": [f.target_label for f in contract.cli_flags],
            }
            for name, contract in sorted(CAPABILITY_CONTRACTS.items())
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list_profiles:
        payload = _list_profiles_payload()
        if args.emit_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print("Built-in capability profiles:")
            for name, info in payload["profiles"].items():
                print(f"  - {name}: {info['description']}")
                print(f"      required: {', '.join(info['required']) or '(none)'}")
                print(f"      optional: {', '.join(info['optional']) or '(none)'}")
        return 0

    if not args.profile and not args.capability:
        parser.error("provide --profile <name> and/or at least one --capability <name>")

    manifest: dict[str, Any] | None = None
    manifest_error: str | None = None
    try:
        manifest = load_overlay_manifest(args.manifest)
    except Exception as exc:
        manifest_error = str(exc)

    image_id = _detect_image_id(args.image_id, manifest)
    if args.profile:
        report = probe_profile(
            args.profile,
            image_id=image_id,
            fail_closed=False,
            extra_required=args.capability,
            manifest=manifest,
        )
    else:
        report = probe_capabilities(
            required=args.capability,
            image_id=image_id,
            profile=None,
            fail_closed=False,
            manifest=manifest,
        )

    gate_ok = report.ok and not (args.strict and manifest_error is not None)
    if args.emit_json:
        payload = report.to_dict()
        payload["strict"] = bool(args.strict)
        payload["ok"] = gate_ok
        if manifest_error is not None:
            payload["manifest_error"] = manifest_error
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_human_report(report, strict=bool(args.strict), manifest_error=manifest_error))

    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
