#!/usr/bin/env python3
"""Build a reproducible daemonless 3-layer overlay tarball for upstream Miles.

Generalizes the pure-Python OCI layer pattern of ``docker/miles-ports/make_layer.py``
for pinned upstream ``radixark/miles`` official base images:

* Layer 1 (base): strictly pinned upstream digest (``repo@sha256:<64hex>``);
  mutable tags without ``@sha256:`` are rejected before any work starts.
* Layer 2 (plugins): unpacks the standalone ``yeto-miles-plugins`` wheel (and
  any optional pure-Python / matching-platform extra wheels) into the base
  image's ``site-packages``.
* Layer 3 (emergency patches): validates ``patches/<target>/*.patch`` via
  ``patch_lint.py`` (mandatory ``Target``, ``Upstream``, ``Sunset``, ``Owner``
  headers + ``<= 300`` cumulative non-blank added/modified LoC cap), applies
  them in lexicographical order against ``--target-src``, and writes patched
  files (plus whiteouts for deleted files and audit patch copies) into the
  overlay layer.
* Metadata: writes ``/opt/yeto/overlay-manifest.json``
  (``schema: yeto.miles.overlay-manifest/v1``) recording ``lineage_kind``
  (``upstream_overlay`` | ``customer_frozen``), base image digest, upstream
  refs, plugins version & SHA-256, and applied patch summaries.

Atomic output: the layer tarball is written to a temporary sibling file and
atomically renamed into ``--out`` only after every check and patch application
succeeds. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any
import zipfile

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import patch_lint  # noqa: E402
from customers import check_frozen  # noqa: E402

MANIFEST_SCHEMA = "yeto.miles.overlay-manifest/v1"
MANIFEST_CONTAINER_PATH = "opt/yeto/overlay-manifest.json"
DEFAULT_SITE_PACKAGES = "opt/sglang/lib/python3.12/site-packages"
DEFAULT_TARGET_DEST = "root/miles"
VALID_LINEAGE_KINDS = ("upstream_overlay", "customer_frozen")
OPAQUE = ".wh..wh..opq"

_DIGEST_REF_RE = re.compile(r"^(?P<head>[^\s@]+)@(?P<digest>sha256:[0-9a-f]{64})$")
_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_NATIVE_PREFIXES = ("sgl-kernel/", "rust/", "csrc/", "kernels/")
_NATIVE_SUFFIXES = (".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp", ".so", ".rs", ".cmake", ".pyx", ".pyi.in")


class OverlayBuildError(RuntimeError):
    """Raised when overlay validation or layer construction fails."""


def _is_native(path: str) -> bool:
    norm = path.lstrip("/")
    return (
        norm.startswith(_NATIVE_PREFIXES)
        or norm.endswith(_NATIVE_SUFFIXES)
        or norm.rsplit("/", 1)[-1] == "CMakeLists.txt"
    )


def _strip_tag_from_repo(head: str) -> str:
    """Strip an optional ``:tag`` from a registry/repo reference, keeping any ``host:port``."""
    last_slash = head.rfind("/")
    last_colon = head.rfind(":")
    if last_colon > last_slash:
        return head[:last_colon]
    return head


def validate_base_image_ref(ref: str) -> tuple[str, str, str]:
    """Validate that ``ref`` carries an immutable ``@sha256:<64hex>`` digest.

    Returns ``(normalized_ref, repository, digest)``. Raises
    :class:`OverlayBuildError` on mutable tags (e.g. ``:latest``) or malformed digests.
    """
    raw = (ref or "").strip()
    if not raw:
        raise OverlayBuildError("base image reference is empty; must pin an immutable '@sha256:<64-hex>' digest")
    m = _DIGEST_REF_RE.match(raw)
    if not m:
        raise OverlayBuildError(
            f"mutable or unpinned base image reference rejected: {raw!r}. "
            "Must pin an immutable manifest digest using '<repository>@sha256:<64-lowercase-hex>'."
        )
    repo = _strip_tag_from_repo(m.group("head"))
    digest = m.group("digest")
    if not repo:
        raise OverlayBuildError(f"base image reference {raw!r} is missing a repository name")
    return f"{repo}@{digest}", repo, digest


def resolve_base_image_from_lock(lock: dict[str, Any]) -> tuple[str, str, str]:
    """Extract and validate ``(pinned_ref, repository, digest)`` from a lock JSON dict."""
    base = lock.get("base_image")
    if isinstance(base, str):
        return validate_base_image_ref(base)
    if isinstance(base, dict):
        if base.get("ref"):
            pinned, repo, digest = validate_base_image_ref(str(base["ref"]))
            declared = base.get("manifest_digest")
            if declared and declared != digest:
                raise OverlayBuildError(
                    f"lock base_image.manifest_digest ({declared}) disagrees with base_image.ref ({digest})"
                )
            return pinned, repo, digest
        repo_raw = str(base.get("repository") or base.get("name") or "").strip()
        digest = str(base.get("manifest_digest") or "").strip()
        if not repo_raw:
            raise OverlayBuildError("lock base_image is missing 'repository' (or 'name')")
        if not _SHA256_RE.match(digest):
            raise OverlayBuildError(
                f"lock base_image.manifest_digest {digest!r} is missing or invalid; "
                "mutable tags without '@sha256:<64-lowercase-hex>' are rejected"
            )
        repo = _strip_tag_from_repo(repo_raw)
        return f"{repo}@{digest}", repo, digest
    raise OverlayBuildError("lock file is missing a valid 'base_image' specification")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack_wheel(
    wheel: Path,
    *,
    platform: str | None = None,
) -> tuple[str, str, str, dict[str, bytes]]:
    """Validate and read a wheel for pure-Python overlay unpacking.

    Returns ``(dist_name, dist_version, wheel_sha256, {site_rel_path: bytes})``.
    """
    if not wheel.is_file():
        raise OverlayBuildError(f"wheel does not exist: {wheel}")
    if not wheel.name.endswith("-none-any.whl"):
        if platform is None or not re.search(
            rf"-(?:cp3\d+|abi3|py3)-manylinux[\w.]*_{re.escape(platform)}\.whl$",
            wheel.name,
        ):
            raise OverlayBuildError(
                f"{wheel.name}: only pure-Python (*-none-any.whl) wheels are supported"
                + (f", or manylinux {platform} wheels" if platform else "")
            )
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.endswith("/"):
                continue
            if ".data/" in name.split(".dist-info/")[0]:
                raise OverlayBuildError(f"{wheel.name}: contains unsupported .data directory ({name})")
            files[name] = archive.read(name)

    dist_infos = sorted({n.split("/", 1)[0] for n in files if n.split("/", 1)[0].endswith(".dist-info")})
    if len(dist_infos) != 1:
        raise OverlayBuildError(f"{wheel.name}: expected exactly one .dist-info directory, found {dist_infos}")
    dist_info = dist_infos[0]
    files[f"{dist_info}/INSTALLER"] = b"yeto-miles-overlay\n"

    dist_name = ""
    dist_version = ""
    meta_bytes = files.get(f"{dist_info}/METADATA")
    if meta_bytes:
        for line in meta_bytes.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                break
            if line.lower().startswith("name:") and not dist_name:
                dist_name = line.split(":", 1)[1].strip()
            elif line.lower().startswith("version:") and not dist_version:
                dist_version = line.split(":", 1)[1].strip()
    if not dist_name or not dist_version:
        stem = dist_info[: -len(".dist-info")]
        parts = stem.rsplit("-", 1)
        if len(parts) == 2:
            dist_name = dist_name or parts[0]
            dist_version = dist_version or parts[1]
    if not dist_version:
        raise OverlayBuildError(f"{wheel.name}: could not determine package version from {dist_info}/METADATA")

    return dist_name, dist_version, sha256_file(wheel), files


def resolve_same_layer_whiteouts(entries: dict[str, tuple[str, bytes | None, int, str | None]]) -> dict[str, tuple[str, bytes | None, int, str | None]]:
    """Rewrite same-layer whiteouts so overlayfs / Docker 29 unpacks cleanly."""
    written = {
        key.rstrip("/")
        for key in entries
        if not key.rstrip("/").rsplit("/", 1)[-1].startswith(".wh.")
    }
    parents = {key.rsplit("/", i)[0] for key in written for i in range(1, key.count("/") + 1)}
    parents |= {key.rstrip("/") for key, (kind, *_rest) in entries.items() if kind == "dir"}
    out = dict(entries)
    for key in list(entries):
        head, _, name = key.rpartition("/")
        if not name.startswith(".wh.") or name == OPAQUE:
            continue
        target = f"{head}/{name[4:]}" if head else name[4:]
        if target in parents:
            del out[key]
            out.setdefault(target + "/", ("dir", None, 0o755, None))
            out[f"{target}/{OPAQUE}"] = ("file", b"", 0o644, None)
        elif target in written:
            del out[key]
    return out


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": "yeto-overlay",
            "GIT_AUTHOR_EMAIL": "overlay@yeto.local",
            "GIT_COMMITTER_NAME": "yeto-overlay",
            "GIT_COMMITTER_EMAIL": "overlay@yeto.local",
        }
    )
    return env


def _populate_target_workspace(target_src: Path, target_ref: str | None, dest: Path) -> None:
    """Populate ``dest`` with a clean snapshot of ``target_src`` (git repo or plain dir)."""
    if (target_src / ".git").exists():
        ref = target_ref or "HEAD"
        proc = subprocess.run(
            ["git", "-C", str(target_src), "archive", ref],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise OverlayBuildError(
                f"failed to export git ref {ref!r} from {target_src}: {proc.stderr.decode(errors='replace').strip()}"
            )
        with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
            tar.extractall(dest, filter="data")
    else:
        if not target_src.is_dir():
            raise OverlayBuildError(f"target source directory does not exist: {target_src}")
        shutil.copytree(
            target_src,
            dest,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
        )


def apply_patches_to_workspace(
    patch_files: list[Path],
    target_src: Path,
    *,
    target_ref: str | None = None,
    allow_native_patches: bool = False,
) -> tuple[dict[str, tuple[bytes, int]], list[str]]:
    """Apply ``patch_files`` in order to a clean snapshot of ``target_src``.

    Returns ``(modified_or_added_files, deleted_rel_paths)`` where each file map
    entry is ``{rel_posix_path: (file_bytes, mode)}``.
    """
    if not patch_files:
        return {}, []

    env = _git_env()
    with tempfile.TemporaryDirectory(prefix="yeto-overlay-patch-") as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        _populate_target_workspace(target_src, target_ref, work)

        # Initialize an isolated scratch git index so `git apply` never walks up
        # into an enclosing repository and we get an exact diff of touched paths.
        subprocess.run(["git", "-C", str(work), "init", "-q"], check=True, env=env, capture_output=True)
        subprocess.run(["git", "-C", str(work), "add", "-A"], check=True, env=env, capture_output=True)
        subprocess.run(
            ["git", "-C", str(work), "commit", "-q", "--allow-empty", "-m", "baseline"],
            check=True,
            env=env,
            capture_output=True,
        )

        for pf in patch_files:
            resolved = pf.resolve()
            chk = subprocess.run(
                ["git", "-C", str(work), "apply", "--check", str(resolved)],
                capture_output=True,
                text=True,
                env=env,
            )
            if chk.returncode != 0:
                raise OverlayBuildError(
                    f"patch {pf.name} failed to apply cleanly against {target_src}"
                    + (f"@{target_ref}" if target_ref else "")
                    + f": {chk.stderr.strip()}"
                )
            subprocess.run(
                ["git", "-C", str(work), "apply", str(resolved)],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )

        # Stage everything so untracked (newly added) and deleted files show up uniformly.
        subprocess.run(["git", "-C", str(work), "add", "-A"], check=True, env=env, capture_output=True)
        status_out = subprocess.run(
            ["git", "-C", str(work), "diff", "--cached", "--name-status", "--no-renames"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout.splitlines()

        changed: dict[str, tuple[bytes, int]] = {}
        deleted: list[str] = []
        for row in status_out:
            kind, rel = row.split("\t", 1)
            if not allow_native_patches and _is_native(rel):
                raise OverlayBuildError(
                    f"patch touches native source {rel!r}; overlay layers only support pure-Python/text patches"
                )
            if kind == "D":
                deleted.append(rel)
            else:
                full = work / rel
                mode = 0o755 if os.access(full, os.X_OK) else 0o644
                changed[rel] = (full.read_bytes(), mode)
        return changed, sorted(deleted)


def build_overlay_layer(
    *,
    base_image: str,
    plugins_wheel: Path,
    out_tar: Path | None,
    manifest_out: Path | None = None,
    lineage_kind: str = "upstream_overlay",
    upstream_miles_ref: str = "",
    upstream_miles_commit: str | None = None,
    upstream_sglang_ref: str | None = None,
    upstream_sglang_commit: str | None = None,
    upstream_origin: str = "https://github.com/radixark/miles",
    image_name: str = "yeto-miles-upstream",
    tag: str = "",
    site_packages: str = DEFAULT_SITE_PACKAGES,
    extra_wheels: list[Path] | None = None,
    wheel_platform: str | None = None,
    replace_base_dists: list[str] | None = None,
    patches_dir: Path | None = None,
    patches_target: str | None = None,
    max_patch_loc: int = patch_lint.MAX_LOC_PER_TARGET,
    target_src: Path | None = None,
    target_ref: str | None = None,
    target_dest: str = DEFAULT_TARGET_DEST,
    allow_native_patches: bool = False,
    customer_meta: dict[str, Any] | None = None,
    lock: dict[str, Any] | None = None,
    dry_run: bool = False,
    mtime: int = 1700000000,
    builder_name: str = "docker/miles-overlay/build.sh (crane append)",
) -> dict[str, Any]:
    """Validate inputs, apply patches, generate manifest, and write overlay layer tar."""
    if lineage_kind not in VALID_LINEAGE_KINDS:
        raise OverlayBuildError(
            f"invalid lineage_kind {lineage_kind!r}: expected one of {VALID_LINEAGE_KINDS}"
        )

    pinned_base, base_repo, base_digest = validate_base_image_ref(base_image)

    if lineage_kind == "customer_frozen" and lock is not None:
        lock_check = check_frozen.validate_frozen_lock(lock, filename=None)
        if not lock_check.ok:
            raise OverlayBuildError(
                "frozen customer lock validation failed: " + "; ".join(lock_check.errors)
            )

    # Layer 2: unpack yeto-miles-plugins wheel + optional extra wheels.
    plugins_name, plugins_version, plugins_sha256, plugin_files = unpack_wheel(
        plugins_wheel, platform=wheel_platform
    )
    extra_wheel_records: list[dict[str, str]] = []
    extra_wheel_files: list[dict[str, bytes]] = []
    for ew in extra_wheels or []:
        ew_name, ew_ver, ew_sha, ew_files = unpack_wheel(ew, platform=wheel_platform)
        extra_wheel_records.append(
            {"name": ew_name, "version": ew_ver, "file": ew.name, "sha256": ew_sha}
        )
        extra_wheel_files.append(ew_files)

    # Layer 3: lint and apply patches/<target>/*.patch in lexicographical order.
    patch_reports: list[patch_lint.PatchReport] = []
    patch_files: list[Path] = []
    resolved_target = patches_target or (patches_dir.name if patches_dir is not None else "miles")
    if patches_dir is not None and patches_dir.exists():
        lint_rep = patch_lint.lint_target_dir(
            patches_dir, max_loc=max_patch_loc, target_name=resolved_target
        )
        if not lint_rep.ok:
            all_errs = list(lint_rep.errors)
            for pr in lint_rep.patches:
                all_errs.extend(f"{pr.name}: {e}" for e in pr.errors)
            raise OverlayBuildError("patch governance check failed: " + "; ".join(all_errs))
        patch_reports = lint_rep.patches
        patch_files = [Path(pr.path) for pr in patch_reports]

    patched_files_map: dict[str, tuple[bytes, int]] = {}
    deleted_files: list[str] = []
    if patch_files:
        if target_src is None:
            raise OverlayBuildError(
                f"patches directory {patches_dir} contains {len(patch_files)} patch(es), "
                "so --target-src is required to apply them into the overlay layer"
            )
        patched_files_map, deleted_files = apply_patches_to_workspace(
            patch_files,
            target_src,
            target_ref=target_ref,
            allow_native_patches=allow_native_patches,
        )

    customer_manifest: dict[str, Any] | None = None
    if lineage_kind == "customer_frozen":
        cmeta = dict(customer_meta or (lock.get("customer") if isinstance(lock, dict) else None) or {})
        slug = str(cmeta.get("slug", "")).strip()
        date_str = str(cmeta.get("date", "")).strip()
        delivery_ref = str(cmeta.get("delivery_ref", "")).strip() or (
            f"customer/{slug}-{date_str}" if slug and date_str else ""
        )
        baseline_source = str(cmeta.get("baseline_source", "")).strip() or pinned_base
        if not slug or not date_str or not delivery_ref:
            raise OverlayBuildError(
                "lineage_kind='customer_frozen' requires customer metadata (slug, date, delivery_ref)"
            )
        customer_manifest = {
            "slug": slug,
            "date": date_str,
            "delivery_ref": delivery_ref,
            "baseline_source": baseline_source,
            "frozen": True,
        }

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "lineage_kind": lineage_kind,
        "image": image_name,
        "tag": tag or f"{lineage_kind}-{upstream_miles_ref or 'custom'}",
        "base_image": pinned_base,
        "base_image_repository": base_repo,
        "base_image_digest": base_digest,
        "upstream_miles_ref": upstream_miles_ref,
        "upstream_miles_commit": upstream_miles_commit,
        "upstream_sglang_ref": upstream_sglang_ref,
        "upstream_sglang_commit": upstream_sglang_commit,
        "upstream_origin": upstream_origin,
        "plugins_package": plugins_name,
        "plugins_version": plugins_version,
        "plugins_sha256": plugins_sha256,
        "plugins_wheel": plugins_wheel.name,
        "extra_wheels": extra_wheel_records,
        "patches_target": resolved_target,
        "patches_total_loc": sum(p.loc for p in patch_reports),
        "patches": [p.manifest_entry() for p in patch_reports],
        "customer": customer_manifest,
        "builder": builder_name,
    }

    if lineage_kind == "customer_frozen" and lock is not None:
        mcheck = check_frozen.validate_frozen_manifest(manifest, lock)
        if not mcheck.ok:
            raise OverlayBuildError(
                "frozen customer manifest check failed: " + "; ".join(mcheck.errors)
            )

    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    # Assemble layer tar entries.
    entries: dict[str, tuple[str, bytes | None, int, str | None]] = {}
    site = site_packages.strip("/")
    dest_prefix = target_dest.strip("/")

    def add_dir(path: str) -> None:
        entries.setdefault(path.strip("/") + "/", ("dir", None, 0o755, None))

    def add_file(path: str, data: bytes, mode: int = 0o644) -> None:
        entries[path.strip("/")] = ("file", data, mode, None)

    for files_dict in (plugin_files, *extra_wheel_files):
        for rel, data in sorted(files_dict.items()):
            mode = 0o755 if rel.endswith(".so") or "/bin/" in rel else 0o644
            add_file(f"{site}/{rel}", data, mode)

    for spec in replace_base_dists or []:
        dist, _, ver = spec.partition("=")
        if not dist or not ver:
            raise OverlayBuildError(f"--replace-base-dist {spec!r}: expected NAME=VERSION")
        add_file(f"{site}/.wh.{dist.replace('-', '_')}-{ver}.dist-info", b"")

    for rel, (data, mode) in sorted(patched_files_map.items()):
        add_file(f"{dest_prefix}/{rel}", data, mode)
    for rel in deleted_files:
        head, tail = os.path.split(f"{dest_prefix}/{rel}")
        add_file(f"{head}/.wh.{tail}", b"")

    add_dir("opt/yeto")
    add_file(MANIFEST_CONTAINER_PATH, manifest_bytes, 0o644)
    if patch_files:
        add_dir("opt/yeto/overlay-patches")
        add_dir(f"opt/yeto/overlay-patches/{resolved_target}")
        for pf in patch_files:
            add_file(f"opt/yeto/overlay-patches/{resolved_target}/{pf.name}", pf.read_bytes(), 0o644)

    entries = resolve_same_layer_whiteouts(entries)

    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_manifest = manifest_out.with_suffix(manifest_out.suffix + ".tmp")
        tmp_manifest.write_bytes(manifest_bytes)
        os.replace(tmp_manifest, manifest_out)

    layer_sha256: str | None = None
    if not dry_run:
        if out_tar is None:
            raise OverlayBuildError("--out is required unless --dry-run is set")
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_tar_str = tempfile.mkstemp(prefix=".layer-", suffix=".tar.tmp", dir=str(out_tar.parent))
        os.close(fd)
        tmp_tar = Path(tmp_tar_str)
        try:
            with tarfile.open(tmp_tar, "w", format=tarfile.PAX_FORMAT) as tar:
                for path in sorted(entries):
                    kind, data, mode, link = entries[path]
                    info = tarfile.TarInfo(path.rstrip("/"))
                    info.mtime, info.uid, info.gid = mtime, 0, 0
                    info.uname, info.gname = "root", "root"
                    info.mode = mode
                    if kind == "dir":
                        info.type = tarfile.DIRTYPE
                        tar.addfile(info)
                    elif kind == "sym":
                        info.type = tarfile.SYMTYPE
                        info.linkname = link or ""
                        tar.addfile(info)
                    else:
                        payload = data or b""
                        info.size = len(payload)
                        tar.addfile(info, io.BytesIO(payload))
            os.replace(tmp_tar, out_tar)
            layer_sha256 = sha256_file(out_tar)
        except Exception:
            tmp_tar.unlink(missing_ok=True)
            raise

    return {
        "ok": True,
        "dry_run": dry_run,
        "layer_tar": str(out_tar) if (out_tar and not dry_run) else None,
        "layer_tar_sha256": layer_sha256,
        "entry_count": len(entries),
        "manifest_path": str(manifest_out) if manifest_out else None,
        "manifest": manifest,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build a 3-layer pure-Python overlay tar + /opt/yeto/overlay-manifest.json."
    )
    p.add_argument("--lock", type=Path, default=None, help="Optional overlay lock JSON file.")
    p.add_argument("--base-image", default=None, help="Pinned base image ref (<repo>@sha256:<64hex>).")
    p.add_argument("--plugins-wheel", type=Path, required=True, help="Built yeto-miles-plugins wheel.")
    p.add_argument("--extra-wheel", type=Path, action="append", default=[], help="Extra wheel to unpack.")
    p.add_argument("--wheel-platform", default=None, help="Optional manylinux platform for binary wheels.")
    p.add_argument(
        "--replace-base-dist",
        action="append",
        default=[],
        metavar="NAME=VERSION",
        help="Whiteout a superseded base dist-info.",
    )
    p.add_argument("--patches-dir", type=Path, default=None, help="Directory containing patches/<target>/*.patch.")
    p.add_argument("--patches-target", default=None, help="Target name for patch metadata (default: dir name).")
    p.add_argument("--max-patch-loc", type=int, default=patch_lint.MAX_LOC_PER_TARGET)
    p.add_argument("--target-src", type=Path, default=None, help="Upstream target checkout/dir for applying patches.")
    p.add_argument("--target-ref", default=None, help="Git ref inside --target-src (default: HEAD).")
    p.add_argument("--target-dest", default=None, help="Container destination dir (default: root/miles).")
    p.add_argument("--allow-native-patches", action="store_true")
    p.add_argument("--site-packages", default=None, help="Container site-packages path.")
    p.add_argument("--lineage-kind", choices=VALID_LINEAGE_KINDS, default=None)
    p.add_argument("--upstream-miles-ref", default=None)
    p.add_argument("--upstream-miles-commit", default=None)
    p.add_argument("--upstream-sglang-ref", default=None)
    p.add_argument("--upstream-sglang-commit", default=None)
    p.add_argument("--upstream-origin", default=None)
    p.add_argument("--image-name", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--manifest-out", type=Path, default=None, help="Write overlay-manifest.json here too.")
    p.add_argument("--out", type=Path, default=None, help="Output overlay layer tar path.")
    p.add_argument("--mtime", type=int, default=1700000000)
    p.add_argument("--dry-run", action="store_true", help="Validate everything and emit manifest without writing tar.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = _parse_args(argv)
    try:
        lock: dict[str, Any] | None = json.loads(a.lock.read_text()) if a.lock else None
        if a.base_image:
            base_image = a.base_image
        elif lock is not None:
            base_image, _, _ = resolve_base_image_from_lock(lock)
        else:
            raise OverlayBuildError("must provide --base-image or --lock with pinned base_image digest")

        upstream = (lock or {}).get("upstream") or {}
        patches_cfg = (lock or {}).get("patches") or {}
        lineage_kind = a.lineage_kind or (lock or {}).get("lineage_kind") or "upstream_overlay"
        patches_dir = a.patches_dir
        if patches_dir is None and isinstance(patches_cfg, dict) and patches_cfg.get("dir"):
            candidate = Path(patches_cfg["dir"])
            if candidate.exists():
                patches_dir = candidate

        result = build_overlay_layer(
            base_image=base_image,
            plugins_wheel=a.plugins_wheel,
            out_tar=a.out,
            manifest_out=a.manifest_out,
            lineage_kind=lineage_kind,
            upstream_miles_ref=a.upstream_miles_ref or str(upstream.get("miles_ref") or ""),
            upstream_miles_commit=a.upstream_miles_commit or upstream.get("miles_commit"),
            upstream_sglang_ref=a.upstream_sglang_ref or upstream.get("sglang_ref"),
            upstream_sglang_commit=a.upstream_sglang_commit or upstream.get("sglang_commit"),
            upstream_origin=a.upstream_origin or str(upstream.get("miles_origin") or "https://github.com/radixark/miles"),
            image_name=a.image_name or str((lock or {}).get("image") or "yeto-miles-upstream"),
            tag=a.tag or "",
            site_packages=a.site_packages or str((lock or {}).get("site_packages") or DEFAULT_SITE_PACKAGES),
            extra_wheels=a.extra_wheel,
            wheel_platform=a.wheel_platform,
            replace_base_dists=a.replace_base_dist,
            patches_dir=patches_dir,
            patches_target=a.patches_target or (patches_cfg.get("target") if isinstance(patches_cfg, dict) else None),
            max_patch_loc=a.max_patch_loc,
            target_src=a.target_src,
            target_ref=a.target_ref,
            target_dest=a.target_dest or (patches_cfg.get("dest") if isinstance(patches_cfg, dict) else None) or DEFAULT_TARGET_DEST,
            allow_native_patches=a.allow_native_patches,
            customer_meta=(lock or {}).get("customer"),
            lock=lock,
            dry_run=a.dry_run,
            mtime=a.mtime,
        )
    except OverlayBuildError as exc:
        print(f"[miles-overlay] ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
