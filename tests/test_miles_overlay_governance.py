"""Comprehensive unit tests for Miles upstream 3-layer overlay & patch governance.

Covers OpenSpec ``miles-upstream-overlay-and-probing`` Tasks 1.1–1.5:
- 1.1: ``packages/yeto-miles-plugins`` stdlib-only wheel build, virtualenv
       install without torch/CUDA, and ``load_function`` hook registry.
- 1.2: ``docker/miles-overlay/patch_lint.py`` mandatory headers
       (``Target``, ``Upstream``, ``Sunset``, ``Owner``), malformed diff
       rejection, and cumulative ``<= 300`` LoC cap per target.
- 1.3: ``docker/miles-overlay/build.sh`` & ``make_overlay_layer.py`` digest
       pinning enforcement, local tarball & dry-run builds, and
       ``/opt/yeto/overlay-manifest.json`` schema generation.
- 1.4: ``docker/miles-overlay/customers/check_frozen.py`` frozen customer
       delivery discipline (``customer_frozen``) rejecting unauthorized
       general feature additions or base upgrades.
- 1.5: ``scripts/miles_upstream_sync.py`` worktree test-apply classification
       (``clean`` / ``conflict`` / ``upstream_landed``), overdue ``Sunset``
       detection, JSON + human reports, and ``--strict`` exit codes.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import venv
import zipfile

import pytest

REPO = Path(__file__).resolve().parents[1]
PLUGINS_PKG_DIR = REPO / "packages" / "yeto-miles-plugins"
OVERLAY_DIR = REPO / "docker" / "miles-overlay"
PATCH_LINT_SCRIPT = OVERLAY_DIR / "patch_lint.py"
MAKE_OVERLAY_SCRIPT = OVERLAY_DIR / "make_overlay_layer.py"
BUILD_SH = OVERLAY_DIR / "build.sh"
CHECK_FROZEN_SCRIPT = OVERLAY_DIR / "customers" / "check_frozen.py"
SYNC_SCRIPT = REPO / "scripts" / "miles_upstream_sync.py"
EXAMPLE_LOCK = OVERLAY_DIR / "versions.lock.example.json"

PINNED_DIGEST_A = "sha256:" + "a" * 64
PINNED_DIGEST_B = "sha256:" + "b" * 64
PINNED_BASE_A = f"docker.io/radixark/miles@{PINNED_DIGEST_A}"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def patch_lint():
    return _load_module("yeto_test_patch_lint", PATCH_LINT_SCRIPT)


@pytest.fixture(scope="module")
def make_overlay():
    return _load_module("yeto_test_make_overlay_layer", MAKE_OVERLAY_SCRIPT)


@pytest.fixture(scope="module")
def check_frozen():
    return _load_module("yeto_test_check_frozen", CHECK_FROZEN_SCRIPT)


@pytest.fixture(scope="module")
def upstream_sync():
    return _load_module("yeto_test_miles_upstream_sync", SYNC_SCRIPT)


@pytest.fixture(scope="module")
def built_plugins_wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    wheel_dir = tmp_path_factory.mktemp("plugins-wheel")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheel_dir),
            str(PLUGINS_PKG_DIR),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"wheel build failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    wheels = sorted(wheel_dir.glob("yeto_miles_plugins-*.whl"))
    assert len(wheels) == 1, f"expected 1 wheel, got {wheels}"
    return wheels[0]


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test Bot",
            "GIT_AUTHOR_EMAIL": "test@yeto.local",
            "GIT_COMMITTER_NAME": "Test Bot",
            "GIT_COMMITTER_EMAIL": "test@yeto.local",
        }
    )
    return env


def _init_git_repo(path: Path, files: dict[str, str], *, tag: str | None = None) -> str:
    path.mkdir(parents=True, exist_ok=True)
    env = _git_env()
    subprocess.run(["git", "-C", str(path), "init", "-q"], check=True, env=env)
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "initial"], check=True, env=env)
    if tag:
        subprocess.run(["git", "-C", str(path), "tag", tag], check=True, env=env)
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _commit_git(path: Path, files: dict[str, str | None], *, message: str = "update", tag: str | None = None) -> str:
    env = _git_env()
    for rel, content in files.items():
        target = path / rel
        if content is None:
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", message], check=True, env=env)
    if tag:
        subprocess.run(["git", "-C", str(path), "tag", tag], check=True, env=env)
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _make_valid_patch(
    *,
    target: str = "radixark/miles@v0.2.1",
    upstream: str = "https://github.com/radixark/miles/pull/999",
    sunset: str = "2027-06-30",
    owner: str = "@rl-platform",
    extra_headers: str = "",
    diff_body: str | None = None,
) -> str:
    header_lines = []
    if target is not None:
        header_lines.append(f"Target: {target}")
    if upstream is not None:
        header_lines.append(f"Upstream: {upstream}")
    if sunset is not None:
        header_lines.append(f"Sunset: {sunset}")
    if owner is not None:
        header_lines.append(f"Owner: {owner}")
    if extra_headers:
        header_lines.append(extra_headers.strip())
    body = diff_body or (
        "--- a/miles/utils/sample.py\n"
        "+++ b/miles/utils/sample.py\n"
        "@@ -1,2 +1,3 @@\n"
        " def value():\n"
        "+    # emergency fix\n"
        "     return 1\n"
    )
    return "\n".join(header_lines) + "\n\n" + body


def _make_n_loc_patch(filename: str, n_loc: int, *, blank_lines: int = 0) -> str:
    added = [f"+line_{i} = {i}" for i in range(n_loc)] + ["+" for _ in range(blank_lines)]
    total_added = n_loc + blank_lines
    diff = (
        f"--- /dev/null\n"
        f"+++ b/miles/utils/{filename}\n"
        f"@@ -0,0 +1,{total_added} @@\n"
        + "\n".join(added)
        + "\n"
    )
    return _make_valid_patch(diff_body=diff)


def _frozen_customer_lock(
    *,
    slug: str = "acme",
    date_str: str = "20261223",
    base_digest: str = PINNED_DIGEST_A,
    plugins_version: str = "0.1.0",
    allowed_patches: list | None = None,
    extra: dict | None = None,
) -> dict:
    doc = {
        "image": f"yeto-miles-customer-{slug}",
        "lineage_kind": "customer_frozen",
        "base_image": {
            "repository": "docker.io/radixark/miles",
            "manifest_digest": base_digest,
            "platform": "linux/amd64",
        },
        "upstream": {
            "miles_ref": "v0.2.1",
            "miles_origin": "https://github.com/radixark/miles",
            "sglang_ref": "v1.0.1",
        },
        "plugins": {
            "package": "yeto-miles-plugins",
            "version": plugins_version,
        },
        "customer": {
            "slug": slug,
            "date": date_str,
            "delivery_ref": f"customer/{slug}-{date_str}",
            "frozen": True,
            "read_only_policy": "bugfix-only",
            "baseline_source": f"docker.io/radixark/miles@{base_digest}",
            "allowed_patches": allowed_patches if allowed_patches is not None else [],
        },
    }
    if extra:
        doc.update(extra)
    return doc


# ---------------------------------------------------------------------------
# Task 1.1: packages/yeto-miles-plugins
# ---------------------------------------------------------------------------


def test_plugins_wheel_is_stdlib_only_and_installable_in_isolated_venv(
    built_plugins_wheel: Path, tmp_path: Path
):
    assert built_plugins_wheel.name.endswith("-py3-none-any.whl")

    with zipfile.ZipFile(built_plugins_wheel) as zf:
        names = set(zf.namelist())
        assert "yeto_miles_plugins/__init__.py" in names
        assert "yeto_miles_plugins/registry.py" in names
        dist_infos = [n for n in names if n.endswith(".dist-info/METADATA")]
        assert len(dist_infos) == 1
        metadata = zf.read(dist_infos[0]).decode("utf-8")
        metadata_headers = metadata.split("\n\n", 1)[0]
        assert "Name: yeto-miles-plugins" in metadata_headers
        assert "Version: 0.1.0" in metadata_headers
        # Strictly zero runtime dependencies: never pulls torch/CUDA/sglang.
        assert "Requires-Dist:" not in metadata_headers
        assert "torch" not in metadata_headers.lower()
        assert "cuda" not in metadata_headers.lower()

        ep_files = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        assert len(ep_files) == 1
        ep_text = zf.read(ep_files[0]).decode("utf-8")
        assert "[yeto.miles_plugins]" in ep_text
        assert "[miles.plugins]" in ep_text

    # Install into a clean isolated venv (without system site-packages, no torch/CUDA).
    venv_dir = tmp_path / "isolated-venv"
    venv.EnvBuilder(with_pip=False, system_site_packages=False).create(venv_dir)
    venv_python = venv_dir / "bin" / "python"
    site_dir = next((venv_dir / "lib").glob("python*/site-packages"))
    with zipfile.ZipFile(built_plugins_wheel) as zf:
        zf.extractall(site_dir)

    probe_code = """
import json, sys
import yeto_miles_plugins as ymp

assert "torch" not in sys.modules
reg = ymp.get_registry()
hooks = reg.list_hooks()
assert any(h.name == "yeto.runtime.describe" for h in hooks)

# Verify load_function-compatible resolution and CLI flag generation.
fn = reg.resolve("yeto.runtime.describe")
meta = fn()
assert meta["package"] == "yeto-miles-plugins"
assert meta["version"] == "0.1.0"
assert "custom_update_weight_post_write_path" in meta["supported_hook_points"]
assert "sglang_custom_pull_weights_pre_read_hook" in meta["supported_hook_points"]
assert any(ep["group"] == "yeto.miles_plugins" for ep in meta["entrypoints"])

# Register a custom hook and inspect its Miles CLI flag + dotted path.
custom = ymp.HookSpec(
    name="yeto.test.post_write",
    hook_point="custom_update_weight_post_write_path",
    target="yeto_miles_plugins.registry:describe_plugin_runtime",
    required_capabilities=("weight_hooks", "disk_delta"),
)
reg.register(custom)
flag, dotted = reg.cli_flag_for("yeto.test.post_write")
assert flag == "--custom-update-weight-post-write-path"
assert dotted == "yeto_miles_plugins.registry.describe_plugin_runtime"
assert reg.resolve(dotted) is fn
assert reg.required_capabilities_for(["yeto.test.post_write"]) == ("weight_hooks", "disk_delta")
print(json.dumps({"ok": True, "version": ymp.__version__, "hooks": len(reg.list_hooks())}))
"""
    proc = subprocess.run(
        [str(venv_python), "-I", "-c", probe_code],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"isolated venv probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True and payload["version"] == "0.1.0"


# ---------------------------------------------------------------------------
# Task 1.2: docker/miles-overlay/patch_lint.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing_header", ["Target", "Upstream", "Sunset", "Owner"])
def test_patch_lint_rejects_missing_mandatory_headers(patch_lint, tmp_path: Path, missing_header: str):
    kwargs = {
        "target": "radixark/miles@v0.2.1",
        "upstream": "https://github.com/radixark/miles/pull/101",
        "sunset": "2027-06-30",
        "owner": "@rl-team",
    }
    kwargs[missing_header.lower()] = None
    pf = tmp_path / f"0001-missing-{missing_header.lower()}.patch"
    pf.write_text(_make_valid_patch(**kwargs), encoding="utf-8")

    rep = patch_lint.lint_patch_file(pf)
    assert not rep.ok
    assert any(missing_header in err for err in rep.errors)

    # Also verify CLI returns non-zero and names the missing header.
    cli = subprocess.run(
        [sys.executable, str(PATCH_LINT_SCRIPT), "--target-dir", str(tmp_path), "--json"],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 1
    data = json.loads(cli.stdout)
    assert data["ok"] is False
    assert any(missing_header in err for err in data["targets"][0]["patches"][0]["errors"])


def test_patch_lint_validates_upstream_sunset_and_malformed_diffs(patch_lint, tmp_path: Path):
    # Valid internal-only reason + version Sunset passes.
    good = tmp_path / "good.patch"
    good.write_text(
        _make_valid_patch(upstream="internal-only: temporary site workaround", sunset="v0.3.0"),
        encoding="utf-8",
    )
    assert patch_lint.lint_patch_file(good).ok

    # Bare internal-only without reason fails.
    bad_up = tmp_path / "bad_up.patch"
    bad_up.write_text(_make_valid_patch(upstream="internal-only"), encoding="utf-8")
    assert not patch_lint.lint_patch_file(bad_up).ok

    # Invalid calendar Sunset date fails.
    bad_sunset = tmp_path / "bad_sunset.patch"
    bad_sunset.write_text(_make_valid_patch(sunset="2026-02-31"), encoding="utf-8")
    assert not patch_lint.lint_patch_file(bad_sunset).ok

    # Empty patch file fails.
    empty = tmp_path / "empty.patch"
    empty.write_text("", encoding="utf-8")
    assert not patch_lint.lint_patch_file(empty).ok

    # Mismatched hunk line count fails.
    bad_hunk = tmp_path / "bad_hunk.patch"
    bad_hunk.write_text(
        _make_valid_patch(
            diff_body=(
                "--- a/miles/a.py\n"
                "+++ b/miles/a.py\n"
                "@@ -1,2 +1,5 @@\n"
                " a = 1\n"
                "+b = 2\n"
            )
        ),
        encoding="utf-8",
    )
    rep_hunk = patch_lint.lint_patch_file(bad_hunk)
    assert not rep_hunk.ok
    assert any("malformed hunk" in e for e in rep_hunk.errors)

    # Binary diff fails.
    binary = tmp_path / "binary.patch"
    binary.write_text(
        _make_valid_patch(
            diff_body="diff --git a/x.bin b/x.bin\nGIT binary patch\nliteral 0\n"
        ),
        encoding="utf-8",
    )
    rep_bin = patch_lint.lint_patch_file(binary)
    assert not rep_bin.ok
    assert any("binary" in e.lower() for e in rep_bin.errors)


def test_patch_lint_enforces_300_loc_cumulative_budget(patch_lint, tmp_path: Path):
    # Exactly 300 non-blank LoC + 10 blank added lines across 2 patches PASSES.
    ok_dir = tmp_path / "miles-ok"
    ok_dir.mkdir()
    (ok_dir / "0001-part-a.patch").write_text(_make_n_loc_patch("a.py", 150, blank_lines=5), encoding="utf-8")
    (ok_dir / "0002-part-b.patch").write_text(_make_n_loc_patch("b.py", 150, blank_lines=5), encoding="utf-8")
    rep_ok = patch_lint.lint_target_dir(ok_dir)
    assert rep_ok.ok
    assert rep_ok.total_loc == 300

    # 301 non-blank LoC across 2 patches FAILS with breakdown and guidance.
    over_301 = tmp_path / "miles-301"
    over_301.mkdir()
    (over_301 / "0001-part-a.patch").write_text(_make_n_loc_patch("a.py", 200), encoding="utf-8")
    (over_301 / "0002-part-b.patch").write_text(_make_n_loc_patch("b.py", 101), encoding="utf-8")
    rep_301 = patch_lint.lint_target_dir(over_301)
    assert not rep_301.ok
    assert rep_301.total_loc == 301
    assert any("301" in e and "300" in e and "yeto-miles-plugins" in e for e in rep_301.errors)

    # 312 LoC scenario from spec also fails via CLI.
    over_312 = tmp_path / "miles-312"
    over_312.mkdir()
    (over_312 / "0001-big.patch").write_text(_make_n_loc_patch("big.py", 312), encoding="utf-8")
    cli = subprocess.run(
        [sys.executable, str(PATCH_LINT_SCRIPT), "--target-dir", str(over_312)],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 1
    assert "312" in cli.stderr and "yeto-miles-plugins" in cli.stderr


# ---------------------------------------------------------------------------
# Task 1.3: docker/miles-overlay/build.sh + make_overlay_layer.py
# ---------------------------------------------------------------------------


def test_overlay_build_script_syntax_and_example_lock(make_overlay):
    subprocess.run(["bash", "-n", str(BUILD_SH)], check=True)
    lock = json.loads(EXAMPLE_LOCK.read_text(encoding="utf-8"))
    pinned, repo, digest = make_overlay.resolve_base_image_from_lock(lock)
    assert repo == "docker.io/radixark/miles"
    assert digest.startswith("sha256:") and len(digest) == 71
    assert pinned == f"{repo}@{digest}"


@pytest.mark.parametrize(
    "bad_base",
    [
        "radixark/miles:latest",
        "docker.io/radixark/miles:v0.2.1",
        "docker.io/radixark/miles",
        "docker.io/radixark/miles@sha256:12345",
        "docker.io/radixark/miles@sha256:" + "A" * 64,
    ],
)
def test_overlay_builder_rejects_mutable_or_invalid_base_image(
    make_overlay, built_plugins_wheel: Path, tmp_path: Path, bad_base: str
):
    with pytest.raises(make_overlay.OverlayBuildError, match="digest|mutable"):
        make_overlay.validate_base_image_ref(bad_base)

    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [
            "bash",
            str(BUILD_SH),
            "--base-image",
            bad_base,
            "--plugins-wheel",
            str(built_plugins_wheel),
            "--out",
            str(out_dir),
            "--local-tar",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHON": sys.executable},
    )
    assert proc.returncode != 0
    assert "sha256" in proc.stderr.lower() or "digest" in proc.stderr.lower()
    assert not (out_dir / "layer.tar").exists()


def test_overlay_build_sh_local_tar_and_dry_run_end_to_end(
    built_plugins_wheel: Path, tmp_path: Path
):
    # Create a synthetic upstream radixark/miles git repo.
    upstream_repo = tmp_path / "radixark-miles"
    commit = _init_git_repo(
        upstream_repo,
        {
            "miles/__init__.py": '__version__ = "0.2.1"\n',
            "miles/utils/sample.py": "def value():\n    return 1\n",
            "miles/utils/obsolete.py": "# remove me\n",
        },
        tag="v0.2.1",
    )

    patches_dir = tmp_path / "patches" / "miles"
    patches_dir.mkdir(parents=True)
    patch_text = _make_valid_patch(
        diff_body=(
            "--- a/miles/utils/sample.py\n"
            "+++ b/miles/utils/sample.py\n"
            "@@ -1,2 +1,3 @@\n"
            " def value():\n"
            "+    # patched by layer 3\n"
            "     return 1\n"
            "--- a/miles/utils/obsolete.py\n"
            "+++ /dev/null\n"
            "@@ -1,1 +0,0 @@\n"
            "-# remove me\n"
        )
    )
    (patches_dir / "0001-sample-fix.patch").write_text(patch_text, encoding="utf-8")

    # 1. Dry-run validates everything & writes manifest without creating layer.tar.
    dry_out = tmp_path / "dry-out"
    dry_proc = subprocess.run(
        [
            "bash",
            str(BUILD_SH),
            "--lock",
            str(EXAMPLE_LOCK),
            "--base-image",
            PINNED_BASE_A,
            "--plugins-wheel",
            str(built_plugins_wheel),
            "--patches-dir",
            str(patches_dir),
            "--target-src",
            str(upstream_repo),
            "--target-ref",
            "v0.2.1",
            "--out",
            str(dry_out),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHON": sys.executable},
    )
    assert dry_proc.returncode == 0, f"dry-run failed:\n{dry_proc.stderr}"
    assert not (dry_out / "layer.tar").exists()
    assert (dry_out / "overlay-manifest.json").is_file()
    dry_rec = json.loads((dry_out / "build-record.json").read_text(encoding="utf-8"))
    assert dry_rec["dry_run"] is True and dry_rec["pushed"] is False

    # 2. Local tarball build creates layer.tar + /opt/yeto/overlay-manifest.json.
    tar_out = tmp_path / "tar-out"
    tar_proc = subprocess.run(
        [
            "bash",
            str(BUILD_SH),
            "--lock",
            str(EXAMPLE_LOCK),
            "--base-image",
            PINNED_BASE_A,
            "--plugins-wheel",
            str(built_plugins_wheel),
            "--patches-dir",
            str(patches_dir),
            "--target-src",
            str(upstream_repo),
            "--target-ref",
            commit,
            "--out",
            str(tar_out),
            "--local-tar",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHON": sys.executable},
    )
    assert tar_proc.returncode == 0, f"local-tar failed:\n{tar_proc.stderr}"
    layer_tar = tar_out / "layer.tar"
    assert layer_tar.is_file()

    with tarfile.open(layer_tar, "r") as tf:
        members = {m.name: m for m in tf.getmembers()}
        # Layer 2: yeto-miles-plugins unpacked into site-packages
        site = "opt/sglang/lib/python3.12/site-packages"
        assert f"{site}/yeto_miles_plugins/__init__.py" in members
        assert f"{site}/yeto_miles_plugins/registry.py" in members
        assert f"{site}/yeto_miles_plugins-0.1.0.dist-info/INSTALLER" in members

        # Layer 3: patched file, whiteout for deleted file, and audit patch copy
        assert "root/miles/miles/utils/sample.py" in members
        patched_py = tf.extractfile(members["root/miles/miles/utils/sample.py"]).read().decode("utf-8")
        assert "# patched by layer 3" in patched_py
        assert "root/miles/miles/utils/.wh.obsolete.py" in members
        assert "opt/yeto/overlay-patches/miles/0001-sample-fix.patch" in members

        # Overlay manifest inside tar matches host manifest file
        assert "opt/yeto/overlay-manifest.json" in members
        manifest = json.loads(tf.extractfile(members["opt/yeto/overlay-manifest.json"]).read().decode("utf-8"))

    assert manifest["schema"] == "yeto.miles.overlay-manifest/v1"
    assert manifest["lineage_kind"] == "upstream_overlay"
    assert manifest["base_image_digest"] == PINNED_DIGEST_A
    assert manifest["upstream_miles_ref"] == "v0.2.1"
    assert manifest["plugins_version"] == "0.1.0"
    assert len(manifest["plugins_sha256"]) == 64
    assert manifest["patches_total_loc"] == 1
    assert len(manifest["patches"]) == 1
    p0 = manifest["patches"][0]
    assert p0["name"] == "0001-sample-fix.patch"
    assert p0["target"] == "radixark/miles@v0.2.1"
    assert p0["owner"] == "@rl-platform"
    assert p0["sunset"] == "2027-06-30"
    assert p0["loc"] == 1 and len(p0["sha256"]) == 64


def test_overlay_builder_atomic_abort_on_conflicting_patch(
    built_plugins_wheel: Path, tmp_path: Path
):
    upstream_repo = tmp_path / "upstream"
    _init_git_repo(upstream_repo, {"miles/utils/sample.py": "def value():\n    return 999\n"})
    patches_dir = tmp_path / "patches" / "miles"
    patches_dir.mkdir(parents=True)
    # Expects `return 1`, will conflict against `return 999`.
    (patches_dir / "0001-conflict.patch").write_text(_make_valid_patch(), encoding="utf-8")

    out_dir = tmp_path / "out-conflict"
    proc = subprocess.run(
        [
            "bash",
            str(BUILD_SH),
            "--base-image",
            PINNED_BASE_A,
            "--plugins-wheel",
            str(built_plugins_wheel),
            "--patches-dir",
            str(patches_dir),
            "--target-src",
            str(upstream_repo),
            "--out",
            str(out_dir),
            "--local-tar",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHON": sys.executable},
    )
    assert proc.returncode != 0
    assert "failed to apply" in proc.stderr.lower()
    assert not (out_dir / "layer.tar").exists()


def test_overlay_build_sh_builds_wheel_from_plugins_src_and_rejects_native_patch(
    make_overlay, built_plugins_wheel: Path, tmp_path: Path
):
    # Building without --plugins-wheel automatically builds yeto-miles-plugins from source.
    out_dir = tmp_path / "auto-wheel-out"
    proc = subprocess.run(
        [
            "bash",
            str(BUILD_SH),
            "--lock",
            str(EXAMPLE_LOCK),
            "--base-image",
            PINNED_BASE_A,
            "--plugins-src",
            str(PLUGINS_PKG_DIR),
            "--out",
            str(out_dir),
            "--local-tar",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHON": sys.executable},
    )
    assert proc.returncode == 0, f"auto-wheel build failed:\n{proc.stderr}"
    assert (out_dir / "layer.tar").is_file()
    manifest = json.loads((out_dir / "overlay-manifest.json").read_text(encoding="utf-8"))
    assert manifest["plugins_package"] == "yeto-miles-plugins"
    assert manifest["plugins_version"] == "0.1.0"
    assert manifest["patches"] == [] and manifest["patches_total_loc"] == 0

    # Native source (.cu) edits inside Layer 3 patches are rejected by default.
    upstream_repo = tmp_path / "native-repo"
    _init_git_repo(upstream_repo, {"csrc/kernel.cu": "__global__ void k() {}\n"})
    pdir = tmp_path / "patches-native"
    pdir.mkdir()
    (pdir / "0001-cuda.patch").write_text(
        _make_valid_patch(
            diff_body=(
                "--- a/csrc/kernel.cu\n"
                "+++ b/csrc/kernel.cu\n"
                "@@ -1,1 +1,2 @@\n"
                " __global__ void k() {}\n"
                "+// native edit\n"
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(make_overlay.OverlayBuildError, match="native source"):
        make_overlay.build_overlay_layer(
            base_image=PINNED_BASE_A,
            plugins_wheel=built_plugins_wheel,
            out_tar=tmp_path / "native.tar",
            patches_dir=pdir,
            target_src=upstream_repo,
        )


def test_overlay_same_layer_whiteout_resolution(make_overlay):
    site = make_overlay.DEFAULT_SITE_PACKAGES
    file_entry = ("file", b"x", 0o644, None)
    entries = {
        f"{site}/.wh.yeto_miles_plugins-0.1.0.dist-info": ("file", b"", 0o644, None),
        f"{site}/yeto_miles_plugins-0.1.0.dist-info/METADATA": file_entry,
        f"{site}/.wh.old_pkg-0.0.1.dist-info": ("file", b"", 0o644, None),
    }
    resolved = make_overlay.resolve_same_layer_whiteouts(entries)
    assert f"{site}/.wh.yeto_miles_plugins-0.1.0.dist-info" not in resolved
    assert f"{site}/yeto_miles_plugins-0.1.0.dist-info/.wh..wh..opq" in resolved
    assert f"{site}/.wh.old_pkg-0.0.1.dist-info" in resolved


# ---------------------------------------------------------------------------
# Task 1.4: docker/miles-overlay/customers/check_frozen.py
# ---------------------------------------------------------------------------


def test_customer_frozen_lock_validation_and_unauthorized_changes_rejected(
    check_frozen, make_overlay, built_plugins_wheel: Path, tmp_path: Path
):
    base_lock = _frozen_customer_lock(
        allowed_patches=[
            {"name": "0001-acme-fix.patch", "scope": "customer_bugfix", "incident": "INC-101"}
        ]
    )
    assert check_frozen.validate_frozen_lock(base_lock, filename="acme-20261223.lock.json").ok

    # Wrong filename date or delivery_ref mismatch fails.
    bad_name = check_frozen.validate_frozen_lock(base_lock, filename="acme-20261224.lock.json")
    assert not bad_name.ok

    # General features flag on customer_frozen fails.
    gen_feat = _frozen_customer_lock()
    gen_feat["customer"]["allow_general_features"] = True
    assert not check_frozen.validate_frozen_lock(gen_feat, filename="acme-20261223.lock.json").ok

    # 1. Unauthorized base image upgrade on frozen customer target -> REJECTED.
    upgraded_base = _frozen_customer_lock(
        base_digest=PINNED_DIGEST_B,
        allowed_patches=base_lock["customer"]["allowed_patches"],
    )
    rep_base = check_frozen.check_frozen_modification(
        base_lock, upgraded_base, filename="acme-20261223.lock.json"
    )
    assert not rep_base.ok
    assert any("base_image" in e and "upstream" in e.lower() for e in rep_base.errors)

    # 2. Unauthorized general plugin upgrade on frozen customer target -> REJECTED.
    upgraded_plugin = _frozen_customer_lock(
        plugins_version="0.2.0",
        allowed_patches=base_lock["customer"]["allowed_patches"],
    )
    rep_plugin = check_frozen.check_frozen_modification(
        base_lock, upgraded_plugin, filename="acme-20261223.lock.json"
    )
    assert not rep_plugin.ok
    assert any("plugin" in e.lower() and "upstream" in e.lower() for e in rep_plugin.errors)

    # 3. Adding unapproved patch without --allow-emergency-hotfix -> REJECTED.
    added_patch = _frozen_customer_lock(
        allowed_patches=[
            *base_lock["customer"]["allowed_patches"],
            {"name": "0002-new-feature.patch", "scope": "general_feature", "incident": "FEAT-9"},
        ]
    )
    assert not check_frozen.check_frozen_modification(
        base_lock, added_patch, filename="acme-20261223.lock.json"
    ).ok

    # 4. Approved scoped customer_bugfix hotfix WITH allow_emergency_hotfix -> ALLOWED.
    emergency_fix = _frozen_customer_lock(
        allowed_patches=[
            *base_lock["customer"]["allowed_patches"],
            {"name": "0002-acme-oom-fix.patch", "scope": "customer_bugfix", "incident": "INC-202"},
        ]
    )
    assert check_frozen.check_frozen_modification(
        base_lock,
        emergency_fix,
        filename="acme-20261223.lock.json",
        allow_emergency_hotfix=True,
    ).ok

    # 5. Overlay build with customer_frozen lock rejects unwhitelisted patch in manifest!
    upstream_repo = tmp_path / "up"
    _init_git_repo(upstream_repo, {"miles/utils/sample.py": "def value():\n    return 1\n"})
    pdir = tmp_path / "p-unlisted"
    pdir.mkdir()
    (pdir / "0099-general-feature.patch").write_text(_make_valid_patch(), encoding="utf-8")
    with pytest.raises(make_overlay.OverlayBuildError, match="allowed_patches"):
        make_overlay.build_overlay_layer(
            base_image=PINNED_BASE_A,
            plugins_wheel=built_plugins_wheel,
            out_tar=tmp_path / "cust.tar",
            lineage_kind="customer_frozen",
            patches_dir=pdir,
            target_src=upstream_repo,
            lock=base_lock,
        )

    # Whitelisted patch builds cleanly and records customer_frozen metadata!
    pdir_ok = tmp_path / "p-ok"
    pdir_ok.mkdir()
    (pdir_ok / "0001-acme-fix.patch").write_text(_make_valid_patch(), encoding="utf-8")
    res = make_overlay.build_overlay_layer(
        base_image=PINNED_BASE_A,
        plugins_wheel=built_plugins_wheel,
        out_tar=tmp_path / "cust-ok.tar",
        lineage_kind="customer_frozen",
        patches_dir=pdir_ok,
        target_src=upstream_repo,
        lock=base_lock,
    )
    assert res["manifest"]["lineage_kind"] == "customer_frozen"
    assert res["manifest"]["customer"]["delivery_ref"] == "customer/acme-20261223"


def test_customer_frozen_git_diff_ci_check(tmp_path: Path):
    repo = tmp_path / "ci-repo"
    lock_rel = "docker/miles-overlay/customers/acme-20261223.lock.json"
    base_lock = _frozen_customer_lock()
    c1 = _init_git_repo(repo, {lock_rel: json.dumps(base_lock, indent=2)})

    # Unauthorized plugin version bump in commit 2.
    bad_lock = _frozen_customer_lock(plugins_version="0.9.0")
    c2 = _commit_git(repo, {lock_rel: json.dumps(bad_lock, indent=2)}, message="bump plugin on frozen target")

    cli = subprocess.run(
        [
            sys.executable,
            str(CHECK_FROZEN_SCRIPT),
            "--repo",
            str(repo),
            "--git-base",
            c1,
            "--git-head",
            c2,
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 1
    data = json.loads(cli.stdout)
    assert data["ok"] is False
    assert any("plugin" in e.lower() for e in data["errors"])


# ---------------------------------------------------------------------------
# Task 1.5: scripts/miles_upstream_sync.py
# ---------------------------------------------------------------------------


def test_upstream_sync_classifies_clean_landed_conflict_and_overdue_sunset(
    tmp_path: Path,
):
    repo = tmp_path / "synthetic-miles"
    _init_git_repo(
        repo,
        {
            "miles/a.py": "A = 1\n",
            "miles/b.py": "B = 1\n",
            "miles/c.py": "C = 1\n",
            "miles/d.py": "D = 1\n",
            "miles/e.py": "E = 1\n",
        },
        tag="v0.2.1",
    )
    # Upstream v0.3.0 absorbs patch B (B=2) and conflicts with patch C (C=99).
    _commit_git(
        repo,
        {
            "miles/b.py": "B = 2\n",
            "miles/c.py": "C = 99\n",
        },
        message="upstream v0.3.0",
        tag="v0.3.0",
    )

    patches_dir = tmp_path / "patches" / "miles"
    patches_dir.mkdir(parents=True)

    # 1. Clean patch with future Sunset.
    (patches_dir / "0001-clean.patch").write_text(
        _make_valid_patch(
            sunset="2027-06-30",
            owner="@alice",
            diff_body="--- a/miles/a.py\n+++ b/miles/a.py\n@@ -1,1 +1,1 @@\n-A = 1\n+A = 2\n",
        ),
        encoding="utf-8",
    )
    # 2. Upstream-landed patch (B=2 already in v0.3.0).
    (patches_dir / "0002-landed.patch").write_text(
        _make_valid_patch(
            sunset="2027-06-30",
            owner="@bob",
            diff_body="--- a/miles/b.py\n+++ b/miles/b.py\n@@ -1,1 +1,1 @@\n-B = 1\n+B = 2\n",
        ),
        encoding="utf-8",
    )
    # 3. Conflicting patch (expects C=1, upstream v0.3.0 has C=99).
    (patches_dir / "0003-conflict.patch").write_text(
        _make_valid_patch(
            sunset="2027-06-30",
            owner="@carol",
            diff_body="--- a/miles/c.py\n+++ b/miles/c.py\n@@ -1,1 +1,1 @@\n-C = 1\n+C = 2\n",
        ),
        encoding="utf-8",
    )
    # 4. Overdue Sunset date (2026-01-15 < 2026-12-23), applies cleanly.
    (patches_dir / "0004-expired.patch").write_text(
        _make_valid_patch(
            sunset="2026-01-15",
            owner="@dave",
            diff_body="--- a/miles/d.py\n+++ b/miles/d.py\n@@ -1,1 +1,1 @@\n-D = 1\n+D = 2\n",
        ),
        encoding="utf-8",
    )
    # 5. Explicitly renewed past today -> NOT overdue.
    (patches_dir / "0005-renewed.patch").write_text(
        _make_valid_patch(
            sunset="2026-01-15",
            owner="@erin",
            extra_headers="Renewed-Until: 2027-03-01",
            diff_body="--- a/miles/e.py\n+++ b/miles/e.py\n@@ -1,1 +1,1 @@\n-E = 1\n+E = 2\n",
        ),
        encoding="utf-8",
    )

    json_out = tmp_path / "sync-report.json"

    # Advisory run (no --strict): exits 0, writes JSON + human summary.
    adv = subprocess.run(
        [
            sys.executable,
            str(SYNC_SCRIPT),
            "--repo",
            str(repo),
            "--ref",
            "v0.3.0",
            "--patches-dir",
            str(patches_dir),
            "--today",
            "2026-12-23",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
    )
    assert adv.returncode == 0, f"advisory run failed:\n{adv.stderr}"
    assert "cleanup candidates:" in adv.stdout
    assert "0002-landed.patch" in adv.stdout
    assert "0004-expired.patch" in adv.stdout

    report = json.loads(json_out.read_text(encoding="utf-8"))
    by_name = {p["name"]: p for p in report["patches"]}
    assert by_name["0001-clean.patch"]["status"] == "clean"
    assert by_name["0001-clean.patch"]["sunset_overdue"] is False

    assert by_name["0002-landed.patch"]["status"] == "upstream_landed"
    assert by_name["0002-landed.patch"]["retirement_recommended"] is True
    assert "delete" in by_name["0002-landed.patch"]["recommended_action"]

    assert by_name["0003-conflict.patch"]["status"] == "conflict"

    assert by_name["0004-expired.patch"]["status"] == "clean"
    assert by_name["0004-expired.patch"]["sunset_overdue"] is True
    assert by_name["0004-expired.patch"]["owner"] == "@dave"
    assert by_name["0004-expired.patch"]["sunset"] == "2026-01-15"

    assert by_name["0005-renewed.patch"]["status"] == "clean"
    assert by_name["0005-renewed.patch"]["sunset_overdue"] is False

    # Verify temporary worktree was cleaned up and source repo is untouched.
    wt_list = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert wt_list.count("worktree ") == 1

    # Strict mode with overdue + conflict -> exits non-zero with clear details.
    strict_fail = subprocess.run(
        [
            sys.executable,
            str(SYNC_SCRIPT),
            "--repo",
            str(repo),
            "--ref",
            "v0.3.0",
            "--patches-dir",
            str(patches_dir),
            "--today",
            "2026-12-23",
            "--strict",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert strict_fail.returncode == 1
    strict_data = json.loads(strict_fail.stdout)
    assert strict_data["ok"] is False
    assert any(
        item["name"] == "0004-expired.patch"
        and item["owner"] == "@dave"
        and item["sunset"] == "2026-01-15"
        for item in strict_data["overdue_patches"]
    )

    # Strict mode on ONLY clean, unexpired patch -> exits 0!
    clean_only = tmp_path / "patches-clean" / "miles"
    clean_only.mkdir(parents=True)
    (clean_only / "0001-clean.patch").write_text(
        (patches_dir / "0001-clean.patch").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    strict_ok = subprocess.run(
        [
            sys.executable,
            str(SYNC_SCRIPT),
            "--repo",
            str(repo),
            "--ref",
            "v0.3.0",
            "--patches-dir",
            str(clean_only),
            "--today",
            "2026-12-23",
            "--strict",
        ],
        capture_output=True,
        text=True,
    )
    assert strict_ok.returncode == 0, f"strict clean run failed:\n{strict_ok.stdout}\n{strict_ok.stderr}"

    # Version-based Sunset: v0.3.0 triggers overdue when ref is v0.3.0, but passes on v0.2.1.
    ver_dir = tmp_path / "patches-ver" / "miles"
    ver_dir.mkdir(parents=True)
    (ver_dir / "0001-ver-sunset.patch").write_text(
        _make_valid_patch(
            sunset="v0.3.0",
            owner="@frank",
            diff_body="--- a/miles/a.py\n+++ b/miles/a.py\n@@ -1,1 +1,1 @@\n-A = 1\n+A = 2\n",
        ),
        encoding="utf-8",
    )
    ver_ok = subprocess.run(
        [
            sys.executable,
            str(SYNC_SCRIPT),
            "--repo",
            str(repo),
            "--ref",
            "v0.2.1",
            "--patches-dir",
            str(ver_dir),
            "--strict",
        ],
        capture_output=True,
        text=True,
    )
    assert ver_ok.returncode == 0
    ver_overdue = subprocess.run(
        [
            sys.executable,
            str(SYNC_SCRIPT),
            "--repo",
            str(repo),
            "--ref",
            "v0.3.0",
            "--patches-dir",
            str(ver_dir),
            "--strict",
        ],
        capture_output=True,
        text=True,
    )
    assert ver_overdue.returncode == 1

    # Sequential patch queue (patch 2 builds on patch 1) + --fail-on-landed check.
    seq_dir = tmp_path / "patches-seq" / "miles"
    seq_dir.mkdir(parents=True)
    (seq_dir / "0001-step1.patch").write_text(
        _make_valid_patch(
            sunset="2027-06-30",
            diff_body="--- a/miles/a.py\n+++ b/miles/a.py\n@@ -1,1 +1,1 @@\n-A = 1\n+A = 2\n",
        ),
        encoding="utf-8",
    )
    (seq_dir / "0002-step2.patch").write_text(
        _make_valid_patch(
            sunset="2027-06-30",
            diff_body="--- a/miles/a.py\n+++ b/miles/a.py\n@@ -1,1 +1,1 @@\n-A = 2\n+A = 3\n",
        ),
        encoding="utf-8",
    )
    seq_run = subprocess.run(
        [
            sys.executable,
            str(SYNC_SCRIPT),
            "--repo",
            str(repo),
            "--ref",
            "v0.3.0",
            "--patches-dir",
            str(seq_dir),
            "--today",
            "2026-12-23",
            "--strict",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert seq_run.returncode == 0
    seq_data = json.loads(seq_run.stdout)
    assert seq_data["counts"]["clean"] == 2

    landed_only = tmp_path / "patches-landed" / "miles"
    landed_only.mkdir(parents=True)
    (landed_only / "0002-landed.patch").write_text(
        (patches_dir / "0002-landed.patch").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    fail_landed = subprocess.run(
        [
            sys.executable,
            str(SYNC_SCRIPT),
            "--repo",
            str(repo),
            "--ref",
            "v0.3.0",
            "--patches-dir",
            str(landed_only),
            "--today",
            "2026-12-23",
            "--strict",
            "--fail-on-landed",
        ],
        capture_output=True,
        text=True,
    )
    assert fail_landed.returncode == 1
