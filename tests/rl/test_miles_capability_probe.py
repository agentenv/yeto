"""Unit and CLI tests for Miles/SGLang capability probing and dual-mode runtime verification."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path
from unittest import mock

import pytest

from yeto.rl.adapters.miles import capability_probe as cp
from yeto.rl.adapters.miles import pins, revision

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHECK_SCRIPT = _REPO_ROOT / "scripts" / "check_image_symbols.py"


def _clear_imported_packages(*prefixes: str) -> None:
    for name in list(sys.modules):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            sys.modules.pop(name, None)


def _write_pkg_file(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip(), encoding="utf-8")
    return path


def _install_real_miles_pkg(
    root: Path,
    *,
    version: str = "0.2.1",
    include_load_function: bool = True,
    include_post_write: bool = True,
    include_pre_read: bool = True,
    include_tito: bool = True,
    transfer_choices: tuple[str, ...] | None = (
        "p2p",
        "broadcast",
        "broadcast_packed",
        "gpu-delta",
        "disk-delta",
    ),
    include_transfer_flag: bool = True,
) -> dict[str, Path]:
    """Create genuine on-disk ``miles`` Python modules for real-file probe testing."""
    files: dict[str, Path] = {}
    files["miles/__init__.py"] = _write_pkg_file(
        root,
        "miles/__init__.py",
        f'__version__ = "{version}"\n',
    )
    files["miles/utils/__init__.py"] = _write_pkg_file(root, "miles/utils/__init__.py", "")

    misc_src = (
        """
        def load_function(path: str):
            return path
        """
        if include_load_function
        else "VALUE = 1\n"
    )
    files["miles/utils/misc.py"] = _write_pkg_file(root, "miles/utils/misc.py", misc_src)

    arg_lines = [
        "def get_miles_extra_args_provider():",
        "    def add_arguments(parser):",
    ]
    if include_post_write:
        arg_lines.append(
            '        parser.add_argument("--custom-update-weight-post-write-path", default=None)'
        )
    if include_pre_read:
        arg_lines.append(
            '        parser.add_argument("--sglang-custom-pull-weights-pre-read-hook", default=None)'
        )
    if include_tito:
        arg_lines.append('        parser.add_argument("--tito-model", default=None)')
    if include_transfer_flag:
        if transfer_choices is None:
            arg_lines.append(
                '        parser.add_argument("--update-weight-transfer-mode", default="broadcast")'
            )
        else:
            arg_lines.append(
                f'        parser.add_argument("--update-weight-transfer-mode", '
                f"choices={list(transfer_choices)!r}, default='broadcast')"
            )
    arg_lines.extend(["        return parser", "    return add_arguments"])
    files["miles/utils/arguments.py"] = _write_pkg_file(
        root,
        "miles/utils/arguments.py",
        "\n".join(arg_lines) + "\n",
    )
    return files


def _install_real_sglang_pkg(
    root: Path,
    *,
    include_stream_output: bool = True,
    include_unified_radix_cache: bool = True,
    include_server_args: bool = True,
) -> dict[str, Path]:
    """Create genuine on-disk ``sglang`` Python modules for real-file probe testing."""
    files: dict[str, Path] = {}
    for pkg in (
        "sglang/__init__.py",
        "sglang/srt/__init__.py",
        "sglang/srt/managers/__init__.py",
        "sglang/srt/managers/scheduler_components/__init__.py",
        "sglang/srt/mem_cache/__init__.py",
    ):
        files[pkg] = _write_pkg_file(root, pkg, "")

    streamer_src = (
        """
        class SchedulerOutputStreamer:
            def stream_output(self, batch, output):
                return (batch, output)
        """
        if include_stream_output
        else """
        class SchedulerOutputStreamer:
            def emit_output_renamed(self, batch, output):
                return (batch, output)
        """
    )
    files["sglang/srt/managers/scheduler_components/output_streamer.py"] = _write_pkg_file(
        root,
        "sglang/srt/managers/scheduler_components/output_streamer.py",
        streamer_src,
    )

    radix_src = (
        """
        class UnifiedRadixCache:
            def match_prefix(self, key):
                return key
            def insert(self, key, value):
                return (key, value)
        """
        if include_unified_radix_cache
        else "class LegacyRadixCache:\n    pass\n"
    )
    files["sglang/srt/mem_cache/unified_radix_cache.py"] = _write_pkg_file(
        root,
        "sglang/srt/mem_cache/unified_radix_cache.py",
        radix_src,
    )

    if include_server_args:
        files["sglang/srt/server_args.py"] = _write_pkg_file(
            root,
            "sglang/srt/server_args.py",
            """
            class ServerArgs:
                @staticmethod
                def add_cli_args(parser):
                    parser.add_argument("--custom-pull-weights-pre-read-hook", default=None)
                    return parser
            """,
        )
    return files


@pytest.fixture
def isolated_site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Add an isolated temporary site-packages directory and clean up imports after each test."""
    site_dir = tmp_path / "site_pkgs"
    site_dir.mkdir()
    _clear_imported_packages("miles", "sglang")
    monkeypatch.syspath_prepend(str(site_dir))
    importlib.invalidate_caches()
    yield site_dir
    _clear_imported_packages("miles", "sglang")
    importlib.invalidate_caches()


def _write_overlay_manifest(
    path: Path,
    *,
    lineage_kind: str = "upstream_overlay",
    base_image: str = "docker.io/radixark/miles@sha256:" + "a" * 64,
    upstream_miles_ref: str = "v0.2.1",
) -> Path:
    payload = {
        "schema": pins.MILES_OVERLAY_MANIFEST_SCHEMA,
        "lineage_kind": lineage_kind,
        "base_image": base_image,
        "base_image_digest": "sha256:" + "a" * 64,
        "upstream_miles_ref": upstream_miles_ref,
        "upstream_origin": pins.MILES_UPSTREAM_REPOSITORY,
        "plugins_version": "0.1.0",
        "plugins_sha256": "b" * 64,
        "patches": [],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Task 2.1: Declarative CapabilityContract probing (pass + fail-closed + anti-mock)
# ---------------------------------------------------------------------------


def test_probe_all_named_profiles_pass_with_real_files(isolated_site: Path):
    miles_files = _install_real_miles_pkg(isolated_site)
    sglang_files = _install_real_sglang_pkg(isolated_site)

    for profile_name in ("upstream-v0.2.1", "fabric-delta", "prm-v6-sglang"):
        report = cp.probe_profile(
            profile_name,
            image_id="radixark/miles@sha256:" + "1" * 64,
            fail_closed=True,
        )
        assert report.ok is True
        assert report.missing_required == ()
        assert report.mock_violations == ()
        for cap in report.capabilities:
            assert cap.ok is True
            for check in cap.checks:
                assert check.status == "ok"
                assert check.resolved_file is not None
                assert Path(check.resolved_file).is_file()

    # Verify resolved files actually match the created files on disk.
    prm = cp.probe_profile("prm-v6-sglang", fail_closed=True)
    resolved_by_target = {
        chk.target: Path(chk.resolved_file).resolve()
        for cap in prm.capabilities
        for chk in cap.checks
        if chk.resolved_file
    }
    assert (
        resolved_by_target[
            "sglang.srt.managers.scheduler_components.output_streamer:SchedulerOutputStreamer.stream_output"
        ]
        == sglang_files["sglang/srt/managers/scheduler_components/output_streamer.py"].resolve()
    )
    assert (
        resolved_by_target["sglang.srt.mem_cache.unified_radix_cache:UnifiedRadixCache"]
        == sglang_files["sglang/srt/mem_cache/unified_radix_cache.py"].resolve()
    )
    assert miles_files["miles/utils/arguments.py"].is_file()


def test_probe_profile_passes_when_only_optional_capabilities_are_absent(isolated_site: Path):
    _install_real_miles_pkg(isolated_site)
    # No sglang installed: upstream-v0.2.1 required capabilities pass, optional sglang fails softly.
    report = cp.probe_profile("upstream-v0.2.1", fail_closed=True)
    assert report.ok is True
    assert report.missing_required == ()
    assert report.mock_violations == ()
    by_cap = {cap.capability: cap for cap in report.capabilities}
    assert by_cap["sglang_output_streamer"].required is False
    assert by_cap["sglang_output_streamer"].ok is False
    assert by_cap["sglang_unified_radix_cache"].required is False
    assert by_cap["sglang_unified_radix_cache"].ok is False


def test_capability_aliases_resolve_cleanly(isolated_site: Path):
    _install_real_miles_pkg(isolated_site)
    report = cp.probe_capabilities(
        required=("gpu-delta", "disk-delta", "broadcast-packed", "tito-model", "weight-hooks"),
        fail_closed=True,
    )
    assert report.ok is True
    names = [cap.capability for cap in report.capabilities]
    assert names == ["gpu_delta", "disk_delta", "broadcast_packed", "tito_model", "weight_hooks"]


def test_fail_closed_when_gpu_delta_choice_is_missing(isolated_site: Path):
    _install_real_miles_pkg(isolated_site, transfer_choices=("p2p", "broadcast", "disk-delta"))
    img = "radixark/miles@sha256:" + "2" * 64
    with pytest.raises(cp.CapabilityContractError) as exc_info:
        cp.probe_capabilities(required=("gpu_delta",), image_id=img, fail_closed=True)
    msg = str(exc_info.value)
    assert "gpu-delta" in msg
    assert "--update-weight-transfer-mode" in msg
    assert img in msg
    assert exc_info.value.image_id == img
    assert "--update-weight-transfer-mode=gpu-delta" in exc_info.value.missing_items


def test_fail_closed_when_transfer_flag_has_no_declared_choices(isolated_site: Path):
    _install_real_miles_pkg(isolated_site, transfer_choices=None)
    with pytest.raises(cp.CapabilityContractError) as exc_info:
        cp.probe_capabilities(required=("gpu_delta",), image_id="img-unconstrained", fail_closed=True)
    assert "declares no choices" in str(exc_info.value)
    assert "img-unconstrained" in str(exc_info.value)


def test_fail_closed_when_hook_flag_is_missing(isolated_site: Path):
    _install_real_miles_pkg(isolated_site, include_post_write=False)
    with pytest.raises(cp.CapabilityContractError) as exc_info:
        cp.probe_profile("fabric-delta", image_id="img-no-post-write", fail_closed=True)
    msg = str(exc_info.value)
    assert "--custom-update-weight-post-write-path" in msg
    assert "img-no-post-write" in msg


def test_fail_closed_when_sglang_hook_symbol_drifts(isolated_site: Path):
    _install_real_sglang_pkg(isolated_site, include_stream_output=False)
    with pytest.raises(cp.CapabilityContractError) as exc_info:
        cp.probe_profile("prm-v6-sglang", image_id="sglang-drifted:v1", fail_closed=True)
    msg = str(exc_info.value)
    assert "sglang.srt.managers.scheduler_components.output_streamer:SchedulerOutputStreamer.stream_output" in msg
    assert "sglang-drifted:v1" in msg


def test_fail_closed_when_unified_radix_cache_missing(isolated_site: Path):
    _install_real_sglang_pkg(isolated_site, include_unified_radix_cache=False)
    with pytest.raises(cp.CapabilityContractError) as exc_info:
        cp.probe_capabilities(
            required=("sglang_unified_radix_cache",),
            image_id="sglang-legacy",
            fail_closed=True,
        )
    msg = str(exc_info.value)
    assert "sglang.srt.mem_cache.unified_radix_cache:UnifiedRadixCache" in msg
    assert "sglang-legacy" in msg


def test_fail_closed_on_signature_mismatch(isolated_site: Path):
    _install_real_miles_pkg(isolated_site)
    custom = {
        "strict_loader": cp.CapabilityContract(
            name="strict_loader",
            description="Requires path and strict_flag parameters",
            symbols=(
                cp.SymbolCheck(
                    symbol="miles.utils.misc:load_function",
                    kind="callable",
                    required_params=("path", "strict_flag"),
                ),
            ),
        )
    }
    with pytest.raises(cp.CapabilityContractError) as exc_info:
        cp.probe_capabilities(
            required=("strict_loader",),
            image_id="sig-img",
            contracts=custom,
            fail_closed=True,
        )
    assert "signature_mismatch" in str(exc_info.value)
    assert "strict_flag" in str(exc_info.value)


def test_fail_closed_on_unknown_capability():
    with pytest.raises(cp.CapabilityContractError) as exc_info:
        cp.probe_capabilities(required=("nonexistent_magic_cap",), image_id="img-x", fail_closed=True)
    assert "unknown_capability" in str(exc_info.value)
    assert "nonexistent_magic_cap" in str(exc_info.value)


def test_rejects_unittest_mock_module_in_sys_modules(
    isolated_site: Path, monkeypatch: pytest.MonkeyPatch
):
    del isolated_site
    fake_mod = mock.MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler_components.output_streamer",
        fake_mod,
    )
    report = cp.probe_capabilities(
        required=("sglang_output_streamer",),
        image_id="mocked-ci",
        fail_closed=False,
    )
    assert report.ok is False
    assert report.mock_violations
    assert report.capabilities[0].checks[0].status == "mock_rejected"
    with pytest.raises(cp.CapabilityContractError, match="mock_rejected"):
        report.raise_for_failures()


def test_rejects_unittest_mock_method_patched_onto_real_class(
    isolated_site: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_real_sglang_pkg(isolated_site)
    mod = importlib.import_module("sglang.srt.managers.scheduler_components.output_streamer")
    monkeypatch.setattr(mod.SchedulerOutputStreamer, "stream_output", mock.MagicMock())
    report = cp.probe_profile("prm-v6-sglang", image_id="patched-mock", fail_closed=False)
    assert report.ok is False
    assert any("sglang_output_streamer" in v for v in report.mock_violations)
    with pytest.raises(cp.CapabilityContractError, match="mock_rejected"):
        report.raise_for_failures()


def test_rejects_in_memory_module_stub_without_real_file(
    isolated_site: Path, monkeypatch: pytest.MonkeyPatch
):
    del isolated_site
    stub = types.ModuleType("sglang.srt.mem_cache.unified_radix_cache")
    stub.UnifiedRadixCache = type("UnifiedRadixCache", (), {})
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.unified_radix_cache", stub)

    report = cp.probe_capabilities(
        required=("sglang_unified_radix_cache",),
        image_id="stub-env",
        fail_closed=False,
    )
    assert report.ok is False
    assert report.capabilities[0].checks[0].status == "mock_rejected"
    assert report.mock_violations


def test_rejects_in_memory_module_stub_with_nonexistent_file(
    isolated_site: Path, monkeypatch: pytest.MonkeyPatch
):
    del isolated_site
    stub = types.ModuleType("miles.utils.arguments")
    stub.__file__ = "/nonexistent/path/miles/utils/arguments.py"
    stub.get_miles_extra_args_provider = lambda: (
        lambda p: p.add_argument("--tito-model", default=None)
    )
    monkeypatch.setitem(sys.modules, "miles.utils.arguments", stub)

    report = cp.probe_capabilities(required=("tito_model",), fail_closed=False)
    assert report.ok is False
    assert report.capabilities[0].checks[0].status == "mock_rejected"


def test_rejects_simple_namespace_and_mock_cli_provider(
    isolated_site: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_real_miles_pkg(isolated_site)
    args_mod = importlib.import_module("miles.utils.arguments")
    monkeypatch.setattr(args_mod, "get_miles_extra_args_provider", mock.MagicMock())
    report = cp.probe_capabilities(required=("tito_model",), fail_closed=False)
    assert report.ok is False
    assert report.capabilities[0].checks[0].status == "mock_rejected"

    misc_mod = importlib.import_module("miles.utils.misc")
    monkeypatch.setattr(misc_mod, "load_function", types.SimpleNamespace())
    sym_report = cp.probe_capabilities(required=("miles_load_function",), fail_closed=False)
    assert sym_report.ok is False
    assert sym_report.capabilities[0].checks[0].status == "mock_rejected"


# ---------------------------------------------------------------------------
# Task 2.2: Dual-mode verify_miles_runtime (pin_locked vs upstream_probed)
# ---------------------------------------------------------------------------


def _fake_git_revision(monkeypatch: pytest.MonkeyPatch, root: Path, *, commit: str, origin: str, status: str = ""):
    responses = {
        ("rev-parse", "HEAD"): commit,
        ("rev-parse", "--abbrev-ref", "HEAD"): "HEAD",
        ("config", "--get", "remote.origin.url"): origin,
        ("status", "--porcelain", "--untracked-files=all"): status,
    }

    def fake_run(argv, **_kwargs):
        return types.SimpleNamespace(stdout=responses[tuple(argv[3:])] + "\n")

    monkeypatch.setattr("yeto.rl.adapters.miles.revision.subprocess.run", fake_run)
    monkeypatch.setattr(
        "yeto.rl.adapters.miles.revision.importlib.import_module",
        lambda _name: types.SimpleNamespace(__file__=root / "miles/__init__.py"),
    )
    return responses


def test_pin_locked_delegates_untouched_to_verify_miles_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    calls: list[tuple[Path, str | None, pins.MilesRevisionPins]] = []

    def spy(root, *, expected_source_sha256=None, expected=pins.MILES_NEXT_PINS):
        calls.append((Path(root), expected_source_sha256, expected))
        return Path(root).resolve()

    monkeypatch.setattr(revision, "verify_miles_revision", spy)
    result = revision.verify_miles_runtime(
        tmp_path,
        expected=pins.MILES_PORTS_V1_PINS,
        expected_source_sha256="c" * 64,
    )
    assert result.mode == pins.MILES_VERIFY_MODE_PIN_LOCKED
    assert result.root == tmp_path.resolve()
    assert os.fspath(result) == str(tmp_path.resolve())
    assert result.probe_report is None
    assert result.manifest is None
    assert calls == [(tmp_path, "c" * 64, pins.MILES_PORTS_V1_PINS)]


@pytest.mark.parametrize(
    ("pin_group", "origin"),
    [
        (pins.MILES_NEXT_PINS, "https://github.com/agentenv/miles"),
        (pins.MILES_NEXT_PINS, "https://github.com/michaellchung/miles.git"),
        (pins.MILES_PORTS_V1_PINS, "https://github.com/agentenv/miles.git"),
    ],
)
def test_pin_locked_preserves_frozen_k31_and_ports_v1_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin_group: pins.MilesRevisionPins, origin: str
):
    _fake_git_revision(monkeypatch, tmp_path, commit=pin_group.commit, origin=origin)
    res = revision.verify_miles_runtime(tmp_path, mode="pin_locked", expected=pin_group)
    assert res.root == tmp_path.resolve()
    assert res.mode == "pin_locked"


def test_pin_locked_still_rejects_radixark_upstream_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _fake_git_revision(
        monkeypatch,
        tmp_path,
        commit=pins.MILES_NEXT_COMMIT,
        origin="https://github.com/radixark/miles",
    )
    with pytest.raises(RuntimeError, match="origin mismatch"):
        revision.verify_miles_runtime(tmp_path, mode="pin_locked")


def test_upstream_probed_accepts_radixark_origin_and_reads_overlay_manifest(
    isolated_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_real_miles_pkg(isolated_site, version="0.2.1")
    manifest_file = _write_overlay_manifest(tmp_path / "overlay-manifest.json")

    def fake_git(argv, **_kwargs):
        cmd = tuple(argv[3:])
        data = {
            ("rev-parse", "HEAD"): "deadbeef" * 5,
            ("config", "--get", "remote.origin.url"): "https://github.com/radixark/miles.git",
        }
        return types.SimpleNamespace(stdout=data[cmd] + "\n")

    monkeypatch.setattr("yeto.rl.adapters.miles.revision.subprocess.run", fake_git)

    res = revision.verify_miles_runtime(
        isolated_site,
        mode="upstream_probed",
        required_capabilities=("miles_load_function", "weight_hooks", "gpu_delta", "disk_delta"),
        manifest_path=manifest_file,
    )
    assert res.mode == "upstream_probed"
    assert res.origin == "https://github.com/radixark/miles.git"
    assert pins.accepts_upstream_miles_origin(res.origin)
    assert res.commit == "deadbeef" * 5
    assert res.miles_version == "0.2.1"
    assert res.manifest is not None
    assert res.manifest["lineage_kind"] == "upstream_overlay"
    assert res.image_id == "docker.io/radixark/miles@sha256:" + "a" * 64
    assert res.probe_report is not None and res.probe_report.ok is True


def test_upstream_probed_works_without_manifest_using_installed_miles_metadata(
    isolated_site: Path, tmp_path: Path
):
    _install_real_miles_pkg(isolated_site, version="0.2.1")
    missing_manifest = tmp_path / "no-such-manifest.json"
    res = revision.verify_miles_runtime(
        mode="upstream_probed",
        profile="upstream-v0.2.1",
        manifest_path=missing_manifest,
    )
    assert res.mode == "upstream_probed"
    assert res.manifest is None
    assert res.miles_version == "0.2.1"
    assert res.image_id == "miles==0.2.1"
    assert res.probe_report is not None and res.probe_report.ok is True


def test_upstream_probed_fails_closed_on_missing_capability_with_manifest_image_id(
    isolated_site: Path, tmp_path: Path
):
    _install_real_miles_pkg(isolated_site, transfer_choices=("p2p", "broadcast"))
    manifest_file = _write_overlay_manifest(
        tmp_path / "overlay-manifest.json",
        base_image="docker.io/radixark/miles@sha256:" + "9" * 64,
    )
    with pytest.raises(cp.CapabilityContractError) as exc_info:
        revision.verify_miles_runtime(
            mode="upstream_probed",
            required_capabilities=("gpu_delta",),
            manifest_path=manifest_file,
        )
    msg = str(exc_info.value)
    assert "gpu-delta" in msg
    assert "docker.io/radixark/miles@sha256:" + "9" * 64 in msg


def test_upstream_probed_rejects_corrupt_overlay_manifest(
    isolated_site: Path, tmp_path: Path
):
    _install_real_miles_pkg(isolated_site)
    bad = tmp_path / "bad-manifest.json"
    bad.write_text('{"schema": "wrong/v0"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="unsupported schema"):
        revision.verify_miles_runtime(mode="upstream_probed", manifest_path=bad)


def test_upstream_probed_rejects_mock_miles_module(
    isolated_site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    del isolated_site
    monkeypatch.setitem(sys.modules, "miles", mock.MagicMock())
    with pytest.raises(cp.CapabilityContractError, match="mock/stub"):
        revision.verify_miles_runtime(
            mode="upstream_probed",
            manifest_path=tmp_path / "absent.json",
        )


def test_verify_miles_runtime_rejects_unknown_mode(tmp_path: Path):
    with pytest.raises(ValueError, match="unsupported Miles verification mode"):
        revision.verify_miles_runtime(tmp_path, mode="permissive")


def test_upstream_origin_helper_accepts_radixark_and_fork_homes():
    assert pins.accepts_upstream_miles_origin("https://github.com/radixark/miles")
    assert pins.accepts_upstream_miles_origin("https://github.com/radixark/miles.git")
    assert pins.accepts_upstream_miles_origin("git@github.com:radixark/miles.git")
    assert pins.accepts_upstream_miles_origin("https://github.com/agentenv/miles")
    assert not pins.accepts_upstream_miles_origin("https://github.com/unrelated/miles")


# ---------------------------------------------------------------------------
# Task 2.3: Standalone CI/onboarding gate scripts/check_image_symbols.py
# ---------------------------------------------------------------------------


def _run_cli(args: list[str], *, extra_pythonpath: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    paths = [str(_REPO_ROOT)]
    if extra_pythonpath is not None:
        paths.insert(0, str(extra_pythonpath))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return subprocess.run(
        [sys.executable, str(_CHECK_SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_cli_list_profiles_json_and_text():
    res_txt = _run_cli(["--list-profiles"])
    assert res_txt.returncode == 0
    assert "upstream-v0.2.1" in res_txt.stdout
    assert "fabric-delta" in res_txt.stdout
    assert "prm-v6-sglang" in res_txt.stdout

    res_json = _run_cli(["--list-profiles", "--json"])
    assert res_json.returncode == 0
    data = json.loads(res_json.stdout)
    assert {"upstream-v0.2.1", "fabric-delta", "prm-v6-sglang"} <= set(data["profiles"])


def test_cli_passes_with_real_files_and_emits_resolved_paths_json(tmp_path: Path):
    site_dir = tmp_path / "env_pkgs"
    site_dir.mkdir()
    miles_files = _install_real_miles_pkg(site_dir)
    sglang_files = _install_real_sglang_pkg(site_dir)
    manifest = _write_overlay_manifest(tmp_path / "overlay-manifest.json")

    for profile_name in ("upstream-v0.2.1", "fabric-delta", "prm-v6-sglang"):
        proc = _run_cli(
            ["--profile", profile_name, "--manifest", str(manifest), "--json", "--strict"],
            extra_pythonpath=site_dir,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["ok"] is True
        assert payload["strict"] is True
        assert payload["profile"] == profile_name
        assert payload["image_id"] == "docker.io/radixark/miles@sha256:" + "a" * 64
        assert payload["missing_required"] == []
        assert payload["mock_violations"] == []
        for cap in payload["capabilities"]:
            for chk in cap["checks"]:
                assert chk["status"] == "ok"
                assert Path(chk["resolved_file"]).is_file()

    # Human-readable output smoke check
    proc_human = _run_cli(
        ["--profile", "upstream-v0.2.1", "--manifest", str(manifest), "--strict"],
        extra_pythonpath=site_dir,
    )
    assert proc_human.returncode == 0
    assert "status=PASS" in proc_human.stdout
    assert str(miles_files["miles/utils/misc.py"].resolve()) in proc_human.stdout
    assert sglang_files["sglang/srt/mem_cache/unified_radix_cache.py"].is_file()


def test_cli_exits_nonzero_when_required_flag_or_symbol_missing(tmp_path: Path):
    site_dir = tmp_path / "env_missing"
    site_dir.mkdir()
    _install_real_miles_pkg(site_dir, include_pre_read=False)
    _install_real_sglang_pkg(site_dir, include_stream_output=False)

    proc_miles = _run_cli(
        ["--profile", "upstream-v0.2.1", "--json", "--strict"],
        extra_pythonpath=site_dir,
    )
    assert proc_miles.returncode == 1
    data_miles = json.loads(proc_miles.stdout)
    assert data_miles["ok"] is False
    assert "weight_hooks" in data_miles["missing_required"]
    assert "--sglang-custom-pull-weights-pre-read-hook" in proc_miles.stdout

    proc_sglang = _run_cli(
        ["--profile", "prm-v6-sglang", "--json", "--strict"],
        extra_pythonpath=site_dir,
    )
    assert proc_sglang.returncode == 1
    data_sglang = json.loads(proc_sglang.stdout)
    assert data_sglang["ok"] is False
    assert "sglang_output_streamer" in data_sglang["missing_required"]


def test_cli_exits_nonzero_on_mock_module_and_corrupt_manifest(
    isolated_site: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    # Provide real sglang/srt/server_args.py in isolated_site so optional check stays isolated.
    _install_real_sglang_pkg(isolated_site)
    # Import script module and invoke main() with mocked/stubbed required SGLang modules.
    spec = importlib.util.spec_from_file_location("check_image_symbols_mod", _CHECK_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler_components.output_streamer",
        mock.MagicMock(),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.unified_radix_cache",
        types.ModuleType("sglang.srt.mem_cache.unified_radix_cache"),
    )

    rc = mod.main(["--profile", "prm-v6-sglang", "--json", "--strict"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert len(out["mock_violations"]) >= 2

    # Also verify --strict fails on a corrupt manifest even if capabilities pass.
    site_dir = tmp_path / "ok_site"
    site_dir.mkdir()
    _install_real_miles_pkg(site_dir)
    bad_manifest = tmp_path / "corrupt.json"
    bad_manifest.write_text("{not-json", encoding="utf-8")
    proc = _run_cli(
        ["--profile", "upstream-v0.2.1", "--manifest", str(bad_manifest), "--json", "--strict"],
        extra_pythonpath=site_dir,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert "manifest_error" in payload


def test_probe_symbol_resolves_real_yeto_repo_files():
    check = cp.SymbolCheck(
        symbol="yeto.rl.adapters.miles.revision:verify_miles_runtime",
        kind="callable",
        required_params=("root", "mode", "required_capabilities", "manifest_path"),
    )
    res = cp.probe_symbol(check, capability="self_check")
    assert res.ok is True
    assert res.status == "ok"
    assert res.resolved_file is not None
    assert Path(res.resolved_file).resolve() == Path(revision.__file__).resolve()


# ---------------------------------------------------------------------------
# B3: required_capabilities_for_argv + island_entry.main dual-mode wiring
# ---------------------------------------------------------------------------


def test_required_capabilities_for_argv_mapping():
    assert cp.required_capabilities_for_argv(None) == ("miles_load_function",)
    assert cp.required_capabilities_for_argv([]) == ("miles_load_function",)
    assert cp.required_capabilities_for_argv(
        ["--update-weight-transfer-mode", "p2p"]
    ) == ("miles_load_function",)
    assert cp.required_capabilities_for_argv(
        ["--update-weight-transfer-mode", "gpu-delta"]
    ) == ("miles_load_function", "gpu_delta")
    assert cp.required_capabilities_for_argv(
        ["--update-weight-transfer-mode=disk-delta"]
    ) == ("miles_load_function", "disk_delta")
    assert cp.required_capabilities_for_argv(
        ["--update-weight-transfer-mode", "broadcast_packed"]
    ) == ("miles_load_function", "broadcast_packed")
    assert cp.required_capabilities_for_argv(
        ["--custom-update-weight-post-write-path my_pkg.hooks:post_write"]
    ) == ("miles_load_function", "weight_hooks")
    assert cp.required_capabilities_for_argv(
        ["--sglang-custom-pull-weights-pre-read-hook=my_pkg.hooks:pre_read"]
    ) == ("miles_load_function", "weight_hooks")
    assert cp.required_capabilities_for_argv(
        ['["--update-weight-transfer-mode", "gpu-delta", "--tito-model", "qwen35"]']
    ) == ("miles_load_function", "gpu_delta", "tito_model")
    assert cp.required_capabilities_for_argv(
        [
            "--update-weight-transfer-mode gpu-delta",
            "--custom-update-weight-post-write-path a.b:c",
            "--sglang-custom-pull-weights-pre-read-hook d.e:f",
            "--tito-model qwen35",
        ]
    ) == ("miles_load_function", "gpu_delta", "weight_hooks", "tito_model")
    assert cp.required_capabilities_for_argv(None, tito_model="qwen35") == (
        "miles_load_function",
        "tito_model",
    )


def _island_main_base_argv(miles_root: Path, *extra: str) -> list[str]:
    return [
        "--model",
        "org/model",
        "--model-revision",
        "a" * 40,
        "--data",
        "org/data",
        "--data-revision",
        "b" * 40,
        "--syncer",
        "127.0.0.1:29400",
        "--learner-id",
        "0",
        "--reward-function",
        "pkg.reward:score",
        "--reward-sha256",
        "e" * 64,
        "--source-sha256",
        "d" * 64,
        "--global-rounds",
        "2",
        "--groups-per-round",
        "2",
        "--samples-per-group",
        "2",
        "--over-sampling-batch-size",
        "2",
        "--optimizer-steps",
        "1",
        "--rollout-max-response-len",
        "16",
        "--completed-groups-path",
        "/tmp/x.pt",
        "--event-tape",
        "/tmp/x.jsonl",
        "--actor-num-nodes",
        "1",
        "--actor-num-gpus-per-node",
        "1",
        "--inner-lr",
        "1e-5",
        "--seq-len",
        "64",
        "--seed",
        "1",
        "--lora-r",
        "8",
        "--lora-targets",
        "attention",
        "--miles-root",
        str(miles_root),
        *extra,
    ]


def _stub_island_attestation(monkeypatch: pytest.MonkeyPatch) -> None:
    import yeto.provenance as provenance

    monkeypatch.setattr(provenance, "verify_source_tree_sha256", lambda value: value)
    monkeypatch.setattr(provenance, "python_spec_sha256", lambda _spec: "e" * 64)


def test_island_entry_pin_locked_calls_verify_miles_revision_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from yeto.rl.adapters.miles import island_entry

    _stub_island_attestation(monkeypatch)
    rev_calls: list[tuple[str, dict[str, object]]] = []
    runtime_calls: list[dict[str, object]] = []

    class _Stop(Exception):
        pass

    def fake_verify_rev(root, **kwargs):
        rev_calls.append((str(root), kwargs))
        raise _Stop

    def fake_verify_runtime(*args, **kwargs):
        runtime_calls.append({"args": args, "kwargs": kwargs})
        raise AssertionError("verify_miles_runtime must not be called in pin_locked mode")

    monkeypatch.setattr(island_entry, "verify_miles_revision", fake_verify_rev)
    monkeypatch.setattr(island_entry, "verify_miles_runtime", fake_verify_runtime)

    with pytest.raises(_Stop):
        island_entry.main(_island_main_base_argv(tmp_path))

    assert len(rev_calls) == 1
    assert rev_calls[0][1] == {}
    assert runtime_calls == []


def test_island_entry_upstream_probed_calls_verify_miles_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from yeto.rl.adapters.miles import island_entry

    _stub_island_attestation(monkeypatch)
    runtime_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _Stop(Exception):
        pass

    def fake_verify_rev(*_args, **_kwargs):
        raise AssertionError("verify_miles_revision must not be called in upstream_probed mode")

    def fake_verify_runtime(*args, **kwargs):
        runtime_calls.append((args, kwargs))
        raise _Stop

    monkeypatch.setattr(island_entry, "verify_miles_revision", fake_verify_rev)
    monkeypatch.setattr(island_entry, "verify_miles_runtime", fake_verify_runtime)
    monkeypatch.setenv("YETO_RL_IMAGE", "docker.io/radixark/miles@sha256:" + "3" * 64)

    argv = _island_main_base_argv(
        tmp_path,
        "--rl-miles-verify-mode",
        "upstream_probed",
        "--rl-miles-upstream-passthrough",
        "--rl-miles-passthrough-argv",
        "--update-weight-transfer-mode gpu-delta --custom-update-weight-post-write-path p.h:fn",
        "--tito-model",
        "qwen35",
    )
    with pytest.raises(_Stop):
        island_entry.main(argv)

    assert len(runtime_calls) == 1
    args_pos, kwargs = runtime_calls[0]
    assert Path(str(args_pos[0])) == tmp_path.resolve()
    assert kwargs["mode"] == "upstream_probed"
    assert kwargs["required_capabilities"] == (
        "miles_load_function",
        "gpu_delta",
        "weight_hooks",
        "tito_model",
    )
    assert kwargs["image_id"] == "docker.io/radixark/miles@sha256:" + "3" * 64


def test_island_entry_upstream_probed_fails_closed_before_miles_launch(
    isolated_site: Path, monkeypatch: pytest.MonkeyPatch
):
    from yeto.rl.adapters.miles import island_entry

    _stub_island_attestation(monkeypatch)
    # Install real miles WITHOUT gpu-delta support.
    _install_real_miles_pkg(isolated_site, transfer_choices=("p2p", "broadcast"))

    post_probe_called: list[str] = []
    monkeypatch.setattr(
        island_entry,
        "probe_syncers",
        lambda _args: post_probe_called.append("probe_syncers"),
    )
    monkeypatch.setattr(
        island_entry,
        "probe_wan_link",
        lambda _args: post_probe_called.append("probe_wan_link"),
    )
    monkeypatch.setenv("YETO_RL_IMAGE", "docker.io/radixark/miles@sha256:" + "4" * 64)

    argv = _island_main_base_argv(
        isolated_site,
        "--rl-miles-verify-mode",
        "upstream_probed",
        "--rl-miles-upstream-passthrough",
        "--rl-miles-passthrough-argv",
        "--update-weight-transfer-mode gpu-delta",
    )
    with pytest.raises(cp.CapabilityContractError) as exc_info:
        island_entry.main(argv)

    msg = str(exc_info.value)
    assert "gpu-delta" in msg
    assert "docker.io/radixark/miles@sha256:" + "4" * 64 in msg
    # Failed closed strictly BEFORE probe_syncers / load_function / any Miles launch.
    assert post_probe_called == []
