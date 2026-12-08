# Before any yeto module is imported (several resolve their state path at import): every
# ~/.yeto state path goes to a temporary root, and writes to the real ~/.yeto are refused
# and fail the session (tests/yeto_home_guard.py).
import yeto_home_guard as _home_guard

_home_guard.isolate()
_home_guard.install_guard()

# Also before any yeto or sky import: no test reaches or starts a sky API server of this
# machine, in this process or a child (tests/sky_server_guard.py).
import sky_server_guard as _sky_server_guard

_sky_server_guard.isolate()
_sky_server_guard.install()

RAY_LOCAL_HINT = (
    "this test starts Ray on this machine (ray.init). "
    "Add the ray_local marker to the test, and run it only with --run-ray-local."
)


def pytest_addoption(parser):
    parser.addoption(
        "--run-ray-local",
        action="store_true",
        default=False,
        help="collect and run tests marked ray_local (they start Ray on this machine)",
    )
    parser.addoption(
        "--shard",
        default=None,
        metavar="I/N",
        help="run only shard I (0-based) of N: whole test files dealt by test count, "
        "so every test runs in exactly one shard",
    )


def pytest_configure(config):
    from hard_exit import note_configure  # the outermost config is the one hard_exit may end

    note_configure(config)
    if not config.pluginmanager.has_plugin("yeto-store-env-guard"):
        config.pluginmanager.register(_StoreEnvGuard(), "yeto-store-env-guard")
    if not config.pluginmanager.has_plugin("yeto-home-guard"):
        config.pluginmanager.register(_YetoHomeGuard(), "yeto-home-guard")
    if not config.pluginmanager.has_plugin("yeto-test-body-env-guard"):
        config.pluginmanager.register(_TestBodyEnvGuard(), "yeto-test-body-env-guard")
    config.addinivalue_line(
        "markers",
        "real_nebius_sg_cleanup: keep cli._nebius_sg_cleanup unpatched (the test fakes the cloud itself)",
    )
    config.addinivalue_line(
        "markers",
        f"{_sky_server_guard.MARKER}: a child process of the test may get its own SKYPILOT_API_SERVER_ENDPOINT "
        "(tests/sky_server_guard.py; local sky API server starts stay refused)",
    )
    config.addinivalue_line(
        "markers",
        "ray_local: test starts Ray on this machine (gcs_server/raylet/ray.init); "
        "not collected unless --run-ray-local is given",
    )


import os as _os

import pytest as _pytest

# YETO_REQUIRE_MILES=1 (the Miles image venv): a test that would skip because a
# ``miles.*`` module is not importable fails instead. Without it the loss_hub
# -> loss/hub move silently skipped every upstream-parity test.
if _os.environ.get("YETO_REQUIRE_MILES") == "1":
    _importorskip = _pytest.importorskip

    def _importorskip_requiring_miles(modname, *args, **kwargs):
        if modname == "miles" or modname.startswith(("miles.", "miles_plugins")):
            import importlib

            importlib.import_module(modname)  # ImportError: the path moved or Miles is missing
        return _importorskip(modname, *args, **kwargs)

    _pytest.importorskip = _importorskip_requiring_miles

@_pytest.fixture
def ports_v1_pin(monkeypatch):
    """Pin the run to the frozen ports-v1 lineage head (the DiLoCo fork/image).

    Feature gates (DP replicas, sharded masters, distopt reader, loss variants)
    and the pin-bound GPU declarations hold on that lineage; on the k31 lineage
    they are off until the batch that brings the feature back (B2/B8) or the
    GPU re-verification lands (yeto-adapter.md 4.2/4.5). Tests of the gate and
    declaration machinery use this fixture; test_rl_engine_pins checks the k31
    pin's own (empty) state.
    """
    from yeto.rl.adapters.miles import config as miles_config
    from yeto.rl.adapters.miles import pins

    monkeypatch.setattr(pins, "MILES_NEXT_COMMIT", pins.MILES_PORTS_V1_COMMIT)
    monkeypatch.setattr(miles_config, "MILES_NEXT_COMMIT", pins.MILES_PORTS_V1_COMMIT)
    return pins.MILES_PORTS_V1_COMMIT


# decoupling 7.7a: islands must declare a compat_group (no default in code).
# Unit tests that build identities at import time run as one H100 island;
# tests of the missing-value error delete it with monkeypatch.
# RISK (as every production default this file changes for every test: DEFAULT_INNER_LR,
# YETO_PREFLIGHT_MODEL, YETO_IMAGE_MANIFEST_CHECK, YETO_SKY_SERVER_CHECK): an island
# env or a rendered argv that lacks it still passes here. A test of an argv handed to
# another process takes the production_defaults fixture (tests/prod_defaults.py;
# tests/test_prod_defaults_argv.py).
_os.environ.setdefault("YETO_RL_COMPAT_GROUP", "nvidia-h100")


import os as _os

# secret-handling-hardening: the legacy syncer refuses to start without an
# island HMAC key. Unit tests spawn it without one on 127.0.0.1; the explicit
# opt-out is inherited by every syncer subprocess.
_os.environ.setdefault("YETO_SYNCER_ALLOW_UNAUTHENTICATED", "1")


_ORIGINAL_ISLAND_HMAC_KEY = _os.environ.get("YETO_ISLAND_HMAC_KEY")


def _reset_island_hmac_key():
    if _ORIGINAL_ISLAND_HMAC_KEY is None:
        _os.environ.pop("YETO_ISLAND_HMAC_KEY", None)
    else:
        _os.environ["YETO_ISLAND_HMAC_KEY"] = _ORIGINAL_ISLAND_HMAC_KEY


# The s3 store client's variables (yeto.cloud.s3_store: endpoint, region, profile, key):
# the launch exports the endpoint into the launcher's own environment
# (launch.storage.apply_object_store_endpoint) and a store CLI puts --endpoint-url /
# --profile there (s3_store.apply_store_client_arguments), both into os.environ directly.
# Restored around every test, so no test sees another's store (a sky island then takes a
# leaked R2 endpoint for its own store). Names only; no value is printed.
_STORE_ENV_NAMES = ("YETO_RL_STORE_S3_ENDPOINT_URL", "YETO_RL_STORE_S3_REGION", "YETO_RL_STORE_S3_PROFILE",
                    "YETO_RL_STORE_S3_ACCESS_KEY_ID", "YETO_RL_STORE_S3_SECRET_ACCESS_KEY",
                    "YETO_RL_STORE_S3_SESSION_TOKEN", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3")


class _StoreEnvGuard:
    """Hooks, not a fixture: autouse fixtures of one scope set up in name order, so a test's
    monkeypatch may be torn down after any fixture of ours and put a deleted value back.
    Saved before any fixture of a test is set up; restored after every one is torn down. A
    plugin of its own (registered in pytest_configure): this module's pytest_runtest_teardown
    is the syncer reaper's."""

    @_pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_setup(self, item):
        item._yeto_store_env = {name: _os.environ.get(name)
                                for name in (*_STORE_ENV_NAMES, *_home_guard.RESTORED_ENV)}
        yield

    @_pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_teardown(self, item, nextitem):
        yield
        for name, value in getattr(item, "_yeto_store_env", {}).items():
            if value is None:
                _os.environ.pop(name, None)
            else:
                _os.environ[name] = value


class _TestBodyEnvGuard:
    """What a test body writes into os.environ itself is put back when the body ends. Island
    entries, worker setup and trial runners export their switches there, as in their own
    process; called in-process they leaked into every later test of the session (LOCAL_RANK,
    YETO_ASCEND_PLUGIN_STACK, YETO_K31_PARTIAL_EXPERTS_PORTS, AGENTENV_API_URL, ...). Saved after
    every fixture is set up, so what fixtures set stays theirs to undo."""

    @_pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        saved = dict(_os.environ)
        yield
        now = dict(_os.environ)
        for name in now.keys() - saved.keys():
            _os.environ.pop(name, None)
        for name, value in saved.items():
            if now.get(name) != value:
                _os.environ[name] = value


class _YetoHomeGuard:
    """Names the running test in what the real-~/.yeto guard records."""

    @_pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        _home_guard.set_current_test(item.nodeid)
        yield
        _home_guard.set_current_test("<between tests>")


def _report_yeto_home(session) -> None:
    """End of the outermost session: a refused write to the real ~/.yeto or ~/yeto-output
    (in this process, or a child named it) fails it; an entry there that is new or changed
    since the start (a child process, or another process on this machine) is a warning."""
    errors, warnings = _home_guard.session_report()
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    write = (lambda line: tr.write_line(line)) if tr is not None else print
    if tr is not None and (errors or warnings):
        tr.ensure_newline()
    if warnings:
        write(f"WARNING real ~/.yeto or ~/yeto-output changed during the session ({len(warnings)} entries; "
              "not from this process: a child process, or another run / test session on this machine):")
        for line in warnings[:_home_guard.WARN_LIST_MAX]:
            write(f"  {line}")
        if len(warnings) > _home_guard.WARN_LIST_MAX:
            write(f"  ... {len(warnings) - _home_guard.WARN_LIST_MAX} more")
    if errors:
        write(f"ERROR tests tried to write the real ~/.yeto or ~/yeto-output ({len(errors)} refused; "
              "tests/yeto_home_guard.py):")
        for line in errors[:_home_guard.WARN_LIST_MAX]:
            write(f"  {line}")
        if len(errors) > _home_guard.WARN_LIST_MAX:
            write(f"  ... {len(errors) - _home_guard.WARN_LIST_MAX} more")
        if session.exitstatus == 0:
            session.exitstatus = 1


@_pytest.fixture(autouse=True)
def _island_hmac_key_does_not_leak():
    """launcher.island_hmac_secret may generate a legacy key into os.environ
    (also from module-scoped fixtures); reset it around every test so no
    syncer subprocess of another test inherits it."""
    _reset_island_hmac_key()
    yield
    _reset_island_hmac_key()


@_pytest.fixture(scope="session", autouse=True)
def _local_output_in_tmp(tmp_path_factory):
    """The launcher's copy of a run's output on this machine (``yeto.delivery.local_output_dir``,
    ``~/yeto-output`` by default) goes to one directory of the session, for every test: a
    launch a test runs never creates or writes the real ~/yeto-output (yeto_home_guard). A
    test of the default deletes the variable with monkeypatch."""
    from yeto.delivery import LOCAL_OUTPUT_ENV

    patch = _pytest.MonkeyPatch()
    patch.setenv(LOCAL_OUTPUT_ENV, str(tmp_path_factory.mktemp("yeto-output")))
    yield
    patch.undo()


@_pytest.fixture(scope="session", autouse=True)
def _subprocess_defaults_bound_first(_local_output_in_tmp):
    """Before the first test: no yeto module is first imported under a test's subprocess stub,
    which it would keep as its ``run=subprocess.run`` default (tests/subprocess_defaults.py)."""
    import subprocess_defaults

    subprocess_defaults.import_modules()


@_pytest.fixture(autouse=True)
def _nc_tools_unpinned():
    """yeto.launch.nc.client.configure_tools pins the National Compute tools for the process
    (an NC provider built from a pool config does), read with the environment of that moment: a
    test's NC_QUERY=true stayed the query tool of every later NcClient (store-sim's nc_ownership
    check then saw "true status" calls). Every test starts unpinned."""
    from yeto.launch.nc import client

    client._TOOLS = None


@_pytest.fixture(autouse=True)
def _reap_syncer_groups():
    """Kill every process group a test started with process_groups.group_popen,
    also when the test failed or timed out before its own cleanup ran."""
    yield
    from process_groups import reap_groups

    reap_groups()


@_pytest.fixture(autouse=True)
def _no_teardown_diagnostics(monkeypatch):
    """launcher.teardown_island pulls logs over ssh/sky before a teardown;
    unit tests exercise it explicitly (test_verda_provider.py) instead."""
    monkeypatch.setenv("YETO_TEARDOWN_DIAG", "0")


@_pytest.fixture(autouse=True)
def _no_modal_volume_listing(monkeypatch):
    """pool --dry-run lists an agentic Modal pool's volume (modal_provider.task_dir_report);
    unit tests pass a fake reader instead of calling Modal."""
    monkeypatch.setenv("YETO_MODAL_VOLUME_CHECK", "0")


@_pytest.fixture(autouse=True)
def _no_real_nebius_sg_cleanup(request, monkeypatch):
    """`yeto down` of a Nebius run deletes the run's leaked security groups through
    the real Nebius API; unit tests must never reach the cloud. Tests of the cleanup
    call yeto.cloud.nebius_sg_cleanup with a fake sky module instead."""
    if request.node.get_closest_marker("real_nebius_sg_cleanup") is None:
        from yeto import cli

        monkeypatch.setattr(cli, "_nebius_sg_cleanup", lambda name, meta: [])


@_pytest.fixture(autouse=True)
def _no_real_model_preflight(monkeypatch):
    """The launch's model preflight asks the Hub / Modal / the bucket; unit tests
    never reach them. Tests of the check set --preflight-model and fake the probes.

    RISK: a rendered launch argv that a real run refuses without --preflight-model off
    passes every test (an image smoke's trainer argv did). production_defaults below
    turns the check back on with stub probes."""
    monkeypatch.setenv("YETO_PREFLIGHT_MODEL", "off")


@_pytest.fixture(autouse=True)
def _no_remote_model_config(monkeypatch):
    """A verl launch without the model's config.json in this host's files fetches it
    (fragment_preflight.remote_hf_config: the Hub, a store, a Modal volume); unit tests
    never reach them. Tests of the fetch call _fetch_config with fake probes."""
    from yeto.launch import fragment_preflight

    monkeypatch.setattr(fragment_preflight, "remote_hf_config", lambda args: (None, "unit tests fetch nothing"))


@_pytest.fixture(autouse=True)
def _no_real_image_manifest_check(monkeypatch):
    """A sky verl island's launch asks the registry for its image manifest
    (launch.image_manifest); unit tests never reach a registry. Tests of the check
    clear the variable and pass a fake opener."""
    monkeypatch.setenv("YETO_IMAGE_MANIFEST_CHECK", "off")


@_pytest.fixture(autouse=True)
def _no_host_disk_check(monkeypatch):
    """The on-site syncer service checks the free space of this host's disk for its
    checkpoints (launch.syncer_disk); unit tests never depend on this host's disk. Tests
    of the check clear the variable and pass a fake statvfs."""
    monkeypatch.setenv("YETO_SYNCER_DISK_CHECK", "off")


@_pytest.fixture(autouse=True)
def _no_sky_server_version_check(monkeypatch):
    """The launch preflight asks the running sky API server for its version (GET
    /api/health); unit tests never depend on a server of this host. Tests of the
    check clear the variable and pass a fake server_common."""
    monkeypatch.setenv("YETO_SKY_SERVER_CHECK", "off")


@_pytest.fixture(autouse=True)
def _no_sky_api_server(request, monkeypatch):
    """A sky client that finds no server at a local endpoint starts one, which outlives
    the session on this machine's sky port. Every test starts with the refusing endpoint
    and sky's own local-start switch off (also after a test that wrote os.environ
    directly), sky's auto-start raising in this process, and every child process given
    both variables (tests/sky_server_guard.py). Tests of code that talks to sky use a
    fake sky or server_common; a test whose child must get another endpoint carries
    @pytest.mark.allow_sky_endpoint."""
    for name, value in _sky_server_guard.ENV.items():
        monkeypatch.setenv(name, value)
    _sky_server_guard.install()
    _sky_server_guard.allow_endpoint(request.node.get_closest_marker(_sky_server_guard.MARKER) is not None)
    yield
    _sky_server_guard.allow_endpoint(False)


@_pytest.fixture(autouse=True)
def _no_ssh_connection_reuse(monkeypatch):
    """The launcher's ssh calls reuse a master connection (ssh_transport), which reads
    the user's SSH configuration (``ssh -G``) and keeps sockets under ~/.yeto; unit
    tests never open a real ssh. Tests of the transport clear the variable."""
    monkeypatch.setenv("YETO_SSH_MUX", "off")


@_pytest.fixture(autouse=True)
def _no_real_ssh_config(tmp_path, monkeypatch):
    """A provider's attach adds an Include of its alias file to ~/.ssh/config
    (node_pool.include_ours); unit tests never edit the user's own file. Tests of the
    include set node_pool.SSH_CONFIG themselves."""
    from yeto.launch.nc import node_pool

    monkeypatch.setattr(node_pool, "SSH_CONFIG", tmp_path / "home-ssh" / "config")


@_pytest.fixture(autouse=True)
def _fixed_thread_reading(monkeypatch):
    """launch-preflight-guards: launch() reads this user's thread count from
    /proc; unit tests must not depend on (or wait for) the host's threads.
    Tests of the thread preflight pass their own counter."""
    from yeto import launch_preflight

    monkeypatch.setattr(launch_preflight, "count_threads",
                        lambda *a, **k: launch_preflight.ThreadCount(100, 0, False, 1))


def pytest_collection_modifyitems(config, items):
    """Deselect ray_local tests unless --run-ray-local is given (deselect, not skip,
    so that no fixture of these tests runs). Then keep only this --shard."""
    if not config.getoption("--run-ray-local"):
        keep, drop = [], []
        for item in items:
            (drop if item.get_closest_marker("ray_local") else keep).append(item)
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = keep
    _select_shard(config, items)
    if not _syncer_build.TOOLCHAIN.ok:
        for item in items:
            reason = _syncer_build.skip_reason(item)
            if reason:
                item.add_marker(_pytest.mark.skip(reason=reason))


def _select_shard(config, items):
    spec = config.getoption("--shard")
    if not spec:
        return
    index, count = (int(x) for x in spec.split("/"))
    if not 0 <= index < count:
        raise _pytest.UsageError(f"--shard {spec}: need 0 <= I < N")
    # Whole files, so each file's tests keep their serial order and module state;
    # files dealt largest-first to the shard with the fewest tests (ties by name),
    # which is deterministic across runners.
    per_file: dict[str, int] = {}
    for item in items:
        path = item.nodeid.split("::", 1)[0]
        per_file[path] = per_file.get(path, 0) + 1
    load = [0] * count
    shard_of: dict[str, int] = {}
    for path, n in sorted(per_file.items(), key=lambda kv: (-kv[1], kv[0])):
        target = min(range(count), key=lambda s: (load[s], s))
        shard_of[path] = target
        load[target] += n
    keep = [item for item in items if shard_of[item.nodeid.split("::", 1)[0]] == index]
    drop = [item for item in items if shard_of[item.nodeid.split("::", 1)[0]] != index]
    print(f"\nshard {index}/{count}: {len(keep)} of {len(items)} tests")
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


@_pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session):
    """Build the syncer binary before the first test when a selected test needs it.

    Otherwise the cold build (8-40 s on a CI runner) ran in the setup of whichever
    syncer test came first in the shard and counted against that test's timeout
    (test_delta_protocol: 20 s, all 12 cases errored). A failed build is only
    reported here: the tests that need the binary rebuild and fail with cargo's error.
    """
    if session.config.option.collectonly:
        return None
    from syncer_build import build_syncer, uses_syncer_build

    if any(uses_syncer_build(item) and not item.get_closest_marker("skip") for item in session.items):
        try:
            build_syncer()
        except Exception as exc:  # noqa: BLE001 - surfaced again by the tests that need it
            print(f"\nsyncer pre-build failed ({exc!r}); syncer tests will retry the build")
    return None


def _blocked_ray_init(*_args, **_kwargs):
    raise RuntimeError(RAY_LOCAL_HINT)


def _patch_ray_init(ray_module):
    """Replace ray.init (and the worker init it aliases); return an undo function."""
    import importlib

    worker = importlib.import_module("ray._private.worker")
    saved = [(ray_module, ray_module.init), (worker, worker.init)]
    ray_module.init = _blocked_ray_init
    worker.init = _blocked_ray_init

    def undo():
        for owner, original in saved:
            owner.init = original

    return undo


class _PatchRayOnImport:
    """Meta-path finder: patch ray.init right after `import ray` runs.
    The guard does not import ray itself, so tests that assert
    "ray" not in sys.modules still hold."""

    def __init__(self):
        self.undo = None

    def find_spec(self, name, path=None, target=None):
        if name != "ray":
            return None
        import importlib.util
        import sys

        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec("ray")
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        real_exec = spec.loader.exec_module
        finder = self

        class _Loader:
            def create_module(self, spec):
                return None

            def exec_module(self, module):
                real_exec(module)
                finder.undo = _patch_ray_init(module)

        spec.loader = _Loader()
        return spec


@_pytest.fixture(autouse=True)
def _block_unmarked_ray_init(request):
    """Default run: make ray.init fail in tests without the ray_local marker.
    This does not stop a subprocess that runs `ray start`; the marker audit covers that."""
    if request.config.getoption("--run-ray-local") or request.node.get_closest_marker("ray_local"):
        yield
        return
    import sys

    if "ray" in sys.modules:
        undo = _patch_ray_init(sys.modules["ray"])
        try:
            yield
        finally:
            undo()
        return
    finder = _PatchRayOnImport()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        if finder.undo is not None:
            finder.undo()


PPU_TEST_IPS = {f"<ppu{i}-eth0-ip>": f"192.0.2.{73 + i}" for i in range(1, 5)}  # TEST-NET-1


@_pytest.fixture(scope="session")
def ppu_plan(tmp_path_factory):
    """examples/stage1/glm53-flash-ppu.yaml + ppu-inventory.yaml with the
    <ppuN-eth0-ip> placeholders filled in with test IPs 192.0.2.74..77."""
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[1] / "examples" / "stage1"
    dst = tmp_path_factory.mktemp("stage1-ppu")
    for name in ("glm53-flash-ppu.yaml", "ppu-inventory.yaml"):
        text = (src / name).read_text()
        for placeholder, ip in PPU_TEST_IPS.items():
            text = text.replace(placeholder, ip)
        (dst / name).write_text(text)
    return dst / "glm53-flash-ppu.yaml"


# Under an isolated HOME the syncer builds with the caller's own Rust toolchain: applied
# before any test module computes its CARGO or runs cargo (tests/syncer_build.py).
import syncer_build as _syncer_build  # noqa: E402

_os.environ.update(_syncer_build.TOOLCHAIN.env)


def pytest_report_header(config):
    tc = _syncer_build.TOOLCHAIN
    if tc.env:
        return f"syncer toolchain: {tc.cargo} with {', '.join(f'{k}={v}' for k, v in sorted(tc.env.items()))}"
    return None if tc.ok else f"syncer toolchain: none ({tc.reason}); syncer tests skip"


# No yeto-syncer subprocess outlives the test that started it (tests/syncer_reaper.py).
from syncer_reaper import (  # noqa: E402,F401
    pytest_fixture_setup,
    pytest_runtest_teardown,
    pytest_sessionstart,
)
from syncer_reaper import pytest_sessionfinish as _reaper_sessionfinish  # noqa: E402

# The process leaves before libarrow's static destructors abort it (tests/hard_exit.py).
from hard_exit import note_exitstatus, pytest_unconfigure  # noqa: E402,F401


def pytest_sessionfinish(session, exitstatus):
    note_exitstatus(session, exitstatus)
    _reaper_sessionfinish(session, exitstatus)
    from hard_exit import is_outermost
    from syncer_build import remove_copies

    # after the reaper: no syncer of this session runs the copy any more; a nested
    # in-process run (pytester with this conftest) shares the process and its copies
    if is_outermost(session.config):
        remove_copies()
        _report_yeto_home(session)  # after the reaper: no child of this session writes any more
        note_exitstatus(session, session.exitstatus)
        _home_guard.remove_root()


# Most launch tests build RL argv without --inner-lr; yeto refuses that
# (yeto.launch.rl_args.refuse_unset_inner_lr). Before any test module builds a
# parser (some at import), the CLI default reads as an explicit value here;
# tests/test_rl_inner_lr_guard.py puts the marked default back.
# RISK: an argv yeto renders without --inner-lr for another `yeto launch` (run up, a
# fleet island, an image smoke) passes here and is refused on the real run. Not made
# opt-in: about 70 % of tests/test_rl_launcher.py alone build RL argv without it. The
# rendered-argv tests take production_defaults instead (tests/test_prod_defaults_argv.py).
import yeto.cli as _yeto_cli  # noqa: E402

_yeto_cli.DEFAULT_INNER_LR = 3e-4


@_pytest.fixture
def production_defaults(monkeypatch):
    """Opt-in: undo, for this test, every production default this file changes that a
    rendered argv's own process does not get (the --inner-lr default, the model / image
    manifest / sky server checks, the compat group), with stub Hub, store, registry and
    sky server probes that answer "present" (tests/prod_defaults.py). Returns the record
    of the probes asked."""
    import prod_defaults

    return prod_defaults.apply(monkeypatch)


@_pytest.fixture(autouse=True)
def _no_release_download_spread(monkeypatch):
    """Background release downloads start at once in tests (production spreads them 0..5 s)."""
    from yeto.rl.engine import policy_release as _pr

    monkeypatch.setattr(_pr, "DOWNLOAD_SPREAD_S", 0.0)
