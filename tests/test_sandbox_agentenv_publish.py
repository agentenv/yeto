"""AgentENV image publishing (:mod:`yeto.sandbox.agentenv_publish`): fake runners, fake registry."""

from __future__ import annotations

import json
import subprocess
import threading
import time
import types
from pathlib import Path

import pytest

from yeto.sandbox import agentenv_publish as pub
from yeto.sandbox.agentenv_images import OciArchive, _canonical
from yeto.sandbox.agentenv_types import (
    ARCHIVE,
    BUILD,
    DOCKERFILE,
    REGISTRY,
    ArchiveSpec,
    ImageNeed,
    TaskDefinitionError,
    WarmupInfraError,
)

D1 = "sha256:" + "1" * 64
D2 = "sha256:" + "2" * 64
IMG_ID = "sha256:" + "a" * 64


def gateway(**kw):
    base = {"name": "g1", "api_url": "https://gw.example", "api_key_env": "AGENTENV_API_KEY",
            "import_parallel": 4, "build_parallel": 2, "staging_registry": None}
    base.update(kw)
    return types.SimpleNamespace(**base)


def fake_name(task_id, scope, service, digest):
    return f"aenv/{task_id}-{scope}-{service}:{digest.split(':')[1][:12]}"


class Runner:
    """Records argv; ``rules`` map a predicate on argv to ``(returncode, stdout, stderr)``."""

    def __init__(self, rules=None, delay=0.0):
        self.calls: list[list[str]] = []
        self.rules = rules or []
        self.delay = delay
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def __call__(self, argv, **kwargs):
        with self.lock:
            self.calls.append(list(argv))
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            for match, answer in self.rules:
                if match(argv):
                    if isinstance(answer, BaseException):
                        raise answer
                    code, out, err = answer
                    return subprocess.CompletedProcess(argv, code, out, err)
            return subprocess.CompletedProcess(argv, 0, "", "")
        finally:
            with self.lock:
                self.active -= 1


def fake_unpack(spec, workdir):
    """Every declared image at IMG_ID, in a layout directory under ``workdir``."""
    layout = Path(workdir) / "layout.oci"
    layout.mkdir(parents=True, exist_ok=True)
    return OciArchive(layout=layout, digests={_canonical(ref): IMG_ID for ref in spec.images})


def make(gw=None, *, aenv=None, digest=None, exists=None, restore=None, build=None, **kw):
    kw.setdefault("buildctl", "/opt/aenv/aenv-buildctl")
    kw.setdefault("layout_digests", lambda layout, d: {d})
    return pub.Publisher(
        gw or gateway(), aenv=aenv or Runner(),
        registry_digest=digest or (lambda ref: D1), exists=exists or (lambda ref: False),
        build_services=build or (lambda *a, **k: {}), name=fake_name,
        restore=restore or fake_unpack, planner="aenv-compose-plan", env={}, **kw)


# -- registry digest ------------------------------------------------------------------


class FakeRegistry:
    def __init__(self, answers):
        self.answers = answers  # list of (status, headers, body), consumed in order
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        return self.answers.pop(0)


def test_pinned_reference_skips_http():
    http = FakeRegistry([])
    assert pub.registry_digest(f"yetalab/papers-2156@{D2}", http=http, env={}) == D2
    assert http.requests == []


def test_docker_hub_anonymous_token_flow():
    http = FakeRegistry([
        (401, {"WWW-Authenticate": 'Bearer realm="https://auth.docker.io/token",'
                                   'service="registry.docker.io",scope="repository:library/python:pull"'}, b""),
        (200, {}, json.dumps({"token": "T"}).encode()),
        (200, {"Docker-Content-Digest": D1}, b""),
    ])
    assert pub.registry_digest("python:3.12", http=http, env={}) == D1
    first, token, manifest = http.requests
    assert first.full_url == "https://registry-1.docker.io/v2/library/python/manifests/3.12"
    assert first.get_method() == "HEAD"
    accept = first.get_header("Accept")
    assert "application/vnd.oci.image.index.v1+json" in accept
    assert "application/vnd.docker.distribution.manifest.list.v2+json" in accept
    assert token.full_url.startswith("https://auth.docker.io/token?")
    assert "scope=repository%3Alibrary%2Fpython%3Apull" in token.full_url
    assert token.get_header("Authorization") is None
    assert manifest.get_header("Authorization") == "Bearer T"


def test_docker_hub_private_uses_credentials_env():
    http = FakeRegistry([
        (401, {"www-authenticate": 'Bearer realm="https://auth.docker.io/token",service="registry.docker.io"'}, b""),
        (200, {}, json.dumps({"access_token": "P"}).encode()),
        (200, {"Docker-Content-Digest": D2}, b""),
    ])
    env = {"HUB_USER": "yetalab", "HUB_TOKEN": "secret"}
    got = pub.registry_digest("yetalab/papers-2156:target-x", http=http, env=env,
                              user_env="HUB_USER", token_env="HUB_TOKEN")
    assert got == D2
    token = http.requests[1]
    assert token.get_header("Authorization").startswith("Basic ")
    assert "scope=repository%3Ayetalab%2Fpapers-2156%3Apull" in token.full_url


def test_private_registry_basic_auth_and_body_hash():
    http = FakeRegistry([
        (401, {"WWW-Authenticate": 'Basic realm="r"'}, b""),
        (200, {}, b""),  # HEAD without a digest header
        (200, {}, b'{"schemaVersion":2}'),
    ])
    env = {pub.REGISTRY_AUTH_ENV: json.dumps({"ghcr.io": "u:p"})}
    got = pub.registry_digest("ghcr.io/org/img:1", http=http, env=env)
    import hashlib
    assert got == "sha256:" + hashlib.sha256(b'{"schemaVersion":2}').hexdigest()
    assert http.requests[2].get_header("Authorization").startswith("Basic ")
    assert http.requests[2].get_method() == "GET"


@pytest.mark.parametrize("status,error", [(404, TaskDefinitionError), (500, WarmupInfraError),
                                          (429, WarmupInfraError), (403, WarmupInfraError)])
def test_registry_failures_classified(status, error):
    http = FakeRegistry([(status, {}, b"")])
    with pytest.raises(error) as info:
        pub.registry_digest("ghcr.io/org/img:1", http=http, env={})
    if error is TaskDefinitionError:
        assert info.value.item == "B2"
    if status == 403:
        assert "private registry auth" in str(info.value)


def test_registry_unreachable_is_infra():
    def http(request, timeout):
        raise OSError("connection refused")
    with pytest.raises(WarmupInfraError, match="unreachable"):
        pub.registry_digest("ghcr.io/org/img:1", http=http, env={})


# -- context digest --------------------------------------------------------------------


def test_context_digest_honours_dockerignore_and_mode(tmp_path):
    ctx = tmp_path / "ctx"
    ctx.mkdir()
    (ctx / "Dockerfile").write_text("FROM x\n")
    (ctx / "app.py").write_text("print(1)\n")
    (ctx / ".dockerignore").write_text("logs\n*.tmp\n")
    base = pub.context_digest(ctx, ctx / "Dockerfile")
    (ctx / "logs").mkdir()
    (ctx / "logs" / "a.txt").write_text("noise")
    (ctx / "x.tmp").write_text("noise")
    assert pub.context_digest(ctx, ctx / "Dockerfile") == base
    (ctx / "app.py").chmod(0o755)
    changed_mode = pub.context_digest(ctx, ctx / "Dockerfile")
    assert changed_mode != base
    (ctx / "app.py").write_text("print(2)\n")
    assert pub.context_digest(ctx, ctx / "Dockerfile") != changed_mode


# -- the four sources -----------------------------------------------------------------


def test_registry_imports_under_the_task_name(tmp_path):
    aenv = Runner()
    p = make(aenv=aenv)
    need = ImageNeed(scope="environment", service="main", kind=REGISTRY, ref="python:3.12")
    out = p.publish("t1", tmp_path / "task", [need], tmp_path / "work")
    ref = fake_name("t1", "environment", "main", D1)
    assert out["environment/main"].aenv_ref == ref
    assert out["environment/main"].source_digest == D1
    assert out["environment/main"].kind == REGISTRY
    (argv,) = aenv.calls
    assert argv[:5] == ["aenv", "build", "--image", "--name", ref.removeprefix("aenv/")]
    context = Path(argv[-1])
    assert context.joinpath("Dockerfile").read_text() == f"FROM python:3.12@{D1}\nRUN [\"true\"]\n"


def test_aenv_reference_only_checked(tmp_path):
    aenv = Runner()
    p = make(aenv=aenv, exists=lambda ref: ref == "aenv/web:v1",
             digest=lambda ref: pytest.fail("no digest for an aenv/ ref"))
    need = ImageNeed(scope="environment", service="web", kind=REGISTRY, ref="aenv/web:v1")
    out = p.publish("t1", tmp_path, [need], tmp_path / "w")
    assert out["environment/web"].aenv_ref == "aenv/web:v1"
    assert out["environment/web"].source_digest == "aenv/web:v1"
    assert aenv.calls == []
    missing = ImageNeed(scope="environment", service="web", kind=REGISTRY, ref="aenv/gone:v1")
    with pytest.raises(TaskDefinitionError) as info:
        p.publish("t1", tmp_path, [missing], tmp_path / "w")
    assert info.value.item == "B2"


def test_archive_unpacks_once_and_imports_from_the_local_layout(tmp_path):
    aenv, restores, wrappers = Runner(), [], []

    def restore(spec, workdir):
        restores.append(spec)
        return fake_unpack(spec, workdir)

    def record(argv, **kw):  # the wrapper exists while its import runs, and is removed after
        wrappers.append(Path(argv[argv.index("--buildctl") + 1]).read_text())
        return aenv(argv, **kw)

    spec = ArchiveSpec(parts=(tmp_path / "images.tar.gz.part-aa",), sha256="0" * 64,
                       images=("target:1", "agent:1", "verifier:1"))
    needs = [ImageNeed(scope="environment", service="target", kind=ARCHIVE, ref="target:1", archive=spec),
             ImageNeed(scope="environment", service="main", kind=ARCHIVE, ref="agent:1", archive=spec),
             ImageNeed(scope="tests", service="main", kind=ARCHIVE, ref="verifier:1", archive=spec)]
    out = make(aenv=record, restore=restore).publish("t785", tmp_path, needs, tmp_path / "w")
    assert len(restores) == 1
    assert set(out) == {"environment/target", "environment/main", "tests/main"}
    assert all(item.source_digest == IMG_ID and item.kind == ARCHIVE for item in out.values())
    target = fake_name("t785", "environment", "target", IMG_ID)
    imported = next(c for c in aenv.calls if c[4] == target.removeprefix("aenv/"))
    assert imported[:5] == ["aenv", "build", "--image", "--name", target.removeprefix("aenv/")]
    assert Path(imported[-1]).joinpath("Dockerfile").read_text() == 'FROM yeto-archive\nRUN ["true"]\n'
    layout = tmp_path / "w" / "layout.oci"
    assert wrappers[0] == pub.buildctl_wrapper("/opt/aenv/aenv-buildctl", layout, IMG_ID)
    assert len(aenv.calls) == 3
    assert not layout.exists()  # the unpacked layout is removed with the task
    assert not list((tmp_path / "w").glob("buildctl-*.sh"))


def test_archive_needs_no_staging_registry_and_no_docker(tmp_path):
    spec = ArchiveSpec(parts=(), sha256="0" * 64, images=("x:1",))
    need = ImageNeed(scope="environment", service="main", kind=ARCHIVE, ref="x:1", archive=spec)
    aenv = Runner()
    out = make(gateway(staging_registry=None), aenv=aenv).publish("t", tmp_path, [need], tmp_path / "w")
    assert out["environment/main"].kind == ARCHIVE
    assert [c[:2] for c in aenv.calls] == [["aenv", "build"]]
    assert not hasattr(pub, "DOCKER_TIMEOUT_S")


def test_archive_without_the_image_is_b3(tmp_path):
    spec = ArchiveSpec(parts=(), sha256="0" * 64, images=("x:1",))
    need = ImageNeed(scope="environment", service="main", kind=ARCHIVE, ref="y:1", archive=spec)
    with pytest.raises(TaskDefinitionError) as info:
        make().publish("t", tmp_path, [need], tmp_path / "w")
    assert info.value.item == "B3" and "docker.io/library/x:1" in str(info.value)


def test_archive_digest_pin_mismatch_is_b3(tmp_path):
    spec = ArchiveSpec(parts=(), sha256="0" * 64, images=("x:1",))
    need = ImageNeed(scope="environment", service="main", kind=ARCHIVE, ref="x:1", archive=spec)
    aenv = Runner()
    p = make(aenv=aenv, layout_digests=lambda layout, d: {d, D1})  # D1: its config digest
    with pytest.raises(TaskDefinitionError) as info:
        p.publish("t", tmp_path, [need], tmp_path / "w", expected_digests={"environment/main": D2})
    assert info.value.item == "B3"
    assert aenv.calls == []
    # The index digest or any digest below it (the classic store's image ID) as the pin passes.
    for pin in (IMG_ID, D1):
        out = p.publish("t", tmp_path, [need], tmp_path / "w", expected_digests={"environment/main": pin})
        assert out["environment/main"].source_digest == IMG_ID


def test_archive_import_failure_is_classified_and_cleaned_up(tmp_path):
    aenv = Runner([(lambda a: a[1] == "build", (1, "", "Error: error sending request: connection reset"))])
    spec = ArchiveSpec(parts=(), sha256="0" * 64, images=("x:1",))
    need = ImageNeed(scope="environment", service="main", kind=ARCHIVE, ref="x:1", archive=spec)
    with pytest.raises(WarmupInfraError):
        make(aenv=aenv).publish("t", tmp_path, [need], tmp_path / "w")
    assert not (tmp_path / "w" / "layout.oci").exists()
    assert not list((tmp_path / "w").glob("buildctl-*.sh"))


def test_buildctl_is_found_beside_aenv(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("aenv", "aenv-buildctl"):
        (bin_dir / name).write_text("#!/bin/sh\n")
        (bin_dir / name).chmod(0o755)
    p = pub.Publisher(gateway(), aenv=Runner(), name=fake_name, env={"PATH": str(bin_dir)})
    assert p._buildctl_path() == str((bin_dir / "aenv-buildctl").resolve())
    (bin_dir / "aenv-buildctl").unlink()
    with pytest.raises(WarmupInfraError, match="aenv-buildctl"):
        p._buildctl_path()


def test_the_wrapper_adds_the_layout_only_to_the_build(tmp_path):
    # Runs the real wrapper text against a fake buildctl that prints its argv.
    fake = tmp_path / "buildctl"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    script = tmp_path / "wrap.sh"
    script.write_text(pub.buildctl_wrapper(str(fake), Path("/l a"), "sha256:ab"))
    script.chmod(0o755)
    build = subprocess.run([str(script), "--addr", "unix:///s", "build", "--local", "context=/c"],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    assert build == ["--addr", "unix:///s", "build", "--local", "context=/c", "--oci-layout", "yeto=/l a",
                     "--opt", "context:yeto-archive=oci-layout://yeto@sha256:ab"]
    assert subprocess.run([str(script), "--version"], capture_output=True, text=True,
                          check=True).stdout.splitlines() == ["--version"]


def test_dockerfile_builds_on_gateway(tmp_path):
    env_dir = tmp_path / "task" / "environment"
    env_dir.mkdir(parents=True)
    (env_dir / "Dockerfile").write_text("FROM ubuntu\n")
    aenv = Runner()
    need = ImageNeed(scope="environment", service="main", kind=DOCKERFILE, context=env_dir)
    out = make(aenv=aenv).publish("t2", tmp_path / "task", [need], tmp_path / "w")
    digest = pub.context_digest(env_dir, env_dir / "Dockerfile")
    ref = fake_name("t2", "environment", "main", digest)
    assert out["environment/main"].aenv_ref == ref and out["environment/main"].source_digest == digest
    assert aenv.calls == [["aenv", "build", "--image", "--name", ref.removeprefix("aenv/"),
                           "-f", str(env_dir / "Dockerfile"), "--progress", "plain", str(env_dir)]]


def test_build_services_reused_once_per_compose_file(tmp_path):
    env_dir = tmp_path / "task" / "environment"
    (env_dir / "web").mkdir(parents=True)
    compose = env_dir / "docker-compose.yaml"
    compose.write_text("services:\n  main:\n    image: python:3.12\n  web:\n    build: ./web\n  db:\n    build: ./db\n")
    calls = []

    def build(planner, planner_file, compose_path, stem, child_env, *, runner, aenv):
        calls.append((planner, compose_path, stem))
        return {"web": D1, "db": D2}

    needs = [ImageNeed(scope="environment", service="web", kind=BUILD, context=env_dir / "web", compose_file=compose),
             ImageNeed(scope="environment", service="db", kind=BUILD, context=env_dir / "db", compose_file=compose)]
    out = make(build=build).publish("t3", tmp_path / "task", needs, tmp_path / "w")
    assert calls == [("aenv-compose-plan", compose, "task")]
    assert out["environment/web"].aenv_ref == D1 and out["environment/db"].aenv_ref == D2
    assert out["environment/web"].source_digest == pub.context_digest(env_dir / "web")
    assert out["environment/db"].kind == BUILD


def test_build_failure_classified(tmp_path):
    from yeto.rl.harness.harbor.agentenv_compose import ComposeInfraError

    compose = tmp_path / "task" / "environment" / "docker-compose.yaml"
    compose.parent.mkdir(parents=True)
    compose.write_text("services:\n  main:\n    build: .\n")
    need = ImageNeed(scope="environment", service="main", kind=BUILD, compose_file=compose)

    def failing(message):
        def build(*a, **k):
            raise ComposeInfraError(message)
        return build

    with pytest.raises(TaskDefinitionError) as info:
        make(build=failing("x: `aenv compose build` failed (1) for services main; ... "
                           "RUN apt-get install nope: exit code 100")).publish("t", tmp_path / "task", [need], tmp_path / "w")
    assert info.value.item == "B3"
    with pytest.raises(WarmupInfraError):
        make(build=failing("x: `aenv compose build` failed (1) for services main; HTTP 503: busy")) \
            .publish("t", tmp_path / "task", [need], tmp_path / "w")
    with pytest.raises(WarmupInfraError):
        make(build=failing("x: `aenv compose build` timed out after 4200 s")) \
            .publish("t", tmp_path / "task", [need], tmp_path / "w")


# -- skipping, classification ----------------------------------------------------------


def test_already_published_skips_every_command(tmp_path):
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM ubuntu\n")
    spec = ArchiveSpec(parts=(), sha256="0" * 64, images=("x:1",))
    needs = [ImageNeed(scope="environment", service="main", kind=REGISTRY, ref="python:3.12"),
             ImageNeed(scope="environment", service="side", kind=DOCKERFILE, context=env_dir),
             ImageNeed(scope="tests", service="main", kind=ARCHIVE, ref="x:1", archive=spec)]
    aenv = Runner()
    out = make(aenv=aenv, exists=lambda ref: True).publish("t", tmp_path, needs, tmp_path / "w")
    assert len(out) == 3
    assert aenv.calls == []


@pytest.mark.parametrize("stderr,error,item", [
    ("Error: HTTP 404: image 'x' not found", TaskDefinitionError, "B2"),
    ("Error: HTTP 500: pull and publish image 'x': boom", WarmupInfraError, None),
    ("Error: transport error: Connection refused", WarmupInfraError, None),
    ("failed to resolve source metadata: pull access denied, repository does not exist", WarmupInfraError, None),
    ("authentication failed (HTTP 401 Unauthorized); run `aenv auth` to update your API key",
     WarmupInfraError, None),
])
def test_import_failure_classified(tmp_path, stderr, error, item):
    aenv = Runner([(lambda a: True, (1, "", stderr))])
    need = ImageNeed(scope="environment", service="main", kind=REGISTRY, ref="python:3.12")
    with pytest.raises(error) as info:
        make(aenv=aenv).publish("t", tmp_path, [need], tmp_path / "w")
    if item:
        assert info.value.item == item
    if "denied" in stderr:
        assert "private registry auth" in str(info.value)


def test_missing_cli_and_timeout_are_infra(tmp_path):
    need = ImageNeed(scope="environment", service="main", kind=REGISTRY, ref="python:3.12")
    with pytest.raises(WarmupInfraError, match="not installed"):
        make(aenv=Runner([(lambda a: True, FileNotFoundError())])).publish("t", tmp_path, [need], tmp_path / "w")
    with pytest.raises(WarmupInfraError, match="timed out"):
        make(aenv=Runner([(lambda a: True, subprocess.TimeoutExpired("aenv", 1))])) \
            .publish("t", tmp_path, [need], tmp_path / "w")


def test_aenv_env_points_at_the_gateway(tmp_path):
    p = pub.Publisher(gateway(), env={"AGENTENV_API_KEY": "k"}, name=fake_name)
    env = p.aenv_env()
    text = (Path(env["XDG_CONFIG_HOME"]) / "aenv" / "credentials").read_text()
    assert text == 'url = "https://gw.example"\napi_key = "k"\n'
    assert p.aenv_env() is env
    assert "XDG_CONFIG_HOME" not in pub.Publisher(gateway(), env={}, name=fake_name).aenv_env()


# -- concurrency ----------------------------------------------------------------------


def test_import_and_build_limits_hold_across_threads(tmp_path):
    aenv = Runner(delay=0.05)
    imports = []
    builds = []
    lock = threading.Lock()
    active = {"import": 0, "build": 0}

    def tracking(argv, **kwargs):
        kind = "build" if "-f" in argv else "import"
        with lock:
            active[kind] += 1
            (builds if kind == "build" else imports).append(active[kind])
        try:
            return aenv(argv, **kwargs)
        finally:
            with lock:
                active[kind] -= 1

    p = make(gateway(import_parallel=3, build_parallel=1), aenv=tracking)
    errors = []

    def one(i):
        env_dir = tmp_path / f"t{i}" / "environment"
        env_dir.mkdir(parents=True)
        (env_dir / "Dockerfile").write_text(f"FROM ubuntu:{i}\n")
        needs = [ImageNeed(scope="environment", service="main", kind=REGISTRY, ref=f"img{i}:1"),
                 ImageNeed(scope="environment", service="side", kind=DOCKERFILE, context=env_dir)]
        try:
            p.publish(f"t{i}", tmp_path / f"t{i}", needs, tmp_path / f"w{i}")
        except (TaskDefinitionError, WarmupInfraError) as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert max(imports) == 3
    assert max(builds) == 1
    assert len(aenv.calls) == 20


def test_archive_local_work_limited(tmp_path):
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    def restore(spec, workdir):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.05)
        with lock:
            state["active"] -= 1
        return fake_unpack(spec, workdir)

    p = make(restore=restore, archive_parallel=2)
    threads = []
    for i in range(6):
        spec = ArchiveSpec(parts=(), sha256=str(i) * 64, images=(f"x{i}:1",))
        need = ImageNeed(scope="environment", service="main", kind=ARCHIVE, ref=f"x{i}:1", archive=spec)
        threads.append(threading.Thread(target=p.publish, args=(f"t{i}", tmp_path, [need], tmp_path / f"w{i}")))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert state["peak"] == 2


def test_took_times_the_unpack_the_import_and_the_queue_apart(tmp_path):
    """``took`` splits a task's publish into the work (unpack, import) and the time it
    queued for a limit: with ``archive_parallel`` 1 the second task's wait is its own
    number, so a slow prepare shows the limit instead of blaming the unpack."""
    def restore(spec, workdir):
        time.sleep(0.1)
        return fake_unpack(spec, workdir)

    p = make(aenv=Runner(delay=0.05), restore=restore, archive_parallel=1)
    took = {}

    def one(i):
        spec = ArchiveSpec(parts=(), sha256=str(i) * 64, images=(f"x{i}:1",))
        need = ImageNeed(scope="environment", service="main", kind=ARCHIVE, ref=f"x{i}:1", archive=spec)
        p.publish(f"t{i}", tmp_path, [need], tmp_path / f"w{i}")
        took[f"t{i}"] = p.took(f"t{i}")

    threads = [threading.Thread(target=one, args=(i,)) for i in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert set(took) == {"t0", "t1"}
    for steps in took.values():
        assert steps["unpack_s"] >= 0.1 and steps["import_s"] >= 0.05
    assert sorted(s["unpack_wait_s"] for s in took.values())[1] >= 0.05, "one task queued for the other"
    assert p.took("t0") == {}, "handed out once, then forgotten"


def test_took_times_a_publish_that_fails_as_far_as_it_got(tmp_path):
    aenv = Runner([(lambda a: True, (1, "", "HTTP 404: image not found"))], delay=0.05)
    p = make(aenv=aenv)
    need = ImageNeed(scope="environment", service="main", kind=REGISTRY, ref="img:1")
    with pytest.raises(TaskDefinitionError):
        p.publish("t0", tmp_path, [need], tmp_path / "w")
    assert p.took("t0")["import_s"] >= 0.05


def test_one_task_failing_leaves_the_others(tmp_path):
    aenv = Runner([(lambda a: "bad-environment-main" in a[4], (1, "", "HTTP 404: image not found"))], delay=0.01)
    p = make(aenv=aenv)
    results, failures = {}, {}

    def one(task):
        need = ImageNeed(scope="environment", service="main", kind=REGISTRY, ref=f"{task}:1")
        try:
            results[task] = p.publish(task, tmp_path, [need], tmp_path / task)
        except TaskDefinitionError as exc:
            failures[task] = exc.item

    threads = [threading.Thread(target=one, args=(t,)) for t in ("a", "bad", "c", "d")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failures == {"bad": "B2"}
    assert set(results) == {"a", "c", "d"}


def test_without_a_lookup_an_aenv_reference_is_taken_as_published(tmp_path):
    # The gateway has no image lookup; the first validation trial catches a missing one.
    aenv = Runner()
    p = pub.Publisher(gateway(), aenv=aenv, registry_digest=lambda ref: D1,
                      name=fake_name, env={})
    need = ImageNeed(scope="environment", service="main", kind=REGISTRY, ref="aenv/arvo:vul")
    out = p.publish("t", tmp_path, [need], tmp_path / "w")
    assert out["environment/main"].aenv_ref == "aenv/arvo:vul" and aenv.calls == []


def test_a_builder_that_lost_a_base_layer_is_infra_not_the_task(tmp_path):
    lost = ("Publishing image to the shared repository...\nError: build failed: wait for copied layer 4 "
            "(sha256:349d): rpc error: code = NotFound desc = content digest sha256:349dad: not found")
    aenv = Runner([(lambda a: a[1] == "build", (1, "", lost))])
    need = ImageNeed(scope="environment", service="main", kind=REGISTRY, ref="python:3.12")
    with pytest.raises(WarmupInfraError):
        make(aenv=aenv).publish("t", tmp_path, [need], tmp_path / "w")


def test_one_image_two_services_is_published_once(tmp_path):
    # 785: the agent's target and the separate verifier's target are the same image.
    aenv = Runner()
    needs = [ImageNeed(scope="environment", service="target", kind=REGISTRY, ref="org/web:1"),
             ImageNeed(scope="tests", service="target", kind=REGISTRY, ref="org/web:1")]
    out = make(aenv=aenv).publish("t", tmp_path, needs, tmp_path / "w")
    assert out["tests/target"] == out["environment/target"]
    assert len([c for c in aenv.calls if c[1] == "build"]) == 1


# -- 12.22: a gateway / backend failure of a build is infra, not the task's -----------

# 12-07 (two nodes, object-storage backend): the layer upload hit ``write part timeout``,
# the build session went to error and ``aenv build`` failed on its BuildKit tunnel with
# tungstenite's 409. Recorded as B2 then, so the task was skipped at its commit for good.
LOG_409 = ("Created image build 7b1f0c2e-5d1a-4f0e-9a43-0c6f0f1d2e3a\nPreparing image builder...\n"
           "Building image...\nError: HTTP error: 409 Conflict")
RUN_FAILED = ('#7 [2/3] RUN make\n#7 ERROR: process "/bin/sh -c make" did not complete successfully: exit code: 2\n'
              "Error: BuildKit build failed (exit status: 1)")
FROM_MISSING = ("ERROR: failed to solve: failed to resolve source metadata for docker.io/library/nope:1: "
                "docker.io/library/nope:1: not found\nError: BuildKit build failed (exit status: 1)")


@pytest.mark.parametrize("stderr", [
    LOG_409,
    "Error: build failed: backend error: write part timeout",
    "Error: build failed: put object: upload part 3: write part timeout",
    "Error: HTTP 409: build is not in a buildable state",
    "Error: HTTP 502: bad gateway",
    "ERROR: failed to solve: rpc error: code = Unavailable desc = error reading from server: EOF",
    "Error: BuildKit tunnel closed",
    "Error: build deadline exceeded",
    "#5 ERROR: process \"/bin/sh -c pip install x\" did not complete successfully: exit code: 137",
    "Error: something nobody has seen before",  # not known to be the task's: retried
])
def test_a_gateway_or_backend_build_failure_is_infra(tmp_path, stderr):
    for need in (ImageNeed(scope="environment", service="main", kind=REGISTRY, ref="python:3.12"),):
        aenv = Runner([(lambda a: a[1] == "build", (1, "", stderr))])
        with pytest.raises(WarmupInfraError):
            make(aenv=aenv).publish("t", tmp_path, [need], tmp_path / "w")
    env_dir = tmp_path / "environment"
    env_dir.mkdir(exist_ok=True)
    (env_dir / "Dockerfile").write_text("FROM ubuntu:24.04\nRUN make\n")
    dockerfile = ImageNeed(scope="environment", service="main", kind=DOCKERFILE, context=env_dir)
    aenv = Runner([(lambda a: a[1] == "build", (1, "", stderr))])
    with pytest.raises(WarmupInfraError):
        make(aenv=aenv).publish("t", tmp_path, [dockerfile], tmp_path / "w")


@pytest.mark.parametrize("stderr", [
    RUN_FAILED,
    FROM_MISSING,
    "ERROR: failed to solve: dockerfile parse error on line 3: unknown instruction: RUNN",
    'ERROR: failed to solve: failed to compute cache key: failed to calculate checksum of ref x: "/app": not found',
    "Error: HTTP 404: image 'x' not found",
])
def test_a_build_the_task_itself_breaks_is_unqualified(tmp_path, stderr):
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM ubuntu:24.04\nRUN make\n")
    need = ImageNeed(scope="environment", service="main", kind=DOCKERFILE, context=env_dir)
    aenv = Runner([(lambda a: a[1] == "build", (1, "", stderr))])
    with pytest.raises(TaskDefinitionError) as info:
        make(aenv=aenv).publish("t", tmp_path, [need], tmp_path / "w")
    assert info.value.item == "B3"


def test_a_compose_build_that_hit_the_gateway_409_is_infra(tmp_path):
    from yeto.rl.harness.harbor.agentenv_compose import ComposeInfraError

    compose = tmp_path / "task" / "environment" / "docker-compose.yaml"
    compose.parent.mkdir(parents=True)
    compose.write_text("services:\n  main:\n    build: .\n")
    need = ImageNeed(scope="environment", service="main", kind=BUILD, compose_file=compose)

    def build(*a, **k):
        raise ComposeInfraError(f"{compose}: `aenv compose build` failed (1) for services main; reproduce with "
                                f"`aenv compose build -f {compose}`: {LOG_409}")

    with pytest.raises(WarmupInfraError):
        make(build=build).publish("t", tmp_path / "task", [need], tmp_path / "w")


def test_build_infra_error_names_the_b2_an_earlier_yeto_recorded_for_a_gateway_failure():
    recorded = ("[B2] import python:3.12@sha256:1 as aenv/t-environment-main:1: `aenv build --image` failed (1): "
                + LOG_409)
    assert pub.build_infra_error(recorded)
    assert pub.build_infra_error("[B3] x: `aenv compose build` failed (1) for services main; ... "
                                 "Error: build failed: backend error: write part timeout")
    assert not pub.build_infra_error("[B3] build Dockerfile as aenv/x: `aenv build --image` failed (1): " + RUN_FAILED)
    assert not pub.build_infra_error("[B2] image x: the registry has no such manifest (HTTP 404)")
    assert not pub.build_infra_error("[A8] main is privileged")
    assert not pub.build_infra_error(None)
    shipped = pub.shipped_pull_error("build x: `aenv build --image` failed (1): pull access denied for yetalabs/907",
                                     "yetalabs/907:1")
    assert not pub.build_infra_error(str(shipped)), "a build pulling a shipped image stays the task's"
