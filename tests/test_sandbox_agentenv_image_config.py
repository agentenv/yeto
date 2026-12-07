"""What ``prepare`` records of a published image's OCI config (ENTRYPOINT / USER / WORKDIR)."""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

from yeto.rl.engine.store_dispense import DirObjects
from yeto.sandbox import agentenv_publish as pub
from yeto.sandbox import ready as ready_mod
from yeto.sandbox.agentenv_image_config import (
    dockerfile_image_config,
    layout_image_config,
    registry_image_config,
)
from yeto.sandbox.agentenv_images import OciArchive, _canonical
from yeto.sandbox.agentenv_types import (
    ARCHIVE,
    DOCKERFILE,
    IMAGE_CONFIGS_KEY,
    REGISTRY,
    STAGED_MARKER,
    ArchiveSpec,
    ImageNeed,
    Published,
    TaskWarmup,
)

ENTRY = ["/bin/sh", "/tests/entry.sh"]


def _blob(layout: Path, document: dict) -> str:
    data = json.dumps(document).encode()
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    path = layout / "blobs" / "sha256" / digest.removeprefix("sha256:")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return digest


def _image(layout: Path, config: dict, *, index: bool = True) -> str:
    """An image in ``layout``: an index (arm64 + amd64 + an attestation) or a bare manifest."""
    cfg = _blob(layout, {"architecture": "amd64", "os": "linux", "config": config})
    other = _blob(layout, {"config": {"Entrypoint": ["/wrong-arch"]}})
    amd64 = _blob(layout, {"schemaVersion": 2, "config": {"digest": cfg}, "layers": []})
    if not index:
        return amd64
    arm64 = _blob(layout, {"schemaVersion": 2, "config": {"digest": other}, "layers": []})
    return _blob(layout, {"schemaVersion": 2, "manifests": [
        {"digest": arm64, "platform": {"os": "linux", "architecture": "arm64"}},
        {"digest": arm64, "platform": {"os": "unknown", "architecture": "unknown"}},
        {"digest": amd64, "platform": {"os": "linux", "architecture": "amd64"}}]})


# -- sources -----------------------------------------------------------------------


def test_layout_config_follows_the_index_to_the_gateway_platform(tmp_path):
    digest = _image(tmp_path, {"Entrypoint": ENTRY, "Cmd": ["x"], "User": "app", "WorkingDir": "/srv"})
    assert layout_image_config(tmp_path, digest) == {"entrypoint": ENTRY, "user": "app", "workdir": "/srv"}
    bare = _image(tmp_path / "b", {"Cmd": ["bash"]}, index=False)
    assert layout_image_config(tmp_path / "b", bare) == {"entrypoint": None, "user": "", "workdir": ""}
    assert layout_image_config(tmp_path, "sha256:" + "0" * 64) is None  # unreadable: unknown


def test_registry_config_reads_manifests_then_the_config_blob(tmp_path):
    blobs: dict[str, bytes] = {}
    layout = tmp_path / "l"
    top = _image(layout, {"Entrypoint": ["/docker-entrypoint.sh"]})
    for path in (layout / "blobs" / "sha256").iterdir():
        blobs["sha256:" + path.name] = path.read_bytes()
    seen: list[str] = []

    def get(path, accept):
        seen.append(path)
        return blobs[path.split("/", 1)[1]]

    config = registry_image_config("nginx:1", top, get=get)
    assert config == {"entrypoint": ["/docker-entrypoint.sh"], "user": "", "workdir": ""}
    assert seen[0] == f"manifests/{top}" and seen[1].startswith("manifests/") and seen[2].startswith("blobs/")

    def broken(path, accept):
        raise pub.WarmupInfraError("registry down")

    assert registry_image_config("nginx:1", top, get=broken) is None


def test_registry_get_answers_the_bearer_challenge():
    calls = []

    def http(request, timeout):
        calls.append((request.full_url, request.get_header("Authorization")))
        if request.full_url.startswith("https://auth.example/"):
            return 200, {}, b'{"token": "t0k"}'
        if request.get_header("Authorization") != "Bearer t0k":
            return 401, {"WWW-Authenticate": 'Bearer realm="https://auth.example/token",service="reg"'}, b""
        return 200, {}, b"BODY"

    body = pub.registry_get("reg.example/acme/app:1", "blobs/sha256:abc", "*/*", http=http, env={})
    assert body == b"BODY"
    assert calls[0] == ("https://reg.example/v2/acme/app/blobs/sha256:abc", None)
    assert calls[-1] == ("https://reg.example/v2/acme/app/blobs/sha256:abc", "Bearer t0k")


# -- Dockerfile ----------------------------------------------------------------------


def _no_base(ref):
    raise AssertionError(f"base {ref} looked up although the stage sets every field")


def test_dockerfile_entrypoint_as_written_in_the_final_stage():
    """The separate verifier image of task 919: ENTRYPOINT in exec form, no base lookup
    once USER and WORKDIR are set too."""
    text = ("FROM python:3.12-slim\nUSER root\nWORKDIR /tests\n"
            'ENTRYPOINT ["/bin/sh", "/tests/entry.sh"]\n')
    assert dockerfile_image_config(text, base=_no_base) == {"entrypoint": ENTRY, "user": "root",
                                                            "workdir": "/tests"}


def test_dockerfile_shell_form_and_inherited_fields():
    asked = []

    def base(ref):
        asked.append(ref)
        return {"entrypoint": ["/base-entry"], "user": "", "workdir": "/app"}

    text = "ARG BASE=acme/base:2\nFROM $BASE\nWORKDIR sub\nENTRYPOINT exec /srv/start --flag\n"
    assert dockerfile_image_config(text, base=base) == {
        "entrypoint": ["/bin/sh", "-c", "exec /srv/start --flag"], "user": "", "workdir": "/app/sub"}
    assert asked == ["acme/base:2"]  # looked up once
    # Inherited: no ENTRYPOINT of its own takes the base image's.
    assert dockerfile_image_config("FROM acme/base:2\nRUN true\n", base=base)["entrypoint"] == ["/base-entry"]
    # ENTRYPOINT [] clears it.
    assert dockerfile_image_config("FROM acme/base:2\nENTRYPOINT []\n", base=base)["entrypoint"] is None


def test_dockerfile_stages_scratch_and_unknowns():
    text = ("FROM scratch AS root\nENTRYPOINT [\"/first\"]\n"
            "FROM golang:1 AS build\nRUN go build\n"
            "FROM root\nUSER $APP_USER\n")
    out = dockerfile_image_config(text, base=lambda ref: None)
    assert out == {"entrypoint": ["/first"], "workdir": ""}  # USER with a variable: unknown
    # A base that cannot be read leaves what the stage does not set unknown.
    assert dockerfile_image_config("FROM private/img:1\n", base=lambda ref: None) == {}


# -- the publisher ---------------------------------------------------------------------


def _gateway():
    return types.SimpleNamespace(name="g1", api_url="https://gw.example", api_key_env="AGENTENV_API_KEY",
                                 import_parallel=2, build_parallel=1, staging_registry=None)


def _name(task_id, scope, service, digest):
    return f"aenv/{task_id}-{scope}-{service}:{digest.split(':')[1][:12]}"


def _publisher(**kw):
    ran = []
    return pub.Publisher(_gateway(), aenv=lambda argv, **_: ran.append(argv) or types.SimpleNamespace(
        returncode=0, stdout="", stderr=""), name=_name, buildctl="/bin/true", env={}, **kw), ran


def test_published_images_carry_their_config(tmp_path):
    tests = tmp_path / "task" / "tests"
    tests.mkdir(parents=True)
    (tests / "Dockerfile").write_text('FROM python:3.12\nUSER root\nWORKDIR /\nENTRYPOINT ["/bin/sh", "/tests/entry.sh"]\n')
    layout = tmp_path / "layout"
    digest = _image(layout, {"Entrypoint": ["/target"], "User": "www"})
    spec = ArchiveSpec(parts=(), sha256="0" * 64, images=("acme/target:1",))

    def restore(spec, workdir):
        return OciArchive(layout=layout, digests={_canonical("acme/target:1"): digest})

    registry = []
    publisher, _ran = _publisher(
        registry_digest=lambda ref: "sha256:" + "1" * 64, restore=restore, layout_digests=lambda l, d: {d},
        registry_config=lambda ref, d: registry.append((ref, d)) or {"entrypoint": None, "user": "", "workdir": ""})
    needs = [ImageNeed("tests", "main", DOCKERFILE, context=tests),
             ImageNeed("environment", "main", ARCHIVE, ref="acme/target:1", archive=spec),
             ImageNeed("environment", "web", REGISTRY, ref="nginx:1")]
    published = publisher.publish("919", tmp_path / "task", needs, tmp_path / "work")
    assert published["tests/main"].config == {"entrypoint": ENTRY, "user": "root", "workdir": "/"}
    assert published["environment/main"].config == {"entrypoint": ["/target"], "user": "www", "workdir": ""}
    assert published["environment/web"].config == {"entrypoint": None, "user": "", "workdir": ""}
    assert registry == [("nginx:1", "sha256:" + "1" * 64)]


def test_a_faked_registry_reads_no_config_and_a_prepublished_image_has_none(tmp_path):
    publisher, _ran = _publisher(registry_digest=lambda ref: "sha256:" + "2" * 64)
    out = publisher.publish("t", tmp_path, [ImageNeed("environment", "main", REGISTRY, ref="x:1"),
                                            ImageNeed("tests", "main", REGISTRY, ref="aenv/ready:1")], tmp_path / "w")
    assert out["environment/main"].config is None and out["tests/main"].config is None


# -- the manifest and the staged marker ------------------------------------------------


def _warmup(config):
    return TaskWarmup(task_id="919", staged=Path("/stage/919"), needs=[], published={
        "environment/main": Published("aenv/919-main:1", "sha256:a", REGISTRY),
        "tests/main": Published("aenv/919-tests-main:2", "c" * 16, DOCKERFILE, config=config)})


def test_the_entry_records_configs_beside_the_images():
    entry = ready_mod.warmup_entry(_warmup({"entrypoint": ENTRY, "user": "root"}))
    assert entry[IMAGE_CONFIGS_KEY] == {"tests/main": {"entrypoint": ENTRY, "user": "root"}}
    assert ready_mod.image_entrypoints(entry) == {"aenv/919-tests-main:2": ENTRY}
    assert ready_mod.marker_image_configs(entry) == {"aenv/919-tests-main:2": {"entrypoint": ENTRY, "user": "root"}}
    # Same images, a config change: the digest (and so the sampler's staged-copy check) stays.
    assert entry["digest"] == ready_mod.warmup_entry(_warmup(None))["digest"]
    assert ready_mod.image_entrypoints(ready_mod.warmup_entry(_warmup({"entrypoint": None}))) == {}


def _ops_fakes(tmp_path, config_box):
    from types import SimpleNamespace

    from yeto.sandbox.agentenv_types import CatalogEntry

    def fetch(entry, stage_root, *, cache_root):
        d = stage_root / entry.task_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "task.toml").write_text("[environment]\ndocker_image = 'x:1'\n")
        return d

    def publish(task_id, task_dir, needs, workdir, expected_digests=None):
        return {"tests/main": Published("aenv/919-tests-main:2", "sha256:t", DOCKERFILE, config=config_box[0])}

    class Lock:
        lease_s = 600.0

        def __init__(self, objects, key, holder):
            self.objects, self.key = objects, key

        def acquire(self):
            return self.objects.create(self.key, b"{}")

        def renew(self):
            return None

        def current(self):
            return None

        def release(self):
            (self.objects.root / self.key).unlink(missing_ok=True)

    kw = {"check": lambda d, **_: [], "fetch": fetch,
          "discover": lambda d: ([ImageNeed("tests", "main", DOCKERFILE)], []),
          "publisher": SimpleNamespace(publish=publish), "rewrite": lambda d, p: None, "lock": Lock}
    return [CatalogEntry(task_id="919", repo="https://git.example/919.git", commit="a" * 40)], kw


def test_prepare_writes_the_entrypoint_into_the_marker_and_rechecks_when_it_changes(tmp_path):
    from yeto.sandbox import agentenv_ops as ao
    from yeto.sandbox.envs import EnvsConfig

    gw = types.SimpleNamespace(name="gw1", api_url="https://gw.example/api", api_key_env="K", sandbox_url=None,
                               import_parallel=1, build_parallel=1, validate_parallel=1, staging_registry=None,
                               max_sandboxes=4)
    cfg = EnvsConfig(run="r1", hosts=[], tasksets=[])
    cfg.gateways = [gw]
    objects = DirObjects(tmp_path / "store")
    box = [None]  # prepared by an earlier yeto: no config recorded
    entries, kw = _ops_fakes(tmp_path, box)

    def prepare(**extra):
        return ao.prepare_gateway(cfg, gw, objects, stage_root=tmp_path / "stage", catalog=entries, **kw, **extra)

    def host():
        return ready_mod.read_manifest(objects, cfg.ready_key)["tasks"]["919"]["hosts"]["agentenv:gw1"]

    prepare()
    marker = tmp_path / "stage" / "919" / STAGED_MARKER
    assert IMAGE_CONFIGS_KEY not in json.loads(marker.read_text())
    ready_mod.merge_task(objects, cfg.ready_key, "r1", "agentenv:gw1", "919",
                         {"validation": {"passed": False, "reason": "[C2] reference solution scored 0"}})
    box[0] = {"entrypoint": ENTRY, "user": "root", "workdir": "/"}
    prepare(recheck=True)
    assert json.loads(marker.read_text())[IMAGE_CONFIGS_KEY] == {"aenv/919-tests-main:2": box[0]}
    assert host()["validation"] is None  # same images, but an ENTRYPOINT now runs: validated again
    ready_mod.merge_task(objects, cfg.ready_key, "r1", "agentenv:gw1", "919", {"validation": {"passed": True}})
    prepare(recheck=True)
    assert host()["validation"] == {"passed": True}  # nothing changed: the verdict stands
    marker.unlink()  # a rerun that re-marks the copy keeps the configs
    prepare()
    assert json.loads(marker.read_text())[IMAGE_CONFIGS_KEY] == {"aenv/919-tests-main:2": box[0]}
