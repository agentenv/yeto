"""Image discovery, archive restore and publish naming of the AgentENV task warm-up
(``yeto.sandbox.agentenv_images``), on minimal fixtures shaped like the three
acceptance tasks: 785 (three private images in an archive at the repository
root), the paper task (two private registry images behind local aliases, one
public verifier image, one Harbor sidecar) and arvo (one pre-published image)."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from yeto.rl.harness.harbor.agentenv_compose import RESOLVABLE_IMAGE_RE
from yeto.sandbox import agentenv_images as ai
from yeto.sandbox.agentenv_types import (
    ARCHIVE,
    BUILD,
    DOCKERFILE,
    REGISTRY,
    ArchiveSpec,
    TaskDefinitionError,
)

DIGEST = "sha256:" + "ab12cd34ef56" + "0" * 52
OTHER = "sha256:" + "ffeeddccbbaa" + "1" * 52
IMAGES_785 = ("yetalabs/785:20261129", "yetalabs/785-agent:20261129", "yetalabs/785-verifier:20261129")


def _write(path: Path, text: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def _blob(blobs: dict[str, bytes], body: dict) -> dict:
    data = json.dumps(body).encode()
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    blobs[digest] = data
    return {"digest": digest, "size": len(data)}


def oci_archive(images=None, *, layout: bool = True) -> bytes:
    """A gzipped ``docker save`` (Docker >= 25) of ``images``: an OCI layout whose
    ``index.json`` names each image; ``layout=False`` is the pre-25 form (no index)."""
    blobs: dict[str, bytes] = {}
    entries = []
    for ref in IMAGES_785 if images is None else images:
        config = _blob(blobs, {"architecture": "amd64", "os": "linux", "config": {"Labels": {"ref": ref}}})
        manifest = _blob(blobs, {"schemaVersion": 2, "config": config, "layers": []})
        index = _blob(blobs, {"schemaVersion": 2, "manifests": [manifest]})
        entries.append({**index, "annotations": {"io.containerd.image.name": ai._canonical(ref),
                                                 "org.opencontainers.image.ref.name": ref.rsplit(":", 1)[-1]}})
    files = {f"blobs/sha256/{d.removeprefix('sha256:')}": b for d, b in blobs.items()}
    if layout:
        files["oci-layout"] = b'{"imageLayoutVersion": "1.0.0"}'
        files["index.json"] = json.dumps({"schemaVersion": 2, "manifests": entries}).encode()
    files["manifest.json"] = b"[]"
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def _parts(directory: Path, payload: bytes | None = None) -> str:
    payload = oci_archive() if payload is None else payload
    half = len(payload) // 2
    _write(directory / "images.tar.gz.part-00", payload[:half])
    _write(directory / "images.tar.gz.part-01", payload[half:])
    return hashlib.sha256(payload).hexdigest()


TARGET_COMPOSE = """\
services:
  main:
    depends_on:
      target:
        condition: service_healthy
  target:
    image: yetalabs/785:20261129
    environment:
      FLAG: ${FLAG:?FLAG must be exported when the task runs}
"""


def _manifest_785(directory: Path) -> None:
    """The repository-root ``environment/`` of task 785: parts, sha256sum file, manifest.md."""
    sha = _parts(directory)
    lines = "".join(f"  {image}  digest sha256:{'4' * 64}  (x)\n" for image in IMAGES_785)
    _write(directory / "manifest.md", f"image:tag list:\n{lines}registry: none\nparts: 2\n"
           "load: cat images.tar.gz.part-* > images.tar.gz && sha256sum -c images.tar.gz.sha256\n")
    _write(directory / "images.tar.gz.sha256", f"{sha}  images.tar.gz\n")


def task_785(root: Path, *, manifest: str = "repo") -> Path:
    """``<repo>/tasks/785`` with its archive at ``<repo>/environment`` ("repo"), exported to
    ``<task>/.repo-environment`` ("export"), or in the task as ``image-archive.json`` ("json")."""
    task = root / "repo" / "tasks" / "785"
    _write(task / "task.toml", """\
[environment]
docker_image = "yetalabs/785-agent:20261129"
image_digest = "sha256:eecc8361343748ca0466fc03cb8daea787da64df6925af955788277afee2205a"
[agent]
timeout_sec = 1800.0
[verifier]
environment_mode = "separate"
timeout_sec = 1200.0
[verifier.environment]
docker_image = "yetalabs/785-verifier:20261129"
""")
    _write(task / "environment" / "docker-compose.yaml", TARGET_COMPOSE)
    _write(task / "tests" / "docker-compose.yaml", TARGET_COMPOSE)
    # Dockerfiles beside a declared image are not built; the stray root compose is ignored.
    _write(task / "environment" / "Dockerfile", "FROM scratch\n")
    _write(task / "tests" / "Dockerfile", "FROM scratch\n")
    _write(task / "docker-compose.yml", "services:\n  target:\n    build: .\n")
    if manifest == "repo":
        _manifest_785(root / "repo" / "environment")
    elif manifest == "export":
        _manifest_785(task / ai.REPO_ENVIRONMENT)
    else:
        sha = _parts(task / "environment")
        _write(task / "environment" / ai.ARCHIVE_MANIFEST, json.dumps({
            "schema": ai.ARCHIVE_SCHEMA, "archive": "images.tar.gz", "sha256": sha, "images": list(IMAGES_785)}))
    return task


PAPER_WS = "rlfactory-delivery:papers-eprint-2026-2156-workspace-f84186039695"
PAPER_TARGET = "rlfactory-target:papers-eprint-2026-2156-1b9d88be0580"
PAPER_VERIFIER = "python:3.12.11-slim-bookworm@sha256:" + "5" * 64


def _paper_manifest(environment: Path, local: str, registry: str, digest: str) -> Path:
    directory = environment / local.replace(":", "_")
    _write(directory / "manifest.md", f"""\
# {local}

| field | value |
| --- | --- |
| name:tag | `{local}` |
| digest | `sha256:{digest}` |
| registry | `{registry}` (private; pull by digest below) |
| registry digest | `sha256:{digest}` |
| artifact | `image.tar (docker save)` |
""")
    return directory


def task_paper(root: Path) -> Path:
    """``<repo>/tasks/eprint-2026-2156``: local image aliases, mapped to the private registry by
    per-image manifests at ``<repo>/environment``; the archives they list are not shipped."""
    repo = root / "papers"
    task = repo / "tasks" / "eprint-2026-2156"
    _write(task / "task.toml", f"""\
[environment]
docker_image = "{PAPER_WS}"
[agent]
timeout_sec = 900.0
[verifier]
environment_mode = "separate"
timeout_sec = 300.0
[verifier.environment]
docker_image = "{PAPER_VERIFIER}"
""")
    _write(task / "environment" / "docker-compose.yaml", f"""\
services:
  main:
    depends_on: [target]
  target:
    image: {PAPER_TARGET}
  harbor-docker-egress-control-sidecar:
    network_mode: none
""")
    _write(task / "tests" / "test.sh", "#!/bin/sh\n")
    env = repo / "environment"
    ws = _paper_manifest(env, PAPER_WS, "yetalab/papers-2156:workspace-f84186039695", "1" * 64)
    target = _paper_manifest(env, PAPER_TARGET, "yetalab/papers-2156:target-1b9d88be0580", "2" * 64)
    _write(env / ai.ARCHIVE_SUMS, f"{'3' * 64}  {ws.name}/image.tar\n{'6' * 64}  {target.name}/image.tar\n")
    return task


def task_arvo(root: Path) -> Path:
    task = root / "arvo-2026-435781342"
    _write(task / "task.toml", """\
[environment]
docker_image = "aenv/arvo-2026-435781342:vul"
[agent]
timeout_sec = 900.0
[verifier]
timeout_sec = 300.0
""")
    (task / "environment").mkdir()
    return task


def _by_key(needs):
    return {(n.scope, n.service): n for n in needs}


# -- discovery -----------------------------------------------------------------


@pytest.mark.parametrize("manifest", ["repo", "export", "json"])
def test_785_three_archived_images(tmp_path, manifest):
    task = task_785(tmp_path, manifest=manifest)
    repo_root = tmp_path / "repo" if manifest == "repo" else None
    needs, findings = ai.discover(task, repo_root=repo_root)
    assert [(f.item, f.level) for f in findings] == [("A3", "warning")]  # the stray root compose
    by = _by_key(needs)
    assert set(by) == {("environment", "main"), ("environment", "target"), ("tests", "main"), ("tests", "target")}
    assert {n.ref for n in needs} == set(IMAGES_785)  # three images; tests/target reuses 785
    assert {n.kind for n in needs} == {ARCHIVE}
    assert by["environment", "main"].ref == "yetalabs/785-agent:20261129"
    assert by["environment", "main"].compose_file is None
    assert by["tests", "main"].ref == "yetalabs/785-verifier:20261129"
    assert by["tests", "target"].ref == by["environment", "target"].ref == "yetalabs/785:20261129"
    assert by["tests", "target"].compose_file == task / "tests" / "docker-compose.yaml"
    spec = by["environment", "target"].archive
    assert set(spec.images) == set(IMAGES_785) and [p.name for p in spec.parts] == [
        "images.tar.gz.part-00", "images.tar.gz.part-01"]


def test_785_without_its_repository_root_is_a_registry_task(tmp_path):
    # Not pullable (registry: none), but nothing in the task says so: the import fails later.
    needs, _ = ai.discover(task_785(tmp_path))
    assert {n.kind for n in needs} == {REGISTRY}


def test_paper_three_registry_images_via_manifests(tmp_path):
    task = task_paper(tmp_path)
    needs, findings = ai.discover(task, repo_root=tmp_path / "papers")
    assert findings == []
    assert {(n.scope, n.service, n.kind, n.ref) for n in needs} == {
        ("environment", "main", REGISTRY, "yetalab/papers-2156:workspace-f84186039695@sha256:" + "1" * 64),
        ("environment", "target", REGISTRY, "yetalab/papers-2156:target-1b9d88be0580@sha256:" + "2" * 64),
        ("tests", "main", REGISTRY, PAPER_VERIFIER),
    }


def test_paper_shipped_image_tar_is_an_archive(tmp_path):
    task = task_paper(tmp_path)
    env = tmp_path / "papers" / "environment"
    _write(env / PAPER_TARGET.replace(":", "_") / "image.tar", b"tar")
    needs, findings = ai.discover(task, repo_root=tmp_path / "papers")
    target = _by_key(needs)["environment", "target"]
    assert findings == [] and target.kind == ARCHIVE and target.ref == PAPER_TARGET
    assert target.archive.sha256 == "6" * 64 and target.archive.images == (PAPER_TARGET,)


def test_paper_split_image_tar_is_an_archive(tmp_path):
    task = task_paper(tmp_path)
    target = tmp_path / "papers" / "environment" / PAPER_TARGET.replace(":", "_")
    for index in (1, 0):
        _write(target / f"image.tar.part-0{index}", b"tar")
    needs, findings = ai.discover(task, repo_root=tmp_path / "papers")
    need = _by_key(needs)["environment", "target"]
    assert findings == [] and need.kind == ARCHIVE and need.archive.sha256 == "6" * 64
    assert [Path(p).name for p in need.archive.parts] == ["image.tar.part-00", "image.tar.part-01"]


def test_arvo_single_prepublished_image(tmp_path):
    needs, findings = ai.discover(task_arvo(tmp_path))
    assert findings == []
    assert [(n.scope, n.service, n.kind, n.ref, n.compose_file) for n in needs] == [
        ("environment", "main", REGISTRY, "aenv/arvo-2026-435781342:vul", None)]
    assert ai.is_prepublished(needs[0])


def test_archive_wins_over_registry_when_both_match(tmp_path):
    # ``python:3.12`` is pullable, but an archive in the task carries it: use the archive.
    task = task_arvo(tmp_path)
    _write(task / "task.toml", '[environment]\ndocker_image = "python:3.12"\n')
    sha = _parts(task / "environment")
    _write(task / "environment" / ai.ARCHIVE_MANIFEST, json.dumps({
        "schema": ai.ARCHIVE_SCHEMA, "archive": "images.tar.gz", "sha256": sha,
        "images": ["docker.io/library/python:3.12"]}))
    (need,), findings = ai.discover(task)
    assert findings == [] and need.kind == ARCHIVE and need.ref == "python:3.12"
    assert not ai.is_prepublished(need)


def test_dockerfile_main_and_build_service(tmp_path):
    task = tmp_path / "t"
    _write(task / "task.toml", "[agent]\ntimeout_sec = 1.0\n")
    _write(task / "environment" / "Dockerfile", "FROM scratch\n")
    _write(task / "environment" / "web" / "Dockerfile", "FROM scratch\n")
    _write(task / "environment" / "docker-compose.yml", """\
services:
  web:
    build: ./web
    image: web:latest
""")
    needs, findings = ai.discover(task)
    assert findings == []
    by = _by_key(needs)
    assert by["environment", "main"].kind == DOCKERFILE
    assert by["environment", "main"].context == task / "environment"
    assert by["environment", "web"].kind == BUILD
    assert by["environment", "web"].context == task / "environment" / "web"


def test_dockerfile_only_task(tmp_path):
    task = tmp_path / "t"
    _write(task / "task.toml", "[agent]\ntimeout_sec = 1.0\n")
    _write(task / "environment" / "Dockerfile", "FROM scratch\n")
    (need,), findings = ai.discover(task)
    assert findings == [] and need.kind == DOCKERFILE and need.service == "main"


def test_unsourced_services_are_a5(tmp_path):
    task = tmp_path / "t"
    _write(task / "task.toml", "[agent]\ntimeout_sec = 1.0\n")
    (tmp_path / "outside").mkdir()
    _write(task / "environment" / "docker-compose.yaml", """\
services:
  ghost: {}
  escape:
    build: ../../outside
  remote:
    build: https://example.com/repo.git
  varied:
    image: ${TARGET_IMAGE}
  defaulted:
    image: ${TARGET_IMAGE:-web:v1}
  published:
    image: aenv/web:v1
""")
    needs, findings = ai.discover(task)
    assert [(n.service, n.ref) for n in needs] == [("defaulted", "web:v1"), ("published", "aenv/web:v1")]
    a5 = [f for f in findings if f.item == "A5"]
    assert all(f.level == "error" and f.fix for f in a5)
    text = " ".join(f.message for f in a5)
    for name in ("main", "ghost", "escape", "remote", "varied"):
        assert name in text


def test_parts_without_manifest_are_a6(tmp_path):
    task = task_arvo(tmp_path)
    _parts(task / "environment")
    needs, findings = ai.discover(task)
    assert [f.item for f in findings] == ["A6"]
    assert needs[0].ref.startswith("aenv/")  # the task image is still found


def test_shared_verifier_adds_no_tests_scope(tmp_path):
    task = task_785(tmp_path, manifest="json")
    toml = (task / "task.toml").read_text().replace('environment_mode = "separate"', "")
    _write(task / "task.toml", toml)
    needs, _ = ai.discover(task)
    assert {n.scope for n in needs} == {"environment"}


def test_broken_toml(tmp_path):
    task = tmp_path / "t"
    _write(task / "task.toml", "[environment\n")
    assert [f.item for f in ai.discover(task)[1]] == ["A2"]
    assert [f.item for f in ai.discover(tmp_path / "missing")[1]] == ["A1"]


# -- naming --------------------------------------------------------------------


def test_publish_name_form_and_validity():
    name = ai.publish_name("arvo-2026-435781342", "environment", "main", DIGEST)
    assert name == "aenv/arvo-2026-435781342-main:ab12cd34ef56"
    assert ai.publish_name("785", "tests", "target", DIGEST) == "aenv/785-tests-target:ab12cd34ef56"
    assert ai.publish_name("785", "environment", "target", DIGEST) != ai.publish_name(
        "785", "tests", "target", DIGEST)
    assert ai.publish_name("785", "environment", "web", "AB12CD34EF56" + "0" * 4).endswith(":ab12cd34ef56")
    assert RESOLVABLE_IMAGE_RE.match(name)


def test_publish_name_normalises_and_stays_unique():
    folded = ai.publish_name("Papers/Eprint 2026", "environment", "Web_Server", DIGEST)
    name = folded.split(":")[0][len("aenv/"):]
    assert name.startswith("papers-eprint-2026-web-server-") and name == name.lower()
    assert RESOLVABLE_IMAGE_RE.match(folded)
    # two spellings that fold to the same text still differ
    assert folded != ai.publish_name("papers-eprint-2026", "environment", "web-server", DIGEST)
    assert ai.publish_name("papers-eprint-2026", "environment", "web-server", DIGEST) == (
        "aenv/papers-eprint-2026-web-server:ab12cd34ef56")


def test_publish_name_same_service_new_content_new_name():
    assert ai.publish_name("t", "environment", "web", DIGEST) != ai.publish_name("t", "environment", "web", OTHER)


def test_publish_name_truncates_long_names_uniquely():
    a = ai.publish_name("x" * 200 + "a", "environment", "main", DIGEST)
    b = ai.publish_name("x" * 200 + "b", "environment", "main", DIGEST)
    assert a != b
    for ref in (a, b):
        assert len(ref.split(":")[0]) - len("aenv/") <= ai.NAME_MAX
        assert RESOLVABLE_IMAGE_RE.match(ref)


@pytest.mark.parametrize("args", [
    ("t", "other", "main", DIGEST),
    ("t", "environment", "main", "sha256:abc"),
    ("t", "environment", "main", "not-a-digest-at-all"),
    ("___", "environment", "main", DIGEST),
])
def test_publish_name_rejects(args):
    with pytest.raises(ValueError):
        ai.publish_name(*args)


# -- archive restore -----------------------------------------------------------


def _spec(task: Path) -> ArchiveSpec:
    return ai.read_archive_manifest(task / "environment")


def _env_785(tmp_path: Path) -> Path:
    return tmp_path / "repo" / "environment"


def test_unpack_ok(tmp_path):
    spec = _spec(task_785(tmp_path, manifest="json"))
    work = tmp_path / "work"
    archive = ai.unpack_archive(spec, work)
    assert set(archive.digests) == {ai._canonical(ref) for ref in IMAGES_785}
    assert (archive.layout / "index.json").is_file()
    assert [p.name for p in work.iterdir()] == [archive.layout.name]  # joined archive removed
    # The pin may be the index digest or anything below it (manifest, config).
    below = ai.layout_digests(archive.layout, archive.digests[ai._canonical(IMAGES_785[0])])
    assert len(below) == 3


def test_unpack_md_manifest_ok(tmp_path):
    task_785(tmp_path)
    spec = ai.read_archive_manifest(_env_785(tmp_path))
    assert len(ai.unpack_archive(spec, tmp_path / "w").digests) == 3


def test_unpack_plain_tar_ok(tmp_path):
    payload = gzip.decompress(oci_archive())
    directory = tmp_path / "env"
    _write(directory / "image.tar.part-00", payload)
    spec = ArchiveSpec(parts=(directory / "image.tar.part-00",), sha256=hashlib.sha256(payload).hexdigest(),
                       images=IMAGES_785)
    assert len(ai.unpack_archive(spec, tmp_path / "w").digests) == 3


def test_unpack_checksum_mismatch_is_a6_without_unpacking(tmp_path):
    task = task_785(tmp_path, manifest="json")
    _write(task / "environment" / "images.tar.gz.part-01", b"tampered")
    with pytest.raises(TaskDefinitionError) as info:
        ai.unpack_archive(_spec(task), tmp_path / "w")
    assert info.value.item == "A6" and "sha256" in info.value.detail
    assert list((tmp_path / "w").iterdir()) == []


def test_unpack_manifest_missing_is_a6(tmp_path):
    task = task_785(tmp_path, manifest="json")
    (task / "environment" / ai.ARCHIVE_MANIFEST).unlink()
    with pytest.raises(TaskDefinitionError) as info:
        ai.read_archive_manifest(task / "environment")
    assert info.value.item == "A6"
    with pytest.raises(TaskDefinitionError) as info:
        ai.unpack_archive(ArchiveSpec(parts=(), sha256="", images=()), tmp_path / "w")
    assert info.value.item == "A6"


def test_unpack_missing_part_is_a6(tmp_path):
    spec = _spec(task_785(tmp_path, manifest="json"))
    spec.parts[1].unlink()
    with pytest.raises(TaskDefinitionError):
        ai.unpack_archive(spec, tmp_path / "w")


def test_restore_md_part_count_mismatch(tmp_path):
    task_785(tmp_path)
    _write(_env_785(tmp_path) / "images.tar.gz.part-02", b"x")
    with pytest.raises(TaskDefinitionError, match="declares 2 parts"):
        ai.read_archive_manifest(_env_785(tmp_path))


def test_unpack_without_a_declared_image_is_a6(tmp_path):
    task = task_785(tmp_path, manifest="json")
    sha = _parts(task / "environment", oci_archive(IMAGES_785[:2]))
    spec = ArchiveSpec(parts=_spec(task).parts, sha256=sha, images=IMAGES_785)
    with pytest.raises(TaskDefinitionError) as info:
        ai.unpack_archive(spec, tmp_path / "w")
    assert info.value.item == "A6"
    assert list((tmp_path / "w").iterdir()) == []


def test_unpack_pre_oci_docker_save_is_b3(tmp_path):
    task = task_785(tmp_path, manifest="json")
    sha = _parts(task / "environment", oci_archive(layout=False))
    spec = ArchiveSpec(parts=_spec(task).parts, sha256=sha, images=IMAGES_785)
    with pytest.raises(TaskDefinitionError) as info:
        ai.unpack_archive(spec, tmp_path / "w")
    assert info.value.item == "B3" and "Docker >= 25" in info.value.detail
    assert list((tmp_path / "w").iterdir()) == []


def test_unpack_not_a_tar_is_a6(tmp_path):
    task = task_785(tmp_path, manifest="json")
    sha = _parts(task / "environment", b"not a tar at all" * 50)
    spec = ArchiveSpec(parts=_spec(task).parts, sha256=sha, images=IMAGES_785)
    with pytest.raises(TaskDefinitionError) as info:
        ai.unpack_archive(spec, tmp_path / "w")
    assert info.value.item == "A6"
