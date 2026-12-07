"""Which images a task runs, where each comes from, and the name it is published under.

Used by ``yeto sandbox prepare`` on an AgentENV gateway, before anything is
published:

* :func:`discover` reads the task as authored -- ``task.toml``, the
  ``environment/`` compose project and a separate verifier's ``tests/`` project,
  Dockerfiles, and the image manifests a task repository ships -- and says, per
  ``(scope, service)``, which of the four source kinds the image has.  A service
  whose image cannot be traced to a source is a finding (standard item A5).
* :func:`unpack_archive` rejoins an archive's parts, checks them against their
  manifest (item A6) and unpacks the OCI image layout inside (item B3).
* :func:`publish_name` is the ``aenv/...`` reference an image is published under.

Image manifests
---------------

Looked up, in this order, in the task's ``environment/``, its ``tests/``, the
task directory, and the repository's ``environment/`` (``repo_root``; a catalog
task may live at ``tasks/<id>`` of a repository that ships its images at the
root), each with its immediate subdirectories.  The first manifest naming an
image wins.  Three forms:

``image-archive.json`` (the form a new task should ship)::

    {"schema": "yeto-image-archive/1",
     "archive": "images.tar.gz",                  # parts are images.tar.gz.part-*
     "parts": ["images.tar.gz.part-00", ...],     # optional; default: every part, sorted
     "sha256": "<64 hex>",                        # of the joined archive
     "images": ["yetalabs/785:20261129", ...]}    # name:tag of every image inside

``manifest.md`` with an image list (task 785: an archive in parts, with a
``sha256sum`` file ``<archive>.sha256`` beside it)::

    image:tag list:
      yetalabs/785:20261129  digest sha256:...  (task root)
      ...
    registry: none
    stream sha256: <64 hex>          # optional when <archive>.sha256 is there
    parts: 2                         # optional; must match the parts present

``manifest.md`` with a field table (the paper tasks: one directory per image,
the image itself on a registry under another name)::

    | name:tag | `rlfactory-target:papers-...` |
    | registry | `yetalab/papers-2156:target-...` (private; ...) |
    | registry digest | `sha256:...` |

which maps the task's local name to ``<registry>@<registry digest>``.  When
``<dir>/image.tar`` is present and listed in the parent's
``image-archives.sha256``, that file is the image's (one-part) archive instead.

An archive is restored by joining its parts in order and unpacking the result
(gzip or plain tar), which must be an OCI image layout -- what ``docker save``
writes since Docker 25: ``oci-layout``, ``index.json`` naming each image in an
``io.containerd.image.name`` annotation, and ``blobs/``.  No docker daemon is
involved.  Parts with no manifest naming their images are a finding (A6).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tarfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yeto.rl.harness.harbor.agentenv_compose import (
    HARBOR_SERVICES,
    MAIN_SERVICE,
    RESOLVABLE_IMAGE_RE,
)
from yeto.sandbox.agentenv_types import (
    ARCHIVE,
    BUILD,
    DOCKERFILE,
    REGISTRY,
    REPO_ENVIRONMENT,
    ArchiveSpec,
    BaseImage,
    Finding,
    ImageNeed,
    TaskDefinitionError,
)

ENVIRONMENT, TESTS = "environment", "tests"
SCOPES = (ENVIRONMENT, TESTS)

# Harbor's file name first; ``.yml`` is the legacy spelling some tasks still use.
COMPOSE_NAMES = ("docker-compose.yaml", "docker-compose.yml")
ARCHIVE_MANIFEST = "image-archive.json"
ARCHIVE_SCHEMA = "yeto-image-archive/1"
LEGACY_MANIFEST = "manifest.md"
ARCHIVE_SUMS = "image-archives.sha256"
SINGLE_ARCHIVE = "image.tar"
PART_MARK = ".part-"
# Where ``fetch_task`` exports the repository root's ``environment/`` beside a
# task that lives in a subdirectory (``yeto.sandbox.catalog.REPO_ENVIRONMENT``).

# What the gateway accepts for a published image (``src/types/image_tag.rs`` of
# AgentENV): ``aenv/<name>:<tag>``, the name lowercase alphanumerics joined by
# single ``.``/``_``/``-`` and at most 128 characters, no ``/``.
NAME_MAX = 128
DIGEST_CHARS = 12
_HASH_CHARS = 8

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LEGACY_IMAGE_RE = re.compile(r"^\s+(\S+:\S+)\s+digest\s+sha256:[0-9a-f]{64}\b")
_LEGACY_SHA_RE = re.compile(r"^\s*stream sha256:\s*([0-9a-fA-F]{64})\s*$", re.MULTILINE)
_LEGACY_PARTS_RE = re.compile(r"^\s*parts:\s*(\d+)\s*$", re.MULTILINE)
_TABLE_ROW_RE = re.compile(r"^\|\s*([^|]+?)\s*\|\s*`([^`]+)`")
# ``index.json`` annotations naming an image: the full reference, then (older
# writers) a ref name that is a whole ``name:tag`` rather than a bare tag.
_IMAGE_NAME_KEYS = ("io.containerd.image.name", "org.opencontainers.image.ref.name")
# ``${VAR:-default}`` / ``${VAR-default}``: the default is the image the task
# runs whenever nobody exports VAR, which a warm-up never does.
_DEFAULTED_RE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*:?-([^}]*)\}$")



# -- naming --------------------------------------------------------------------


def _component(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def publish_name(task_id: str, scope: str, service: str, digest: str) -> str:
    """``aenv/<task>-<service>:<digest12>`` (a separate verifier's: ``<task>-tests-<service>``).

    ``aenv build --image --name`` takes ``NAME[:TAG]``, so the source digest is
    the tag and one name owns every content version of a service.  Task id and
    service are lowercased with every other run of characters made one ``-``;
    when that changed anything, or the name exceeds the gateway's 128
    characters (then cut), an 8-hex hash of the raw triple is appended, so two
    spellings that fold to the same text still get different names.  The
    digest (``sha256:<hex>`` or bare hex) must have at least 12 hex digits.
    """
    if scope not in SCOPES:
        raise ValueError(f"publish_name: scope must be one of {SCOPES}, not {scope!r}")
    hex_digest = digest.split(":", 1)[1] if ":" in digest else digest
    hex_digest = hex_digest.lower()
    if len(hex_digest) < DIGEST_CHARS or not re.fullmatch(r"[0-9a-f]+", hex_digest):
        raise ValueError(f"publish_name: {digest!r} is not a digest of at least {DIGEST_CHARS} hex digits")
    parts = [task_id] + ([TESTS] if scope == TESTS else []) + [service]
    folded = [_component(part) for part in parts]
    if not all(folded):
        raise ValueError(f"publish_name: task id {task_id!r} and service {service!r} need a letter or digit")
    name = "-".join(folded)
    lossy = any(fold != part for fold, part in zip(folded, parts))
    if lossy or len(name) > NAME_MAX:
        tail = hashlib.sha256(f"{task_id}\0{scope}\0{service}".encode()).hexdigest()[:_HASH_CHARS]
        name = f"{name[:NAME_MAX - _HASH_CHARS - 1].rstrip('-')}-{tail}"
    return f"aenv/{name}:{hex_digest[:DIGEST_CHARS]}"


# -- archives ------------------------------------------------------------------


def _parts_of(directory: Path, archive: str) -> list[Path]:
    return sorted(directory.glob(f"{_glob_escape(archive)}{PART_MARK}*"))


def _glob_escape(text: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", text)


def _bare_sha(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text.split(":", 1)[1] if text.startswith("sha256:") else text


def _read_json_manifest(directory: Path) -> ArchiveSpec:
    path = directory / ARCHIVE_MANIFEST
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TaskDefinitionError("A6", f"{path.name}: cannot read the archive manifest: {exc}") from None
    if not isinstance(document, dict) or document.get("schema") != ARCHIVE_SCHEMA:
        raise TaskDefinitionError("A6", f"{path.name}: schema must be {ARCHIVE_SCHEMA!r}")
    archive = str(document.get("archive") or "")
    if not archive or "/" in archive:
        raise TaskDefinitionError("A6", f"{path.name}: 'archive' must name the archive file")
    if document.get("parts") is not None:
        names = document["parts"]
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and "/" not in n for n in names):
            raise TaskDefinitionError("A6", f"{path.name}: 'parts' must list part file names")
        parts = [directory / name for name in names]
    else:
        parts = _parts_of(directory, archive)
    images = document.get("images")
    if not isinstance(images, list) or not images or not all(isinstance(i, str) and i for i in images):
        raise TaskDefinitionError("A6", f"{path.name}: 'images' must list the name:tag of every image inside")
    return _checked_spec(path, parts, _bare_sha(document.get("sha256")), images)


def _read_legacy_manifest(directory: Path) -> ArchiveSpec:
    path = directory / LEGACY_MANIFEST
    text = path.read_text(encoding="utf-8", errors="replace")
    images = [m.group(1) for line in text.splitlines() if (m := _LEGACY_IMAGE_RE.match(line))]
    if not images:
        raise TaskDefinitionError("A6", f"{path.name}: lists no '<name:tag>  digest sha256:...' image lines")
    sha = ""
    match = _LEGACY_SHA_RE.search(text)
    if match:
        sha = match.group(1).lower()
    archive = ""
    for sums in sorted(directory.glob("*.sha256")):
        fields = sums.read_text(encoding="utf-8", errors="replace").split()
        if len(fields) >= 2 and _SHA256_RE.match(fields[0].lower()):
            archive = fields[1].lstrip("*")
            if sha and sha != fields[0].lower():
                raise TaskDefinitionError("A6", f"{path.name} and {sums.name} disagree on the archive sha256")
            sha = sha or fields[0].lower()
            break
    if not archive:
        stems = {p.name.split(PART_MARK, 1)[0] for p in directory.glob(f"*{PART_MARK}*")}
        if len(stems) != 1:
            raise TaskDefinitionError("A6", f"{path.name}: cannot tell which parts form the archive")
        archive = stems.pop()
    parts = _parts_of(directory, archive)
    count = _LEGACY_PARTS_RE.search(text)
    if count and int(count.group(1)) != len(parts):
        raise TaskDefinitionError(
            "A6", f"{path.name} declares {count.group(1)} parts of {archive}, {len(parts)} are present")
    return _checked_spec(path, parts, sha, images)


def _checked_spec(manifest: Path, parts: list[Path], sha: str, images: list[str]) -> ArchiveSpec:
    if not _SHA256_RE.match(sha):
        raise TaskDefinitionError("A6", f"{manifest.name}: no sha256 of the joined archive")
    if not parts:
        raise TaskDefinitionError("A6", f"{manifest.name}: no archive parts beside it")
    missing = [part.name for part in parts if not part.is_file()]
    if missing:
        raise TaskDefinitionError("A6", f"{manifest.name}: missing archive parts {missing}")
    return ArchiveSpec(parts=tuple(parts), sha256=sha, images=tuple(images))


def _table_fields(text: str) -> dict[str, str]:
    """``{field: first backquoted value}`` of a markdown field table."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        match = _TABLE_ROW_RE.match(line.strip())
        if match:
            fields.setdefault(match.group(1).strip().lower(), match.group(2).strip())
    return fields


def _listed_sums(path: Path) -> dict[str, str]:
    """``{relative file: sha256}`` of a ``sha256sum`` file; empty when unreadable."""
    sums: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return sums
    for line in lines:
        fields = line.split(None, 1)
        if len(fields) == 2 and _SHA256_RE.match(fields[0].lower()):
            sums[fields[1].strip().lstrip("*")] = fields[0].lower()
    return sums


def read_image_manifest(directory: Path) -> tuple[ArchiveSpec | None, dict[str, str]]:
    """``(archive, {local name: registry ref})`` that ``directory`` ships; ``(None, {})`` for none.

    A manifest that cannot be read, or parts no manifest names, raise
    ``TaskDefinitionError("A6", ...)``.
    """
    has_parts = any(directory.glob(f"*{PART_MARK}*"))
    if (directory / ARCHIVE_MANIFEST).is_file():
        return _read_json_manifest(directory), {}
    legacy = directory / LEGACY_MANIFEST
    text = legacy.read_text(encoding="utf-8", errors="replace") if legacy.is_file() else ""
    if "image:tag list:" in text:
        return _read_legacy_manifest(directory), {}
    fields = _table_fields(text)
    if fields.get("name:tag"):
        name = fields["name:tag"]
        archive = directory / SINGLE_ARCHIVE
        listed = _listed_sums(directory.parent / ARCHIVE_SUMS).get(f"{directory.name}/{SINGLE_ARCHIVE}")
        parts = [archive] if archive.is_file() else _parts_of(directory, SINGLE_ARCHIVE)
        if parts and listed:
            return ArchiveSpec(parts=tuple(parts), sha256=listed, images=(name,)), {}
        registry = fields.get("registry", "").split()[0] if fields.get("registry") else ""
        if registry and registry.lower() != "none":
            digest = _bare_sha(fields.get("registry digest"))
            pinned = f"{registry}@sha256:{digest}" if _SHA256_RE.match(digest) and "@" not in registry else registry
            return None, {name: pinned}
        if has_parts:
            raise TaskDefinitionError("A6", f"{directory.name}/{LEGACY_MANIFEST}: names no archive or registry")
        return None, {}
    if has_parts:
        raise TaskDefinitionError(
            "A6", f"{directory.name}/ has image archive parts but no {ARCHIVE_MANIFEST} listing "
                  "the images inside, the parts and the archive sha256")
    return None, {}


def read_archive_manifest(directory: Path) -> ArchiveSpec | None:
    """The archive shipped in ``directory`` (see :func:`read_image_manifest`)."""
    return read_image_manifest(directory)[0]


@dataclass(frozen=True)
class OciArchive:
    """An unpacked image archive: its OCI layout and the index digest of every image in it."""

    layout: Path
    digests: Mapping[str, str]  # canonical name:tag -> "sha256:<hex>"


def unpack_archive(spec: ArchiveSpec, workdir: Path) -> OciArchive:
    """Join ``spec``'s parts, check their sha256 and unpack the OCI image layout inside.

    A missing part or manifest field, a checksum mismatch, an unreadable tar, or
    an archive that lacks a declared image is the task's fault (A6); an archive
    that is not an OCI layout (``docker save`` before Docker 25) is B3.  The
    joined file is removed; the caller removes ``layout`` when done.
    """
    if not spec.parts or not _SHA256_RE.match(_bare_sha(spec.sha256)) or not spec.images:
        raise TaskDefinitionError("A6", "image archive manifest is missing its parts, sha256 or images")
    missing = [str(part) for part in spec.parts if not Path(part).is_file()]
    if missing:
        raise TaskDefinitionError("A6", f"image archive parts are missing: {missing}")
    workdir.mkdir(parents=True, exist_ok=True)
    stem = Path(spec.parts[0]).name.split(PART_MARK, 1)[0]
    joined = workdir / f"{stem}.joined"
    layout = workdir / f"{stem}.oci"
    shutil.rmtree(layout, ignore_errors=True)
    try:
        digest = hashlib.sha256()
        with open(joined, "wb") as out:
            for part in spec.parts:
                with open(part, "rb") as handle:
                    while chunk := handle.read(1 << 20):
                        digest.update(chunk)
                        out.write(chunk)
        actual = digest.hexdigest()
        if actual != _bare_sha(spec.sha256):
            raise TaskDefinitionError(
                "A6", f"image archive sha256 mismatch: manifest {_bare_sha(spec.sha256)}, parts join to {actual}")
        layout.mkdir()
        try:
            with tarfile.open(joined, "r:*") as archive:
                archive.extractall(layout, filter="data")
        except (tarfile.TarError, EOFError, OSError) as exc:
            raise TaskDefinitionError("A6", f"image archive {stem} does not unpack: {exc}") from None
        digests = _layout_images(layout, stem)
        absent = sorted(ref for ref in spec.images if _canonical(ref) not in digests)
        if absent:
            raise TaskDefinitionError(
                "A6", f"the archive holds {sorted(digests)}, its manifest declares {sorted(spec.images)}")
        return OciArchive(layout=layout, digests=digests)
    except BaseException:
        shutil.rmtree(layout, ignore_errors=True)
        raise
    finally:
        joined.unlink(missing_ok=True)


def _layout_images(layout: Path, stem: str) -> dict[str, str]:
    """``{canonical name:tag: index digest}`` of an OCI layout's ``index.json``."""
    try:
        if not (layout / "oci-layout").is_file():
            raise ValueError("no oci-layout file")
        index = json.loads((layout / "index.json").read_text(encoding="utf-8"))
        entries = index["manifests"]
    except (OSError, ValueError, KeyError, TypeError):
        raise TaskDefinitionError(
            "B3", f"image archive {stem} is not an OCI image layout (no oci-layout/index.json): "
                  "save it again with Docker >= 25 (`docker save` writes an OCI layout)") from None
    digests: dict[str, str] = {}
    for entry in entries if isinstance(entries, list) else ():
        notes = (entry.get("annotations") or {}) if isinstance(entry, dict) else {}
        digest = entry.get("digest") if isinstance(entry, dict) else None
        for key in _IMAGE_NAME_KEYS:
            name = str(notes.get(key) or "")
            if digest and ("/" in name or ":" in name):
                digests.setdefault(_canonical(name), str(digest))
                break
    return digests


def layout_digests(layout: Path, digest: str) -> set[str]:
    """``digest`` and every manifest and config digest below it in ``layout``.

    A task's ``image_digest`` may be the index digest (containerd image store),
    a platform manifest or the config digest (the classic store's image ID).
    """
    found: set[str] = set()
    pending = [digest]
    while pending:
        current = pending.pop()
        if current in found:
            continue
        found.add(current)
        try:
            body = json.loads((layout / "blobs" / "sha256" / current.removeprefix("sha256:")).read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(body, dict):
            continue
        children = list(body.get("manifests") or ())
        if isinstance(body.get("config"), dict):
            children.append(body["config"])
        pending += [c["digest"] for c in children if isinstance(c, dict) and isinstance(c.get("digest"), str)]
    return found


# -- Dockerfile base images -------------------------------------------------------

_DIRECTIVE_RE = re.compile(r"^#\s*([A-Za-z]+)\s*=\s*(\S+)\s*$")
_HEREDOC_RE = re.compile(r"<<(-?)([\"']?)([A-Za-z_][A-Za-z0-9_]*)\2")
_HEREDOC_INSTRUCTIONS = ("RUN", "COPY", "ADD")
_ARG_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# ``$NAME``, ``${NAME}``, ``${NAME:-default}``, ``${NAME-default}``: what a FROM line may
# hold; any other form (``${NAME:+x}``, ``${NAME#x}`` ...) leaves a ``$`` and is unresolved.
_VARIABLE_RE = re.compile(
    r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)(?:(?P<op>:?-)(?P<default>[^}$]*))?\}"
    r"|(?P<bare>[A-Za-z_][A-Za-z0-9_]*))")


def _logical_lines(text: str) -> list[str]:
    """A Dockerfile's instructions, continuations joined; comments and heredoc bodies dropped."""
    lines = text.splitlines()
    escape = "\\"
    for line in lines:  # parser directives head the file
        directive = _DIRECTIVE_RE.match(line)
        if directive is None:
            break
        if directive.group(1).lower() == "escape" and directive.group(2) in ("\\", "`"):
            escape = directive.group(2)
    out: list[str] = []
    current = ""
    heredocs: list[tuple[bool, str]] = []
    for line in lines:
        if heredocs:
            strip_tabs, word = heredocs[0]
            if (line.lstrip("\t") if strip_tabs else line).rstrip("\r") == word:
                heredocs.pop(0)
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue  # also inside a continuation, as BuildKit reads it
        if stripped.endswith(escape):
            current += stripped[:-len(escape)] + " "
            continue
        instruction = (current + stripped).strip()
        current = ""
        out.append(instruction)
        if instruction.split(None, 1)[0].upper() in _HEREDOC_INSTRUCTIONS:
            heredocs += [(dash == "-", word) for dash, _quote, word in _HEREDOC_RE.findall(instruction)]
    if current.strip():
        out.append(current.strip())
    return out


def _expand(text: str, values: Mapping[str, str | None]) -> str | None:
    """``text`` with build arguments substituted; ``None`` when one has no known value."""
    unresolved = False

    def value(match: re.Match[str]) -> str:
        nonlocal unresolved
        current = values.get(match.group("braced") or match.group("bare"))
        if match.group("op"):
            empty = current is None or (match.group("op") == ":-" and current == "")
            return match.group("default") if empty else str(current)
        if current is None:
            unresolved = True
            return ""
        return current

    expanded = _VARIABLE_RE.sub(value, text)
    return None if unresolved or "$" in expanded else expanded


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def dockerfile_bases(text: str, build_args: Mapping[str, str | None] | None = None
                     ) -> list[tuple[str, str | None]]:
    """``[(as written, as resolved | None)]``: every image a Dockerfile reads from outside.

    That is each ``FROM`` image and each ``COPY --from`` image -- not ``scratch``, not
    an earlier stage (``FROM ... AS <stage>``), not a stage index.  ``FROM`` flags
    (``--platform=...``) are skipped.  Build arguments are the global ``ARG`` lines
    (before the first ``FROM``) with their defaults, overridden by ``build_args`` for
    the ones declared, as BuildKit expands a ``FROM``; a reference that needs an
    argument with no value (or a form of expansion other than ``$X``, ``${X}``,
    ``${X:-default}``, ``${X-default}``) resolves to ``None``.
    """
    given = dict(build_args or {})
    values: dict[str, str | None] = {}
    stages: set[str] = set()
    seen_from = False
    out: list[tuple[str, str | None]] = []

    def add(raw: str) -> None:
        if raw.lower() in stages or raw.isdigit():
            return
        resolved = _expand(raw, values)
        if resolved is not None and (resolved.lower() == "scratch" or resolved.lower() in stages):
            return
        out.append((raw, resolved))

    for line in _logical_lines(text):
        keyword, _, rest = line.partition(" ")
        keyword = keyword.upper()
        if keyword == "ARG" and not seen_from:
            for token in rest.split():
                name, eq, default = token.partition("=")
                if not _ARG_NAME_RE.match(name):
                    continue
                if name in given and given[name] is not None:
                    values[name] = given[name]
                else:
                    values[name] = _expand(_unquote(default), values) if eq else None
        elif keyword == "FROM":
            seen_from = True
            words = [w for w in rest.split() if not w.startswith("--")]
            if not words:
                continue
            add(words[0])
            if len(words) >= 3 and words[1].lower() == "as":
                stages.add(words[2].lower())
        elif keyword == "COPY":
            for word in rest.split():
                if word.lower().startswith("--from="):
                    add(word.split("=", 1)[1])
                elif not word.startswith("--"):
                    break
    return out


def familiar_name(ref: str) -> str:
    """``ref`` as BuildKit keys a named build context (``reference.FamiliarString``,
    ``:latest`` trimmed): ``docker.io/library/python:latest`` -> ``python``."""
    name, at, pinned = _canonical(ref).partition("@")
    if name.startswith("docker.io/library/") and "/" not in name[len("docker.io/library/"):]:
        name = name[len("docker.io/library/"):]
    elif name.startswith("docker.io/"):
        name = name[len("docker.io/"):]
    return (name + at + pinned).removesuffix(":latest")


# -- discovery -----------------------------------------------------------------


def _canonical(ref: str) -> str:
    """``ref`` the way Docker resolves it, so ``python`` and ``docker.io/library/python:latest`` meet."""
    name, at, pinned = ref.partition("@")
    first, slash, _rest = name.partition("/")
    if not (slash and ("." in first or ":" in first or first == "localhost")):
        name = f"docker.io/{name}" if slash else f"docker.io/library/{name}"
    if not at and ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"
    return name + at + pinned


def _load_toml(task_dir: Path) -> tuple[dict[str, Any], Finding | None]:
    try:
        with open(task_dir / "task.toml", "rb") as handle:
            return tomllib.load(handle), None
    except FileNotFoundError:
        return {}, Finding("A1", "error", "task.toml is missing", "Add task.toml at the task root.")
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return {}, Finding("A2", "error", f"task.toml cannot be parsed: {exc}", "Fix the TOML syntax.")


def _table(document: Mapping[str, Any], *path: str) -> dict[str, Any]:
    node: Any = document
    for key in path:
        node = node.get(key) if isinstance(node, Mapping) else None
    return node if isinstance(node, dict) else {}


def _compose_file(directory: Path) -> Path | None:
    return next((directory / n for n in COMPOSE_NAMES if (directory / n).is_file()), None)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


class _Collector:
    def __init__(self, task_dir: Path, archived: Mapping[str, ArchiveSpec], aliases: Mapping[str, str]) -> None:
        self.task_dir = task_dir
        self.archived = archived
        self.aliases = aliases
        self.needs: list[ImageNeed] = []
        self.findings: list[Finding] = []

    def fail(self, item: str, message: str, fix: str) -> None:
        self.findings.append(Finding(item, "error", message, fix))

    def image(self, scope: str, service: str, image: Any, compose_file: Path | None, where: str) -> None:
        """One declared image reference (see :func:`discover` for the order)."""
        ref = str(image).strip()
        defaulted = _DEFAULTED_RE.match(ref)
        if defaulted:
            ref = defaulted.group(1).strip()
        if not ref or "$" in ref:
            self.fail("A5", f"{where}: image {str(image)!r} depends on a variable with no default",
                      "Write the image reference out, or give the variable a default (${VAR:-image:tag}).")
            return
        if RESOLVABLE_IMAGE_RE.match(ref):
            self.needs.append(ImageNeed(scope, service, REGISTRY, ref=ref, compose_file=compose_file))
            return
        canonical = _canonical(ref)
        spec = self.archived.get(canonical)
        if spec is not None:
            self.needs.append(ImageNeed(scope, service, ARCHIVE, ref=ref, archive=spec, compose_file=compose_file))
            return
        ref = self.aliases.get(canonical, ref)
        self.needs.append(ImageNeed(scope, service, REGISTRY, ref=ref, compose_file=compose_file))

    def build(self, scope: str, service: str, build: Any, image: Any, compose_file: Path) -> None:
        context = build.get("context", ".") if isinstance(build, dict) else build
        if not isinstance(context, str) or "://" in context or context.startswith("git@"):
            self.fail("A5", f"{compose_file.name}: services.{service}.build context {context!r} is not a "
                            "directory in the repository", "Point build.context at a directory of the task.")
            return
        directory = (compose_file.parent / context)
        if not _inside(directory, self.task_dir) or not directory.is_dir():
            self.fail("A5", f"{compose_file.name}: services.{service}.build context {context!r} is not a "
                            "directory inside the task", "Move the build context into the task directory.")
            return
        ref = str(image) if isinstance(image, str) and image else None
        section = build if isinstance(build, dict) else {}
        where = f"{scope}/{compose_file.name}: services.{service}.build"
        inline = section.get("dockerfile_inline")
        if isinstance(inline, str):
            bases = self.bases(where, inline, section.get("args"))
        else:
            bases = self.bases(where, directory / str(section.get("dockerfile") or "Dockerfile"),
                               section.get("args"))
        self.needs.append(ImageNeed(scope, service, BUILD, ref=ref, context=directory, compose_file=compose_file,
                                    bases=bases or (), shipped=self.shipped() if bases is not None else ()))

    def shipped(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.archived) | set(self.aliases)))

    def bases(self, where: str, dockerfile: Path | str, args: Any) -> tuple[BaseImage, ...] | None:
        """The images the task ships that ``dockerfile`` (a path, or inline text) builds from;
        ``None`` when the task ships none (nothing to hand a build).  A ``FROM`` whose build
        argument has no value is left to the build, with a warning: it may name one."""
        if not self.archived and not self.aliases:
            return None
        if isinstance(dockerfile, Path):
            try:
                text = dockerfile.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return ()  # the build reports a missing Dockerfile itself
        else:
            text = dockerfile
        found: dict[str, BaseImage] = {}
        for raw, resolved in dockerfile_bases(text, _build_args(args)):
            if resolved is None:
                self.findings.append(Finding(
                    "A5", "warning",
                    f"{where}: base image {raw!r} depends on a build argument with no value yeto can "
                    f"resolve, so it is left to the build; if it is one of the images the task ships "
                    f"({', '.join(familiar_name(n) for n in self.shipped())}), the build pulls it from a "
                    "registry and fails",
                    "Write the image out in FROM, or give the ARG a default (ARG BASE=name:tag)."))
                continue
            canonical = _canonical(resolved)
            if canonical in self.archived:
                base = BaseImage(resolved, archive=self.archived[canonical])
            elif canonical in self.aliases:
                base = BaseImage(resolved, ref=self.aliases[canonical])
            else:
                continue  # a public base image: the build pulls it
            found.setdefault(familiar_name(resolved), base)
        return tuple(found[key] for key in sorted(found))

    def main_fallback(self, scope: str, declared: Any, directory: Path, where: str) -> None:
        """Main without a compose image: the task.toml image, else ``<directory>/Dockerfile``."""
        if declared:
            self.image(scope, MAIN_SERVICE, declared, None, where)
        elif (directory / "Dockerfile").is_file():
            bases = self.bases(f"{scope}/Dockerfile", directory / "Dockerfile", None)
            self.needs.append(ImageNeed(scope, MAIN_SERVICE, DOCKERFILE, context=directory, bases=bases or (),
                                        shipped=self.shipped() if bases is not None else ()))
        else:
            self.fail("A5", f"{scope}: main has no image: no {where}, no compose image and no "
                            f"{directory.name}/Dockerfile",
                      f"Set {where} or add {directory.name}/Dockerfile.")

    def compose(self, scope: str, compose_file: Path, declared: Any, toml_where: str) -> None:
        import yaml

        try:
            document = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            self.fail("A4", f"{compose_file.name}: cannot be parsed: {exc}", "Fix the YAML syntax.")
            return
        services = document.get("services") if isinstance(document, dict) else None
        if not isinstance(services, dict):
            self.fail("A4", f"{scope}/{compose_file.name}: has no services mapping", "Declare services:.")
            return
        if MAIN_SERVICE not in services:
            services = {MAIN_SERVICE: {}, **services}  # Harbor's overlay defines main
        for name, service in services.items():
            name = str(name)
            if name in HARBOR_SERVICES:
                continue  # dropped before planning; AgentENV does its job itself
            service = service if isinstance(service, dict) else {}
            where = f"{scope}/{compose_file.name}: services.{name}"
            if service.get("build") is not None:
                self.build(scope, name, service["build"], service.get("image"), compose_file)
            elif service.get("image"):
                self.image(scope, name, service["image"], compose_file, where)
            elif name == MAIN_SERVICE:
                self.main_fallback(scope, declared, compose_file.parent, toml_where)
            else:
                self.fail("A5", f"{where} has neither image nor build",
                          f"Give services.{name} an image reference or a build context in the task.")


def _build_args(args: Any) -> dict[str, str | None]:
    """A compose ``build.args`` (mapping or ``KEY=VALUE`` list) as plain values.  A value
    taken from the environment (``KEY`` alone, ``${VAR}``) is unknown: ``prepare`` exports
    nothing, so ``${VAR:-default}`` is its default."""
    if isinstance(args, dict):
        items = [(str(key), None if value is None else str(value)) for key, value in args.items()]
    elif isinstance(args, list):
        items = []
        for item in args:
            key, eq, value = str(item).partition("=")
            items.append((key, value if eq else None))
    else:
        return {}
    out: dict[str, str | None] = {}
    for key, value in items:
        if value is not None:
            defaulted = _DEFAULTED_RE.match(value.strip())
            value = defaulted.group(1) if defaulted else value
            if "$" in value:
                value = None
        out[key] = value
    return out


def _manifest_dirs(task_dir: Path, repo_root: Path | None) -> list[Path]:
    roots = [task_dir / ENVIRONMENT, task_dir / TESTS, task_dir]
    roots.append(Path(repo_root) / ENVIRONMENT if repo_root is not None else task_dir / REPO_ENVIRONMENT)
    seen: set[Path] = set()
    ordered: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        # The task directory's own subdirectories are the task (solution/, app/ ...).
        children = [] if root == task_dir else sorted(c for c in root.iterdir() if c.is_dir())
        for directory in (root, *children):
            key = directory.resolve()
            if key not in seen:
                seen.add(key)
                ordered.append(directory)
    return ordered


def _sources(task_dir: Path, repo_root: Path | None) -> tuple[dict[str, ArchiveSpec], dict[str, str], list[Finding]]:
    """``(archived, aliases, findings)``: canonical name -> archive / registry ref."""
    archived: dict[str, ArchiveSpec] = {}
    aliases: dict[str, str] = {}
    findings: list[Finding] = []
    for directory in _manifest_dirs(task_dir, repo_root):
        try:
            spec, mapped = read_image_manifest(directory)
        except TaskDefinitionError as exc:
            findings.append(Finding("A6", "error", exc.detail,
                                    f"Ship {ARCHIVE_MANIFEST} (schema {ARCHIVE_SCHEMA}) beside the parts."))
            continue
        for image in spec.images if spec is not None else ():
            archived.setdefault(_canonical(image), spec)
        for name, ref in mapped.items():
            aliases.setdefault(_canonical(name), ref)
    return archived, aliases, findings


def is_prepublished(need: ImageNeed) -> bool:
    """The task already names an AgentENV image (``aenv/...`` / ``sha256:...``): nothing to
    publish, the gateway only has to have it."""
    return need.kind == REGISTRY and bool(need.ref) and bool(RESOLVABLE_IMAGE_RE.match(need.ref or ""))


def discover(task_dir: Path, *, repo_root: Path | None = None) -> tuple[list[ImageNeed], list[Finding]]:
    """Every image ``task_dir`` runs, one :class:`ImageNeed` per ``(scope, service)``, and the findings.

    ``environment`` is the agent's project (``[environment].docker_image``,
    ``environment/docker-compose.yaml``, ``environment/Dockerfile``); ``tests``
    exists for a separate verifier (``[verifier].environment_mode = "separate"``)
    that declares its own image, ``tests/docker-compose.yaml`` or
    ``tests/Dockerfile`` -- otherwise Harbor runs it from the agent's image.  A
    declared image wins over a Dockerfile beside it (Harbor does not build then).

    A declared reference becomes, in this order: a pre-published ``registry``
    need when it is already an AgentENV reference (see :func:`is_prepublished`);
    an ``archive`` need when an archive in the task or repository carries it
    (it may not be pullable at all: ``registry: none``); a ``registry`` need on
    the registry reference an image manifest maps the local name to; else a
    ``registry`` need on the reference itself.  ``repo_root`` is the checkout
    the task directory lives in (its ``environment/`` is searched for
    manifests); without it, ``<task>/.repo-environment`` is.  The
    same image used by two services yields two needs; the publisher shares
    the work.
    """
    task_dir = Path(task_dir)
    document, broken = _load_toml(task_dir)
    if broken is not None:
        return [], [broken]
    archived, aliases, findings = _sources(task_dir, repo_root)
    collector = _Collector(task_dir, archived, aliases)
    collector.findings.extend(findings)

    stray = _compose_file(task_dir)
    if stray is not None:
        collector.findings.append(Finding(
            "A3", "warning", f"{stray.name} at the task root is ignored: Harbor reads "
                             f"environment/{COMPOSE_NAMES[0]} (and tests/ for a separate verifier)",
            "Delete it, or move it to environment/."))

    declared = _table(document, "environment").get("docker_image")
    environment_dir = task_dir / ENVIRONMENT
    compose = _compose_file(environment_dir)
    if compose is not None:
        collector.compose(ENVIRONMENT, compose, declared, "[environment].docker_image")
    else:
        collector.main_fallback(ENVIRONMENT, declared, environment_dir, "[environment].docker_image")

    if _table(document, "verifier").get("environment_mode") == "separate":
        tests_dir = task_dir / TESTS
        verifier_image = _table(document, "verifier", "environment").get("docker_image")
        compose = _compose_file(tests_dir)
        where = "[verifier.environment].docker_image"
        if compose is not None:
            collector.compose(TESTS, compose, verifier_image, where)
        elif verifier_image or (tests_dir / "Dockerfile").is_file():
            collector.main_fallback(TESTS, verifier_image, tests_dir, where)
    return collector.needs, collector.findings
