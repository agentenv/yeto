"""``pool --dry-run``: does the pool's sampler image carry the engine its sampler spec runs?

A pool whose spec runs ``engine.adapter: vllm-server`` on an SGLang image (or the other
way round) passes every other offline check, then every member exits at engine start
(``No module named vllm``) until ``pool.node_cap``. This check reads what yeto knows of
the image without pulling it, most certain first:

1. the pinned engine image catalog (:func:`yeto.launch.engine_images.engine_image_of`,
   by digest, or by its repository and tag);
2. the site image catalog (``yeto image adopt``: :mod:`yeto.launch.site_images`), whose
   record names the engine the image was smoke-tested with;
3. the interpreter the pool or the spec runs (``provider.python``,
   ``engine.server.python``): the SGLang images' engine lives in ``/opt/sglang/bin``;
4. the image's repository name (``lmsysorg/sglang``, ``vllm/vllm-openai``).

Any of them that names the other engine refuses the pool (a problem: exit 2), unless a
site catalog record of that very image names the spec's engine (an adopted image is the
site's word). An image none of them knows, or whose only hint is its tag, is a note: the
engine cannot be verified before the members start.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

# the sampler adapters and the image engines they need (yeto.launch.nc.cli.SAMPLER_ENGINES, inverted)
ADAPTER_ENGINES = {"vllm-server": ("vllm", "vllm-ascend"), "sglang-server": ("sglang",)}
SGLANG_PYTHON_PREFIX = "/opt/sglang/"


def _family(engine: str) -> str:
    """``vllm`` / ``sglang`` (vllm-ascend is a vLLM)."""
    return "sglang" if engine == "sglang" else "vllm"


def _strip(ref: str) -> str:
    return str(ref).strip().removeprefix("docker:")


def _parts(ref: str) -> tuple[str, str | None, str | None]:
    """``(repository path without the registry, tag, digest)`` of an image reference."""
    ref = _strip(ref)
    ref, _, digest = ref.partition("@")
    head, _, last = ref.rpartition("/")
    name, _, tag = last.partition(":")
    path = f"{head}/{name}" if head else name
    first, _, rest = path.partition("/")
    if rest and ("." in first or ":" in first or first == "localhost"):
        path = rest  # drop the registry host
    return path.lower(), (tag or None), (digest or None)


def _name_engines(text: str) -> set[str]:
    tokens = set(re.split(r"[^a-z0-9]+", text.lower()))
    found = set()
    if any("sglang" in t for t in tokens):
        found.add("sglang")
    if any("vllm" in t for t in tokens):
        found.add("vllm")
    return found


def _catalog_engine(ref: str) -> tuple[str, str] | None:
    """``(engine, image name)`` of a pinned catalog image ``ref`` names (digest, or repository + tag)."""
    from yeto.launch import engine_images  # noqa: PLC0415

    image = engine_images.engine_image_of(_strip(ref))
    if image is not None:
        return image.engine, image.name
    path, tag, digest = _parts(ref)
    if tag is None or digest is not None:
        return None
    for image in engine_images.engine_images():
        if not image.tag:
            continue
        pinned_path, _pinned_tag, _ = _parts(image.pull_ref)
        if ":" in image.tag:  # a full upstream reference (lmsysorg/sglang:dev-...)
            t_path, t_tag, _ = _parts(image.tag)
            if (t_path, t_tag) == (path, tag):
                return image.engine, image.name
        elif pinned_path.rsplit("/", 1)[-1] == path.rsplit("/", 1)[-1] and image.tag == tag:
            return image.engine, image.name
    return None


def _site_engines(ref: str, catalog: Any = None) -> tuple[set[str], str | None]:
    """The sampler engines the site image catalog records for ``ref`` (by digest or the
    exact reference), and a note when the catalog cannot be read."""
    from yeto.launch import site_images  # noqa: PLC0415

    try:
        records = site_images.load(catalog)
    except (site_images.SiteImagesError, OSError) as error:
        return set(), f"site image catalog not read ({error})"
    _, _, digest = _parts(ref)
    out = set()
    for record in records:
        if record.role != "sampler" or record.status == site_images.RETIRED:
            continue
        _, _, record_digest = _parts(record.ref)
        if (digest and record_digest == digest) or _strip(record.ref) == _strip(ref):
            out.add(record.engine)
    return out, None


def pool_image(cfg: Mapping[str, Any]) -> str | None:
    """The image the pool's members run (``provider.image``, the pool's ``image``, or the
    default of its ``engine`` / ``platform``); None: the route's own default."""
    section = cfg.get("provider") if isinstance(cfg.get("provider"), Mapping) else {}
    if section.get("image"):
        return str(section["image"])
    if cfg.get("image"):
        return str(cfg["image"])
    from yeto.launch.nc import cli  # noqa: PLC0415

    try:
        return cli.pool_sampler_image(dict(cfg))
    except (ValueError, LookupError):
        return None  # check_sampler_engine reports it


def report(cfg: Mapping[str, Any], spec: Mapping[str, Any], *, site_catalog: Any = None) -> tuple[list[str], list[str]]:
    """``(problems, notes)`` of the pool's image against its spec's ``engine.adapter``."""
    engine_section = spec.get("engine") if isinstance(spec.get("engine"), Mapping) else {}
    adapter = str(engine_section.get("adapter") or "")
    wanted = ADAPTER_ENGINES.get(adapter)
    if wanted is None:
        return [], []  # a fake / custom adapter: no engine image to check
    want = _family(wanted[0])
    image = pool_image(cfg)
    if not image:
        return [], []
    other = "sglang" if want == "vllm" else "vllm"
    fix = (f"set the pool's image (provider.image) to a {want} sampler image, or set the spec's "
           f"engine.adapter to {other}-server to run this image's engine")
    head = f"sampler image engine: the spec runs engine.adapter {adapter} ({want}) but the pool image {image}"

    site, site_note = _site_engines(image, site_catalog)
    site_families = {_family(e) for e in site}
    if want in site_families:
        return [], []  # adopted for this engine: the site's word
    if site_families:
        return [f"{head} is recorded in the site image catalog as a {'/'.join(sorted(site))} image; {fix}"], []
    catalog = _catalog_engine(image)
    if catalog is not None:
        engine, name = catalog
        if _family(engine) == want:
            return [], []
        return [f"{head} is the pinned {engine} image {name}; {fix}"], []
    section = cfg.get("provider") if isinstance(cfg.get("provider"), Mapping) else {}
    server = engine_section.get("server") if isinstance(engine_section.get("server"), Mapping) else {}
    for key, python in (("provider.python", section.get("python")), ("engine.server.python", server.get("python"))):
        if want == "vllm" and python and str(python).startswith(SGLANG_PYTHON_PREFIX):
            return [f"{head} is run with {key} {python}, the SGLang images' interpreter (no vllm module); "
                    f"{fix}"], []
    path, tag, _ = _parts(image)
    by_path = _name_engines(path)
    if by_path == {other}:
        return [f"{head} is an {other} image by its repository name {path!r}; {fix} (if the name misleads, "
                f"record it with `yeto image adopt {image} --role sampler --engine {wanted[0]} --model <model>`)"], []
    notes = [site_note] if site_note else []
    by_tag = _name_engines(tag or "")
    hint = f" (its tag {tag!r} names {other})" if not by_path and by_tag == {other} else ""
    if by_path == {want} or (not by_path and by_tag == {want}):
        return [], notes
    notes.append(f"{head} is not a pinned image nor in the site image catalog: its engine cannot be verified "
                 f"before the members start{hint}; check that the image has {want} for {_python_hint(section, server)}, "
                 f"or record it with `yeto image adopt {image} --role sampler --engine {wanted[0]} --model <model>`")
    return [], notes


def _python_hint(section: Mapping[str, Any], server: Mapping[str, Any]) -> str:
    return str(server.get("python") or section.get("python") or "python3")
