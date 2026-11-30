"""pool --dry-run: the pool's sampler image must carry the engine its spec runs."""

from __future__ import annotations

import pytest

from yeto.launch import engine_images, site_images
from yeto.launch.nc import engine_image_check as check
from yeto.rl import sampler_pins as pins

SGLANG_CUDA = pins.SGLANG_SAMPLER_IMAGE_CUDA.removeprefix("docker:")
VLLM_CUDA = pins.VLLM_SAMPLER_IMAGE_CUDA.removeprefix("docker:")
VLLM_ROCM = pins.VLLM_SAMPLER_IMAGE_ROCM.removeprefix("docker:")
SITE_DIGEST = "sha256:" + "ab" * 32


@pytest.fixture(autouse=True)
def _empty_site_catalog(tmp_path, monkeypatch):
    monkeypatch.setenv(site_images.PATH_ENV, str(tmp_path / "site-images.yaml"))


def _spec(adapter="vllm-server", python=None):
    server = {"python": python} if python else {}
    return {"engine": {"adapter": adapter, "server": server}}


def _cfg(image, python=None):
    provider = {"kind": "modal", "image": image}
    if python:
        provider["python"] = python
    return {"provider": provider}


def test_vllm_spec_on_pinned_sglang_image_is_refused():
    problems, notes = check.report(_cfg(SGLANG_CUDA, "/opt/sglang/bin/python3"), _spec())
    assert len(problems) == 1 and not notes
    assert "vllm-server" in problems[0] and "sglang-cuda-k31" in problems[0] and "provider.image" in problems[0]


def test_sglang_spec_on_pinned_vllm_image_is_refused():
    problems, _ = check.report(_cfg(VLLM_ROCM), _spec("sglang-server"))
    assert problems and "vllm-rocm-k31" in problems[0]


@pytest.mark.parametrize("ref", [VLLM_CUDA, VLLM_ROCM, "docker:" + VLLM_ROCM])
def test_matching_pinned_images_pass(ref):
    assert check.report(_cfg(ref), _spec()) == ([], [])


def test_pinned_sglang_image_passes_an_sglang_spec():
    assert check.report(_cfg(SGLANG_CUDA, "/opt/sglang/bin/python3"), _spec("sglang-server")) == ([], [])


def test_pinned_image_by_tag():
    problems, _ = check.report(_cfg(pins.SGLANG_SAMPLER_IMAGE_ROCM_TAG), _spec())
    assert problems and "sglang-rocm-k31" in problems[0]
    assert check.report(_cfg(pins.VLLM_SAMPLER_IMAGE_ROCM_TAG), _spec()) == ([], [])


def test_unknown_image_with_sglang_python_is_refused():
    problems, _ = check.report(_cfg(f"registry.example.com/team/sampler@{SITE_DIGEST}", "/opt/sglang/bin/python3"),
                               _spec())
    assert problems and "/opt/sglang/bin/python3" in problems[0]
    problems, _ = check.report(_cfg(f"registry.example.com/team/sampler@{SITE_DIGEST}"),
                               _spec(python="/opt/sglang/bin/python3"))
    assert problems and "engine.server.python" in problems[0]


def test_repository_name_names_the_other_engine():
    problems, _ = check.report(_cfg(f"registry.example.com/team/sglang-sampler@{SITE_DIGEST}"), _spec())
    assert problems and "repository name" in problems[0] and "yeto image adopt" in problems[0]
    assert check.report(_cfg(f"registry.example.com/team/vllm-sampler@{SITE_DIGEST}"), _spec()) == ([], [])


def test_unknown_image_is_a_note_not_a_refusal():
    problems, notes = check.report(_cfg(f"registry.example.com/team/sampler:sglang-dev"), _spec())
    assert not problems and len(notes) == 1
    assert "cannot be verified" in notes[0] and "names sglang" in notes[0]
    problems, notes = check.report(_cfg(f"registry.example.com/team/sampler@{SITE_DIGEST}"), _spec())
    assert not problems and "cannot be verified" in notes[0]


def _adopt(engine, ref, status=site_images.VERIFIED):
    site_images.add({"model": "Qwen/Qwen3-4B", "role": "sampler", "engine": engine, "ref": ref,
                     "cpu_arch": "x86_64", "card_archs": ["sm90"], "status": status,
                     "evidence": {"at": "2026-11-30T00:00:00Z", "node": "n0", "seconds": 1, "result": "pass"}})


def test_site_catalog_engine_decides():
    ref = f"registry.example.com/team/sglang-sampler@{SITE_DIGEST}"
    _adopt("vllm", ref)  # adopted for vllm: the misleading name is not refused
    assert check.report(_cfg(ref), _spec()) == ([], [])
    problems, _ = check.report(_cfg(ref), _spec("sglang-server"))
    assert problems and "site image catalog" in problems[0]


def test_retired_site_record_is_ignored():
    ref = f"registry.example.com/team/sampler@{SITE_DIGEST}"
    _adopt("sglang", ref, status=site_images.RETIRED)
    problems, notes = check.report(_cfg(ref), _spec())
    assert not problems and notes


def test_vllm_ascend_site_image_serves_vllm_server():
    ref = f"registry.example.com/team/ascend-sampler@{SITE_DIGEST}"
    _adopt("vllm-ascend", ref)
    assert check.report(_cfg(ref), _spec()) == ([], [])


def test_non_engine_adapter_and_no_image_are_skipped():
    assert check.report(_cfg(SGLANG_CUDA), _spec("fake")) == ([], [])
    assert check.report({"provider": {"kind": "nc"}}, _spec()) == ([], [])


def test_pool_engine_default_image():
    # engine/platform without an image: the default table's image, which matches its engine
    assert check.report({"engine": "vllm", "platform": "rocm"}, _spec()) == ([], [])
    problems, _ = check.report({"engine": "sglang", "platform": "cuda"}, _spec())
    assert problems  # check_spec_engine refuses this too; the image check agrees


def test_every_pinned_image_is_recognised():
    for image in engine_images.engine_images():
        adapter = "sglang-server" if image.engine == "sglang" else "vllm-server"
        assert check.report(_cfg(image.pull_ref), _spec(adapter)) == ([], []), image.name
