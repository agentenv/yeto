"""Tests for tiered /dev/shm + local NVMe fast-recovery weight caching
(yeto.rl.engine.weight_fast_cache) and its integration with EngineAgent,
engine_agent_entry, and nc/engine_role."""

from __future__ import annotations

import copy
import errno
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_engine_agent import CrashableEngine, FakeReleases, _checks, _record, _release, _spec, _store, _wait_on_disk
from tests.test_nc_pool_run import _cfg
from tests.test_nc_pool_run import _env  # noqa: F401 - autouse NC env fixture
from tests.test_session_host_spec import _section
from tests.test_session_host_spec import _spec as _host_spec
from yeto.launch.nc import engine_role, pool_run
from yeto.rl.engine import engine_agent as ea
from yeto.rl.engine import engine_agent_entry as entry
from yeto.rl.engine import weight_fast_cache as wfc
from yeto.rl.engine.policy_release import PolicyRelease, PolicyReleaseStore
from yeto.rl.engine.resume import CheckpointStore


@pytest.fixture(autouse=True)
def _no_download_spread(monkeypatch):
    monkeypatch.setenv("YETO_RL_RELEASE_SPREAD_S", "0")


class _Tape(list):
    def __call__(self, event, **fields):
        self.append({"event": event, **fields})

    def events(self, name=None):
        return [r for r in self if name is None or r["event"] == name]


def _statvfs_gib(free_gib: float, total_gib: float = 128.0):
    frsize = 4096
    bavail = int(free_gib * wfc.GIB // frsize)
    blocks = int(total_gib * wfc.GIB // frsize)
    return lambda _path: SimpleNamespace(f_bavail=bavail, f_blocks=blocks, f_frsize=frsize)


def _mem_gib(avail_gib: float):
    return lambda: {"MemAvailable": int(avail_gib * 1024), "MemTotal": 512 * 1024}


def _make_release_dir(root: Path, name: str, files: dict[str, bytes], *, symlinks: dict[str, Path] | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    for rel, target in (symlinks or {}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, p)
    return d


# ------------------------------------------------------------------ config validation
def test_parse_fast_cache_config_defaults_and_validation(tmp_path):
    assert wfc.parse_fast_cache_config(None) is None
    disabled = wfc.parse_fast_cache_config({})
    assert disabled is not None and disabled.enabled is False and disabled.mode == wfc.MODE_AUTO

    cfg = wfc.parse_fast_cache_config({
        "enabled": True,
        "shm_dir": str(tmp_path / "shm"),
        "max_shm_gib": 32,
        "min_shm_free_gib": 8,
        "min_host_available_gib": 64,
        "mode": "shm_only_if_fits",
        "verify_sha256": False,
    })
    assert cfg is not None
    assert cfg.enabled is True
    assert cfg.shm_dir == tmp_path / "shm"
    assert cfg.max_shm_gib == 32.0
    assert cfg.min_shm_free_gib == 8.0
    assert cfg.min_host_available_gib == 64.0
    assert cfg.mode == "shm_only_if_fits"
    assert cfg.verify_sha256 is False

    for bad in (
        "not-a-dict",
        {"unknown_key": 1},
        {"enabled": "yes"},
        {"shm_dir": ""},
        {"max_shm_gib": -1},
        {"min_shm_free_gib": True},
        {"min_host_available_gib": -5},
        {"mode": "invalid_mode"},
        {"verify_sha256": "true"},
    ):
        with pytest.raises(ValueError):
            wfc.parse_fast_cache_config(bad)


# ------------------------------------------------------------------ stage / lookup / isolation
def test_stage_and_lookup_hit_with_sibling_manifest_and_namespace_isolation(tmp_path):
    tape = _Tape()
    nvme_dir = _make_release_dir(tmp_path / "nvme", "r5-v5", {
        "model-00001.safetensors": b"expert-weights-payload-1",
        "model.safetensors.index.json": b'{"weight_map": {"w": "model-00001.safetensors"}}',
    })
    rel = PolicyRelease(
        seq=5,
        version=5,
        policy_hash="h5",
        path="r5-v5",
        files={
            "model-00001.safetensors": len(b"expert-weights-payload-1"),
            "model.safetensors.index.json": len(b'{"weight_map": {"w": "model-00001.safetensors"}}'),
        },
    )
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=16.0,
        min_shm_free_gib=8.0,
        min_host_available_gib=32.0,
    )
    cache = wfc.WeightFastCache(
        cfg,
        engine_id="eng-0",
        store_key="store-abc",
        emit=tape,
        statvfs=_statvfs_gib(64.0),
        meminfo=_mem_gib(256.0),
        release_memory=lambda: None,
    )

    staged = cache.stage(rel, nvme_dir)
    assert staged.tier == wfc.TIER_SHM
    assert staged.directory == tmp_path / "shm" / "eng-0" / "store-abc" / "r5-v5"
    # Sibling manifest keeps the release directory identical to the source.
    assert sorted(p.name for p in staged.directory.iterdir()) == [
        "model-00001.safetensors",
        "model.safetensors.index.json",
    ]
    assert cache.manifest_path("r5-v5").is_file()
    assert tape.events(wfc.STAGED_EVENT)[0]["seq"] == 5

    found = cache.lookup(rel, nvme_dir=nvme_dir)
    assert found.tier == wfc.TIER_SHM and found.directory == staged.directory
    assert cache.status()["hits_shm"] == 1

    # Another engine_id / store_key cannot see or collide with eng-0/store-abc.
    other = wfc.WeightFastCache(
        cfg,
        engine_id="eng-1",
        store_key="store-abc",
        statvfs=_statvfs_gib(64.0),
        meminfo=_mem_gib(256.0),
        release_memory=lambda: None,
    )
    assert other.lookup(rel).tier == wfc.TIER_MISS

    # Cleanup of eng-0 does not delete eng-1.
    other.stage(rel, nvme_dir)
    assert other.entry_dir("r5-v5").is_dir()
    freed = cache.cleanup()
    assert freed > 0 and not cache.engine_root.exists()
    assert other.entry_dir("r5-v5").is_dir()


def test_partial_overlay_preserves_readonly_base_symlinks_without_copying_base(tmp_path):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    base_shard = base_dir / "base-shard-00001.safetensors"
    base_shard.write_bytes(b"B" * 4096)

    nvme_dir = _make_release_dir(
        tmp_path / "nvme",
        "r7-v7",
        {
            "hot-expert.safetensors": b"H" * 256,
            "model.safetensors.index.json": b'{"weight_map": {}}',
        },
        symlinks={"base-shard-00001.safetensors": base_shard},
    )
    rel = PolicyRelease(
        seq=7,
        version=7,
        policy_hash="h7",
        path="r7-v7",
        manifest={"partial_experts": {"trainable_sha256": "abc"}},
    )
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=1.0,
        min_shm_free_gib=1.0,
        min_host_available_gib=1.0,
    )
    cache = wfc.WeightFastCache(
        cfg,
        engine_id="e0",
        store_key="k1",
        statvfs=_statvfs_gib(32.0),
        meminfo=_mem_gib(128.0),
        release_memory=lambda: None,
    )

    staged = cache.stage(rel, nvme_dir, base_dir=base_dir)
    assert staged.tier == wfc.TIER_SHM
    link_in_shm = staged.directory / "base-shard-00001.safetensors"
    assert link_in_shm.is_symlink() and Path(os.readlink(link_in_shm)) == base_shard
    # Base shard bytes were not copied and are not counted in shm_used_bytes.
    assert staged.bytes_staged == 256 + len(b'{"weight_map": {}}')
    assert cache.shm_used_bytes() < 4096
    assert cache.lookup(rel, nvme_dir=nvme_dir).tier == wfc.TIER_SHM


# ------------------------------------------------------------------ three hard guardrails
def test_64gib_shm_container_rejects_207gb_k31_release_and_falls_back_to_nvme(tmp_path):
    """Spec scenario: 64 GiB /dev/shm container encountering a 207 GB K3.1 full
    release must reject before writing a single byte, leave no partial files,
    emit a structured fallback event, and return the local NVMe directory."""
    tape = _Tape()
    nvme_dir = _make_release_dir(tmp_path / "nvme", "r2-v2", {"model-00001.safetensors": b"tiny-placeholder"})
    # Declare 207 GB in release.files (real K3.1 MXFP4 full checkpoint size).
    rel = PolicyRelease(
        seq=2,
        version=2,
        policy_hash="k31-full",
        path="r2-v2",
        files={"model-00001.safetensors": 207 * wfc.GIB},
    )
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=48.0,
        min_shm_free_gib=8.0,
        min_host_available_gib=64.0,
    )
    cache = wfc.WeightFastCache(
        cfg,
        engine_id="e0",
        store_key="k31",
        emit=tape,
        statvfs=_statvfs_gib(64.0, total_gib=64.0),
        meminfo=_mem_gib(512.0),
        release_memory=lambda: None,
    )

    result = cache.stage(rel, nvme_dir)
    assert result.tier == wfc.TIER_NVME
    assert result.directory == nvme_dir
    assert result.reason == "exceeds_max_shm_gib"
    assert not (tmp_path / "shm").exists()  # no directory or partial file created
    fallbacks = tape.events(wfc.FALLBACK_EVENT)
    assert len(fallbacks) == 1 and fallbacks[0]["reason"] == "exceeds_max_shm_gib"

    # Also test when max_shm_gib is raised above 207 GB, but /dev/shm free is only 64 GiB.
    cfg_large_quota = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm2",
        max_shm_gib=256.0,
        min_shm_free_gib=8.0,
        min_host_available_gib=64.0,
    )
    cache2 = wfc.WeightFastCache(
        cfg_large_quota,
        engine_id="e0",
        store_key="k31",
        emit=tape,
        statvfs=_statvfs_gib(64.0, total_gib=64.0),
        meminfo=_mem_gib(512.0),
        release_memory=lambda: None,
    )
    result2 = cache2.stage(rel, nvme_dir)
    assert result2.tier == wfc.TIER_NVME and result2.reason == "insufficient_shm_free"
    assert not (tmp_path / "shm2").exists()


def test_host_mem_available_guardrail_and_proactive_eviction(tmp_path):
    """Spec scenario: when host MemAvailable approaches / drops below
    min_host_available_gib, staging falls back to NVMe and proactive eviction
    drops unpinned /dev/shm entries (preserving pinned entries) and calls
    release_host_memory."""
    tape = _Tape()
    nvme1 = _make_release_dir(tmp_path / "nvme", "r1-v1", {"w.safetensors": b"a" * 4096})
    nvme2 = _make_release_dir(tmp_path / "nvme", "r2-v2", {"w.safetensors": b"b" * 4096})
    r1 = PolicyRelease(seq=1, version=1, policy_hash="h1", path="r1-v1", files={"w.safetensors": 4096})
    r2 = PolicyRelease(seq=2, version=2, policy_hash="h2", path="r2-v2", files={"w.safetensors": 4096})

    mem_avail_gib = [128.0]
    trimmed = []
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=48.0,
        min_shm_free_gib=8.0,
        min_host_available_gib=64.0,
    )
    cache = wfc.WeightFastCache(
        cfg,
        engine_id="e0",
        store_key="k1",
        emit=tape,
        statvfs=_statvfs_gib(64.0),
        meminfo=lambda: {"MemAvailable": int(mem_avail_gib[0] * 1024)},
        release_memory=lambda: trimmed.append(1),
    )

    assert cache.stage(r1, nvme1).tier == wfc.TIER_SHM
    assert cache.stage(r2, nvme2, serving=r2.path).tier == wfc.TIER_SHM

    # Host memory drops below 64 GiB while r2 is pinned by an active load.
    mem_avail_gib[0] = 40.0
    with cache.pinned(r2):
        evicted = cache.check_memory_pressure(serving=r2.path)
        assert evicted == ["r1-v1"]
        assert not cache.entry_dir("r1-v1").exists()
        assert cache.entry_dir("r2-v2").is_dir()  # pinned entry untouched
        assert len(trimmed) >= 1

    # Once r2 is unpinned and memory stays critical, even the serving entry is evicted
    # (local NVMe remains intact for fallback).
    evicted2 = cache.check_memory_pressure(serving=r2.path)
    assert evicted2 == ["r2-v2"]
    assert not cache.entry_dir("r2-v2").exists()
    assert cache.lookup(r2, nvme_dir=nvme2).tier == wfc.TIER_NVME

    # Attempting to stage while MemAvailable is below redline falls back immediately.
    r3 = PolicyRelease(seq=3, version=3, policy_hash="h3", path="r3-v3", files={"w.safetensors": 4096})
    nvme3 = _make_release_dir(tmp_path / "nvme", "r3-v3", {"w.safetensors": b"c" * 4096})
    res3 = cache.stage(r3, nvme3)
    assert res3.tier == wfc.TIER_NVME and res3.reason == "insufficient_host_memory"
    assert not cache.entry_dir("r3-v3").exists()


def test_corrupt_shm_entry_is_invalidated_deleted_and_falls_back_to_nvme(tmp_path):
    """Spec scenario: missing shard, size mismatch, or digest corruption in
    /dev/shm removes the corrupt entry, records an invalidation event, and falls
    back cleanly to local NVMe."""
    tape = _Tape()
    nvme_dir = _make_release_dir(tmp_path / "nvme", "r4-v4", {"model.safetensors": b"clean-weights-1234"})
    rel = PolicyRelease(
        seq=4,
        version=4,
        policy_hash="h4",
        path="r4-v4",
        files={"model.safetensors": len(b"clean-weights-1234")},
    )
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=16.0,
        min_shm_free_gib=1.0,
        min_host_available_gib=1.0,
    )
    cache = wfc.WeightFastCache(
        cfg,
        engine_id="e0",
        store_key="k1",
        emit=tape,
        statvfs=_statvfs_gib(32.0),
        meminfo=_mem_gib(128.0),
        release_memory=lambda: None,
    )

    # 1. Corrupt bytes (same size -> caught by parallel digest or sha256).
    staged = cache.stage(rel, nvme_dir)
    assert staged.tier == wfc.TIER_SHM
    (staged.directory / "model.safetensors").write_bytes(b"CORRUPT-weights-12")
    assert len(b"CORRUPT-weights-12") == len(b"clean-weights-1234")
    found = cache.lookup(rel, nvme_dir=nvme_dir)
    assert found.tier == wfc.TIER_NVME and found.directory == nvme_dir
    assert found.invalid_reason in ("sha256_mismatch", "digest_mismatch")
    assert not staged.directory.exists() and not cache.manifest_path("r4-v4").exists()

    # 2. Missing shard file.
    staged2 = cache.stage(rel, nvme_dir)
    assert staged2.tier == wfc.TIER_SHM
    (staged2.directory / "model.safetensors").unlink()
    found2 = cache.lookup(rel, nvme_dir=nvme_dir)
    assert found2.tier == wfc.TIER_NVME and found2.invalid_reason == "missing_file"
    assert not staged2.directory.exists()

    # 3. Missing NVMe too -> returns miss so caller re-fetches from store.
    staged3 = cache.stage(rel, nvme_dir)
    (staged3.directory / "model.safetensors").write_bytes(b"short")
    (nvme_dir / "model.safetensors").unlink()
    found3 = cache.lookup(rel, nvme_dir=nvme_dir)
    assert found3.tier == wfc.TIER_MISS and found3.directory is None
    assert found3.invalid_reason == "size_mismatch"
    assert len(tape.events(wfc.INVALID_EVENT)) == 3


def test_enospc_during_copy_leaves_no_partial_files_and_falls_back(tmp_path, monkeypatch):
    tape = _Tape()
    nvme_dir = _make_release_dir(tmp_path / "nvme", "r9-v9", {"model.safetensors": b"payload"})
    rel = PolicyRelease(seq=9, version=9, policy_hash="h9", path="r9-v9", files={"model.safetensors": 7})
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=16.0,
        min_shm_free_gib=1.0,
        min_host_available_gib=1.0,
    )
    cache = wfc.WeightFastCache(
        cfg,
        engine_id="e0",
        store_key="k1",
        emit=tape,
        statvfs=_statvfs_gib(32.0),
        meminfo=_mem_gib(128.0),
        release_memory=lambda: None,
    )

    def _boom(_src, _dst):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(wfc, "_copy_file_with_sha256", _boom)
    res = cache.stage(rel, nvme_dir)
    assert res.tier == wfc.TIER_NVME and res.reason == "os_error"
    assert not cache.entry_dir("r9-v9").exists()
    assert not list(cache.namespace_dir.glob(f"{wfc.STAGING_PREFIX}*"))


def test_nvme_pinned_mode_never_writes_shm(tmp_path):
    nvme_dir = _make_release_dir(tmp_path / "nvme", "r1-v1", {"model.safetensors": b"abc"})
    rel = PolicyRelease(seq=1, version=1, policy_hash="h1", path="r1-v1", files={"model.safetensors": 3})
    cfg = wfc.FastCacheConfig(enabled=True, shm_dir=tmp_path / "shm", mode=wfc.MODE_NVME_PINNED)
    cache = wfc.WeightFastCache(cfg, engine_id="e0", store_key="k1", release_memory=lambda: None)
    staged = cache.stage(rel, nvme_dir)
    assert staged.tier == wfc.TIER_NVME and staged.reason == "mode_nvme_pinned"
    assert not (tmp_path / "shm").exists()
    found = cache.lookup(rel, nvme_dir=nvme_dir)
    assert found.tier == wfc.TIER_NVME and found.directory == nvme_dir


def test_prune_except_drops_old_entries_and_overlays_but_keeps_serving_and_pinned(tmp_path):
    nvme1 = _make_release_dir(tmp_path / "nvme", "r1-v1", {"model.safetensors": b"111"})
    nvme2 = _make_release_dir(tmp_path / "nvme", "r2-v2", {"model.safetensors": b"222"})
    nvme3 = _make_release_dir(tmp_path / "nvme", "r3-v3", {"model.safetensors": b"333"})
    r1 = PolicyRelease(seq=1, version=1, policy_hash="h1", path="r1-v1", files={"model.safetensors": 3})
    r2 = PolicyRelease(seq=2, version=2, policy_hash="h2", path="r2-v2", files={"model.safetensors": 3})
    r3 = PolicyRelease(seq=3, version=3, policy_hash="h3", path="r3-v3", files={"model.safetensors": 3})
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=16.0,
        min_shm_free_gib=1.0,
        min_host_available_gib=1.0,
    )
    cache = wfc.WeightFastCache(
        cfg,
        engine_id="e0",
        store_key="k1",
        statvfs=_statvfs_gib(32.0),
        meminfo=_mem_gib(128.0),
        release_memory=lambda: None,
    )
    for r, d in ((r1, nvme1), (r2, nvme2), (r3, nvme3)):
        assert cache.stage(r, d).tier == wfc.TIER_SHM
    (cache.namespace_dir / "r1-v1.overlay").mkdir()
    with cache.pinned(r2):
        removed = cache.prune_except(keep_paths=("r3-v3",))
        assert removed == ["r1-v1"]
        assert not cache.entry_dir("r1-v1").exists()
        assert not (cache.namespace_dir / "r1-v1.overlay").exists()
        assert cache.entry_dir("r2-v2").is_dir()
        assert cache.entry_dir("r3-v3").is_dir()


# ------------------------------------------------------------------ EngineAgent fault injection
def test_engine_agent_exit_137_fast_recovery_from_shm_skips_store_download(tmp_path):
    """Fault injection: vLLM crashes with SIGKILL (exit 137) while serving r5;
    EngineAgent.heal_once validates /dev/shm cache, restarts vLLM directly from
    /dev/shm without calling store.resolve(), reports checked=True, emits
    fast_cache_hit='shm' with heal_s, and cleans up /dev/shm on stop()."""
    tape = _Tape()
    releases = FakeReleases(tmp_path / "nvme_cache")
    r5 = _release(5)
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=16.0,
        min_shm_free_gib=1.0,
        min_host_available_gib=1.0,
    )
    fast_cache = wfc.WeightFastCache(
        cfg,
        engine_id="e0",
        store_key="store1",
        emit=tape,
        statvfs=_statvfs_gib(32.0),
        meminfo=_mem_gib(128.0),
        release_memory=lambda: None,
    )
    engine = CrashableEngine()
    agent = ea.EngineAgent(
        engine,
        releases,
        engine_id="e0",
        incarnation="inc-shm",
        emit=tape,
        checks=_checks(),
        fast_cache=fast_cache,
    )
    agent.boot()
    agent.prefetch(_record(r5))
    ready = _wait_on_disk(agent, 5)
    assert ready["on_disk"]
    assert releases.resolved == [(5, False)]
    shm_r5 = fast_cache.entry_dir(r5.path)
    assert shm_r5.is_dir()

    # Load r5: served from /dev/shm.
    loaded = agent.load(_record(r5))
    assert loaded["state"]["served"]["seq"] == 5 and loaded["state"]["checked"]
    assert engine.loads[-1] == (str(shm_r5), 5)
    assert tape.events(ea.LOADED_EVENT)[-1]["fast_cache_hit"] == "shm"

    # Inject SIGKILL (exit 137) on vLLM while host & engine_agent survive.
    engine.crash()
    engine.last_exit = {"returncode": -9, "exit_code": 137, "signal": "SIGKILL"}
    assert agent.heal_once() == "restarted"

    # Must have restarted from /dev/shm without re-downloading from the store.
    assert releases.resolved == [(5, False)]
    assert engine.loads[-1] == (str(shm_r5), 5)
    state = agent.state()
    assert state["checked"] is True and state["served"]["seq"] == 5 and state["restarts"] == 1
    assert state["fast_cache"]["hits_shm"] >= 2
    restarted = tape.events(ea.RESTARTED_EVENT)[-1]
    assert restarted["fast_cache_hit"] == "shm"
    assert isinstance(restarted["heal_s"], float) and restarted["heal_s"] >= 0.0

    # Graceful stop cleans up /dev/shm/<engine_id>.
    agent.stop()
    assert not fast_cache.engine_root.exists()
    assert tape.events(wfc.CLEANUP_EVENT)


def test_engine_agent_heal_falls_back_from_corrupt_shm_to_nvme_then_store(tmp_path):
    """When /dev/shm is corrupted before exit 137, heal_once invalidates it and
    recovers from local NVMe (fast_cache_hit='nvme'); when both /dev/shm and
    NVMe are lost, heal_once re-fetches from the store (fast_cache_hit='store')."""
    tape = _Tape()
    releases = FakeReleases(tmp_path / "nvme_cache")
    r2 = _release(2)
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=16.0,
        min_shm_free_gib=1.0,
        min_host_available_gib=1.0,
    )
    fast_cache = wfc.WeightFastCache(
        cfg,
        engine_id="e0",
        store_key="store1",
        emit=tape,
        statvfs=_statvfs_gib(32.0),
        meminfo=_mem_gib(128.0),
        release_memory=lambda: None,
    )
    engine = CrashableEngine()
    agent = ea.EngineAgent(
        engine,
        releases,
        engine_id="e0",
        incarnation="inc-fb",
        emit=tape,
        checks=_checks(),
        fast_cache=fast_cache,
    )
    agent.boot()
    agent.prefetch(_record(r2))
    _wait_on_disk(agent, 2)
    agent.load(_record(r2))
    assert releases.resolved == [(2, False)]

    # 1. Corrupt /dev/shm copy and crash engine -> must fall back to local NVMe without store download.
    (fast_cache.entry_dir(r2.path) / "model.safetensors").write_bytes(b"corrupted-bytes")
    engine.crash()
    assert agent.heal_once() == "restarted"
    assert releases.resolved == [(2, False)]  # still no second download
    nvme_r2 = tmp_path / "nvme_cache" / r2.path
    assert engine.loads[-1] == (str(nvme_r2), 2)
    assert not fast_cache.entry_dir(r2.path).exists()
    assert tape.events(wfc.INVALID_EVENT)
    assert tape.events(ea.RESTARTED_EVENT)[-1]["fast_cache_hit"] == "nvme"

    # 2. Remove NVMe copy too and crash engine -> must re-fetch from store and recover.
    (nvme_r2 / "model.safetensors").unlink()
    nvme_r2.rmdir()
    engine.crash()
    assert agent.heal_once() == "restarted"
    assert releases.resolved == [(2, False), (2, True)]
    assert agent.state()["checked"] is True
    assert tape.events(ea.RESTARTED_EVENT)[-1]["fast_cache_hit"] == "store"
    agent.stop()


def test_engine_agent_mark_served_prunes_old_shm_entries(tmp_path):
    releases, (r1, r2) = _store(tmp_path, versions=(1, 2))
    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=16.0,
        min_shm_free_gib=1.0,
        min_host_available_gib=1.0,
    )
    fast_cache = wfc.WeightFastCache(
        cfg,
        engine_id="e0",
        store_key="s1",
        statvfs=_statvfs_gib(32.0),
        meminfo=_mem_gib(128.0),
        release_memory=lambda: None,
    )
    agent = ea.EngineAgent(
        CrashableEngine(),
        releases,
        engine_id="e0",
        incarnation="inc-prune",
        emit=_Tape(),
        checks=_checks(),
        fast_cache=fast_cache,
    )
    agent.boot()
    for rel in (r1, r2):
        agent.prefetch(_record(rel))
        _wait_on_disk(agent, int(rel.seq))
    assert fast_cache.entry_dir(r1.path).is_dir() and fast_cache.entry_dir(r2.path).is_dir()
    agent.load(_record(r2))
    agent.mark_served(2)
    assert not fast_cache.entry_dir(r1.path).exists()
    assert fast_cache.entry_dir(r2.path).is_dir()
    agent.stop()


def test_engine_agent_default_disabled_fast_cache_has_zero_behavior_change(tmp_path):
    releases, (r1,) = _store(tmp_path, versions=(1,))
    tape = _Tape()
    agent = ea.EngineAgent(
        CrashableEngine(),
        releases,
        engine_id="e0",
        incarnation="inc-off",
        emit=tape,
        checks=_checks(),
    )
    agent.boot()
    agent.prefetch(_record(r1))
    _wait_on_disk(agent, 1)
    agent.load(_record(r1))
    assert agent.fast_cache is None
    assert "fast_cache" not in agent.state()
    assert "fast_cache_hit" not in tape.events(ea.LOADED_EVENT)[-1]
    agent.engine.crash()
    assert agent.heal_once() == "restarted"
    assert "fast_cache_hit" not in tape.events(ea.RESTARTED_EVENT)[-1]
    assert "heal_s" not in tape.events(ea.RESTARTED_EVENT)[-1]


# ------------------------------------------------------------------ entry & engine_role wiring
def test_engine_agent_entry_parses_fast_cache_and_cleans_up_on_stop(tmp_path):
    shm_dir = tmp_path / "shm"
    spec = _spec(tmp_path)
    spec["engine_agent"]["fast_cache"] = {
        "enabled": True,
        "shm_dir": str(shm_dir),
        "max_shm_gib": 16.0,
        "min_shm_free_gib": 0.0,
        "min_host_available_gib": 0.0,
    }
    settings = entry.agent_settings(spec)
    assert settings.fast_cache is not None and settings.fast_cache.enabled is True

    # Invalid fast_cache rejected as AgentSpecError.
    bad = copy.deepcopy(spec)
    bad["engine_agent"]["fast_cache"]["mode"] = "bogus"
    with pytest.raises(entry.AgentSpecError, match="mode"):
        entry.agent_settings(bad)

    # Full run() lifecycle creates agent with fast_cache and cleans up shm on stop.
    stop = threading.Event()
    bound: dict = {}
    codes: list[int] = []
    thread = threading.Thread(
        target=lambda: codes.append(
            entry.run(
                spec,
                environ={},
                incarnation="inc-entry",
                stop=stop,
                resource_sampler=lambda _emit: None,
                on_server=lambda _srv, ag: bound.update(agent=ag),
            )
        ),
        daemon=True,
    )
    thread.start()
    deadline = time.monotonic() + 10.0
    while (not bound or not bound["agent"].state()["checked"]) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert bound["agent"].fast_cache is not None
    # Plant a file inside the agent's shm namespace to confirm shutdown removes it.
    marker = bound["agent"].fast_cache.namespace_dir / "marker"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("x")
    stop.set()
    thread.join(10.0)
    assert codes == [0]
    assert not bound["agent"].fast_cache.engine_root.exists()


def test_engine_role_passes_fast_cache_and_keeps_default_dry_run_identical(tmp_path, capsys):
    key, secret = tmp_path / "tunnel.key", tmp_path / "agent.secret"
    key.write_text("fake-tunnel-key-material\n")
    secret.write_text("the-agent-secret-value\n")
    key.chmod(0o600)
    secret.chmod(0o600)

    engines = {"pool": {"vllm_ports": "31000-31003", "agent_ports": "32000-32003"}, "agent_secret": {"env": "AGENT_KEY"}}
    spec_doc = _host_spec(_section(engines=engines), sampler_id="host-a")

    base_cfg, base_path = _cfg(
        tmp_path,
        spec_doc=spec_doc,
        role="engine",
        engine_tunnel={"key": {"path": str(key)}, "user": "yeto-tunnel"},
        engine_agent={"secret": {"path": str(secret)}, "settings": {"watchdog_interval_s": 0}},
        target=1,
        accounts=[1, 4],
    )
    assert pool_run.dry_run(base_cfg, base_path) == 0
    base_out = capsys.readouterr().out
    assert "fast-cache" not in base_out

    # Enabling fast_cache surfaces in agent_spec and dry_run_report.
    fc_cfg = copy.deepcopy(base_cfg)
    fc_cfg["engine_agent"]["fast_cache"] = {
        "enabled": True,
        "shm_dir": "/dev/shm/yeto-weights",
        "max_shm_gib": 32.0,
        "min_shm_free_gib": 8.0,
        "min_host_available_gib": 64.0,
    }
    agent_cfg = engine_role.agent_config(fc_cfg)
    assert agent_cfg.fast_cache is not None and agent_cfg.fast_cache["enabled"] is True
    host = engine_role.session_host_of(spec_doc)
    shard = engine_role.engine_shard(spec_doc, host, "nc-0", agent_cfg, 0)
    rendered = engine_role.agent_spec(spec_doc, shard, agent_cfg)
    assert rendered["engine_agent"]["fast_cache"]["max_shm_gib"] == 32.0

    fc_path = tmp_path / "pool-fc.json"
    fc_path.write_text(json.dumps(fc_cfg))
    assert pool_run.dry_run(fc_cfg, str(fc_path)) == 0
    fc_out = capsys.readouterr().out
    assert "engine fast-cache:" in fc_out and "max_shm_gib=32" in fc_out

    # Setting fast_cache in both engine_agent.fast_cache and engine_agent.settings.fast_cache is refused.
    dup = copy.deepcopy(fc_cfg)
    dup["engine_agent"]["settings"]["fast_cache"] = {"enabled": True}
    with pytest.raises(engine_role.EngineRoleError, match="not both"):
        engine_role.agent_config(dup)

    # Invalid fast_cache field is refused statically.
    bad = copy.deepcopy(base_cfg)
    bad["engine_agent"]["fast_cache"] = {"enabled": True, "max_shm_gib": -10}
    with pytest.raises(engine_role.EngineRoleError, match="max_shm_gib"):
        engine_role.agent_config(bad)
