"""Unit tests for parallel BLAKE3 / multi-threaded SHA-256 weight verification,
WeightFastCache parallel verification + legacy SHA-256 manifest compatibility,
and weight_stream parallel chunk verification telemetry.

Self-contained (no cross-test imports) so it runs cleanly under any pytest
invocation with ``PYTHONPATH=.``.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from yeto.rl.engine import parallel_hash as ph
from yeto.rl.engine import weight_fast_cache as wfc
from yeto.rl.engine import weight_stream as ws
from yeto.rl.engine.policy_release import PolicyRelease, SCHEMA, check_release_files


class _Tape(list):
    def __call__(self, event: str, **fields):
        self.append({"event": event, **fields})

    def events(self, name: str | None = None):
        return [rec for rec in self if name is None or rec["event"] == name]


def _statvfs_gib(free_gib: float, total_gib: float = 128.0):
    frsize = 4096
    bavail = int(free_gib * wfc.GIB // frsize)
    blocks = int(total_gib * wfc.GIB // frsize)
    return lambda _path: SimpleNamespace(f_bavail=bavail, f_blocks=blocks, f_frsize=frsize)


def _mem_gib(avail_gib: float):
    return lambda: {"MemAvailable": int(avail_gib * 1024), "MemTotal": 512 * 1024}


def _make_fake_blake3_module(*, track_calls: list[dict] | None = None) -> ModuleType:
    """Minimal stand-in mimicking the ``blake3`` Python package API."""
    mod = ModuleType("blake3")

    class _FakeBlake3:
        def __init__(self, data: bytes | bytearray | memoryview | None = None, *, max_threads: int = 1):
            self._h = hashlib.sha256(b"fake-blake3-domain:")
            self.max_threads = max_threads
            if track_calls is not None:
                track_calls.append({"max_threads": max_threads, "mmap": False})
            if data is not None:
                self._h.update(data)

        def update(self, data: bytes | bytearray | memoryview) -> None:
            self._h.update(data)

        def update_mmap(self, path: str) -> None:
            if track_calls is not None and track_calls:
                track_calls[-1]["mmap"] = True
            with open(path, "rb") as fh:
                self._h.update(fh.read())

        def hexdigest(self) -> str:
            return self._h.hexdigest()

    mod.blake3 = _FakeBlake3  # type: ignore[attr-defined]
    return mod


# ------------------------------------------------------------------ Task 1.1: parallel_hash.py


def test_default_hash_workers_and_algo_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ph.default_hash_workers(cpu_count=1) == 2
    assert ph.default_hash_workers(cpu_count=4) == 2
    assert ph.default_hash_workers(cpu_count=8) == 2
    assert ph.default_hash_workers(cpu_count=16) == 4
    assert ph.default_hash_workers(cpu_count=32) == 8
    assert ph.default_hash_workers(cpu_count=128) == 8

    for bad in (0, -4, True, "4"):
        with pytest.raises(ValueError):
            ph.default_hash_workers(cpu_count=bad)  # type: ignore[arg-type]

    # When blake3 is absent, auto / blake3(allow_fallback=True) resolves to sha256_parallel.
    monkeypatch.setattr(ph, "_load_blake3_module", lambda: None)
    assert ph.blake3_available() is False
    assert ph.default_hash_algo() == ph.ALGO_SHA256_PARALLEL
    assert ph.resolve_hash_algo("auto") == ph.ALGO_SHA256_PARALLEL
    assert ph.resolve_hash_algo("blake3", allow_fallback=True) == ph.ALGO_SHA256_PARALLEL
    assert ph.resolve_hash_algo("sha256") == ph.ALGO_SHA256
    with pytest.raises(ValueError, match="not installed"):
        ph.resolve_hash_algo("blake3", allow_fallback=False)
    with pytest.raises(ValueError, match="unsupported hash algorithm"):
        ph.resolve_hash_algo("md5")

    # When blake3 is installed, auto resolves to blake3.
    fake_mod = _make_fake_blake3_module()
    monkeypatch.setattr(ph, "_load_blake3_module", lambda: fake_mod)
    assert ph.blake3_available() is True
    assert ph.default_hash_algo() == ph.ALGO_BLAKE3
    assert ph.resolve_hash_algo("auto") == ph.ALGO_BLAKE3
    assert ph.resolve_hash_algo("blake3", allow_fallback=False) == ph.ALGO_BLAKE3


def test_buffer_file_and_copy_parity_across_all_algorithms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict] = []
    fake_b3 = _make_fake_blake3_module(track_calls=calls)
    monkeypatch.setitem(sys.modules, "blake3", fake_b3)

    chunk_bytes = 4096
    for label, payload in (
        ("empty", b""),
        ("small", b"tiny-weight-header"),
        ("aligned", bytes((i * 37 + 11) % 256 for i in range(chunk_bytes * 5))),
        ("unaligned", bytes((i * 19 + 3) % 256 for i in range(chunk_bytes * 4 + 777))),
    ):
        src = tmp_path / f"{label}.src"
        src.write_bytes(payload)

        for algo in (ph.ALGO_SHA256_PARALLEL, ph.ALGO_SHA256, ph.ALGO_BLAKE3):
            buf_res = ph.hash_buffer(payload, algo=algo, chunk_bytes=chunk_bytes, workers=4)
            file_res = ph.hash_file(src, algo=algo, chunk_bytes=chunk_bytes, workers=4)
            dst = tmp_path / f"{label}.{algo}.dst"
            copied_size, copy_res = ph.copy_and_hash_file(src, dst, algo=algo, chunk_bytes=chunk_bytes, workers=4)

            assert copied_size == len(payload)
            assert dst.read_bytes() == payload
            assert buf_res.algo == file_res.algo == copy_res.algo == algo
            assert buf_res.digest == file_res.digest == copy_res.digest
            assert len(buf_res.digest) == 64

            ok_buf, _ = ph.verify_buffer(payload, buf_res.digest, algo=algo, chunk_bytes=chunk_bytes, workers=4)
            ok_file, _ = ph.verify_file(dst, file_res.digest, algo=algo, chunk_bytes=chunk_bytes, workers=4)
            assert ok_buf is True and ok_file is True

            if algo == ph.ALGO_SHA256:
                assert buf_res.digest == hashlib.sha256(payload).hexdigest()

    # Verify os.pread fallback matches mmap path byte-for-byte when mmap fails.
    pread_src = tmp_path / "pread.bin"
    pread_data = os.urandom(chunk_bytes * 6 + 333)
    pread_src.write_bytes(pread_data)
    expected = ph.hash_buffer(pread_data, algo=ph.ALGO_SHA256_PARALLEL, chunk_bytes=chunk_bytes, workers=4).digest

    def _no_mmap(*_args, **_kwargs):
        raise OSError("simulated non-mmapable fd")

    monkeypatch.setattr(mmap, "mmap", _no_mmap)
    pread_res = ph.hash_file(pread_src, algo=ph.ALGO_SHA256_PARALLEL, chunk_bytes=chunk_bytes, workers=4)
    assert pread_res.digest == expected
    assert any(c["mmap"] for c in calls)


def test_byte_level_corruption_detection_across_all_algorithms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_b3 = _make_fake_blake3_module()
    monkeypatch.setitem(sys.modules, "blake3", fake_b3)

    chunk_bytes = 4096
    raw = bytearray(os.urandom(chunk_bytes * 5 + 512))
    fpath = tmp_path / "weights.safetensors"
    fpath.write_bytes(raw)

    # Flip single bits at start, chunk boundary, middle, and final byte.
    flip_positions = (0, chunk_bytes - 1, chunk_bytes, len(raw) // 2, len(raw) - 1)
    for algo in (ph.ALGO_SHA256_PARALLEL, ph.ALGO_SHA256, ph.ALGO_BLAKE3):
        clean_digest = ph.hash_buffer(raw, algo=algo, chunk_bytes=chunk_bytes, workers=4).digest
        assert ph.verify_file(fpath, clean_digest, algo=algo, chunk_bytes=chunk_bytes, workers=4)[0] is True

        for pos in flip_positions:
            corrupted = bytearray(raw)
            corrupted[pos] ^= 0x01
            ok_buf, _ = ph.verify_buffer(corrupted, clean_digest, algo=algo, chunk_bytes=chunk_bytes, workers=4)
            assert ok_buf is False, f"{algo} missed 1-bit flip at offset {pos}"

            bad_file = tmp_path / f"bad-{algo}-{pos}.safetensors"
            bad_file.write_bytes(corrupted)
            ok_file, _ = ph.verify_file(bad_file, clean_digest, algo=algo, chunk_bytes=chunk_bytes, workers=4)
            assert ok_file is False, f"{algo} file verify missed 1-bit flip at offset {pos}"

    # Truncation / length change also rejected.
    clean_p = ph.hash_buffer(raw, algo=ph.ALGO_SHA256_PARALLEL, chunk_bytes=chunk_bytes).digest
    assert ph.verify_buffer(raw[:-1], clean_p, algo=ph.ALGO_SHA256_PARALLEL, chunk_bytes=chunk_bytes)[0] is False


def test_parallel_hash_measurable_speedup_over_single_threaded_sha256() -> None:
    """Task 1.1: confirm measurable parallel speedup over single-threaded SHA-256
    on a synthetic multi-100 MiB buffer (>= 3x on >= 8-core hosts)."""
    buf_bytes = 192 * 1024 * 1024  # 192 MiB (24 x 8 MiB chunks)
    # Construct deterministic non-zero buffer quickly via pattern repetition.
    pattern = os.urandom(1024 * 1024)
    buf = bytearray(pattern) * 192
    assert len(buf) == buf_bytes

    workers = ph.default_hash_workers()
    with ph.ParallelHasher(algo=ph.ALGO_SHA256_PARALLEL, chunk_bytes=ph.DEFAULT_CHUNK_BYTES, workers=workers) as hasher:
        # Warm caches & thread pool once so page faults do not skew timing.
        warm_par = hasher.hash_buffer(buf)
        warm_single = ph.hash_buffer(buf, algo=ph.ALGO_SHA256)
        assert len(warm_par.digest) == 64 and len(warm_single.digest) == 64

        single_times = [ph.hash_buffer(buf, algo=ph.ALGO_SHA256).elapsed_s for _ in range(3)]
        par_times = [hasher.hash_buffer(buf).elapsed_s for _ in range(3)]

    single_med = sorted(single_times)[1]
    par_med = sorted(par_times)[1]
    speedup = single_med / par_med
    min_expected = 3.0 if workers >= 4 else 1.5
    assert speedup >= min_expected, (
        f"expected >= {min_expected}x parallel speedup with {workers} workers, "
        f"got {speedup:.2f}x (single={single_med:.4f}s, parallel={par_med:.4f}s)"
    )


# ------------------------------------------------------------------ Task 1.2: WeightFastCache & weight_stream


def test_fast_cache_parallel_verify_events_and_telemetry(tmp_path: Path) -> None:
    tape = _Tape()
    nvme_dir = tmp_path / "nvme" / "r5-v5"
    nvme_dir.mkdir(parents=True)
    payload = os.urandom(256 * 1024)
    (nvme_dir / "model-00001.safetensors").write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    rel = PolicyRelease(
        seq=5,
        version=5,
        policy_hash="h5",
        path="r5-v5",
        files={"model-00001.safetensors": len(payload)},
        file_sha256={"model-00001.safetensors": sha},
    )

    cfg = wfc.FastCacheConfig(
        enabled=True,
        shm_dir=tmp_path / "shm",
        max_shm_gib=16.0,
        min_shm_free_gib=1.0,
        min_host_available_gib=1.0,
        hash_chunk_bytes=64 * 1024,
    )
    cache = wfc.WeightFastCache(
        cfg,
        engine_id="eng-0",
        store_key="store-1",
        emit=tape,
        statvfs=_statvfs_gib(64.0),
        meminfo=_mem_gib(256.0),
        release_memory=lambda: None,
    )
    assert cache.digest_algo == ph.default_hash_algo()

    staged = cache.stage(rel, nvme_dir)
    assert staged.tier == wfc.TIER_SHM
    assert staged.digest_algo == cache.digest_algo
    assert staged.stage_gib_s > 0.0

    # Manifest records digest_algo & chunk_bytes under schema yeto.rl.weight-fast-cache/v1.
    manifest = json.loads(cache.manifest_path("r5-v5").read_text(encoding="utf-8"))
    assert manifest["schema"] == wfc.MANIFEST_SCHEMA
    assert manifest["digest_algo"] == cache.digest_algo
    assert manifest["chunk_bytes"] == 64 * 1024
    assert "digest" in manifest["files"]["model-00001.safetensors"]

    staged_events = tape.events(wfc.STAGED_EVENT)
    assert len(staged_events) == 1
    assert staged_events[0]["digest_algo"] == cache.digest_algo
    assert staged_events[0]["stage_gib_s"] > 0.0

    # Lookup verifies in parallel and emits VERIFIED_EVENT with digest_algo, verify_gib_s, recovery_s.
    found = cache.lookup(rel, nvme_dir=nvme_dir)
    assert found.tier == wfc.TIER_SHM
    assert found.digest_algo == cache.digest_algo
    assert found.legacy_manifest is False
    assert found.verified_bytes == len(payload)
    assert found.verify_gib_s > 0.0
    assert found.recovery_s >= 0.0

    ver_events = tape.events(wfc.VERIFIED_EVENT)
    assert len(ver_events) == 1
    assert ver_events[0]["fast_cache_hit"] == "shm"
    assert ver_events[0]["digest_algo"] == cache.digest_algo
    assert ver_events[0]["verify_gib_s"] > 0.0
    assert ver_events[0]["recovery_s"] >= 0.0

    st = cache.status()
    assert st["digest_algo"] == cache.digest_algo
    assert st["last_verify_algo"] == cache.digest_algo
    assert st["last_verify_gib_s"] > 0.0

    # Flip one byte (same size) -> invalidated with digest_mismatch + digest_algo in INVALID_EVENT.
    corrupt_target = staged.directory / "model-00001.safetensors"
    mutated = bytearray(payload)
    mutated[12345] ^= 0x80
    corrupt_target.write_bytes(mutated)
    found_bad = cache.lookup(rel, nvme_dir=nvme_dir)
    assert found_bad.tier == wfc.TIER_NVME
    assert found_bad.invalid_reason == "digest_mismatch"
    assert not staged.directory.exists()
    inv_events = tape.events(wfc.INVALID_EVENT)
    assert len(inv_events) == 1
    assert inv_events[0]["digest_algo"] == cache.digest_algo
    assert inv_events[0]["reason"] == "digest_mismatch"


def test_fast_cache_legacy_v1_sha256_manifest_backward_compatibility(tmp_path: Path) -> None:
    """Spec scenario: legacy yeto.rl.weight-fast-cache/v1 manifest lacking
    digest_algo and carrying only files[rel]['sha256'] verifies cleanly without
    false corruption, and catches corruption with legacy 'sha256_mismatch'."""
    tape = _Tape()
    payload = b"legacy-cached-shard-content" * 2048
    sha = hashlib.sha256(payload).hexdigest()
    nvme_dir = tmp_path / "nvme" / "r3-v3"
    nvme_dir.mkdir(parents=True)
    (nvme_dir / "model-00001.safetensors").write_bytes(payload)

    rel = PolicyRelease(
        seq=3,
        version=3,
        policy_hash="legacy-h3",
        path="r3-v3",
        files={"model-00001.safetensors": len(payload)},
        file_sha256={"model-00001.safetensors": sha},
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
        engine_id="eng-legacy",
        store_key="store-legacy",
        emit=tape,
        statvfs=_statvfs_gib(64.0),
        meminfo=_mem_gib(256.0),
        release_memory=lambda: None,
    )

    # Plant an exact legacy v1 manifest on disk (no digest_algo, no chunk_bytes).
    shm_entry = cache.entry_dir(rel.path)
    shm_entry.mkdir(parents=True, exist_ok=True)
    (shm_entry / "model-00001.safetensors").write_bytes(payload)
    legacy_manifest = {
        "schema": wfc.MANIFEST_SCHEMA,
        "engine_id": "eng-legacy",
        "store_key": "store-legacy",
        "seq": 3,
        "version": 3,
        "path": "r3-v3",
        "policy_hash": "legacy-h3",
        "partial": False,
        "total_bytes": len(payload),
        "staged_at": 1700000000.0,
        "files": {"model-00001.safetensors": {"size": len(payload), "sha256": sha}},
        "symlinks": {},
    }
    cache.manifest_path(rel.path).write_text(json.dumps(legacy_manifest), encoding="utf-8")

    # 1. Valid legacy manifest hits /dev/shm via legacy sha256 path.
    hit = cache.lookup(rel, nvme_dir=nvme_dir)
    assert hit.tier == wfc.TIER_SHM
    assert hit.directory == shm_entry
    assert hit.digest_algo == ph.ALGO_SHA256
    assert hit.legacy_manifest is True
    assert hit.verify_gib_s > 0.0
    ver = tape.events(wfc.VERIFIED_EVENT)[-1]
    assert ver["digest_algo"] == ph.ALGO_SHA256
    assert ver["legacy_manifest"] is True

    # 2. Tampering legacy /dev/shm file invalidates with 'sha256_mismatch' and falls back to NVMe.
    mutated = bytearray(payload)
    mutated[0] ^= 0xFF
    (shm_entry / "model-00001.safetensors").write_bytes(mutated)
    fallback = cache.lookup(rel, nvme_dir=nvme_dir)
    assert fallback.tier == wfc.TIER_NVME
    assert fallback.invalid_reason == "sha256_mismatch"
    assert not shm_entry.exists()


def test_fast_cache_parse_config_hash_fields_and_explicit_blake3_mode(tmp_path: Path) -> None:
    cfg = wfc.parse_fast_cache_config(
        {
            "enabled": True,
            "shm_dir": str(tmp_path / "shm"),
            "hash_algo": "sha256_parallel",
            "hash_chunk_bytes": 65536,
            "hash_workers": 2,
        }
    )
    assert cfg is not None
    assert cfg.hash_algo == "sha256_parallel"
    assert cfg.hash_chunk_bytes == 65536
    assert cfg.hash_workers == 2

    for bad in (
        {"hash_algo": "md5"},
        {"hash_chunk_bytes": 16},
        {"hash_chunk_bytes": True},
        {"hash_workers": 0},
        {"hash_workers": True},
    ):
        with pytest.raises(ValueError):
            wfc.parse_fast_cache_config(bad)

    # Injected blake3_hasher stages & verifies with digest_algo='blake3'.
    nvme_dir = tmp_path / "nvme" / "r8-v8"
    nvme_dir.mkdir(parents=True)
    data = b"blake3-shard" * 500
    (nvme_dir / "w.safetensors").write_bytes(data)
    rel = PolicyRelease(seq=8, version=8, policy_hash="h8", path="r8-v8", files={"w.safetensors": len(data)})
    b3_fn = lambda mv: hashlib.sha256(b"b3-test:" + bytes(mv)).hexdigest()

    b3_cache = wfc.WeightFastCache(
        wfc.FastCacheConfig(
            enabled=True,
            shm_dir=tmp_path / "shm-b3",
            min_shm_free_gib=1.0,
            min_host_available_gib=1.0,
            hash_algo="blake3",
        ),
        engine_id="e-b3",
        store_key="s-b3",
        statvfs=_statvfs_gib(32.0),
        meminfo=_mem_gib(128.0),
        release_memory=lambda: None,
        blake3_hasher=b3_fn,
    )
    res = b3_cache.stage(rel, nvme_dir)
    assert res.tier == wfc.TIER_SHM and res.digest_algo == "blake3"
    hit = b3_cache.lookup(rel, nvme_dir=nvme_dir)
    assert hit.tier == wfc.TIER_SHM and hit.digest_algo == "blake3"


def test_weight_stream_defaults_to_parallel_chunk_verification_and_nack_recovery(tmp_path: Path) -> None:
    """Task 1.2: DirectStreamSender defaults to parallel chunk verification
    (blake3 if installed else sha256_parallel), detects bit flips, and records
    digest_algo + verify_gib_s on DirectReleaseSession."""
    run_id = "run-ws-parallel"
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="p-par")
    src = tmp_path / "src"
    src.mkdir()
    cache = tmp_path / "cache"
    payload = os.urandom(64 * 1024)
    p = src / "model-00001.safetensors"
    p.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    specs = [ws.SendFileSpec(file_name="model-00001.safetensors", local_path=p, wire_sha256=sha, target_sha256=sha)]
    record = {
        "schema": SCHEMA,
        "seq": rk.seq,
        "version": rk.version,
        "policy_hash": rk.policy_hash,
        "path": rk.path,
        "weights": "full",
        "files": {"model-00001.safetensors": len(payload)},
        "file_sha256": {"model-00001.safetensors": sha},
    }

    # Negotiation falls back cleanly: blake3 -> sha256_parallel -> sha256.
    assert ws.negotiate_hash_alg(ws.HASH_BLAKE3, supported=(ws.HASH_SHA256, ws.HASH_SHA256_PARALLEL)) == (
        ws.HASH_SHA256_PARALLEL
    )
    assert ws.negotiate_hash_alg(ws.HASH_BLAKE3, supported=(ws.HASH_SHA256,)) == ws.HASH_SHA256

    faults = ws.FaultInjector(corrupt_chunks={("model-00001.safetensors", 3): 1})
    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = ws.service_route(run_id, "seed-0")
    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity("pool-a", "seed-0", run_id, "seed"),
            peer_endpoints=endpoints,
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity("train-a", "trainer-0", run_id, "trainer"),
            peer_endpoints=endpoints,
            faults=faults,
        )
        server = ws.DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        server.start()
        try:
            sender = ws.DirectStreamSender(cli_t, sender_node_id="trainer-0", chunk_bytes=8192, ack_window=4)
            assert sender.hash_alg == ws.default_stream_hash_alg()
            stats = sender.push_release(
                peer_id="seed-0",
                service=svc,
                run_id=run_id,
                release_key=rk,
                files=specs,
                manifest_record=record,
            )
            assert stats.accepted_hash_alg == ws.default_stream_hash_alg()
            assert stats.chunks_retransmitted == 1
            sess = server.get_session(rk)
            assert sess is not None and sess.state == ws.SessionState.READY
            vm = sess.verify_metrics()
            assert vm["digest_algo"] == ws.default_stream_hash_alg()
            assert vm["verify_bytes"] >= len(payload)
            assert vm["verify_s"] > 0.0
            assert vm["verify_gib_s"] > 0.0
            check_release_files(PolicyRelease.from_record(record), cache / rk.path)
            assert (cache / rk.path / "model-00001.safetensors").read_bytes() == payload
        finally:
            server.close()
            srv_t.close()
            cli_t.close()
