"""Tests for PR2: per-shard ``on_shard_written`` hooks, per-node ``NodeStreamPusher``,
and direct-stream integration in ``PolicyReleaseStore`` / ``ReleasingPublisher``.

Covers:
  * Task 2.1: ``release_nodes.write_hf_shards_by_node`` and
    ``release_plugin.write_by_node`` / ``full_checkpoint_writer`` optional
    ``on_shard_written`` callback (byte-for-byte parity when disabled;
    per-shard firing order when enabled).
  * Task 2.2: bounded-memory ``NodeStreamPusher`` (<= 256 MiB), pipelined
    streaming before final shard write completes, mixed full + ``release_delta``
    v1/v2 streams with ``MAX_DELTA_RATIO`` / ``NO_BASE`` / ``BASE_DIGEST``
    fallbacks, mid-stream disconnect ``RESUME`` recovery, and 16-node
    ``by-node`` concurrent direct push with no single-node aggregation.
  * Task 2.3: ``PolicyReleaseStore.release_staged`` and
    ``ReleasingPublisher._release`` direct-stream send path preserving
    two-phase ``ReleaseBaselines`` (``pending -> current``) promotion,
    concurrent ``release_flips`` measurement with ``rl_policy_flips``
    back-reporting, and no baseline promotion on failed releases.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from yeto.rl.adapters.miles import release_plugin as rp
from yeto.rl.adapters.miles import sampler_island as si
from yeto.rl.engine import release_baseline as rb
from yeto.rl.engine import release_delta as rd
from yeto.rl.engine import release_flips as rf
from yeto.rl.engine import release_nodes as rn
from yeto.rl.engine import weight_stream as ws
from yeto.rl.engine.object_store import DirectoryObjectStore
from yeto.rl.engine.policy_release import (
    BackgroundReleaser,
    DeltaChain,
    PolicyRelease,
    PolicyReleaseStore,
    node_encoding,
)
from yeto.rl.engine.resume import CheckpointStore


# ------------------------------------------------------------------ helpers


class _FakeDist:
    """Deterministic single-rank mock of ``torch.distributed`` for fast unit tests."""

    def __init__(self, hosts: list[str], rank: int = 0) -> None:
        self._hosts = list(hosts)
        self._rank = int(rank)

    def get_rank(self, group: Any = None) -> int:
        _ = group
        return self._rank

    def get_world_size(self, group: Any = None) -> int:
        _ = group
        return len(self._hosts)

    def all_gather_object(self, out: list[Any], obj: Any, group: Any = None) -> None:
        _ = group
        for idx in range(len(self._hosts)):
            if idx == self._rank:
                out[idx] = obj
            elif isinstance(obj, str):
                out[idx] = self._hosts[idx]
            elif isinstance(obj, dict) and "weight_map" in obj:
                out[idx] = {"error": None, "weight_map": {}, "total_size": 0, "buckets": obj["buckets"]}
            else:
                out[idx] = None


def _make_buckets(num_buckets: int = 4, *, seed: int = 11) -> list[list[tuple[str, torch.Tensor]]]:
    g = torch.Generator().manual_seed(seed)
    out: list[list[tuple[str, torch.Tensor]]] = []
    for b in range(num_buckets):
        layer = b + 1
        w = torch.randint(0, 255, (8, 32), generator=g, dtype=torch.uint8)
        s = torch.randint(118, 128, (8, 2), generator=g, dtype=torch.uint8)
        out.append([
            (f"language_model.model.layers.{layer}.block_sparse_moe.experts.0.w1.weight", w),
            (f"language_model.model.layers.{layer}.block_sparse_moe.experts.0.w1.weight_scale", s),
        ])
    return out


def _make_base_checkpoint(tmp_path: Path) -> Path:
    base = tmp_path / "base_ckpt"
    base.mkdir(parents=True, exist_ok=True)
    (base / "config.json").write_text(json.dumps({"num_hidden_layers": 4}), encoding="utf-8")
    (base / "tokenizer.json").write_text("{}", encoding="utf-8")
    return base


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _words(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 1 << 16, size=n, dtype=np.uint16)


def _changed_words(words: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    out = words.copy()
    idx = np.random.default_rng(seed).choice(words.size, size=max(1, int(words.size * fraction)), replace=False)
    out[idx] ^= 1
    return out


def _write_words(path: Path, words: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(words.astype("<u2").tobytes())
    return path


def _make_store(root: Path) -> CheckpointStore:
    store = CheckpointStore(root)
    store.objects = DirectoryObjectStore(root)
    return store


def _mxfp4_shard(path: Path, *, seed: int, flip_bytes: int = 0) -> None:
    """Write a real MXFP4 safetensors shard recognized by ``release_flips``."""
    rng = np.random.default_rng(seed)
    packed = rng.integers(0, 256, size=(8, 32), dtype=np.uint8)
    if flip_bytes > 0:
        packed.reshape(-1)[:flip_bytes] ^= 0x05
    scales = rng.integers(118, 126, size=(8, 2), dtype=np.uint8)
    prefix = "language_model.model.layers.1.block_sparse_moe.experts.0.w1"
    save_file(
        {
            f"{prefix}{rf.FP4_SUFFIX}": torch.from_numpy(packed.copy()),
            f"{prefix}{rf.E8M0_SUFFIX}": torch.from_numpy(scales.copy()),
        },
        str(path),
    )


def _v2_zstd_available() -> bool:
    try:
        rd._zstd()
        return True
    except Exception:
        return False


class _State:
    def __init__(self, version: int, digest: str) -> None:
        self.policy_version = version
        self._digest = digest

    def policy_tensor_hash(self) -> str:
        return self._digest


# ------------------------------------------------------------------ Task 2.1 tests


def test_write_hf_shards_by_node_callback_parity_and_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch.distributed as dist

    fake_dist = _FakeDist(["node0"], rank=0)
    monkeypatch.setattr(dist, "get_rank", fake_dist.get_rank)
    monkeypatch.setattr(dist, "get_world_size", fake_dist.get_world_size)
    monkeypatch.setattr(dist, "all_gather_object", fake_dist.all_gather_object)

    base = _make_base_checkpoint(tmp_path)
    buckets = _make_buckets(5, seed=42)

    dir_off = tmp_path / "off" / "v1-a"
    report_off = rn.write_hf_shards_by_node(dir_off, buckets, base_checkpoint=base, host="node0")

    events: list[tuple[str, Path, int]] = []
    dir_on = tmp_path / "on" / "v1-b"

    def on_written(name: str, shard_path: Path, size: int) -> None:
        assert shard_path.is_file()
        assert shard_path.stat().st_size == size > 0
        events.append((name, shard_path, size))

    report_on = rn.write_hf_shards_by_node(
        dir_on, buckets, base_checkpoint=base, host="node0", on_shard_written=on_written
    )

    assert [name for name, _, _ in events] == [rn.shard_name(k) for k in range(1, 6)]
    assert report_off["files"] == report_on["files"]
    assert report_off["census"] == report_on["census"]
    for name in report_off["files"]:
        assert (dir_off / name).read_bytes() == (dir_on / name).read_bytes()


def test_write_hf_shards_by_node_callback_error_fails_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch.distributed as dist

    fake_dist = _FakeDist(["node0"], rank=0)
    monkeypatch.setattr(dist, "get_rank", fake_dist.get_rank)
    monkeypatch.setattr(dist, "get_world_size", fake_dist.get_world_size)
    monkeypatch.setattr(dist, "all_gather_object", fake_dist.all_gather_object)

    dir_fail = tmp_path / "fail" / "v1-err"

    def boom(name: str, shard_path: Path, size: int) -> None:
        _ = (shard_path, size)
        if name == rn.shard_name(2):
            raise RuntimeError("stream queue broken")

    with pytest.raises(Exception, match="stream queue broken"):
        rn.write_hf_shards_by_node(dir_fail, _make_buckets(3), host="node0", on_shard_written=boom)
    assert not dir_fail.exists()


def test_release_plugin_forwards_on_shard_written_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured_kwargs: list[dict[str, Any]] = []

    class _FakeActor:
        def run_plugin(self, fn_path: str, kwargs: dict[str, Any]) -> list[dict[str, Any]]:
            assert fn_path == rp.WRITE_FULL_CHECKPOINT
            captured_kwargs.append(dict(kwargs))
            return []

    runner = SimpleNamespace(run=lambda x: x)

    # Default: on_shard_written omitted so plugin kwargs remain byte-for-byte identical.
    writer_default = rp.full_checkpoint_writer(_FakeActor(), runner, all_ranks=True, by_node=True)
    writer_default(3, tmp_path / "v3")
    assert "on_shard_written" not in captured_kwargs[-1]

    # Opt-in: callback is forwarded through full_checkpoint_writer -> write_by_node -> write_hf_shards_by_node.
    cb = lambda name, p, sz: None  # noqa: E731
    writer_opt_in = rp.full_checkpoint_writer(
        _FakeActor(), runner, all_ranks=True, by_node=True, on_shard_written=cb
    )
    writer_opt_in(4, tmp_path / "v4")
    assert captured_kwargs[-1]["on_shard_written"] is cb

    # Verify write_by_node passes on_shard_written through to release_nodes.write_hf_shards_by_node.
    forwarded: list[Any] = []

    def fake_write_hf_shards_by_node(path: Any, buckets: Any, **kw: Any) -> dict[str, Any]:
        _ = (path, buckets)
        forwarded.append(kw.get("on_shard_written"))
        return {"rank": 0, "host": "h0", "writer": True, "files": {}, "census": None}

    monkeypatch.setattr(rn, "write_hf_shards_by_node", fake_write_hf_shards_by_node)

    # Stub miles imports used lazily inside write_by_node.
    import sys
    import types

    miles_named = types.ModuleType("miles.backends.megatron_utils.named_weights")
    miles_named.named_params_and_buffers = lambda args, model, convert_to_global_name=True: []
    miles_dist = types.ModuleType("miles.utils.distributed_utils")
    miles_dist.get_gloo_group = lambda: None
    for mod_name in (
        "miles",
        "miles.backends",
        "miles.backends.megatron_utils",
        "miles.utils",
    ):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(sys.modules, "miles.backends.megatron_utils.named_weights", miles_named)
    monkeypatch.setitem(sys.modules, "miles.utils.distributed_utils", miles_dist)

    fake_actor = SimpleNamespace(
        args=SimpleNamespace(hf_checkpoint=None, offload_train=False),
        model=object(),
        snapshot_publisher=SimpleNamespace(_iterator=SimpleNamespace(iter_hf_weights=lambda w: iter([]))),
        _asleep=False,
    )
    rp.write_by_node(fake_actor, path=str(tmp_path / "v5"), on_shard_written=cb)
    assert forwarded == [cb]


# ------------------------------------------------------------------ Task 2.2 tests


def test_node_stream_pusher_enforces_256mib_buffer_cap(tmp_path: Path) -> None:
    run_id = "run-buf-cap"
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="h1")
    with ws.MtlsCertAuthority() as ca:
        t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="c1", node_id="trainer-0", run_id=run_id, role="trainer"),
        )
        try:
            with pytest.raises(ValueError, match="max_buffer_bytes"):
                ws.NodeStreamPusher(
                    t,
                    peer_id="seed-0",
                    service=ws.service_route(run_id, "seed-0"),
                    run_id=run_id,
                    release_key=rk,
                    staged_dir=tmp_path / "v1",
                    sender_node_id="trainer-0",
                    chunk_bytes=64 * 1024,
                    max_buffer_bytes=ws.DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES + 1,
                )
            with pytest.raises(ValueError, match="max_buffer_bytes"):
                ws.NodeStreamPusher(
                    t,
                    peer_id="seed-0",
                    service=ws.service_route(run_id, "seed-0"),
                    run_id=run_id,
                    release_key=rk,
                    staged_dir=tmp_path / "v1",
                    sender_node_id="trainer-0",
                    chunk_bytes=64 * 1024,
                    max_buffer_bytes=32 * 1024,
                )
        finally:
            t.close()


def test_node_stream_pusher_streams_first_shard_before_last_shard_written(tmp_path: Path) -> None:
    run_id = "run-overlap"
    service = ws.service_route(run_id, "seed-0")
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-overlap")
    peers: dict[tuple[str, str], tuple[str, int]] = {}

    first_shard_arrived = threading.Event()
    arrival_times: dict[str, float] = {}
    write_times: dict[str, float] = {}

    def on_file_verified(file_name: str, _path: Path) -> None:
        arrival_times[file_name] = time.perf_counter()
        if file_name == rn.shard_name(1):
            first_shard_arrived.set()

    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="sampler", node_id="seed-0", run_id=run_id, role="sampler"),
            peer_endpoints=peers,
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="trainer", node_id="trainer-0", run_id=run_id, role="trainer"),
            peer_endpoints=peers,
        )
        server = ws.DirectStreamReceiverServer(
            srv_t,
            cache_dir=tmp_path / "receiver_cache",
            run_id=run_id,
            service=service,
            on_file_verified=on_file_verified,
        )
        server.start()
        try:
            staged = tmp_path / "staged" / "v1-overlap"
            staged.mkdir(parents=True)
            pusher = ws.NodeStreamPusher(
                cli_t,
                peer_id="seed-0",
                service=service,
                run_id=run_id,
                release_key=rk,
                staged_dir=staged,
                sender_node_id="trainer-0",
                chunk_bytes=16 * 1024,
                max_buffer_bytes=256 * 1024,
            )
            assert pusher.buffer_bytes_allocated <= pusher.max_buffer_bytes <= ws.DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES

            num_shards = 6
            expected_bytes: dict[str, bytes] = {}
            for k in range(1, num_shards + 1):
                if k == num_shards:
                    # Deterministic overlap proof: shard 1 must already have streamed & verified on receiver
                    # before the final shard is even written to disk.
                    assert first_shard_arrived.wait(timeout=10.0), "shard 1 did not stream before final shard write"
                name = rn.shard_name(k)
                payload = bytes([(k * 37 + i) % 251 for i in range(48 * 1024)])
                shard_path = staged / name
                shard_path.write_bytes(payload)
                write_times[name] = time.perf_counter()
                expected_bytes[name] = payload
                pusher.on_shard_written(name, shard_path, len(payload))

            report = pusher.finish(raise_on_error=True)
            assert not report.errors
            assert arrival_times[rn.shard_name(1)] < write_times[rn.shard_name(num_shards)]

            record = PolicyRelease(
                seq=rk.seq,
                version=rk.version,
                policy_hash=rk.policy_hash,
                path=rk.path,
                buffer_selected=0,
                released_at=1.0,
                files=report.sizes,
                file_sha256={name: hashlib.sha256(data).hexdigest() for name, data in expected_bytes.items()},
            )
            ws.push_release_manifest(
                cli_t,
                peer_id="seed-0",
                service=service,
                run_id=run_id,
                release_key=rk,
                record=asdict(record),
                sender_node_id="trainer-0",
                chunk_bytes=16 * 1024,
            )
            sess = server.get_session(rk)
            assert sess is not None and sess.state == ws.SessionState.READY and sess.ready_dir is not None
            for name, payload in expected_bytes.items():
                assert (sess.ready_dir / name).read_bytes() == payload
        finally:
            server.close()
            cli_t.close()
            srv_t.close()


@pytest.mark.parametrize("delta_fmt", [1, pytest.param(2, marks=pytest.mark.skipif(not _v2_zstd_available(), reason="zstd unavailable"))])
def test_node_stream_pusher_mixed_delta_and_full_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delta_fmt: int
) -> None:
    monkeypatch.setattr(rd, "MIN_DELTA_BYTES", 1024)
    run_id = f"run-mixed-v{delta_fmt}"
    service = ws.service_route(run_id, "seed-0")
    peers: dict[tuple[str, str], tuple[str, int]] = {}

    # Prepare node local baseline (current/) for r1-v1.
    node_root = tmp_path / "node0"
    base_pending = node_root / "v1-base"
    base_words = {
        "model-00001.safetensors": _words(16_000, 1),
        "model-00002.safetensors": _words(16_000, 2),
        "model-00004.safetensors": _words(16_000, 4),
    }
    for name, w in base_words.items():
        _write_words(base_pending / name, w)
    (base_pending / "config.json").write_text('{"v": 1}', encoding="utf-8")
    base_stamp = rb.BaselineStamp(1, "r1-v1")
    rb.promote(base_pending, base_stamp)
    base_dir = node_root / rb.CURRENT

    # Prepare new release v2 exercising every fallback rule:
    #  - model-00001: 1% changed -> DELTA
    #  - model-00002: completely rewritten -> FULL (over_ratio > MAX_DELTA_RATIO=0.5)
    #  - model-00003: absent from baseline -> FULL (no_base_file)
    #  - model-00004: base_sha256 mismatch -> FULL (base_sha256)
    #  - config.json: non-weight metadata -> FULL (not_a_delta_file)
    staged = node_root / "v2-cur"
    _write_words(staged / "model-00001.safetensors", _changed_words(base_words["model-00001.safetensors"], 0.01, 101))
    _write_words(staged / "model-00002.safetensors", _words(16_000, 202))
    _write_words(staged / "model-00003.safetensors", _words(16_000, 303))
    _write_words(staged / "model-00004.safetensors", _changed_words(base_words["model-00004.safetensors"], 0.01, 404))
    (staged / "config.json").write_text('{"v": 2}', encoding="utf-8")

    base_sha256 = {
        "model-00001.safetensors": _sha256(base_dir / "model-00001.safetensors"),
        "model-00002.safetensors": _sha256(base_dir / "model-00002.safetensors"),
        # Deliberately wrong digest for model-00004 to trigger BASE_DIGEST fallback.
        "model-00004.safetensors": "0" * 64,
        "config.json": _sha256(base_dir / "config.json"),
    }
    encode_cfg = {"base": base_stamp.to_json(), "base_sha256": base_sha256, "fmt": delta_fmt}
    rk = ws.ReleaseKey(seq=2, version=2, path="r2-v2", policy_hash="hash-v2")

    rebuilt_root = tmp_path / "rebuilt_v2"

    def materialize_delta(release: PolicyRelease, partial_dir: Path) -> Path:
        assert release.delta is not None
        entries = {n: rd.FileEntry.from_dict(v) for n, v in release.delta["files"].items()}
        rd.apply_directory(base_dir, [(partial_dir, entries)], rebuilt_root)
        return rebuilt_root

    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="sampler", node_id="seed-0", run_id=run_id, role="sampler"),
            peer_endpoints=peers,
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="trainer", node_id="trainer-0", run_id=run_id, role="trainer"),
            peer_endpoints=peers,
        )
        server = ws.DirectStreamReceiverServer(
            srv_t,
            cache_dir=tmp_path / "receiver_cache",
            run_id=run_id,
            service=service,
            delta_materializer=materialize_delta,
        )
        server.start()
        try:
            pusher = rn.create_node_stream_pusher(
                cli_t,
                peer_id="seed-0",
                service=service,
                run_id=run_id,
                release_key=rk,
                staged_dir=staged,
                sender_node_id="trainer-0",
                chunk_bytes=8 * 1024,
                max_buffer_bytes=256 * 1024,
                encode=encode_cfg,
                encode_workers=2,
            )
            for fname in sorted(rn.local_files(staged)):
                pusher.on_shard_written(fname, staged / fname, (staged / fname).stat().st_size)

            report = pusher.finish(raise_on_error=True)
            assert not report.errors
            assert report.entries is not None
            assert report.entries["model-00001.safetensors"].mode == rd.DELTA
            assert report.entries["model-00002.safetensors"].mode == rd.FULL_COPY
            assert report.entries["model-00003.safetensors"].mode == rd.FULL_COPY
            assert report.entries["model-00004.safetensors"].mode == rd.FULL_COPY
            assert report.entries["config.json"].mode == rd.FULL_COPY
            assert report.reasons == {
                rd.BASE_DIGEST: 1,
                rd.NO_BASE: 1,
                rd.OVER_RATIO: 1,
                rd.WHOLE_KIND: 1,
            }
            assert "model-00001.safetensors.ydelta" in report.sizes
            assert "model-00002.safetensors" in report.sizes
            # Temporary .stream-delta scratch directory must be cleaned up.
            assert not list(node_root.glob("*.stream-delta"))

            total_target = sum(e.size for e in report.entries.values())
            ratio = sum(report.sizes.values()) / max(1, total_target)
            record = PolicyRelease(
                seq=2,
                version=2,
                policy_hash="hash-v2",
                path="r2-v2",
                buffer_selected=10,
                released_at=2.0,
                files=report.sizes,
                delta={
                    "base_seq": 1,
                    "base_path": "r1-v1",
                    "base_version": 1,
                    "ratio": round(ratio, 6),
                    "files": {n: e.to_dict() for n, e in sorted(report.entries.items())},
                },
            )
            ws.push_release_manifest(
                cli_t,
                peer_id="seed-0",
                service=service,
                run_id=run_id,
                release_key=rk,
                record=asdict(record),
                sender_node_id="trainer-0",
                chunk_bytes=8 * 1024,
            )
            sess = server.get_session(rk)
            assert sess is not None and sess.state == ws.SessionState.READY
            assert sess.ready_dir == rebuilt_root
            for fname in rn.local_files(staged):
                assert (rebuilt_root / fname).read_bytes() == (staged / fname).read_bytes()
        finally:
            server.close()
            cli_t.close()
            srv_t.close()


def test_node_stream_pusher_resumes_after_mid_stream_disconnect(tmp_path: Path) -> None:
    run_id = "run-pusher-resume"
    service = ws.service_route(run_id, "seed-0")
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-resume")
    peers: dict[tuple[str, str], tuple[str, int]] = {}
    faults = ws.FaultInjector(disconnect_after_chunks=3, max_disconnects=1)

    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="sampler", node_id="seed-0", run_id=run_id, role="sampler"),
            peer_endpoints=peers,
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="trainer", node_id="trainer-0", run_id=run_id, role="trainer"),
            peer_endpoints=peers,
            faults=faults,
        )
        server = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=tmp_path / "recv", run_id=run_id, service=service
        )
        server.start()
        try:
            staged = tmp_path / "staged" / "v1-res"
            staged.mkdir(parents=True)
            data = bytes([(i * 13) % 251 for i in range(80 * 1024)])
            shard = staged / "model-00001.safetensors"
            shard.write_bytes(data)

            pusher = ws.NodeStreamPusher(
                cli_t,
                peer_id="seed-0",
                service=service,
                run_id=run_id,
                release_key=rk,
                staged_dir=staged,
                sender_node_id="trainer-0",
                chunk_bytes=8 * 1024,
                ack_window=1,
                max_buffer_bytes=128 * 1024,
                max_reconnects=3,
            )
            pusher.submit_file("model-00001.safetensors", shard)
            report = pusher.finish(
                manifest_record=asdict(
                    PolicyRelease(
                        seq=1,
                        version=1,
                        policy_hash="hash-resume",
                        path="r1-v1",
                        buffer_selected=0,
                        released_at=1.0,
                        files={"model-00001.safetensors": len(data)},
                        file_sha256={"model-00001.safetensors": hashlib.sha256(data).hexdigest()},
                    )
                ),
                raise_on_error=True,
            )
            assert faults.disconnects_triggered == 1
            assert report.stats.chunks_skipped_resume >= 3
            assert report.manifest_acked is True
            sess = server.get_session(rk)
            assert sess is not None and sess.state == ws.SessionState.READY and sess.ready_dir is not None
            assert (sess.ready_dir / "model-00001.safetensors").read_bytes() == data
        finally:
            server.close()
            cli_t.close()
            srv_t.close()


def test_16_node_by_node_concurrent_direct_stream_no_aggregation_and_bounded_memory(tmp_path: Path) -> None:
    """Simulate 16 trainer nodes streaming 32 shards concurrently in by-node mode.

    Verifies:
      1. Shard 1 streams and verifies on the receiver before the final shard is written.
      2. No single node aggregates another node's shards on disk.
      3. Per-node buffer allocation and Python heap peak stay well below the 256 MiB cap.
      4. Receiver atomically commits all 32 shards + index/config to READY byte-for-byte.
    """
    num_nodes = 16
    shards_per_node = 2
    total_shards = num_nodes * shards_per_node
    writers = list(range(num_nodes))
    run_id = "run-16node-k31"
    service = ws.service_route(run_id, "seed-0")
    rk = ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="hash-16n")
    peers: dict[tuple[str, str], tuple[str, int]] = {}

    first_shard_verified = threading.Event()
    verified_at: dict[str, float] = {}
    written_at: dict[str, float] = {}
    verified_lock = threading.Lock()

    def on_file_verified(file_name: str, _path: Path) -> None:
        with verified_lock:
            verified_at[file_name] = time.perf_counter()
        if file_name == rn.shard_name(1):
            first_shard_verified.set()

    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="sampler", node_id="seed-0", run_id=run_id, role="sampler"),
            peer_endpoints=peers,
        )
        node_transports = [
            ws.LoopbackMtlsTransport(
                ca=ca,
                identity=ws.PeerIdentity(
                    cluster_id="trainer", node_id=f"b300-{i:02d}", run_id=run_id, role="trainer"
                ),
                peer_endpoints=peers,
            )
            for i in range(num_nodes)
        ]
        server = ws.DirectStreamReceiverServer(
            srv_t,
            cache_dir=tmp_path / "seed_cache",
            run_id=run_id,
            service=service,
            on_file_verified=on_file_verified,
        )
        server.start()
        tracemalloc.start()
        try:
            node_dirs = [tmp_path / f"node-{i:02d}" / "v1-k31" for i in range(num_nodes)]
            for d in node_dirs:
                d.mkdir(parents=True)

            expected_files: dict[str, bytes] = {}
            weight_map: dict[str, str] = {}
            node_owned: list[list[int]] = [[] for _ in range(num_nodes)]
            for idx in range(1, total_shards + 1):
                owner = rn.shard_owner(idx, writers)
                node_owned[owner].append(idx)
                fname = rn.shard_name(idx)
                weight_map[f"layers.{idx}.experts.w1.weight"] = fname

            # Build metadata on node 0 only (rank 0).
            config_bytes = json.dumps({"num_hidden_layers": total_shards}).encode("utf-8")
            index_bytes = json.dumps({"metadata": {"total_size": total_shards * 32 * 1024}, "weight_map": weight_map}, indent=2).encode("utf-8")
            expected_files["config.json"] = config_bytes
            expected_files[rn.INDEX_FILE] = index_bytes

            pushers = [
                ws.NodeStreamPusher(
                    node_transports[i],
                    peer_id="seed-0",
                    service=service,
                    run_id=run_id,
                    release_key=rk,
                    staged_dir=node_dirs[i],
                    sender_node_id=f"b300-{i:02d}",
                    total_senders=num_nodes,
                    chunk_bytes=8 * 1024,
                    max_buffer_bytes=128 * 1024,
                )
                for i in range(num_nodes)
            ]
            for p in pushers:
                assert p.buffer_bytes_allocated <= ws.DEFAULT_NODE_PUSHER_MAX_BUFFER_BYTES

            reports: list[ws.NodePushReport | None] = [None] * num_nodes
            node_errors: list[BaseException] = []
            files_lock = threading.Lock()

            def run_node(i: int) -> None:
                try:
                    for shard_pos, bucket_idx in enumerate(node_owned[i]):
                        if i == num_nodes - 1 and shard_pos == shards_per_node - 1:
                            assert first_shard_verified.wait(timeout=15.0), "first shard did not stream early"
                        fname = rn.shard_name(bucket_idx)
                        payload = bytes([(bucket_idx * 29 + j) % 251 for j in range(32 * 1024)])
                        fpath = node_dirs[i] / fname
                        fpath.write_bytes(payload)
                        with files_lock:
                            written_at[fname] = time.perf_counter()
                            expected_files[fname] = payload
                        pushers[i].on_shard_written(fname, fpath, len(payload))
                    if i == 0:
                        (node_dirs[0] / "config.json").write_bytes(config_bytes)
                        (node_dirs[0] / rn.INDEX_FILE).write_bytes(index_bytes)
                        pushers[0].submit_file("config.json", node_dirs[0] / "config.json")
                        pushers[0].submit_file(rn.INDEX_FILE, node_dirs[0] / rn.INDEX_FILE)
                    reports[i] = pushers[i].finish(raise_on_error=True)
                except BaseException as exc:
                    node_errors.append(exc)

            threads = [threading.Thread(target=run_node, args=(i,)) for i in range(num_nodes)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30.0)
                assert not t.is_alive()
            assert not node_errors, node_errors

            # Verify no single node holds another node's shards on disk.
            for i in range(num_nodes):
                on_disk = set(rn.local_files(node_dirs[i]))
                expected_local = {rn.shard_name(idx) for idx in node_owned[i]}
                if i == 0:
                    expected_local |= {"config.json", rn.INDEX_FILE}
                assert on_disk == expected_local

            # Verify first shard finished streaming before the final shard was written.
            assert verified_at[rn.shard_name(1)] < written_at[rn.shard_name(total_shards)]

            # Aggregate reports via publish_direct_node_shares and commit RELEASE_MANIFEST from rank 0.
            shares = [
                rn.NodeShare(node=f"n{i}", host=f"b300-{i:02d}", files=rn.local_files(node_dirs[i]))
                for i in range(num_nodes)
            ]
            node_upload = rn.publish_direct_node_shares(
                shares,
                rk,
                lambda _s: [r.to_node_result() for r in reports if r is not None],
                index_path=node_dirs[0] / rn.INDEX_FILE,
                log=lambda _line: None,
            )
            assert len(node_upload.files) == total_shards + 2

            record = PolicyRelease(
                seq=1,
                version=1,
                policy_hash="hash-16n",
                path="r1-v1",
                buffer_selected=0,
                released_at=1.0,
                files=node_upload.files,
                file_sha256={n: hashlib.sha256(b).hexdigest() for n, b in expected_files.items()},
            )
            ws.push_release_manifest(
                node_transports[0],
                peer_id="seed-0",
                service=service,
                run_id=run_id,
                release_key=rk,
                record=asdict(record),
                sender_node_id="b300-00",
                total_senders=num_nodes,
                chunk_bytes=8 * 1024,
            )

            _, peak_bytes = tracemalloc.get_traced_memory()
            # Total heap peak across all 16 simulated senders + receiver must remain far below 256 MiB.
            assert peak_bytes < 64 * 1024 * 1024

            sess = server.get_session(rk)
            assert sess is not None and sess.state == ws.SessionState.READY and sess.ready_dir is not None
            for fname, payload in expected_files.items():
                assert (sess.ready_dir / fname).read_bytes() == payload
        finally:
            tracemalloc.stop()
            server.close()
            for t in node_transports:
                t.close()
            srv_t.close()


# ------------------------------------------------------------------ Task 2.3 tests


def test_releasing_publisher_direct_stream_baselines_and_flips_backreport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct-stream release preserves two-phase ``pending -> current`` baselines
    and concurrent ``release_flips`` with ``rl_policy_flips`` back-reporting."""
    monkeypatch.setattr(rd, "MIN_DELTA_BYTES", 512)
    run_id = "run-pub-flips"
    service = ws.service_route(run_id, "seed-0")
    peers: dict[tuple[str, str], tuple[str, int]] = {}

    # Force the v2 flip measurement to still be running when release_staged returns
    # so rl_policy_released reports status="pending" and settlement emits rl_policy_flips.
    real_measure = rf.measure_files
    gate = threading.Event()
    measure_started = threading.Event()
    calls = {"n": 0}

    def slow_measure(new: Any, old: Any, names: Any = None, *, cancel: Any = None, workers: Any = None) -> dict[str, Any]:
        calls["n"] += 1
        measure_started.set()
        gate.wait(timeout=5.0)
        return real_measure(new, old, names, cancel=cancel, workers=workers)

    monkeypatch.setattr(rf, "measure_files", slow_measure)

    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="sampler", node_id="seed-0", run_id=run_id, role="sampler"),
            peer_endpoints=peers,
        )
        cli_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="trainer", node_id="trainer-0", run_id=run_id, role="trainer"),
            peer_endpoints=peers,
        )
        server = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=tmp_path / "recv_cache", run_id=run_id, service=service
        )
        server.start()
        try:
            store = _make_store(tmp_path / "store")
            releases = PolicyReleaseStore(store, keep=3)
            staging = tmp_path / "staging"
            baselines = rb.ReleaseBaselines(staging, delta=True, measure=True, log=lambda _line: None)
            chain = DeltaChain(full_every=3)
            events: list[tuple[str, dict[str, Any]]] = []

            def export(version: int, directory: Path) -> None:
                directory.mkdir(parents=True, exist_ok=True)
                _mxfp4_shard(directory / "model-00001.safetensors", seed=7, flip_bytes=0 if version == 1 else 16)
                (directory / "config.json").write_text(json.dumps({"v": version}), encoding="utf-8")

            direct = ws.SingleWriterDirectStream(
                cli_t,
                peer_id="seed-0",
                service=service,
                run_id=run_id,
                sender_node_id="trainer-0",
                chunk_bytes=4 * 1024,
                max_buffer_bytes=64 * 1024,
                archive_mode="off",
            )

            def on_emit(event: str, **fields: Any) -> None:
                events.append((event, fields))
                # Once v2's rl_policy_released is emitted with pending flips, release the gate
                # so settlement completes the measurement and emits rl_policy_flips.
                if event == "rl_policy_released" and fields.get("policy_version") == 2:
                    gate.set()

            pub = si.ReleasingPublisher(
                inner=SimpleNamespace(publish=lambda s: None),
                releases=releases,
                export=export,
                read_position=lambda: 10,
                emit=on_emit,
                staging=staging,
                releaser=BackgroundReleaser(),
                delta=chain,
                baselines=baselines,
                direct_stream=direct,
            )

            # Release v1 (full) -> promotes r1-v1 to current/
            pub.publish(_State(1, "h1"))
            pub.drain_releases()
            assert rb.current(staging)[1] == rb.BaselineStamp(1, "r1-v1")
            assert baselines.stamp == rb.BaselineStamp(1, "r1-v1")
            assert chain.base() is not None and chain.base().release.path == "r1-v1"

            # Release v2 (delta + concurrent MXFP4 flips) -> pending on release, back-reported on settle.
            pub.publish(_State(2, "h2"))
            pub.drain_releases()
            assert measure_started.is_set() and calls["n"] >= 1
            assert rb.current(staging)[1] == rb.BaselineStamp(2, "r2-v2")
            assert baselines.stamp == rb.BaselineStamp(2, "r2-v2")

            released = [f for e, f in events if e == "rl_policy_released"]
            assert [r["policy_version"] for r in released] == [1, 2]
            assert released[0]["delivery_mode"] == "direct_stream"
            assert released[1]["delivery_mode"] == "direct_stream"
            assert released[1]["direct_stream_bytes"] > 0
            assert released[1][rf.MEASURE_FIELD] == rf.PENDING

            flips_events = [f for e, f in events if e == rf.FLIPS_EVENT]
            assert len(flips_events) == 1
            assert flips_events[0]["seq"] == 2
            assert flips_events[0][rf.MEASURE_FIELD] == rf.MEASURED
            assert flips_events[0][rf.COUNTS_FIELD]["fp4_codes_changed"] > 0

            # Both releases are READY on the receiver.
            sess1 = server.get_session(ws.ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="h1"))
            sess2 = server.get_session(ws.ReleaseKey(seq=2, version=2, path="r2-v2", policy_hash="h2"))
            assert sess1 is not None and sess1.state == ws.SessionState.READY
            assert sess2 is not None and sess2.state == ws.SessionState.READY
        finally:
            gate.set()
            server.close()
            cli_t.close()
            srv_t.close()


def test_by_node_direct_stream_failure_never_advances_current_baseline(tmp_path: Path) -> None:
    """When a direct-stream release fails (e.g. manifest commit rejected or node push fails),
    each node's ``current`` baseline stays on the previous published release and pending
    staging is discarded."""
    run_id = "run-fail-baseline"
    service = ws.service_route(run_id, "seed-0")
    peers: dict[tuple[str, str], tuple[str, int]] = {}

    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="sampler", node_id="seed-0", run_id=run_id, role="sampler"),
            peer_endpoints=peers,
        )
        t0 = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="trainer", node_id="n0", run_id=run_id, role="trainer"),
            peer_endpoints=peers,
        )
        t1 = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="trainer", node_id="n1", run_id=run_id, role="trainer"),
            peer_endpoints=peers,
        )
        server = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=tmp_path / "recv_cache", run_id=run_id, service=service
        )
        server.start()
        try:
            store = _make_store(tmp_path / "store")
            releases = PolicyReleaseStore(store, keep=3)
            node_roots = {"n0": tmp_path / "n0", "n1": tmp_path / "n1"}
            baselines = rb.ReleaseBaselines(node_roots["n0"], delta=True, measure=True, log=lambda _line: None)
            chain = DeltaChain(full_every=4)
            events: list[tuple[str, dict[str, Any]]] = []

            fail_version = {"v": 2}
            active_shares: dict[Path, list[rn.NodeShare]] = {}

            def node_dir(node: str, staged: Path) -> Path:
                return staged if node == "n0" else node_roots["n1"] / staged.name

            def settle_nodes(shares: list[rn.NodeShare], staged: Path, stamp: Any, keep: bool, wait_s: float = 0.0):
                return rn.settle_node_shares(
                    shares,
                    staged,
                    stamp,
                    keep,
                    lambda items, s, st, kp, wait_s=0.0: [
                        rb.settle_measured(node_dir(sh.node, Path(s)), None if st is None else st.to_json(), keep=kp, wait_s=wait_s)
                        for sh in items
                    ],
                    log=lambda _line: None,
                    wait_s=wait_s,
                )

            def export(version: int, staged: Path) -> None:
                d0, d1 = node_dir("n0", staged), node_dir("n1", staged)
                d0.mkdir(parents=True, exist_ok=True)
                d1.mkdir(parents=True, exist_ok=True)
                _mxfp4_shard(d0 / "model-00001.safetensors", seed=10, flip_bytes=version)
                _mxfp4_shard(d1 / "model-00002.safetensors", seed=20, flip_bytes=version)
                (d0 / "config.json").write_text(json.dumps({"v": version}), encoding="utf-8")
                (d0 / rn.INDEX_FILE).write_text(
                    json.dumps({
                        "weight_map": {
                            "t0": "model-00001.safetensors",
                            "t1": "model-00002.safetensors",
                        }
                    }),
                    encoding="utf-8",
                )
                reports = [
                    {"rank": 0, "host": "h0", "writer": True, "node": "n0", "files": rn.local_files(d0),
                     "census": rf.census_files(d0)},
                    {"rank": 1, "host": "h1", "writer": True, "node": "n1", "files": rn.local_files(d1),
                     "census": rf.census_files(d1)},
                ]
                shares = rn.node_shares(reports)
                active_shares[staged] = shares
                baselines.note_nodes(
                    staged,
                    reports,
                    lambda stamp, keep, wait_s=0.0: settle_nodes(shares, staged, stamp, keep, wait_s=wait_s),
                )

            class _ByNodeDirectDriver:
                archive_mode = "off"

                def prepare(self, *, seq: int, version: int, path: str, policy_hash: str, staged: Path,
                            encode: Any, baseline: Any):
                    _ = baseline
                    rk = ws.ReleaseKey(seq=seq, version=version, path=path, policy_hash=policy_hash)

                    class _Sess:
                        archive_mode = "off"

                        def push(self, _seq: int, _path: str, staged_dir: Path, *, encode: Any, delta_base: Any,
                                 digest_full: bool):
                            _ = (delta_base, digest_full)
                            shares = active_shares.pop(staged_dir)
                            keep_copy = baselines.keeps_export(staged_dir)
                            measure_cfg = baselines.node_measure(staged_dir)
                            transports = {"n0": t0, "n1": t1}

                            def run_on_node(items: list[rn.NodeShare]) -> list[Any]:
                                out = []
                                for sh in items:
                                    ndir = node_dir(sh.node, staged_dir)
                                    if version == fail_version["v"] and sh.node == "n1":
                                        # Mark pending as a real node would before failing push.
                                        rb.mark_pending(ndir, rb.BaselineStamp(rk.seq, rk.path))
                                        out.append(ws.WeightStreamError("simulated link drop on n1"))
                                        continue
                                    pusher = rn.create_node_stream_pusher(
                                        transports[sh.node],
                                        peer_id="seed-0",
                                        service=service,
                                        run_id=run_id,
                                        release_key=rk,
                                        staged_dir=ndir,
                                        sender_node_id=sh.node,
                                        total_senders=2,
                                        chunk_bytes=4 * 1024,
                                        max_buffer_bytes=64 * 1024,
                                        encode=encode,
                                    )
                                    out.append(
                                        rn.push_node_share(
                                            ndir,
                                            sh.files,
                                            rk,
                                            pusher,
                                            remove=not keep_copy,
                                            measure=measure_cfg,
                                        )
                                    )
                                return out

                            return rn.publish_direct_node_shares(
                                shares,
                                rk,
                                run_on_node,
                                index_path=node_dir("n0", staged_dir) / rn.INDEX_FILE,
                                log=lambda _line: None,
                                on_results=lambda res: baselines.note_upload(staged_dir, res),
                                encoded=encode is not None,
                            )

                        def commit_manifest(self, record: PolicyRelease) -> dict[str, Any]:
                            ws.push_release_manifest(
                                t0,
                                peer_id="seed-0",
                                service=service,
                                run_id=run_id,
                                release_key=rk,
                                record=asdict(record),
                                sender_node_id="n0",
                                total_senders=2,
                                chunk_bytes=4 * 1024,
                            )
                            return {
                                "delivery_mode": "direct_stream",
                                "direct_stream_bytes": sum((record.files or {}).values()),
                                "direct_ready_nodes": 1,
                                "archive_mode": "off",
                                "archive_state": "off",
                            }

                        def abort(self, *, reason: str = "aborted") -> None:
                            _ = reason

                    return _Sess()

            pub = si.ReleasingPublisher(
                inner=SimpleNamespace(publish=lambda s: None),
                releases=releases,
                export=export,
                read_position=lambda: 5,
                emit=lambda ev, **f: events.append((ev, f)),
                staging=node_roots["n0"],
                releaser=BackgroundReleaser(),
                delta=chain,
                baselines=baselines,
                direct_stream=_ByNodeDirectDriver(),
            )

            # v1 succeeds: both nodes promote current -> r1-v1.
            pub.publish(_State(1, "h1"))
            pub.drain_releases()
            assert rb.current(node_roots["n0"])[1] == rb.BaselineStamp(1, "r1-v1")
            assert rb.current(node_roots["n1"])[1] == rb.BaselineStamp(1, "r1-v1")
            v1_n0_bytes = (node_roots["n0"] / rb.CURRENT / "model-00001.safetensors").read_bytes()
            v1_n1_bytes = (node_roots["n1"] / rb.CURRENT / "model-00002.safetensors").read_bytes()

            # v2 fails on n1: neither node may promote current, and pending dirs are discarded.
            pub.publish(_State(2, "h2"))
            with pytest.raises(Exception, match="simulated link drop on n1"):
                pub.drain_releases()
            assert rb.current(node_roots["n0"])[1] == rb.BaselineStamp(1, "r1-v1")
            assert rb.current(node_roots["n1"])[1] == rb.BaselineStamp(1, "r1-v1")
            assert (node_roots["n0"] / rb.CURRENT / "model-00001.safetensors").read_bytes() == v1_n0_bytes
            assert (node_roots["n1"] / rb.CURRENT / "model-00002.safetensors").read_bytes() == v1_n1_bytes
            assert baselines.stamp == rb.BaselineStamp(1, "r1-v1")
            assert chain.base() is not None and chain.base().release.path == "r1-v1"
            assert not list(node_roots["n0"].glob("v2-*"))
            assert not list(node_roots["n1"].glob("v2-*"))

            # v3 subsequently succeeds cleanly against intact r1-v1 baseline.
            pub.publish(_State(3, "h3"))
            pub.drain_releases()
            assert rb.current(node_roots["n0"])[1] == rb.BaselineStamp(2, "r2-v3")
            assert rb.current(node_roots["n1"])[1] == rb.BaselineStamp(2, "r2-v3")
        finally:
            server.close()
            t0.close()
            t1.close()
            srv_t.close()


def test_direct_stream_off_preserves_legacy_event_schema(tmp_path: Path) -> None:
    """With ``direct_stream=None`` (default), no direct-stream fields appear in events."""
    store = _make_store(tmp_path / "store")
    releases = PolicyReleaseStore(store, keep=3)
    staging = tmp_path / "staging"
    events: list[tuple[str, dict[str, Any]]] = []

    def export(version: int, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model-00001.safetensors").write_bytes(bytes([version]) * 64)

    pub = si.ReleasingPublisher(
        inner=SimpleNamespace(publish=lambda s: None),
        releases=releases,
        export=export,
        read_position=lambda: 0,
        emit=lambda ev, **f: events.append((ev, f)),
        staging=staging,
        releaser=BackgroundReleaser(),
    )
    pub.publish(_State(1, "h1"))
    pub.drain_releases()
    assert releases.last_direct_stream is None
    released = [f for e, f in events if e == "rl_policy_released"]
    assert len(released) == 1
    assert "delivery_mode" not in released[0]
    assert "direct_stream_bytes" not in released[0]
    assert "direct_stream_s" not in released[0]
    assert "archive_mode" not in released[0]


def test_by_node_direct_stream_sync_archive_and_node_flips_backreport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """By-node direct stream with ``archive_mode='sync'`` archives to object store,
    runs per-node ``release_flips`` concurrently with ``push_node_share`` without
    directory races, settles held measurements, and emits ``rl_policy_flips``."""
    run_id = "run-bynode-flips-sync"
    service = ws.service_route(run_id, "seed-0")
    peers: dict[tuple[str, str], tuple[str, int]] = {}

    real_measure = rf.measure_files
    gate = threading.Event()

    def gated_measure(new: Any, old: Any, names: Any = None, *, cancel: Any = None, workers: Any = None) -> dict[str, Any]:
        gate.wait(timeout=5.0)
        return real_measure(new, old, names, cancel=cancel, workers=workers)

    monkeypatch.setattr(rf, "measure_files", gated_measure)

    with ws.MtlsCertAuthority() as ca:
        srv_t = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="sampler", node_id="seed-0", run_id=run_id, role="sampler"),
            peer_endpoints=peers,
        )
        t0 = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="trainer", node_id="n0", run_id=run_id, role="trainer"),
            peer_endpoints=peers,
        )
        t1 = ws.LoopbackMtlsTransport(
            ca=ca,
            identity=ws.PeerIdentity(cluster_id="trainer", node_id="n1", run_id=run_id, role="trainer"),
            peer_endpoints=peers,
        )
        server = ws.DirectStreamReceiverServer(
            srv_t, cache_dir=tmp_path / "recv_cache", run_id=run_id, service=service
        )
        server.start()
        try:
            store = _make_store(tmp_path / "store")
            releases = PolicyReleaseStore(store, keep=3)
            node_roots = {"n0": tmp_path / "n0", "n1": tmp_path / "n1"}
            baselines = rb.ReleaseBaselines(node_roots["n0"], delta=False, measure=True, log=lambda _line: None)
            events: list[tuple[str, dict[str, Any]]] = []
            active_shares: dict[Path, list[rn.NodeShare]] = {}

            def node_dir(node: str, staged: Path) -> Path:
                return staged if node == "n0" else node_roots["n1"] / staged.name

            def settle_nodes(shares: list[rn.NodeShare], staged: Path, stamp: Any, keep: bool, wait_s: float = 0.0):
                def run_settle(items: list[rn.NodeShare], s: str, st: Any, kp: bool, wait_s: float = 0.0) -> list[Any]:
                    out = []
                    for sh in items:
                        nd = node_dir(sh.node, Path(s))
                        held = rf.join_held(nd, wait_s) if (st is not None and wait_s > 0) else []
                        res = rb.settle_measured(nd, None if st is None else st.to_json(), keep=kp)
                        out.append({**res, "flips": [*held, *(res.get("flips") or [])]})
                    return out

                return rn.settle_node_shares(
                    shares, staged, stamp, keep, run_settle, log=lambda _line: None, wait_s=wait_s
                )

            def export(version: int, staged: Path) -> None:
                d0, d1 = node_dir("n0", staged), node_dir("n1", staged)
                d0.mkdir(parents=True, exist_ok=True)
                d1.mkdir(parents=True, exist_ok=True)
                _mxfp4_shard(d0 / "model-00001.safetensors", seed=31, flip_bytes=0 if version == 1 else 12)
                _mxfp4_shard(d1 / "model-00002.safetensors", seed=32, flip_bytes=0 if version == 1 else 20)
                (d0 / "config.json").write_text(json.dumps({"v": version}), encoding="utf-8")
                (d0 / rn.INDEX_FILE).write_text(
                    json.dumps({"weight_map": {"a": "model-00001.safetensors", "b": "model-00002.safetensors"}}),
                    encoding="utf-8",
                )
                reports = [
                    {"rank": 0, "host": "h0", "writer": True, "node": "n0", "files": rn.local_files(d0),
                     "census": rf.census_files(d0)},
                    {"rank": 1, "host": "h1", "writer": True, "node": "n1", "files": rn.local_files(d1),
                     "census": rf.census_files(d1)},
                ]
                shares = rn.node_shares(reports)
                active_shares[staged] = shares
                baselines.note_nodes(
                    staged,
                    reports,
                    lambda stamp, keep, wait_s=0.0: settle_nodes(shares, staged, stamp, keep, wait_s=wait_s),
                )

            def sync_uploader(staged: Path):
                shares = active_shares[staged]

                def upload(prefix: str, encode: Any = None):
                    _ = encode
                    return rn.publish_node_shares(
                        shares,
                        prefix,
                        store.objects,
                        lambda items: [
                            rn.upload_node_share(node_dir(sh.node, staged), sh.files, prefix, store.objects, remove=False)
                            for sh in items
                        ],
                        log=lambda _line: None,
                    )

                return upload

            class _ByNodeSyncDriver:
                archive_mode = "sync"

                def prepare(self, *, seq: int, version: int, path: str, policy_hash: str, staged: Path,
                            encode: Any, baseline: Any):
                    _ = (staged, encode, baseline)
                    rk = ws.ReleaseKey(seq=seq, version=version, path=path, policy_hash=policy_hash)

                    class _Sess:
                        archive_mode = "sync"

                        def push(self, _seq: int, _path: str, staged_dir: Path, *, encode: Any, delta_base: Any,
                                 digest_full: bool):
                            _ = (delta_base, digest_full)
                            shares = active_shares[staged_dir]
                            keep_copy = baselines.keeps_export(staged_dir)
                            measure_cfg = baselines.node_measure(staged_dir)
                            transports = {"n0": t0, "n1": t1}

                            def run_on_node(items: list[rn.NodeShare]) -> list[Any]:
                                out = []
                                for sh in items:
                                    ndir = node_dir(sh.node, staged_dir)
                                    pusher = rn.create_node_stream_pusher(
                                        transports[sh.node],
                                        peer_id="seed-0",
                                        service=service,
                                        run_id=run_id,
                                        release_key=rk,
                                        staged_dir=ndir,
                                        sender_node_id=sh.node,
                                        total_senders=2,
                                        chunk_bytes=4 * 1024,
                                        max_buffer_bytes=64 * 1024,
                                        encode=encode,
                                    )
                                    out.append(
                                        rn.push_node_share(
                                            ndir, sh.files, rk, pusher, remove=not keep_copy, measure=measure_cfg
                                        )
                                    )
                                return out

                            return rn.publish_direct_node_shares(
                                shares,
                                rk,
                                run_on_node,
                                index_path=node_dir("n0", staged_dir) / rn.INDEX_FILE,
                                log=lambda _line: None,
                                on_results=lambda res: baselines.note_upload(staged_dir, res),
                                encoded=encode is not None,
                            )

                        def commit_manifest(self, record: PolicyRelease) -> dict[str, Any]:
                            ws.push_release_manifest(
                                t0,
                                peer_id="seed-0",
                                service=service,
                                run_id=run_id,
                                release_key=rk,
                                record=asdict(record),
                                sender_node_id="n0",
                                total_senders=2,
                                chunk_bytes=4 * 1024,
                            )
                            return {
                                "delivery_mode": "direct_stream",
                                "direct_stream_bytes": sum((record.files or {}).values()),
                                "direct_ready_nodes": 1,
                                "archive_mode": "sync",
                                "archive_state": "synced",
                            }

                        def abort(self, *, reason: str = "aborted") -> None:
                            _ = reason

                    return _Sess()

            def on_emit(ev: str, **f: Any) -> None:
                events.append((ev, f))
                if ev == "rl_policy_released" and f.get("policy_version") == 2:
                    gate.set()

            pub = si.ReleasingPublisher(
                inner=SimpleNamespace(publish=lambda s: None),
                releases=releases,
                export=export,
                read_position=lambda: 7,
                emit=on_emit,
                staging=node_roots["n0"],
                releaser=BackgroundReleaser(),
                uploader=sync_uploader,
                baselines=baselines,
                direct_stream=_ByNodeSyncDriver(),
            )

            pub.publish(_State(1, "h1"))
            pub.drain_releases()
            assert releases.latest() is not None and releases.latest().version == 1

            pub.publish(_State(2, "h2"))
            pub.drain_releases()
            latest = releases.latest()
            assert latest is not None and latest.version == 2
            assert rb.current(node_roots["n0"])[1] == rb.BaselineStamp(2, "r2-v2")
            assert rb.current(node_roots["n1"])[1] == rb.BaselineStamp(2, "r2-v2")

            released = [f for e, f in events if e == "rl_policy_released"]
            assert released[1]["archive_mode"] == "sync"
            assert released[1]["archive_state"] == "synced"
            assert released[1][rf.MEASURE_FIELD] == rf.PENDING

            flips_events = [f for e, f in events if e == rf.FLIPS_EVENT]
            assert len(flips_events) == 1
            assert flips_events[0]["seq"] == 2
            assert flips_events[0][rf.MEASURE_FIELD] == rf.MEASURED
            assert flips_events[0][rf.COUNTS_FIELD]["fp4_codes_changed"] > 0
        finally:
            gate.set()
            server.close()
            t0.close()
            t1.close()
            srv_t.close()

