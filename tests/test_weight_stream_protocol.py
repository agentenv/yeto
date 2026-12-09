"""Tests for direct weight streaming protocol (yeto.rl.weight-stream/v1).

Covers Tasks 1.1-1.3 of the direct-weight-streaming change:
  * Frame codec round-trip for all 9 frame types, bad magic / unknown type /
    malformed header rejection, and strict path-traversal / hidden-control-file
    validation.
  * Per-chunk SHA-256 and optional BLAKE3 negotiation, whole-file SHA-256
    verification, out-of-order os.pwrite staging, persistent .bitmap.bin
    checkpointing, disk_space.check_free preflight, and atomic os.replace READY
    commit.
  * LoopbackMtlsTransport (TLS 1.3 mutual authentication, run_id & role
    binding, untrusted/plaintext rejection, openssl CLI fallback, programmable
    fault injection, 60% disconnect + RESUME incremental transfer, and
    multi-source concurrent shard push).
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import os
import random
import socket
import struct
import time
from pathlib import Path
from typing import Any

import pytest

from yeto.rl.engine import disk_space
from yeto.rl.engine.policy_release import PolicyRelease, RECORD, SCHEMA, check_release_files
from yeto.rl.engine.weight_stream import (
    AuthenticationError,
    BITMAP_FILENAME,
    ByteStream,
    ChunkBitmap,
    DirectReleaseSession,
    DirectStreamReceiverServer,
    DirectStreamSender,
    FRAME_HEADER_FMT,
    FRAME_MAGIC,
    FaultInjector,
    FrameType,
    HASH_BLAKE3,
    HASH_SHA256,
    IntegrityError,
    InvalidPathError,
    LoopbackMtlsTransport,
    MODE_DELTA,
    MODE_FULL,
    MtlsCertAuthority,
    PROTOCOL_VERSION,
    PeerIdentity,
    ProtocolError,
    ReleaseKey,
    SendFileSpec,
    SessionState,
    StreamAbortedError,
    abort_header,
    canonical_manifest_sha256,
    chunk_ack_header,
    chunk_data_header,
    chunk_nack_header,
    compute_chunk_digest,
    compute_file_sha256,
    decode_frame_bytes,
    encode_frame,
    file_meta_header,
    hello_header,
    negotiate_hash_alg,
    read_frame,
    read_frame_into,
    ready_ack_header,
    release_manifest_header,
    resume_header,
    safe_join,
    service_route,
    validate_relative_path,
    write_frame,
)


# ------------------------------------------------------------------ helpers


class _MemoryByteStream(ByteStream):
    """In-memory ByteStream for pure codec unit tests."""

    def __init__(self, initial: bytes = b"", peer: PeerIdentity | None = None) -> None:
        self._buf = io.BytesIO(initial)
        self._out = io.BytesIO()
        self._peer = peer or PeerIdentity("c0", "n0", "run-1", "trainer")

    def read_exact(self, n: int) -> bytes:
        data = self._buf.read(n)
        if len(data) != n:
            raise EOFError(f"short read: {len(data)} < {n}")
        return data

    def readinto_exact(self, buf: bytearray | memoryview) -> int:
        mv = memoryview(buf)
        data = self.read_exact(len(mv))
        mv[:] = data
        return len(mv)

    def write_all(self, data: bytes | bytearray | memoryview) -> None:
        self._out.write(data)

    def written_bytes(self) -> bytes:
        return self._out.getvalue()

    def close_write(self) -> None:
        pass

    def close(self) -> None:
        pass

    def peer_identity(self) -> PeerIdentity:
        return self._peer


def _make_release_files(src_dir: Path, specs: dict[str, bytes]) -> tuple[list[SendFileSpec], dict[str, Any]]:
    src_dir.mkdir(parents=True, exist_ok=True)
    file_specs: list[SendFileSpec] = []
    files_map: dict[str, int] = {}
    sha_map: dict[str, str] = {}
    for rel, content in sorted(specs.items()):
        p = src_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        file_specs.append(SendFileSpec(file_name=rel, local_path=p, wire_sha256=digest, target_sha256=digest))
        files_map[rel] = len(content)
        sha_map[rel] = digest
    return file_specs, {"files": files_map, "file_sha256": sha_map}


def _manifest_record(rk: ReleaseKey, meta: dict[str, Any], *, delta: dict[str, Any] | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "schema": SCHEMA,
        "seq": rk.seq,
        "version": rk.version,
        "policy_hash": rk.policy_hash,
        "path": rk.path,
        "weights": "full",
        "files": meta["files"],
        "file_sha256": None if delta is not None else meta["file_sha256"],
    }
    if delta is not None:
        rec["delta"] = delta
    return rec


def _fake_blake3(data: bytes | bytearray | memoryview) -> str:
    """Deterministic keyed SHA-256 stand-in for testing BLAKE3 negotiation without blake3 wheel."""
    return hashlib.sha256(b"test-blake3-domain:" + bytes(data)).hexdigest()


# ------------------------------------------------------------------ Task 1.1: codec & path validation


def test_all_nine_frame_types_round_trip():
    rk = ReleaseKey(seq=7, version=42, path="r7-v42", policy_hash="abc123def456")
    dummy_sha = "a" * 64
    sample_record = {
        "schema": SCHEMA,
        "seq": 7,
        "version": 42,
        "policy_hash": "abc123def456",
        "path": "r7-v42",
        "files": {"model-00001.safetensors": 8192},
        "file_sha256": {"model-00001.safetensors": dummy_sha},
    }
    bm = ChunkBitmap(10)
    bm.set(0)
    bm.set(5)

    frames = [
        (
            FrameType.HELLO,
            hello_header(
                run_id="run-k31",
                release_key=rk,
                sender_node_id="b300-0",
                sender_role="trainer",
                hash_alg=HASH_SHA256,
                chunk_bytes=4096,
                total_senders=16,
                expected_files={"model-00001.safetensors": 8192},
            ),
            b"",
        ),
        (
            FrameType.RESUME,
            resume_header(
                release_key=rk,
                accepted_hash_alg=HASH_SHA256,
                file_bitmaps={"model-00001.safetensors": bm.to_b64()},
            ),
            b"",
        ),
        (
            FrameType.FILE_META,
            file_meta_header(
                file_name="model-00001.safetensors",
                wire_name="model-00001.safetensors",
                mode=MODE_FULL,
                wire_size=8192,
                target_size=8192,
                target_sha256=dummy_sha,
                wire_sha256=dummy_sha,
                num_chunks=2,
            ),
            b"",
        ),
        (
            FrameType.CHUNK_DATA,
            chunk_data_header(
                release_key=rk,
                file_name="model-00001.safetensors",
                chunk_index=0,
                offset=0,
                length=16,
                encoding=MODE_FULL,
                chunk_digest=hashlib.sha256(b"0123456789abcdef").hexdigest(),
            ),
            b"0123456789abcdef",
        ),
        (
            FrameType.CHUNK_ACK,
            chunk_ack_header(file_name="model-00001.safetensors", chunk_index=0),
            b"",
        ),
        (
            FrameType.CHUNK_NACK,
            chunk_nack_header(file_name="model-00001.safetensors", chunk_index=1, reason="digest_mismatch"),
            b"",
        ),
        (
            FrameType.RELEASE_MANIFEST,
            release_manifest_header(release_key=rk, record=sample_record),
            b"",
        ),
        (
            FrameType.READY_ACK,
            ready_ack_header(release_key=rk, state="ready"),
            b"",
        ),
        (
            FrameType.ABORT,
            abort_header(release_key=rk, reason="cancelled"),
            b"",
        ),
    ]
    assert {ft for ft, _, _ in frames} == set(FrameType)

    # Test encode_frame / decode_frame_bytes as well as stream write_frame / read_frame / read_frame_into.
    writer = _MemoryByteStream()
    for ftype, hdr, payload in frames:
        raw = encode_frame(ftype, hdr, payload, flags=3)
        decoded, consumed = decode_frame_bytes(raw)
        assert consumed == len(raw)
        assert decoded.frame_type == ftype
        assert decoded.flags == 3
        assert decoded.header == hdr
        assert decoded.payload == payload
        write_frame(writer, ftype, hdr, payload, flags=3)

    reader = _MemoryByteStream(writer.written_bytes())
    reusable = bytearray(4096)
    for ftype, hdr, payload in frames:
        got_type, got_flags, got_hdr, got_view = read_frame_into(reader, reusable)
        assert got_type == ftype
        assert got_flags == 3
        assert got_hdr == hdr
        assert bytes(got_view) == payload

    # Also check read_frame helper with optional payload_buf.
    reader2 = _MemoryByteStream(writer.written_bytes())
    for ftype, hdr, payload in frames:
        frame = read_frame(reader2, payload_buf=reusable)
        assert frame.frame_type == ftype
        assert frame.header == hdr
        assert frame.payload == payload


def test_frame_codec_rejects_bad_magic_unknown_type_and_malformed_json():
    # Bad magic
    bad_magic = struct.pack(FRAME_HEADER_FMT, b"BAD!", int(FrameType.HELLO), 0, 2, 0) + b"{}"
    with pytest.raises(ProtocolError, match="bad frame magic"):
        decode_frame_bytes(bad_magic)
    with pytest.raises(ProtocolError, match="bad frame magic"):
        read_frame(_MemoryByteStream(bad_magic))

    # Unknown frame type
    bad_type = struct.pack(FRAME_HEADER_FMT, FRAME_MAGIC, 99, 0, 2, 0) + b"{}"
    with pytest.raises(ProtocolError, match="unknown frame type"):
        decode_frame_bytes(bad_type)

    # Truncated header
    with pytest.raises(ProtocolError, match="truncated"):
        decode_frame_bytes(b"YWS1\x01")

    # Malformed JSON header
    bad_json = struct.pack(FRAME_HEADER_FMT, FRAME_MAGIC, int(FrameType.HELLO), 0, 3, 0) + b"not"
    with pytest.raises(ProtocolError, match="malformed frame JSON"):
        decode_frame_bytes(bad_json)

    # JSON non-object header
    non_obj = struct.pack(FRAME_HEADER_FMT, FRAME_MAGIC, int(FrameType.HELLO), 0, 2, 0) + b"[]"
    with pytest.raises(ProtocolError, match="must be an object"):
        decode_frame_bytes(non_obj)

    # Excessive payload length
    huge = struct.pack(FRAME_HEADER_FMT, FRAME_MAGIC, int(FrameType.CHUNK_DATA), 0, 2, 1024 * 1024 * 1024) + b"{}"
    with pytest.raises(ProtocolError, match="exceeds limit"):
        decode_frame_bytes(huge)


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "..",
        ".",
        "../escape.safetensors",
        "subdir/../../etc/passwd",
        "/etc/passwd",
        "/tmp/model.safetensors",
        "dir/",
        "dir//model.safetensors",
        "dir\\model.safetensors",
        "C:model.safetensors",
        "model\x00.safetensors",
        ".bitmap.bin",
        ".yeto-control",
        ".partial",
        ".complete",
        "sub/.hidden",
        "RELEASE.json",
        "LATEST.json",
        "PENDING.json",
        "BASELINE.json",
        "nested/RELEASE.json",
    ],
)
def test_illegal_paths_and_hidden_control_files_rejected(bad_path: str, tmp_path: Path):
    with pytest.raises(InvalidPathError):
        validate_relative_path(bad_path)
    with pytest.raises(InvalidPathError):
        safe_join(tmp_path, bad_path)


def test_valid_relative_paths_and_safe_join(tmp_path: Path):
    for good in (
        "model-00001-of-00008.safetensors",
        "model.safetensors.index.json",
        "config.json",
        "shards/model-00001.safetensors.ydelta",
    ):
        assert validate_relative_path(good) == good
        joined = safe_join(tmp_path, good)
        assert joined.relative_to(tmp_path.resolve())


def test_chunk_bitmap_rle_round_trip_and_compactness():
    # Empty file (0 chunks)
    bm0 = ChunkBitmap(0)
    assert bm0.is_complete()
    assert ChunkBitmap.from_b64(bm0.to_b64(), expected_num_chunks=0).num_chunks == 0

    # K3.1 414 GB scale (~52,992 chunks of 8 MiB) at 60% contiguous completion -> tiny RLE payload!
    total = 52_992
    bm = ChunkBitmap(total)
    for i in range(int(total * 0.6)):
        bm.set(i)
    encoded = bm.encode_rle()
    assert len(encoded) < 64  # just 2 runs!
    restored = ChunkBitmap.decode_rle(encoded, expected_num_chunks=total)
    assert restored.count_set() == int(total * 0.6)
    assert restored.is_set(0)
    assert restored.is_set(int(total * 0.6) - 1)
    assert not restored.is_set(int(total * 0.6))

    # Sparse / alternating pattern
    bm2 = ChunkBitmap(37)
    for i in range(0, 37, 3):
        bm2.set(i)
    restored2 = ChunkBitmap.from_b64(bm2.to_b64(), expected_num_chunks=37)
    assert restored2.completed_indices() == list(range(0, 37, 3))
    assert restored2.missing_indices() == [i for i in range(37) if i % 3 != 0]


def test_peer_identity_spiffe_uri_round_trip():
    ident = PeerIdentity(cluster_id="b300-east", node_id="node-07", run_id="run-k31-01", role="trainer")
    uri = ident.spiffe_uri()
    parsed = PeerIdentity.from_spiffe_uri(uri)
    assert parsed == ident

    with pytest.raises(AuthenticationError):
        PeerIdentity.from_spiffe_uri("https://example.com/not-spiffe")
    with pytest.raises(AuthenticationError):
        PeerIdentity.from_spiffe_uri("spiffe://wrong.domain/cluster/c/run/r/role/trainer/node/n")


# ------------------------------------------------------------------ Task 1.2: verification, pwrite, disk preflight, READY commit


def test_hash_algorithm_negotiation_and_blake3_per_chunk_with_sha256_file(tmp_path: Path):
    # Unknown alg rejected
    with pytest.raises(ProtocolError, match="unsupported hash"):
        negotiate_hash_alg("md5")

    # Requesting blake3 when only sha256 is supported gracefully falls back to sha256
    assert negotiate_hash_alg(HASH_BLAKE3, supported=(HASH_SHA256,)) == HASH_SHA256
    assert negotiate_hash_alg(HASH_BLAKE3, supported=(HASH_SHA256, HASH_BLAKE3)) == HASH_BLAKE3

    # End-to-end transfer using negotiated blake3 for per-chunk digests + sha256 for whole-file verification
    run_id = "run-blake3"
    rk = ReleaseKey(seq=1, version=1, path="r1-v1", policy_hash="p1")
    src = tmp_path / "src"
    cache = tmp_path / "cache"
    payload = os.urandom(30_000)
    specs, meta = _make_release_files(src, {"model-00001.safetensors": payload})
    record = _manifest_record(rk, meta)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "sampler-0")
    with MtlsCertAuthority() as ca:
        srv_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("pool-a", "sampler-0", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        cli_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("train-a", "trainer-0", run_id, "trainer"),
            peer_endpoints=endpoints,
        )
        server = DirectStreamReceiverServer(
            srv_t, cache_dir=cache, run_id=run_id, service=svc, blake3_hasher=_fake_blake3
        )
        server.start()
        try:
            sender = DirectStreamSender(
                cli_t,
                sender_node_id="trainer-0",
                chunk_bytes=4096,
                hash_alg=HASH_BLAKE3,
                blake3_hasher=_fake_blake3,
            )
            stats = sender.push_release(
                peer_id="sampler-0",
                service=svc,
                run_id=run_id,
                release_key=rk,
                files=specs,
                manifest_record=record,
            )
            assert stats.accepted_hash_alg == HASH_BLAKE3
            sess = server.get_session(rk)
            assert sess is not None
            assert sess.state == SessionState.READY
            assert sess.hash_alg == HASH_BLAKE3
            assert (cache / rk.path / "model-00001.safetensors").read_bytes() == payload
            check_release_files(PolicyRelease.from_record(record), cache / rk.path)
        finally:
            server.close()
            srv_t.close()
            cli_t.close()


def test_out_of_order_pwrite_byte_for_byte_and_atomic_ready_commit(tmp_path: Path):
    run_id = "run-ooo"
    rk = ReleaseKey(seq=2, version=10, path="r2-v10", policy_hash="hash-ooo")
    src = tmp_path / "src"
    cache = tmp_path / "cache"
    rng = random.Random(20261209)
    data_a = rng.randbytes(4096 * 11 + 777)
    data_b = rng.randbytes(4096 * 7 + 13)
    specs, meta = _make_release_files(
        src,
        {
            "model-00001.safetensors": data_a,
            "model-00002.safetensors": data_b,
            "empty.txt": b"",
            "config.json": b'{"architectures":["KimiK3"]}',
        },
    )
    record = _manifest_record(rk, meta)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "sampler-0")
    with MtlsCertAuthority() as ca:
        srv_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("pool-a", "sampler-0", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        cli_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("train-a", "trainer-0", run_id, "trainer"),
            peer_endpoints=endpoints,
        )
        server = DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        server.start()
        try:
            sender = DirectStreamSender(cli_t, sender_node_id="trainer-0", chunk_bytes=4096, ack_window=4)

            def reverse_shuffle(indices: list[int]) -> list[int]:
                out = list(indices)
                rng.shuffle(out)
                return out

            stats = sender.push_release(
                peer_id="sampler-0",
                service=svc,
                run_id=run_id,
                release_key=rk,
                files=specs,
                manifest_record=record,
                chunk_order_fn=reverse_shuffle,
            )
            assert stats.chunks_sent == 12 + 8 + 1
            target = cache / rk.path
            assert target.is_dir()
            assert not (target / BITMAP_FILENAME).exists()
            assert (target / RECORD).is_file()
            assert (target / "model-00001.safetensors").read_bytes() == data_a
            assert (target / "model-00002.safetensors").read_bytes() == data_b
            assert (target / "empty.txt").read_bytes() == b""
            assert (target / "config.json").read_bytes() == b'{"architectures":["KimiK3"]}'
            # Partial directory must be gone after atomic os.replace.
            assert not list(cache.glob(".stream-*.partial"))
            check_release_files(PolicyRelease.from_record(record), target)
        finally:
            server.close()
            srv_t.close()
            cli_t.close()


def test_single_chunk_bit_flip_triggers_nack_and_recovers(tmp_path: Path):
    run_id = "run-nack"
    rk = ReleaseKey(seq=3, version=3, path="r3-v3", policy_hash="hash-nack")
    src = tmp_path / "src"
    cache = tmp_path / "cache"
    payload = bytes(range(256)) * 200  # 51,200 bytes -> 13 chunks of 4096
    specs, meta = _make_release_files(src, {"model-00001.safetensors": payload})
    record = _manifest_record(rk, meta)

    faults = FaultInjector(corrupt_chunks={("model-00001.safetensors", 5): 1})
    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "sampler-0")
    with MtlsCertAuthority() as ca:
        srv_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("pool-a", "sampler-0", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        cli_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("train-a", "trainer-0", run_id, "trainer"),
            peer_endpoints=endpoints,
            faults=faults,
        )
        server = DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        server.start()
        try:
            sender = DirectStreamSender(cli_t, sender_node_id="trainer-0", chunk_bytes=4096, ack_window=4)
            stats = sender.push_release(
                peer_id="sampler-0",
                service=svc,
                run_id=run_id,
                release_key=rk,
                files=specs,
                manifest_record=record,
            )
            assert faults.corruptions_triggered == 1
            assert stats.chunks_retransmitted == 1
            sess = server.get_session(rk)
            assert sess is not None
            assert sess.state == SessionState.READY
            assert sess.stats.chunks_rejected_nack == 1
            assert (cache / rk.path / "model-00001.safetensors").read_bytes() == payload
        finally:
            server.close()
            srv_t.close()
            cli_t.close()


def test_whole_file_sha256_mismatch_rejects_commit_and_keeps_target_clean(tmp_path: Path):
    run_id = "run-badsha"
    rk = ReleaseKey(seq=4, version=4, path="r4-v4", policy_hash="hash-badsha")
    src = tmp_path / "src"
    cache = tmp_path / "cache"
    payload = b"x" * 10_000
    specs, meta = _make_release_files(src, {"model-00001.safetensors": payload})
    # Deliberately lie about wire_sha256 in FILE_META while per-chunk digests still match payload!
    wrong_sha = "f" * 64
    specs[0].wire_sha256 = wrong_sha
    specs[0].target_sha256 = wrong_sha
    record = _manifest_record(rk, {"files": meta["files"], "file_sha256": {"model-00001.safetensors": wrong_sha}})

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "sampler-0")
    with MtlsCertAuthority() as ca:
        srv_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("pool-a", "sampler-0", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        cli_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("train-a", "trainer-0", run_id, "trainer"),
            peer_endpoints=endpoints,
        )
        server = DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        server.start()
        try:
            sender = DirectStreamSender(cli_t, sender_node_id="trainer-0", chunk_bytes=4096, ack_window=1)
            with pytest.raises(StreamAbortedError, match="IntegrityError"):
                sender.push_release(
                    peer_id="sampler-0",
                    service=svc,
                    run_id=run_id,
                    release_key=rk,
                    files=specs,
                    manifest_record=record,
                )
            sess = server.get_session(rk)
            assert sess is not None
            assert sess.state == SessionState.FAILED
            assert sess.failure_reason == "file_sha256_mismatch"
            assert not (cache / rk.path).exists()
            assert not sess.partial_dir.exists()
        finally:
            server.close()
            srv_t.close()
            cli_t.close()


def test_insufficient_disk_space_preflight_rejects_before_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    run_id = "run-enospc"
    rk = ReleaseKey(seq=5, version=5, path="r5-v5", policy_hash="hash-enospc")
    src = tmp_path / "src"
    cache = tmp_path / "cache"
    specs, meta = _make_release_files(src, {"model-00001.safetensors": b"z" * 16_384})
    record = _manifest_record(rk, meta)

    # Simulate only 1 KiB free on disk.
    monkeypatch.setattr(disk_space, "free_bytes", lambda _path: 1024)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "sampler-0")
    with MtlsCertAuthority() as ca:
        srv_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("pool-a", "sampler-0", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        cli_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("train-a", "trainer-0", run_id, "trainer"),
            peer_endpoints=endpoints,
        )
        server = DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        server.start()
        try:
            sender = DirectStreamSender(cli_t, sender_node_id="trainer-0", chunk_bytes=4096)
            with pytest.raises(StreamAbortedError) as exc_info:
                sender.push_release(
                    peer_id="sampler-0",
                    service=svc,
                    run_id=run_id,
                    release_key=rk,
                    files=specs,
                    manifest_record=record,
                )
            assert exc_info.value.reason == "insufficient_disk_space"
            assert not (cache / rk.path).exists()
            assert not list(cache.glob(".stream-*.partial"))
        finally:
            server.close()
            srv_t.close()
            cli_t.close()


def test_malicious_path_traversal_frame_aborts_session_without_escape(tmp_path: Path):
    run_id = "run-escape"
    rk = ReleaseKey(seq=6, version=6, path="r6-v6", policy_hash="hash-escape")
    cache = tmp_path / "cache"
    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "sampler-0")
    with MtlsCertAuthority() as ca:
        srv_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("pool-a", "sampler-0", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        cli_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("train-a", "trainer-0", run_id, "trainer"),
            peer_endpoints=endpoints,
        )
        server = DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        server.start()
        try:
            with cli_t.open_stream("sampler-0", svc, run_id=run_id) as stream:
                write_frame(
                    stream,
                    FrameType.HELLO,
                    hello_header(
                        run_id=run_id,
                        release_key=rk,
                        sender_node_id="trainer-0",
                        chunk_bytes=4096,
                    ),
                )
                resume = read_frame(stream)
                assert resume.frame_type == FrameType.RESUME
                # Craft raw malicious FILE_META bypassing client helper validation.
                write_frame(
                    stream,
                    FrameType.FILE_META,
                    {
                        "file_name": "../outside.safetensors",
                        "wire_name": "../outside.safetensors",
                        "mode": MODE_FULL,
                        "wire_size": 16,
                        "target_size": 16,
                        "target_sha256": "a" * 64,
                        "wire_sha256": "a" * 64,
                        "num_chunks": 1,
                    },
                )
                reply = read_frame(stream)
                assert reply.frame_type == FrameType.ABORT
                assert reply.header["reason"] == "InvalidPathError"
            assert not (tmp_path / "outside.safetensors").exists()
            assert not (cache / rk.path).exists()
            sess = server.get_session(rk)
            assert sess is not None
            assert sess.state == SessionState.ABORTED
            assert not sess.partial_dir.exists()
        finally:
            server.close()
            srv_t.close()
            cli_t.close()


def test_delta_release_materializer_commit_and_missing_base_fallback(tmp_path: Path):
    run_id = "run-delta"
    rk = ReleaseKey(seq=8, version=8, path="r8-v8", policy_hash="hash-delta")
    cache = tmp_path / "cache"
    delta_bytes = b"YDLT-mock-delta-payload" * 300
    wire_sha = hashlib.sha256(delta_bytes).hexdigest()
    target_sha = hashlib.sha256(b"reconstructed-target-bytes").hexdigest()
    peer = PeerIdentity("train", "trainer-0", run_id, "trainer")

    rebuilt_dir = tmp_path / "mirror" / rk.path

    def ok_materializer(release: PolicyRelease, partial_dir: Path) -> Path:
        assert (partial_dir / "model-00001.safetensors.ydelta").read_bytes() == delta_bytes
        rebuilt_dir.mkdir(parents=True, exist_ok=True)
        (rebuilt_dir / "model-00001.safetensors").write_bytes(b"reconstructed-target-bytes")
        return rebuilt_dir

    sess = DirectReleaseSession(cache, rk, run_id=run_id, delta_materializer=ok_materializer)
    sess.handle_hello(
        hello_header(
            run_id=run_id,
            release_key=rk,
            sender_node_id="trainer-0",
            chunk_bytes=4096,
            expected_files={"model-00001.safetensors.ydelta": len(delta_bytes)},
        ),
        peer,
    )
    num_chunks = (len(delta_bytes) + 4095) // 4096
    sess.handle_file_meta(
        file_meta_header(
            file_name="model-00001.safetensors",
            wire_name="model-00001.safetensors.ydelta",
            mode=MODE_DELTA,
            wire_size=len(delta_bytes),
            target_size=len(b"reconstructed-target-bytes"),
            target_sha256=target_sha,
            wire_sha256=wire_sha,
            num_chunks=num_chunks,
            delta_base={"base_seq": 7, "base_path": "r7-v7"},
        )
    )
    for idx in range(num_chunks):
        off = idx * 4096
        chunk = delta_bytes[off : off + 4096]
        ok, _ack = sess.handle_chunk_data(
            chunk_data_header(
                release_key=rk,
                file_name="model-00001.safetensors",
                chunk_index=idx,
                offset=off,
                length=len(chunk),
                encoding=MODE_DELTA,
                chunk_digest=compute_chunk_digest(chunk, HASH_SHA256),
            ),
            chunk,
        )
        assert ok

    delta_rec = _manifest_record(
        rk,
        {"files": {"model-00001.safetensors.ydelta": len(delta_bytes)}, "file_sha256": {}},
        delta={
            "base_seq": 7,
            "base_path": "r7-v7",
            "base_version": 7,
            "ratio": 0.12,
            "files": {
                "model-00001.safetensors": {
                    "mode": "delta",
                    "size": len(b"reconstructed-target-bytes"),
                    "sha256": target_sha,
                }
            },
        },
    )
    ack = sess.handle_release_manifest(release_manifest_header(release_key=rk, record=delta_rec))
    assert ack["state"] == "ready"
    assert sess.state == SessionState.READY
    assert sess.ready_dir == rebuilt_dir

    # Missing base triggers FALLBACK_STORE
    rk2 = ReleaseKey(seq=9, version=9, path="r9-v9", policy_hash="hash-delta2")

    def failing_materializer(_release: PolicyRelease, _partial_dir: Path) -> Path:
        raise FileNotFoundError("delta base r8-v8 missing in mirror")

    sess2 = DirectReleaseSession(cache, rk2, run_id=run_id, delta_materializer=failing_materializer)
    sess2.handle_hello(
        hello_header(run_id=run_id, release_key=rk2, sender_node_id="trainer-0", chunk_bytes=4096),
        peer,
    )
    sess2.handle_file_meta(
        file_meta_header(
            file_name="model-00001.safetensors",
            wire_name="model-00001.safetensors.ydelta",
            mode=MODE_DELTA,
            wire_size=len(delta_bytes),
            target_size=len(b"reconstructed-target-bytes"),
            target_sha256=target_sha,
            wire_sha256=wire_sha,
            num_chunks=num_chunks,
        )
    )
    for idx in range(num_chunks):
        off = idx * 4096
        chunk = delta_bytes[off : off + 4096]
        sess2.handle_chunk_data(
            chunk_data_header(
                release_key=rk2,
                file_name="model-00001.safetensors",
                chunk_index=idx,
                offset=off,
                length=len(chunk),
                encoding=MODE_DELTA,
                chunk_digest=compute_chunk_digest(chunk, HASH_SHA256),
            ),
            chunk,
        )
    delta_rec2 = _manifest_record(
        rk2,
        {"files": {"model-00001.safetensors.ydelta": len(delta_bytes)}, "file_sha256": {}},
        delta={
            "base_seq": 8,
            "base_path": "r8-v8",
            "base_version": 8,
            "ratio": 0.12,
            "files": {
                "model-00001.safetensors": {
                    "mode": "delta",
                    "size": len(b"reconstructed-target-bytes"),
                    "sha256": target_sha,
                }
            },
        },
    )
    with pytest.raises(FileNotFoundError):
        sess2.handle_release_manifest(release_manifest_header(release_key=rk2, record=delta_rec2))
    assert sess2.state == SessionState.FALLBACK_STORE
    assert sess2.failure_reason == "delta_base_missing"
    assert not (cache / rk2.path).exists()


# ------------------------------------------------------------------ Task 1.3: LoopbackMtlsTransport, auth, 60% RESUME


def test_mtls_rejects_untrusted_ca_plaintext_wrong_run_id_and_wrong_role(tmp_path: Path):
    run_id = "run-auth-main"
    rk = ReleaseKey(seq=10, version=10, path="r10-v10", policy_hash="hash-auth")
    src = tmp_path / "src"
    cache = tmp_path / "cache"
    specs, meta = _make_release_files(src, {"model-00001.safetensors": b"secret-weights" * 400})
    record = _manifest_record(rk, meta)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "sampler-0")

    with MtlsCertAuthority() as trusted_ca, MtlsCertAuthority(common_name="rogue-ca") as rogue_ca:
        srv_t = LoopbackMtlsTransport(
            ca=trusted_ca,
            identity=PeerIdentity("pool-a", "sampler-0", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        server = DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        listener = server.start()
        try:
            # 1. Plaintext raw TCP connection must fail TLS handshake.
            host, port = endpoints[("sampler-0", svc)]
            with socket.create_connection((host, port), timeout=5.0) as raw:
                raw.sendall(b"YWS1plaintext-attempt")
                raw.settimeout(2.0)
                try:
                    resp = raw.recv(1024)
                except OSError:
                    resp = b""
                assert not resp.startswith(FRAME_MAGIC)

            # 2. Client signed by an untrusted CA must fail mTLS handshake.
            rogue_t = LoopbackMtlsTransport(
                ca=rogue_ca,
                identity=PeerIdentity("train-rogue", "trainer-rogue", run_id, "trainer"),
                peer_endpoints=endpoints,
                trust_ca_cert_path=trusted_ca.ca_cert_path,
            )
            try:
                rogue_sender = DirectStreamSender(rogue_t, sender_node_id="trainer-rogue", chunk_bytes=4096)
                with pytest.raises((AuthenticationError, OSError)):
                    rogue_sender.push_release(
                        peer_id="sampler-0",
                        service=svc,
                        run_id=run_id,
                        release_key=rk,
                        files=specs,
                        manifest_record=record,
                    )
            finally:
                rogue_t.close()

            # 3. Trusted CA client with wrong run_id in cert must be rejected at HELLO (no partial dir!).
            wrong_run_t = LoopbackMtlsTransport(
                ca=trusted_ca,
                identity=PeerIdentity("train-a", "trainer-other", "run-other-999", "trainer"),
                peer_endpoints=endpoints,
            )
            try:
                with wrong_run_t.open_stream("sampler-0", svc, run_id=run_id) as stream:
                    write_frame(
                        stream,
                        FrameType.HELLO,
                        hello_header(
                            run_id=run_id,
                            release_key=rk,
                            sender_node_id="trainer-other",
                            chunk_bytes=4096,
                        ),
                    )
                    reply = read_frame(stream)
                    assert reply.frame_type == FrameType.ABORT
                    assert reply.header["reason"] == "auth_rejected"
            finally:
                wrong_run_t.close()

            # 4. Trusted CA client with unauthorized role ("sampler") must be rejected at HELLO.
            wrong_role_t = LoopbackMtlsTransport(
                ca=trusted_ca,
                identity=PeerIdentity("pool-a", "sampler-evil", run_id, "sampler"),
                peer_endpoints=endpoints,
            )
            try:
                sender_bad_role = DirectStreamSender(
                    wrong_role_t, sender_node_id="sampler-evil", sender_role="sampler", chunk_bytes=4096
                )
                with pytest.raises(StreamAbortedError) as exc_info:
                    sender_bad_role.push_release(
                        peer_id="sampler-0",
                        service=svc,
                        run_id=run_id,
                        release_key=rk,
                        files=specs,
                        manifest_record=record,
                    )
                assert exc_info.value.reason == "auth_rejected"
            finally:
                wrong_role_t.close()

            # Verify security rejections recorded and ZERO staging/target files created.
            assert len(server.security_rejections) >= 2
            assert server.get_session(rk) is None
            assert not cache.exists() or not list(cache.iterdir())
        finally:
            listener.close()
            server.close()
            srv_t.close()


def test_sixty_percent_disconnect_resume_skips_verified_chunks_and_sends_remaining_forty_percent(tmp_path: Path):
    run_id = "run-resume-60"
    rk = ReleaseKey(seq=11, version=22, path="r11-v22", policy_hash="hash-resume-60")
    src = tmp_path / "src"
    cache = tmp_path / "cache"
    rng = random.Random(12345)
    # 2 files x 10 chunks of 4096 = 20 chunks total; disconnect at 12 chunks = exactly 60%.
    chunk_bytes = 4096
    file1 = rng.randbytes(chunk_bytes * 10)
    file2 = rng.randbytes(chunk_bytes * 10)
    specs, meta = _make_release_files(
        src,
        {
            "model-00001.safetensors": file1,
            "model-00002.safetensors": file2,
        },
    )
    record = _manifest_record(rk, meta)

    faults = FaultInjector(disconnect_after_chunks=12, max_disconnects=1)
    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "sampler-0")

    with MtlsCertAuthority() as ca:
        srv_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("pool-a", "sampler-0", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        cli_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("train-a", "trainer-0", run_id, "trainer"),
            peer_endpoints=endpoints,
            faults=faults,
        )
        server = DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        server.start()
        try:
            sender = DirectStreamSender(cli_t, sender_node_id="trainer-0", chunk_bytes=chunk_bytes, ack_window=1)

            # Attempt 1: severs at exactly 60% (12 of 20 chunks).
            with pytest.raises((ConnectionError, OSError, EOFError)):
                sender.push_release(
                    peer_id="sampler-0",
                    service=svc,
                    run_id=run_id,
                    release_key=rk,
                    files=specs,
                    manifest_record=record,
                )

            assert faults.disconnects_triggered == 1
            assert not (cache / rk.path).exists()

            # Wait briefly for server handler to detach and verify persistent .bitmap.bin on disk!
            sess = server.get_session(rk)
            assert sess is not None
            deadline = time.monotonic() + 3.0
            while sess.state != SessionState.PAUSED and time.monotonic() < deadline:
                time.sleep(0.02)
            assert sess.state == SessionState.PAUSED
            assert sess.bitmap_path.is_file()

            # Verify crash/restart recovery: a brand-new DirectReleaseSession loaded from disk sees exact 60%!
            reloaded = DirectReleaseSession(cache, rk, run_id=run_id)
            assert reloaded.state == SessionState.PAUSED
            verified_chunks = sum(st.bitmap.count_set() for st in reloaded.files.values())
            assert verified_chunks == 12
            reloaded.close()

            # Attempt 2: RESUME handshake skips 60% (12 chunks) and transmits ONLY remaining 40% (8 chunks).
            stats2 = sender.push_release(
                peer_id="sampler-0",
                service=svc,
                run_id=run_id,
                release_key=rk,
                files=specs,
                manifest_record=record,
            )
            assert stats2.chunks_total == 20
            assert stats2.chunks_skipped_resume == 12
            assert stats2.chunks_sent == 8
            assert stats2.bytes_sent == 8 * chunk_bytes

            assert sess.state == SessionState.READY
            assert sess.stats.resumes >= 1
            target = cache / rk.path
            assert (target / "model-00001.safetensors").read_bytes() == file1
            assert (target / "model-00002.safetensors").read_bytes() == file2
            check_release_files(PolicyRelease.from_record(record), target)
        finally:
            server.close()
            srv_t.close()
            cli_t.close()


def test_multi_source_concurrent_shard_push_over_mtls(tmp_path: Path):
    """Simulate 4 trainer nodes pushing disjoint shards concurrently + rank 0 sending manifest."""
    run_id = "run-multisrc"
    rk = ReleaseKey(seq=12, version=30, path="r12-v30", policy_hash="hash-multisrc")
    src = tmp_path / "src"
    cache = tmp_path / "cache"
    rng = random.Random(999)
    raw_files = {
        f"model-{i:05d}-of-00004.safetensors": rng.randbytes(4096 * 5 + i * 111)
        for i in range(1, 5)
    }
    raw_files["model.safetensors.index.json"] = b'{"weight_map":{}}'
    all_specs, meta = _make_release_files(src, raw_files)
    spec_by_name = {s.file_name: s for s in all_specs}
    record = _manifest_record(rk, meta)

    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "seed-0")

    with MtlsCertAuthority() as ca:
        srv_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("pool-a", "seed-0", run_id, "seed"),
            peer_endpoints=endpoints,
        )
        server = DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        server.start()
        senders_t: list[LoopbackMtlsTransport] = []
        try:
            for rank in range(4):
                senders_t.append(
                    LoopbackMtlsTransport(
                        ca=ca,
                        identity=PeerIdentity("b300-cluster", f"trainer-{rank}", run_id, "trainer"),
                        peer_endpoints=endpoints,
                    )
                )

            def push_worker(rank: int) -> None:
                shard_name = f"model-{rank + 1:05d}-of-00004.safetensors"
                sender = DirectStreamSender(
                    senders_t[rank], sender_node_id=f"trainer-{rank}", chunk_bytes=4096, ack_window=4
                )
                sender.push_release(
                    peer_id="seed-0",
                    service=svc,
                    run_id=run_id,
                    release_key=rk,
                    files=[spec_by_name[shard_name]],
                    manifest_record=None,
                    total_senders=4,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(push_worker, r) for r in range(4)]
                for f in futs:
                    f.result()

            # Rank 0 pushes index metadata and final RELEASE_MANIFEST to commit READY.
            rank0_sender = DirectStreamSender(
                senders_t[0], sender_node_id="trainer-0", chunk_bytes=4096, ack_window=4
            )
            rank0_sender.push_release(
                peer_id="seed-0",
                service=svc,
                run_id=run_id,
                release_key=rk,
                files=[spec_by_name["model.safetensors.index.json"]],
                manifest_record=record,
                total_senders=4,
            )

            sess = server.get_session(rk)
            assert sess is not None
            assert sess.state == SessionState.READY
            target = cache / rk.path
            for fname, expected_bytes in raw_files.items():
                assert (target / fname).read_bytes() == expected_bytes
            check_release_files(PolicyRelease.from_record(record), target)
        finally:
            server.close()
            srv_t.close()
            for t in senders_t:
                t.close()


def test_fault_injector_rate_limit_and_drop_chunks_and_openssl_cli_fallback(tmp_path: Path):
    """Verify openssl CLI cert fallback, bandwidth rate limit, and drop_chunks fault."""
    run_id = "run-openssl-cli"
    rk = ReleaseKey(seq=13, version=1, path="r13-v1", policy_hash="hash-cli")
    src = tmp_path / "src"
    cache = tmp_path / "cache"
    payload = b"m" * 16_384
    specs, meta = _make_release_files(src, {"model-00001.safetensors": payload})
    record = _manifest_record(rk, meta)

    faults = FaultInjector(
        bandwidth_limit_bps=500_000.0,  # ~32 ms for 16 KiB
        drop_chunks={("model-00001.safetensors", 2): 1},
    )
    endpoints: dict[tuple[str, str], tuple[str, int]] = {}
    svc = service_route(run_id, "sampler-cli")

    with MtlsCertAuthority(prefer_openssl_cli=True) as ca:
        srv_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("pool-cli", "sampler-cli", run_id, "sampler"),
            peer_endpoints=endpoints,
        )
        cli_t = LoopbackMtlsTransport(
            ca=ca,
            identity=PeerIdentity("train-cli", "trainer-cli", run_id, "trainer"),
            peer_endpoints=endpoints,
            faults=faults,
        )
        server = DirectStreamReceiverServer(srv_t, cache_dir=cache, run_id=run_id, service=svc)
        server.start()
        try:
            sender = DirectStreamSender(cli_t, sender_node_id="trainer-cli", chunk_bytes=4096, ack_window=1)
            # First attempt hits drop_chunks on chunk 2.
            with pytest.raises((ConnectionResetError, OSError)):
                sender.push_release(
                    peer_id="sampler-cli",
                    service=svc,
                    run_id=run_id,
                    release_key=rk,
                    files=specs,
                    manifest_record=record,
                )
            assert faults.drops_triggered == 1

            # Second attempt resumes and succeeds under rate limit.
            t0 = time.monotonic()
            stats = sender.push_release(
                peer_id="sampler-cli",
                service=svc,
                run_id=run_id,
                release_key=rk,
                files=specs,
                manifest_record=record,
            )
            elapsed = time.monotonic() - t0
            assert stats.chunks_skipped_resume == 2
            assert stats.chunks_sent == 2
            assert elapsed >= 0.01  # rate limiter applied
            assert (cache / rk.path / "model-00001.safetensors").read_bytes() == payload
        finally:
            server.close()
            srv_t.close()
            cli_t.close()
